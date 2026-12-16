#include "bvh.h"

#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/rhi/shader_shared.h"

// scalar builds on one thread: parts build on the loading job, the top level on the frame's
#define NO_DOUBLE_PRECISION_SUPPORT
#define NO_THREADED_BUILDS
#define NO_VOXEL_SUPPORT
#define TINYBVH_NO_SIMD
#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace tau::renderer::bvh
{
    namespace
    {
        constexpr u32 NONE = ~0u;
        constexpr f32 FAR = std::numeric_limits<f32>::max();
        // a refit tree's cost over its build's past this: build again
        constexpr f32 REFIT_LOOSENESS = 1.5f;
        static_assert(TAU_BVH_FORCE_NO_OPAQUE == VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR);

        // the deepest part built, for the walk's stack
        std::atomic<u32> g_part_levels = 0;
        std::atomic<bool> g_stack_warned = false;

        // a walk stacks one entry per level below each root: a top level path and a part's
        void check_stack(u32 top_levels)
        {
            const u32 part_levels = g_part_levels.load(std::memory_order_relaxed);
            if (top_levels + part_levels <= TAU_BVH_STACK + 2 || g_stack_warned.exchange(true)) { return; }
            TAU_LOG_WARN("BVH", "{} top level and {} part levels pass the walk's stack of {}: rays may miss",
                         top_levels, part_levels, TAU_BVH_STACK);
        }

        vec3 vmin(vec3 a, vec3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
        vec3 vmax(vec3 a, vec3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

        // the smallest e with 255 * 2^e >= extent, held to normal floats (tinybvh's CWBVHQuantExp)
        i32 quant_exp(f32 extent)
        {
            if (!(extent > 0.0f)) { return -126; }
            const u32 b = std::bit_cast<u32>(extent * (1.0f / 255.0f));
            const i32 e = static_cast<i32>((b >> 23) & 255u) - 127;
            if (e < -126) { return -126; }
            if (e > 125) { return 126; }
            return (b & 0x7FFFFFu) != 0 ? e + 1 : e;
        }

        f32 exp2i(i32 e) { return std::bit_cast<f32>(static_cast<u32>(127 + e) << 23); }

        f32 half_area(vec3 lo, vec3 hi)
        {
            const vec3 d = {std::max(hi.x - lo.x, 0.0f), std::max(hi.y - lo.y, 0.0f), std::max(hi.z - lo.z, 0.0f)};
            return d.x * d.y + d.y * d.z + d.z * d.x;
        }

        // the surface area heuristic's shape: every node's box area over the root's
        f32 tree_cost(const tree_t& tree)
        {
            if (tree.nodes.empty()) { return 0.0f; }
            f32 sum = 0.0f;
            for (const tree_t::node_t& n : tree.nodes) { sum += half_area(n.lo, n.hi); }
            const f32 root = half_area(tree.nodes[0].lo, tree.nodes[0].hi);
            return root > 0.0f ? sum / root : 0.0f;
        }

        // tinybvh's tree, collapsed to 8 wide with up to LEAF_MAX elements a leaf (SplitLeafs holds every leaf to it),
        // renumbered breadth-first from the root (no unused nodes); a leaf root gets a parent
        void collapse(tinybvh::BVH& binary, tree_t& out)
        {
            binary.SplitLeafs(LEAF_MAX);
            tinybvh::MBVH<8> wide;
            wide.leafPrimLimit = LEAF_MAX;
            wide.ConvertFrom(binary, true);

            out.nodes.clear();
            out.prims.assign(binary.primIdx, binary.primIdx + binary.idxCount);
            std::vector<u32> queue = {0};
            const auto add = [&](u32 source)
            {
                const auto& n = wide.mbvhNode[source];
                tree_t::node_t o;
                o.lo = {n.aabbMin.x, n.aabbMin.y, n.aabbMin.z};
                o.hi = {n.aabbMax.x, n.aabbMax.y, n.aabbMax.z};
                if (n.isLeaf())
                {
                    o.first = n.firstTri;
                    o.count = n.triCount;
                }
                return o;
            };
            if (wide.mbvhNode[0].isLeaf())
            {
                tree_t::node_t root = add(0);
                root.first = 0;
                root.count = 0;
                root.children = 1;
                root.child[0] = 1;
                out.nodes.push_back(root);
                out.nodes.push_back(add(0));
                queue.clear();
            }
            for (size_t i = 0; i < queue.size(); i++)
            {
                const auto& n = wide.mbvhNode[queue[i]];
                out.nodes.push_back(add(queue[i]));
                if (n.isLeaf()) { continue; }
                for (u32 c = 0; c < 8; c++)
                {
                    if (n.child[c] == 0) { continue; }
                    out.nodes[i].child[out.nodes[i].children++] = static_cast<u32>(queue.size());
                    queue.push_back(n.child[c]);
                }
            }
        }

        // Ylitie et al.'s greedy assignment: a child goes to the slot of the octant it lies furthest towards
        void assign_slots(const tree_t& tree, const tree_t::node_t& node, u32 slots[8])
        {
            const vec3 centre = {(node.lo.x + node.hi.x) * 0.5f, (node.lo.y + node.hi.y) * 0.5f,
                                 (node.lo.z + node.hi.z) * 0.5f};
            f32 cost[8][8];
            for (u32 i = 0; i < node.children; i++)
            {
                const tree_t::node_t& c = tree.nodes[node.child[i]];
                const vec3 d = {(c.lo.x + c.hi.x) * 0.5f - centre.x, (c.lo.y + c.hi.y) * 0.5f - centre.y,
                                (c.lo.z + c.hi.z) * 0.5f - centre.z};
                for (u32 s = 0; s < 8; s++)
                {
                    cost[s][i] = ((s & 4) ? -d.x : d.x) + ((s & 2) ? -d.y : d.y) + ((s & 1) ? -d.z : d.z);
                }
            }
            bool taken[8] = {};
            bool placed[8] = {};
            for (u32 s = 0; s < 8; s++) { slots[s] = NONE; }
            for (;;)
            {
                f32 best = FAR;
                u32 bs = NONE;
                u32 bi = NONE;
                for (u32 s = 0; s < 8; s++)
                {
                    if (taken[s]) { continue; }
                    for (u32 i = 0; i < node.children; i++)
                    {
                        if (!placed[i] && cost[s][i] < best)
                        {
                            best = cost[s][i];
                            bs = s;
                            bi = i;
                        }
                    }
                }
                if (bs == NONE) { break; }
                taken[bs] = true;
                placed[bi] = true;
                slots[bs] = node.child[bi];
            }
        }

        // q with origin + q * 2^e at or outside the child's side, as floats compute it
        void quantize(f32 origin, f32 scale, f32 lo, f32 hi, u8& qlo, u8& qhi)
        {
            const f32 inv = 1.0f / scale;
            i32 l = std::clamp(static_cast<i32>(std::floor((lo - origin) * inv)), 0, 255);
            while (l > 0 && origin + static_cast<f32>(l) * scale > lo) { l--; }
            i32 h = std::clamp(static_cast<i32>(std::ceil((hi - origin) * inv)), 0, 255);
            while (h < 255 && origin + static_cast<f32>(h) * scale < hi) { h++; }
            qlo = static_cast<u8>(l);
            qhi = static_cast<u8>(h);
        }

        void lay_out(const tree_t& tree, layout_t& out)
        {
            out.order.assign(1, 0);
            out.order.reserve(tree.nodes.size());
            out.slots.clear();
            out.slots.reserve(tree.nodes.size());
            out.child_base.clear();
            out.child_base.reserve(tree.nodes.size());
            out.first_element.clear();
            out.first_element.reserve(tree.nodes.size());
            out.elements.clear();
            out.elements.reserve(tree.prims.size());
            out.depths.assign(1, 0);
            // a depth ends where the queue stood when it began
            u32 depth_end = 1;
            for (size_t i = 0; i < out.order.size(); i++)
            {
                if (i == depth_end)
                {
                    out.depths.push_back(static_cast<u32>(i));
                    depth_end = static_cast<u32>(out.order.size());
                }
                const tree_t::node_t& n = tree.nodes[out.order[i]];
                std::array<u32, 8>& slots = out.slots.emplace_back();
                assign_slots(tree, n, slots.data());
                out.child_base.push_back(static_cast<u32>(out.order.size()));
                out.first_element.push_back(static_cast<u32>(out.elements.size()));
                for (u32 s = 0; s < 8; s++)
                {
                    if (slots[s] == NONE) { continue; }
                    const tree_t::node_t& c = tree.nodes[slots[s]];
                    if (c.count == 0) { out.order.push_back(slots[s]); }
                    else
                    {
                        for (u32 k = 0; k < c.count; k++) { out.elements.push_back(tree.prims[c.first + k]); }
                    }
                }
            }
            out.depths.push_back(static_cast<u32>(out.order.size()));
        }

        void write_node(const tree_t& tree, const u32 slots[8], u32 child_base, u32 element_block, u8* out)
        {
            vec3 lo = {FAR, FAR, FAR};
            vec3 hi = {-FAR, -FAR, -FAR};
            for (u32 s = 0; s < 8; s++)
            {
                if (slots[s] == NONE) { continue; }
                lo = vmin(lo, tree.nodes[slots[s]].lo);
                hi = vmax(hi, tree.nodes[slots[s]].hi);
            }
            if (lo.x > hi.x)
            {
                lo = {};
                hi = {};
            }
            i32 e[3];
            f32 scale[3];
            for (i32 k = 0; k < 3; k++)
            {
                e[k] = quant_exp(hi[k] - lo[k]);
                while (e[k] < 126 && lo[k] + 255.0f * exp2i(e[k]) < hi[k]) { e[k]++; }
                scale[k] = exp2i(e[k]);
            }

            u8 meta[8] = {};
            u8 q[48];
            u8 imask = 0;
            u32 offset = 0;
            for (u32 s = 0; s < 8; s++)
            {
                if (slots[s] == NONE)
                {
                    q[s] = q[s + 8] = q[s + 16] = 255;
                    q[s + 24] = q[s + 32] = q[s + 40] = 0;
                    continue;
                }
                const tree_t::node_t& c = tree.nodes[slots[s]];
                for (u32 k = 0; k < 3; k++)
                {
                    quantize(lo[static_cast<i32>(k)], scale[k], c.lo[static_cast<i32>(k)], c.hi[static_cast<i32>(k)],
                             q[s + k * 8], q[s + 24 + k * 8]);
                }
                if (c.count == 0)
                {
                    imask = static_cast<u8>(imask | (1u << s));
                    meta[s] = static_cast<u8>((1u << 5) | (24u + s));
                    continue;
                }
                const u32 unary = c.count == 1 ? 0b001u : c.count == 2 ? 0b011u : 0b111u;
                meta[s] = static_cast<u8>((unary << 5) | offset);
                offset += c.count;
            }

            const u8 exponents[4] = {static_cast<u8>(e[0] + 127), static_cast<u8>(e[1] + 127),
                                     static_cast<u8>(e[2] + 127), imask};
            std::memcpy(out, &lo, 12);
            std::memcpy(out + 12, exponents, 4);
            std::memcpy(out + 16, &child_base, 4);
            std::memcpy(out + 20, &element_block, 4);
            std::memcpy(out + 24, meta, 8);
            std::memcpy(out + 32, q, 48);
        }

        // element(prim, out) writes one element of element_bytes
        template <class element_f>
        void write_blob(const tree_t& tree, const layout_t& layout, u32 element_bytes, const element_f& element,
                        std::vector<u8>& blob)
        {
            const u32 nodes = static_cast<u32>(layout.order.size());
            const u32 element_blocks = element_bytes / 16;
            blob.resize(size_t(nodes) * NODE_BYTES + layout.elements.size() * element_bytes);
            for (u32 i = 0; i < nodes; i++)
            {
                write_node(tree, layout.slots[i].data(), layout.child_base[i],
                           nodes * (NODE_BYTES / 16) + layout.first_element[i] * element_blocks,
                           blob.data() + size_t(i) * NODE_BYTES);
            }
            u8* const elements = blob.data() + size_t(nodes) * NODE_BYTES;
            for (size_t k = 0; k < layout.elements.size(); k++)
            {
                element(layout.elements[k], elements + k * element_bytes);
            }
        }

        // affine inverse rows; zero when singular (rays through it reach nothing)
        void invert(const vec4 m[3], vec4 out[3])
        {
            const vec3 a = m[0].xyz();
            const vec3 b = m[1].xyz();
            const vec3 c = m[2].xyz();
            const vec3 bc = {b.y * c.z - b.z * c.y, b.z * c.x - b.x * c.z, b.x * c.y - b.y * c.x};
            const vec3 ca = {c.y * a.z - c.z * a.y, c.z * a.x - c.x * a.z, c.x * a.y - c.y * a.x};
            const vec3 ab = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
            const f32 det = a.x * bc.x + a.y * bc.y + a.z * bc.z;
            if (!(std::abs(det) > 1e-30f))
            {
                out[0] = out[1] = out[2] = {};
                return;
            }
            const f32 r = 1.0f / det;
            // the inverse's columns are bc, ca, ab over det: its rows are their components
            const vec3 rows[3] = {
                {bc.x * r, ca.x * r, ab.x * r},
                {bc.y * r, ca.y * r, ab.y * r},
                {bc.z * r, ca.z * r, ab.z * r}
            };
            const vec3 t = {m[0].w, m[1].w, m[2].w};
            for (i32 i = 0; i < 3; i++) { out[i] = {rows[i], -(rows[i].x * t.x + rows[i].y * t.y + rows[i].z * t.z)}; }
        }

        // refit: the layout of the last build, its boxes again
        void encode_top(top_t& top, std::span<const instance_t> instances, std::vector<u8>& blob, bool refit)
        {
            if (!refit)
            {
                lay_out(top.tree, top.layout);
                check_stack(static_cast<u32>(top.layout.depths.size()) - 1);
            }
            write_blob(
                top.tree, top.layout, INSTANCE_BYTES,
                [&](u32 prim, u8* out)
                {
                    const instance_t& inst = instances[prim];
                    vec4 rows[3];
                    invert(inst.world, rows);
                    const u32 bits = u32(inst.mask) | u32(inst.flags) << 8;
                    std::memcpy(out, rows, 48);
                    std::memcpy(out + 48, &inst.blob, 8);
                    std::memcpy(out + 56, &inst.slot, 4);
                    std::memcpy(out + 60, &bits, 4);
                },
                blob);
            top.nodes = static_cast<u32>((blob.size() - instances.size() * INSTANCE_BYTES) / NODE_BYTES);
        }
    } // namespace

    void build_part(std::span<const vec3> positions, std::span<const u32> indices, part_t& out)
    {
        ZoneScopedN("BVH part");
        out = {};
        const u32 prims = static_cast<u32>(indices.size() / 3);
        if (prims == 0 || positions.empty()) { return; }

        // tinybvh reads 16 bytes a vertex
        std::vector<tinybvh::bvhvec4> vertices(positions.size());
        for (size_t i = 0; i < positions.size(); i++)
        {
            vertices[i] = tinybvh::bvhvec4(positions[i].x, positions[i].y, positions[i].z, 0.0f);
        }
        tinybvh::BVH binary;
        binary.Build(
            tinybvh::bvhvec4slice(vertices.data(), static_cast<u32>(vertices.size()), sizeof(tinybvh::bvhvec4)),
            indices.data(), prims);
        tree_t tree;
        collapse(binary, tree);
        layout_t layout;
        lay_out(tree, layout);
        const u32 levels = static_cast<u32>(layout.depths.size()) - 1;
        u32 seen = g_part_levels.load(std::memory_order_relaxed);
        while (levels > seen && !g_part_levels.compare_exchange_weak(seen, levels, std::memory_order_relaxed)) {}
        write_blob(
            tree, layout, TRIANGLE_BYTES,
            [&](u32 prim, u8* dst)
            {
                const vec4 v[3] = {
                    {positions[indices[prim * 3]],     std::bit_cast<f32>(prim)},
                    {positions[indices[prim * 3 + 1]], 0.0f                    },
                    {positions[indices[prim * 3 + 2]], 0.0f                    }
                };
                std::memcpy(dst, v, sizeof(v));
            },
            out.blob);
        out.depths = std::move(layout.depths);
        out.triangles = prims;
        out.nodes = static_cast<u32>((out.blob.size() - size_t(prims) * TRIANGLE_BYTES) / NODE_BYTES);
    }

    void build_top(top_t& top, std::span<const instance_t> instances, std::vector<u8>& blob)
    {
        ZoneScopedN("BVH top build");
        top = {};
        top.instances = static_cast<u32>(instances.size());
        if (instances.empty())
        {
            // a root with every slot empty
            top.tree.nodes.resize(1);
            encode_top(top, instances, blob, false);
            return;
        }
        std::vector<tinybvh::bvhvec4> boxes(instances.size() * 2);
        for (size_t i = 0; i < instances.size(); i++)
        {
            boxes[i * 2] = tinybvh::bvhvec4(instances[i].lo.x, instances[i].lo.y, instances[i].lo.z, 0.0f);
            boxes[i * 2 + 1] = tinybvh::bvhvec4(instances[i].hi.x, instances[i].hi.y, instances[i].hi.z, 0.0f);
        }
        tinybvh::BVH binary;
        binary.BuildAABB(boxes.data(), static_cast<u32>(instances.size()));
        collapse(binary, top.tree);
        top.built_cost = tree_cost(top.tree);
        encode_top(top, instances, blob, false);
    }

    bool refit_top(top_t& top, std::span<const instance_t> instances, std::vector<u8>& blob)
    {
        if (instances.size() != top.instances || instances.empty() || top.tree.nodes.empty()) { return false; }
        ZoneScopedN("BVH top refit");
        std::vector<tree_t::node_t>& nodes = top.tree.nodes;
        for (size_t i = nodes.size(); i-- > 0;)
        {
            tree_t::node_t& n = nodes[i];
            n.lo = {FAR, FAR, FAR};
            n.hi = {-FAR, -FAR, -FAR};
            for (u32 k = 0; k < n.count; k++)
            {
                const instance_t& inst = instances[top.tree.prims[n.first + k]];
                n.lo = vmin(n.lo, inst.lo);
                n.hi = vmax(n.hi, inst.hi);
            }
            for (u32 c = 0; c < n.children; c++)
            {
                n.lo = vmin(n.lo, nodes[n.child[c]].lo);
                n.hi = vmax(n.hi, nodes[n.child[c]].hi);
            }
        }
        if (tree_cost(top.tree) > top.built_cost * REFIT_LOOSENESS) { return false; }
        encode_top(top, instances, blob, true);
        return true;
    }
} // namespace tau::renderer::bvh
