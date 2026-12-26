#include "mesh_cooker.h"

#include "tau/assets/mesh_format.h"
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/os.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <meshoptimizer.h>
#include <vector>

namespace tau::cooker::mesh
{
    namespace
    {
        // a submesh above this is cut into spatial chunks of about the target, each with its own vertices
        constexpr u32 SPLIT_MIN_TRIS = 100000;
        constexpr u32 SPLIT_TARGET_TRIS = 32000;
        // a chain stops around here; each level aims at half the last; a level saving under 15 % ends it
        constexpr u32 LOD_MIN_TRIS = 120;
        constexpr f32 LOD_RATIO = 0.5f;
        constexpr f32 LOD_MIN_GAIN = 0.85f;
        constexpr f32 LOD_TARGET_ERROR = 0.5f;
        // meshoptimizer's suggestion for culling by normal cone
        constexpr f32 MESHLET_CONE_WEIGHT = 0.25f;

        // the core streams come first, in file order
        enum core_e : u32
        {
            POSITION,
            NORMAL,
            UV0,
            TANGENT,
            CORE_COUNT,
        };

        struct stream_t
        {
            mesh_stream_e kind = mesh_stream_e::UV1;
            u32 element_size = 0;
            std::string name;
            std::vector<u8> data;
        };

        // vertices of a submesh or a part: every stream holds vertex_count elements
        struct geometry_t
        {
            std::vector<stream_t> streams;
            std::vector<u32> indices;
            u32 vertex_count = 0;
            // meshopt_SimplifyVertex_Lock on chunk cuts
            std::vector<u8> lock;
        };

        const f32* floats(const stream_t& stream) { return reinterpret_cast<const f32*>(stream.data.data()); }

        template <typename T>
        bool fill(stream_t& stream, const std::vector<T>& values, u32 count)
        {
            stream.data.assign(static_cast<size_t>(count) * stream.element_size, 0);
            if (values.empty() || values.size() * sizeof(T) < stream.data.size()) { return false; }
            std::memcpy(stream.data.data(), values.data(), stream.data.size());
            return true;
        }

        // joints u16 x4 + weights unorm16 x4 summing to 65535, false without both
        bool fill_skin(stream_t& stream, const std::vector<u16>& joints, const std::vector<f32>& weights, u32 count)
        {
            stream.data.assign(static_cast<size_t>(count) * stream.element_size, 0);
            if (joints.size() < static_cast<size_t>(count) * 4 || weights.size() < static_cast<size_t>(count) * 4)
            {
                return false;
            }
            for (u32 v = 0; v < count; v++)
            {
                u16 record[8] = {};
                f32 sum = 0.0f;
                for (u32 i = 0; i < 4; i++) { sum += std::max(weights[v * 4 + i], 0.0f); }
                u32 total = 0;
                u32 largest = 0;
                for (u32 i = 0; i < 4; i++)
                {
                    const f32 w = sum > 0.0f ? std::max(weights[v * 4 + i], 0.0f) / sum : (i == 0 ? 1.0f : 0.0f);
                    record[i] = joints[v * 4 + i];
                    record[4 + i] = static_cast<u16>(std::lround(w * 65535.0f));
                    total += record[4 + i];
                    if (record[4 + i] > record[4 + largest]) { largest = i; }
                }
                // rounding residue on the largest weight
                record[4 + largest] =
                    static_cast<u16>(static_cast<i32>(record[4 + largest]) + 65535 - static_cast<i32>(total));
                std::memcpy(stream.data.data() + static_cast<size_t>(v) * 16, record, 16);
            }
            return true;
        }

        // a copy holding only `vertices`, in that order
        geometry_t gather(const geometry_t& from, const std::vector<u32>& vertices)
        {
            geometry_t to;
            to.vertex_count = static_cast<u32>(vertices.size());
            to.streams.resize(from.streams.size());
            for (size_t s = 0; s < from.streams.size(); s++)
            {
                const stream_t& in = from.streams[s];
                stream_t& out = to.streams[s];
                out.kind = in.kind;
                out.element_size = in.element_size;
                out.name = in.name;
                out.data.resize(vertices.size() * in.element_size);
                for (size_t v = 0; v < vertices.size(); v++)
                {
                    std::memcpy(out.data.data() + v * in.element_size,
                                in.data.data() + static_cast<size_t>(vertices[v]) * in.element_size, in.element_size);
                }
            }
            if (!from.lock.empty())
            {
                to.lock.resize(vertices.size());
                for (size_t v = 0; v < vertices.size(); v++) { to.lock[v] = from.lock[vertices[v]]; }
            }
            return to;
        }

        // every stream and the lock flags through a meshopt remap of `unique` vertices
        void remap_streams(geometry_t& g, const std::vector<u32>& remap, size_t source_count, size_t unique)
        {
            for (stream_t& stream : g.streams)
            {
                std::vector<u8> out(unique * stream.element_size);
                meshopt_remapVertexBuffer(out.data(), stream.data.data(), source_count, stream.element_size,
                                          remap.data());
                stream.data = std::move(out);
            }
            if (!g.lock.empty())
            {
                std::vector<u8> out(unique);
                meshopt_remapVertexBuffer(out.data(), g.lock.data(), source_count, 1, remap.data());
                g.lock = std::move(out);
            }
            g.vertex_count = static_cast<u32>(unique);
        }

        // per-corner tangents, then the vertices split where corners disagree (uv mirror seams)
        void generate_tangents(geometry_t& g)
        {
            const size_t corners = g.indices.size();
            if (corners == 0) { return; }

            std::vector<f32> corner_tangents(corners * 4);
            meshopt_generateTangents(corner_tangents.data(), g.indices.data(), corners, floats(g.streams[POSITION]),
                                     g.vertex_count, 12, floats(g.streams[NORMAL]), 12, floats(g.streams[UV0]), 8, 0);
            // the bitangent it means goes along v, down the image; glTF's normal maps have y up
            for (size_t c = 0; c < corners; c++) { corner_tangents[c * 4 + 3] = -corner_tangents[c * 4 + 3]; }

            // unindexed: one vertex per corner
            geometry_t flat;
            flat.streams = g.streams;
            for (size_t s = 0; s < g.streams.size(); s++)
            {
                const u32 size = g.streams[s].element_size;
                stream_t& out = flat.streams[s];
                out.data.resize(corners * size);
                if (s == TANGENT)
                {
                    std::memcpy(out.data.data(), corner_tangents.data(), out.data.size());
                    continue;
                }
                for (size_t c = 0; c < corners; c++)
                {
                    std::memcpy(out.data.data() + c * size,
                                g.streams[s].data.data() + static_cast<size_t>(g.indices[c]) * size, size);
                }
            }

            std::vector<meshopt_Stream> streams;
            for (const stream_t& stream : flat.streams)
            {
                streams.push_back({stream.data.data(), stream.element_size, stream.element_size});
            }
            std::vector<u32> remap(corners);
            const size_t unique = meshopt_generateVertexRemapMulti(remap.data(), nullptr, corners, corners,
                                                                   streams.data(), streams.size());

            g.indices.resize(corners);
            meshopt_remapIndexBuffer(g.indices.data(), nullptr, corners, remap.data());
            g.streams = std::move(flat.streams);
            remap_streams(g, remap, corners, unique);
        }

        // median splits along the longest axis of the triangle centroids until each range holds at most `target`
        void split_range(u32* order, u32 count, const vec3* centroid, u32 target, std::vector<u32>& ends, u32 base)
        {
            if (count <= target)
            {
                ends.push_back(base + count);
                return;
            }
            vec3 lo = {FLT_MAX, FLT_MAX, FLT_MAX};
            vec3 hi = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (u32 i = 0; i < count; i++)
            {
                const vec3& c = centroid[order[i]];
                lo = {std::min(lo.x, c.x), std::min(lo.y, c.y), std::min(lo.z, c.z)};
                hi = {std::max(hi.x, c.x), std::max(hi.y, c.y), std::max(hi.z, c.z)};
            }
            const vec3 e = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
            const i32 axis = e.x >= e.y && e.x >= e.z ? 0 : (e.y >= e.z ? 1 : 2);
            const u32 half = count / 2;
            std::nth_element(order, order + half, order + count,
                             [&](u32 a, u32 b) { return centroid[a][axis] < centroid[b][axis]; });
            split_range(order, half, centroid, target, ends, base);
            split_range(order + half, count - half, centroid, target, ends, base + half);
        }

        // chunks above SPLIT_MIN_TRIS, positions on a cut locked so neighbouring chunks' LODs keep meeting
        std::vector<geometry_t> split(geometry_t g)
        {
            const u32 tris = static_cast<u32>(g.indices.size() / 3);
            std::vector<geometry_t> pieces;
            if (tris < SPLIT_MIN_TRIS)
            {
                pieces.push_back(std::move(g));
                return pieces;
            }

            const f32* pos = floats(g.streams[POSITION]);
            std::vector<vec3> centroid(tris);
            std::vector<u32> order(tris);
            for (u32 t = 0; t < tris; t++)
            {
                vec3 c;
                for (u32 k = 0; k < 3; k++)
                {
                    const f32* p = pos + static_cast<size_t>(g.indices[t * 3 + k]) * 3;
                    c = {c.x + p[0], c.y + p[1], c.z + p[2]};
                }
                centroid[t] = {c.x / 3.0f, c.y / 3.0f, c.z / 3.0f};
                order[t] = t;
            }
            std::vector<u32> ends;
            split_range(order.data(), tris, centroid.data(), SPLIT_TARGET_TRIS, ends, 0);

            // a position used by more than one chunk (also through a duplicate at a uv seam) is on a cut
            std::vector<u32> pos_id(g.vertex_count);
            std::vector<u32> pos_chunk(g.vertex_count, ~0u);
            std::vector<u8> pos_cut(g.vertex_count, 0);
            meshopt_generatePositionRemap(pos_id.data(), pos, g.vertex_count, 12);
            u32 begin = 0;
            for (const u32 end : ends)
            {
                for (u32 t = begin; t < end; t++)
                {
                    for (u32 k = 0; k < 3; k++)
                    {
                        const u32 id = pos_id[g.indices[order[t] * 3 + k]];
                        if (pos_chunk[id] != ~0u && pos_chunk[id] != end) { pos_cut[id] = 1; }
                        pos_chunk[id] = end;
                    }
                }
                begin = end;
            }
            g.lock.assign(g.vertex_count, 0);
            for (u32 v = 0; v < g.vertex_count; v++)
            {
                if (pos_cut[pos_id[v]]) { g.lock[v] = meshopt_SimplifyVertex_Lock; }
            }

            std::vector<u32> local(g.vertex_count, ~0u);
            std::vector<u32> touched;
            begin = 0;
            for (const u32 end : ends)
            {
                touched.clear();
                std::vector<u32> indices;
                indices.reserve(static_cast<size_t>(end - begin) * 3);
                for (u32 t = begin; t < end; t++)
                {
                    for (u32 k = 0; k < 3; k++)
                    {
                        const u32 v = g.indices[order[t] * 3 + k];
                        if (local[v] == ~0u)
                        {
                            local[v] = static_cast<u32>(touched.size());
                            touched.push_back(v);
                        }
                        indices.push_back(local[v]);
                    }
                }
                geometry_t& piece = pieces.emplace_back(gather(g, touched));
                piece.indices = std::move(indices);
                for (const u32 v : touched) { local[v] = ~0u; }
                begin = end;
            }
            return pieces;
        }

        void box_of(const f32* positions, u32 count, vec3& lo, vec3& hi)
        {
            lo = {FLT_MAX, FLT_MAX, FLT_MAX};
            hi = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (u32 v = 0; v < count; v++)
            {
                for (u32 c = 0; c < 3; c++)
                {
                    lo[c] = std::min(lo[c], positions[v * 3 + c]);
                    hi[c] = std::max(hi[c], positions[v * 3 + c]);
                }
            }
            if (count == 0) { lo = hi = {0.0f, 0.0f, 0.0f}; }
        }

        void sphere_of(const f32* positions, u32 count, vec3& center, f32& radius)
        {
            center = {};
            radius = 0.0f;
            if (count == 0) { return; }

            vec3 lo = {FLT_MAX, FLT_MAX, FLT_MAX};
            vec3 hi = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (u32 v = 0; v < count; v++)
            {
                const f32* p = positions + static_cast<size_t>(v) * 3;
                lo = {std::min(lo.x, p[0]), std::min(lo.y, p[1]), std::min(lo.z, p[2])};
                hi = {std::max(hi.x, p[0]), std::max(hi.y, p[1]), std::max(hi.z, p[2])};
            }
            center = {(lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f, (lo.z + hi.z) * 0.5f};
            f32 max_sq = 0.0f;
            for (u32 v = 0; v < count; v++)
            {
                const f32* p = positions + static_cast<size_t>(v) * 3;
                const f32 dx = p[0] - center.x;
                const f32 dy = p[1] - center.y;
                const f32 dz = p[2] - center.z;
                max_sq = std::max(max_sq, dx * dx + dy * dy + dz * dz);
            }
            radius = std::sqrt(max_sq);
        }

        // the positions, then each morph target's at weight 1: bounds that hold any single target
        std::vector<f32> deformed_extent(const std::vector<stream_t>& streams, u32 first, u32 count, size_t first_morph)
        {
            const f32* pos = floats(streams[POSITION]) + static_cast<size_t>(first) * 3;
            std::vector<f32> out(pos, pos + static_cast<size_t>(count) * 3);
            for (size_t s = first_morph; s < streams.size(); s += 2)
            {
                const f32* delta = floats(streams[s]) + static_cast<size_t>(first) * 3;
                for (size_t i = 0; i < static_cast<size_t>(count) * 3; i++) { out.push_back(pos[i] + delta[i]); }
            }
            return out;
        }

        // per joint the mesh space box of the vertices it moves (morph extremes included)
        std::vector<f32> joint_boxes(const std::vector<stream_t>& streams, u32 count, size_t skin, size_t first_morph)
        {
            const u8* records = streams[skin].data.data();
            const std::vector<f32> extent = deformed_extent(streams, 0, count, first_morph);
            const size_t copies = extent.size() / (static_cast<size_t>(count) * 3);
            std::vector<f32> boxes;
            for (u32 v = 0; v < count; v++)
            {
                u16 record[8];
                std::memcpy(record, records + static_cast<size_t>(v) * 16, 16);
                for (u32 i = 0; i < 4; i++)
                {
                    if (record[4 + i] == 0) { continue; }
                    const size_t joint = record[i];
                    if (boxes.size() < (joint + 1) * 6)
                    {
                        const size_t from = boxes.size();
                        boxes.resize((joint + 1) * 6);
                        for (size_t b = from; b < boxes.size(); b += 6)
                        {
                            for (u32 c = 0; c < 3; c++)
                            {
                                boxes[b + c] = FLT_MAX;
                                boxes[b + 3 + c] = -FLT_MAX;
                            }
                        }
                    }
                    for (size_t k = 0; k < copies; k++)
                    {
                        const f32* p = extent.data() + (k * count + v) * 3;
                        for (u32 c = 0; c < 3; c++)
                        {
                            boxes[joint * 6 + c] = std::min(boxes[joint * 6 + c], p[c]);
                            boxes[joint * 6 + 3 + c] = std::max(boxes[joint * 6 + 3 + c], p[c]);
                        }
                    }
                }
            }
            // joints moving nothing: an empty box at the origin
            for (size_t b = 0; b < boxes.size(); b += 6)
            {
                if (boxes[b] > boxes[b + 3])
                {
                    std::fill(boxes.begin() + static_cast<std::ptrdiff_t>(b),
                              boxes.begin() + static_cast<std::ptrdiff_t>(b) + 6, 0.0f);
                }
            }
            return boxes;
        }

        // a part's meshlets: records, part-local vertex refs, triangle bytes, and level 0's meshlet per triangle
        struct meshlets_t
        {
            std::vector<mesh_meshlet_t> meshlets;
            std::vector<u32> vertices;
            std::vector<u8> triangles;
            std::vector<u16> primitives;
        };

        // the triangles by the pieces that hang together (vertices at one place are one), in their first one's order
        std::vector<std::vector<u32>> loose_pieces(const std::vector<u32>& indices, const f32* positions,
                                                   u32 vertex_count)
        {
            std::vector<u32> root(vertex_count);
            meshopt_generatePositionRemap(root.data(), positions, vertex_count, 12);
            const auto find = [&](u32 v)
            {
                while (root[v] != v)
                {
                    root[v] = root[root[v]];
                    v = root[v];
                }
                return v;
            };
            for (size_t t = 0; t + 2 < indices.size(); t += 3)
            {
                const u32 a = find(indices[t]);
                root[find(indices[t + 1])] = a;
                root[find(indices[t + 2])] = a;
            }
            std::vector<u32> piece_of(vertex_count, ~0u);
            std::vector<std::vector<u32>> pieces;
            for (size_t t = 0; t + 2 < indices.size(); t += 3)
            {
                u32& piece = piece_of[find(indices[t])];
                if (piece == ~0u)
                {
                    piece = static_cast<u32>(pieces.size());
                    pieces.emplace_back();
                }
                pieces[piece].insert(pieces[piece].end(), indices.begin() + static_cast<std::ptrdiff_t>(t),
                                     indices.begin() + static_cast<std::ptrdiff_t>(t) + 3);
            }
            return pieces;
        }

        // a meshlet as thin along its widest triangle's normal as a pane (both its sides in one): that axis as
        // mesh_meshlet_t::cone holds it, else 0
        u32 pane_axis(const u32* vertices, const u8* triangles, u32 triangle_count, u32 vertex_count,
                      const f32* positions, f32 radius)
        {
            constexpr f32 THIN = 0.1f;
            const auto at = [&](u32 v)
            {
                const f32* p = positions + vertices[v] * 3ull;
                return vec3{p[0], p[1], p[2]};
            };
            vec3 axis = {0.0f, 0.0f, 0.0f};
            for (u32 t = 0; t < triangle_count; t++)
            {
                const vec3 a = at(triangles[t * 3]);
                const vec3 n = cross(at(triangles[t * 3 + 1]) - a, at(triangles[t * 3 + 2]) - a);
                if (dot(n, n) > dot(axis, axis)) { axis = n; }
            }
            const f32 len = length(axis);
            if (!(len > 0.0f)) { return 0; }
            axis = axis * (1.0f / len);
            f32 lo = FLT_MAX;
            f32 hi = -FLT_MAX;
            for (u32 v = 0; v < vertex_count; v++)
            {
                const f32 d = dot(at(v), axis);
                lo = std::min(lo, d);
                hi = std::max(hi, d);
            }
            if (hi - lo > THIN * radius) { return 0; }
            const auto s8 = [](f32 x) { return u32(u8(static_cast<i8>(std::lround(x * 127.0f)))); };
            return s8(axis.x) | s8(axis.y) << 8 | s8(axis.z) << 16;
        }

        // triangles as meshlets appended to `out`; panes: pane_axis where they have no cone
        void append_meshlets(const std::vector<u32>& indices, const f32* positions, u32 vertex_count, bool panes,
                             meshlets_t& out)
        {
            const size_t bound =
                meshopt_buildMeshletsBound(indices.size(), MESHLET_MAX_VERTICES, MESHLET_MAX_TRIANGLES);
            std::vector<meshopt_Meshlet> built(bound);
            std::vector<u32> vertices(bound * MESHLET_MAX_VERTICES);
            std::vector<u8> triangles(bound * MESHLET_MAX_TRIANGLES * 3);
            const size_t n = meshopt_buildMeshlets(built.data(), vertices.data(), triangles.data(), indices.data(),
                                                   indices.size(), positions, vertex_count, 12, MESHLET_MAX_VERTICES,
                                                   MESHLET_MAX_TRIANGLES, MESHLET_CONE_WEIGHT);
            for (size_t i = 0; i < n; i++)
            {
                const meshopt_Meshlet& m = built[i];
                u32* mv = vertices.data() + m.vertex_offset;
                u8* mt = triangles.data() + m.triangle_offset;
                meshopt_optimizeMeshlet(mv, mt, m.triangle_count, m.vertex_count);
                const meshopt_Bounds b =
                    meshopt_computeMeshletBounds(mv, mt, m.triangle_count, positions, vertex_count, 12);

                mesh_meshlet_t& r = out.meshlets.emplace_back();
                r.center = {b.center[0], b.center[1], b.center[2]};
                r.radius = b.radius;
                r.cone = u32(u8(b.cone_axis_s8[0])) | u32(u8(b.cone_axis_s8[1])) << 8 |
                         u32(u8(b.cone_axis_s8[2])) << 16 | u32(u8(b.cone_cutoff_s8)) << 24;
                if (panes && b.cone_cutoff_s8 == 127)
                {
                    r.cone = pane_axis(mv, mt, m.triangle_count, m.vertex_count, positions, b.radius) | 127u << 24;
                }
                r.vertex_offset = static_cast<u32>(out.vertices.size());
                r.triangle_offset = static_cast<u32>(out.triangles.size());
                r.counts = m.vertex_count | m.triangle_count << 8;
                out.vertices.insert(out.vertices.end(), mv, mv + m.vertex_count);
                out.triangles.insert(out.triangles.end(), mt, mt + m.triangle_count * 3);
            }
        }

        // one level's triangles as meshlets appended to `out`; loose: each piece that hangs together on its own
        mesh_lod_t meshlets_of(const std::vector<u32>& indices, const f32* positions, u32 vertex_count, f32 error,
                               bool loose, meshlets_t& out)
        {
            // more pieces (a pile of shards): no pane is worth sorting among them
            constexpr size_t MOST_PIECES = 2048;
            mesh_lod_t lod = {static_cast<u32>(out.meshlets.size()), 0, static_cast<u32>(indices.size() / 3), error};
            std::vector<std::vector<u32>> pieces;
            if (loose) { pieces = loose_pieces(indices, positions, vertex_count); }
            if (pieces.empty() || pieces.size() > MOST_PIECES)
            {
                append_meshlets(indices, positions, vertex_count, loose, out);
            }
            else
            {
                for (const std::vector<u32>& piece : pieces)
                {
                    append_meshlets(piece, positions, vertex_count, true, out);
                }
            }
            lod.meshlet_count = static_cast<u32>(out.meshlets.size()) - lod.first_meshlet;
            return lod;
        }

        // level 0 and the chain below it, as meshlet runs in `out` (transparent: the drawn level's loose pieces apart)
        u32 build_lods(const geometry_t& g, bool transparent, meshlets_t& out, mesh_lod_t* lods)
        {
            const f32* pos = floats(g.streams[POSITION]);
            lods[0] = meshlets_of(g.indices, pos, g.vertex_count, 0.0f, transparent, out);
            // a ray hit's primitive (level 0 in meshlet order) to its meshlet
            for (u32 m = 0; m < lods[0].meshlet_count; m++)
            {
                out.primitives.insert(out.primitives.end(), out.meshlets[m].counts >> 8, static_cast<u16>(m));
            }

            const f32* nrm = floats(g.streams[NORMAL]);
            const f32* uv = floats(g.streams[UV0]);
            std::vector<f32> attr(static_cast<size_t>(g.vertex_count) * 5);
            for (u32 v = 0; v < g.vertex_count; v++)
            {
                std::memcpy(&attr[v * 5ull], nrm + v * 3ull, 12);
                std::memcpy(&attr[v * 5ull + 3], uv + v * 2ull, 8);
            }
            static const f32 weights[5] = {0.5f, 0.5f, 0.5f, 0.25f, 0.25f};
            const u8* lock = g.lock.empty() ? nullptr : g.lock.data();

            const f32 scale = meshopt_simplifyScale(pos, g.vertex_count, 12);
            f32 error = 0.0f;
            std::vector<u32> cur = g.indices;
            std::vector<u32> dst;
            u32 level = 1;
            while (level < MESH_MAX_LODS && cur.size() > LOD_MIN_TRIS * 3)
            {
                dst.resize(cur.size());
                f32 e = 0.0f;
                const size_t target = static_cast<size_t>(static_cast<f32>(cur.size()) * LOD_RATIO) / 3 * 3;
                const size_t n =
                    meshopt_simplifyWithAttributes(dst.data(), cur.data(), cur.size(), pos, g.vertex_count, 12,
                                                   attr.data(), 20, weights, 5, lock, target, LOD_TARGET_ERROR, 0, &e);
                if (n == 0 || static_cast<f32>(n) > static_cast<f32>(cur.size()) * LOD_MIN_GAIN) { break; }

                // a level simplifies the last one: errors add up, conservatively
                error += e * scale;
                dst.resize(n);
                meshopt_optimizeVertexCache(dst.data(), dst.data(), n, g.vertex_count);
                lods[level] = meshlets_of(dst, pos, g.vertex_count, error, false, out);
                cur.swap(dst);
                level++;
            }
            return level;
        }
    } // namespace

    bool write_mesh(const model::mesh_desc_t& mesh, std::span<const submesh_source_t> submeshes,
                    bool generate_missing_tangents, const std::string& output_path)
    {
        // the streams every part carries; extras are written when some submesh has them
        std::vector<stream_t> layout = {
            {mesh_stream_e::UV1,   12, "position", {}},
            {mesh_stream_e::UV1,   12, "normal",   {}},
            {mesh_stream_e::UV1,   8,  "uv0",      {}},
            {mesh_stream_e::UV1,   16, "tangent",  {}},
            {mesh_stream_e::UV1,   8,  {},         {}},
            {mesh_stream_e::COLOR, 16, {},         {}},
            {mesh_stream_e::SKIN,  16, {},         {}},
        };
        constexpr size_t SKIN = CORE_COUNT + 2;
        constexpr size_t FIRST_MORPH = SKIN + 1;

        // morph targets only when every submesh has the mesh's target count
        const size_t target_count = mesh.target_names.size() > 0 ? mesh.target_names.size()
                                    : submeshes.empty()          ? 0
                                                                 : submeshes[0].primitive->targets.size();
        const bool morphs =
            target_count > 0 && std::all_of(submeshes.begin(), submeshes.end(), [&](const submesh_source_t& s)
                                            { return s.primitive->targets.size() == target_count; });
        if (morphs)
        {
            for (size_t t = 0; t < target_count; t++)
            {
                const std::string name = t < mesh.target_names.size() ? mesh.target_names[t] : std::to_string(t);
                layout.push_back({mesh_stream_e::MORPH_POSITION, 12, name, {}});
                layout.push_back({mesh_stream_e::MORPH_NORMAL, 12, name, {}});
            }
        }
        std::vector<bool> present(layout.size(), false);
        for (size_t s = FIRST_MORPH; s < layout.size(); s += 2) { present[s] = true; }

        std::vector<mesh_submesh_record_t> records;
        std::vector<mesh_part_record_t> parts;
        std::vector<geometry_t> part_geometry;
        meshlets_t meshlets;
        u32 vertex_count = 0;

        for (const submesh_source_t& source : submeshes)
        {
            const model::primitive_desc_t& p = *source.primitive;
            const u32 count = p.vertex_count();

            geometry_t g;
            g.vertex_count = count;
            g.streams = layout;
            fill(g.streams[POSITION], p.positions, count);
            const bool has_normals = fill(g.streams[NORMAL], p.normals, count);
            const bool has_uv = fill(g.streams[UV0], p.uv0, count);
            const bool has_tangents = fill(g.streams[TANGENT], p.tangents, count);
            present[CORE_COUNT + 0] = fill(g.streams[CORE_COUNT + 0], p.uv1, count) || present[CORE_COUNT + 0];
            present[CORE_COUNT + 1] = fill(g.streams[CORE_COUNT + 1], p.colors, count) || present[CORE_COUNT + 1];
            const bool skinned = fill_skin(g.streams[SKIN], p.joints, p.weights, count);
            present[SKIN] = skinned || present[SKIN];
            if (morphs)
            {
                for (size_t t = 0; t < target_count; t++)
                {
                    fill(g.streams[FIRST_MORPH + t * 2], p.targets[t].positions, count);
                    present[FIRST_MORPH + t * 2 + 1] =
                        fill(g.streams[FIRST_MORPH + t * 2 + 1], p.targets[t].normals, count) ||
                        present[FIRST_MORPH + t * 2 + 1];
                }
            }
            g.indices.reserve(p.indices.size());
            for (const u32 index : p.indices) { g.indices.push_back(index < count ? index : 0); }

            if (!has_tangents && generate_missing_tangents && has_normals && has_uv) { generate_tangents(g); }

            mesh_submesh_record_t& record = records.emplace_back();
            record.first_part = static_cast<u32>(parts.size());
            // skinned: never chunked
            std::vector<geometry_t> pieces;
            if (skinned) { pieces.push_back(std::move(g)); }
            else
            {
                pieces = split(std::move(g));
            }
            for (geometry_t& piece : pieces)
            {
                if (piece.indices.empty()) { continue; }

                // one fetch order per part, unreferenced vertices dropped
                meshopt_optimizeVertexCache(piece.indices.data(), piece.indices.data(), piece.indices.size(),
                                            piece.vertex_count);
                std::vector<u32> remap(piece.vertex_count);
                const size_t unique = meshopt_optimizeVertexFetchRemap(remap.data(), piece.indices.data(),
                                                                       piece.indices.size(), piece.vertex_count);
                meshopt_remapIndexBuffer(piece.indices.data(), piece.indices.data(), piece.indices.size(),
                                         remap.data());
                remap_streams(piece, remap, piece.vertex_count, unique);

                mesh_part_record_t& part = parts.emplace_back();
                part.submesh = static_cast<u32>(records.size() - 1);
                part.first_vertex = vertex_count;
                part.vertex_count = piece.vertex_count;
                part.first_meshlet = static_cast<u32>(meshlets.meshlets.size());
                part.first_meshlet_vertex = static_cast<u32>(meshlets.vertices.size());
                part.first_meshlet_triangle_byte = static_cast<u32>(meshlets.triangles.size());
                part.first_primitive_meshlet = static_cast<u32>(meshlets.primitives.size());
                meshlets_t own;
                part.lod_count = build_lods(piece, source.transparent, own, part.lods);
                if (own.meshlets.size() > 0xFFFF)
                {
                    TAU_LOG_ERROR("MESH_COOKER", "A part of {} meshlets: more than a u16 names", own.meshlets.size());
                    return false;
                }
                meshlets.meshlets.insert(meshlets.meshlets.end(), own.meshlets.begin(), own.meshlets.end());
                meshlets.vertices.insert(meshlets.vertices.end(), own.vertices.begin(), own.vertices.end());
                meshlets.triangles.insert(meshlets.triangles.end(), own.triangles.begin(), own.triangles.end());
                meshlets.primitives.insert(meshlets.primitives.end(), own.primitives.begin(), own.primitives.end());
                // the next part's runs start 4-aligned (shaders read whole words)
                meshlets.triangles.resize((meshlets.triangles.size() + 3) & ~size_t(3), 0);
                meshlets.primitives.resize((meshlets.primitives.size() + 1) & ~size_t(1), 0);
                const std::vector<f32> extent = deformed_extent(piece.streams, 0, piece.vertex_count, FIRST_MORPH);
                sphere_of(extent.data(), static_cast<u32>(extent.size() / 3), part.local_center, part.local_radius);
                box_of(extent.data(), static_cast<u32>(extent.size() / 3), part.aabb_min, part.aabb_max);
                vertex_count += piece.vertex_count;
                part_geometry.push_back(std::move(piece));
            }
            record.part_count = static_cast<u32>(parts.size()) - record.first_part;
            record.material_guid = source.material_guid;
            record.material_path_length = static_cast<u32>(source.material_path.size());
            record.material_name_length = static_cast<u32>(source.material_name.size());
        }

        // every stream of every part, concatenated
        std::vector<stream_t> all = layout;
        for (size_t s = 0; s < all.size(); s++)
        {
            all[s].data.clear();
            all[s].data.reserve(static_cast<size_t>(vertex_count) * all[s].element_size);
            for (const geometry_t& piece : part_geometry)
            {
                all[s].data.insert(all[s].data.end(), piece.streams[s].data.begin(), piece.streams[s].data.end());
            }
        }

        mesh_header_t header;
        header.vertex_count = vertex_count;
        header.meshlet_count = static_cast<u32>(meshlets.meshlets.size());
        header.meshlet_vertex_count = static_cast<u32>(meshlets.vertices.size());
        header.meshlet_triangle_bytes = static_cast<u32>(meshlets.triangles.size());
        header.primitive_meshlet_count = static_cast<u32>(meshlets.primitives.size());
        header.submesh_count = static_cast<u32>(records.size());
        header.part_count = static_cast<u32>(parts.size());
        const std::vector<f32> extent = deformed_extent(all, 0, vertex_count, FIRST_MORPH);
        sphere_of(extent.data(), static_cast<u32>(extent.size() / 3), header.local_center, header.local_radius);

        byte_writer_t out;
        out.write(header);
        for (size_t i = 0; i < records.size(); i++)
        {
            mesh_submesh_record_t& record = records[i];
            // the submesh's parts are contiguous
            const u32 first_vertex = record.part_count > 0 ? parts[record.first_part].first_vertex : 0;
            const u32 last_vertex = record.part_count > 0
                                        ? parts[record.first_part + record.part_count - 1].first_vertex +
                                              parts[record.first_part + record.part_count - 1].vertex_count
                                        : 0;
            const std::vector<f32> range = deformed_extent(all, first_vertex, last_vertex - first_vertex, FIRST_MORPH);
            sphere_of(range.data(), static_cast<u32>(range.size() / 3), record.local_center, record.local_radius);
            out.write(record);
            out.string(submeshes[i].material_path);
            out.string(submeshes[i].material_name);
        }
        for (const mesh_part_record_t& part : parts) { out.write(part); }
        for (u32 s = 0; s < CORE_COUNT; s++) { out.put(all[s].data.data(), all[s].data.size()); }
        out.put(meshlets.meshlets.data(), meshlets.meshlets.size() * sizeof(mesh_meshlet_t));
        out.put(meshlets.vertices.data(), meshlets.vertices.size() * sizeof(u32));
        out.put(meshlets.triangles.data(), meshlets.triangles.size());
        out.put(meshlets.primitives.data(), meshlets.primitives.size() * sizeof(u16));

        u32 stream_count = 0;
        const auto write_stream =
            [&](mesh_stream_e kind, u32 element_size, u32 count, const std::string& name, const void* data, size_t size)
        {
            out.write(mesh_stream_record_t{kind, element_size, count, static_cast<u32>(name.size())});
            out.string(name);
            out.put(data, size);
            stream_count++;
        };
        for (size_t s = CORE_COUNT; s < all.size(); s++)
        {
            if (present[s])
            {
                write_stream(all[s].kind, all[s].element_size, vertex_count, all[s].name, all[s].data.data(),
                             all[s].data.size());
            }
        }
        if (present[SKIN])
        {
            const std::vector<f32> boxes = joint_boxes(all, vertex_count, SKIN, FIRST_MORPH);
            write_stream(mesh_stream_e::SKIN_BOXES, 24, static_cast<u32>(boxes.size() / 6), {}, boxes.data(),
                         boxes.size() * sizeof(f32));
        }
        if (morphs && !mesh.default_weights.empty())
        {
            write_stream(mesh_stream_e::MORPH_WEIGHTS, sizeof(f32), static_cast<u32>(mesh.default_weights.size()), {},
                         mesh.default_weights.data(), mesh.default_weights.size() * sizeof(f32));
        }

        header.stream_count = stream_count;
        std::memcpy(out.data.data(), &header, sizeof(header));

        return os::write_file_atomic(output_path, out.data);
    }
} // namespace tau::cooker::mesh
