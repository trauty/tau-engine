#include "transparency.h"

#include "tau/profiling.h"
#include "tau/render/classes.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/geometry.h"
#include "tau/render/gi.h"
#include "tau/render/history.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/materials.h"
#include "tau/render/particles.h"
#include "tau/render/post/aa.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/regions.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/stats.h"
#include "tau/render/table.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <span>
#include <utility>
#include <vector>

namespace tau::renderer::transparency
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/transparent.slang";
        constexpr const char* LIGHT_PATH = "engine://assets/shaders/transparent_light.slang";
        // the instance and part tables are read by the mesh shader and the surface rebuild
        // switches: full (the local lights through the medium, dense volumes, per-pixel lights), untested (untested
        // lights around the view a ray each)
        pipelines::family_h g_plain;
        pipelines::family_h g_class;
        pipelines::family_h g_shaded;
        u32 g_max_groups = 65535;
        history::view_map_t<stats_t> g_stats;

        // gpu::TransparentEntry.light: from the froxels
        constexpr u32 NO_LIGHT = ~0u;

        // a visible level-0 meshlet of a transparent instance; dist2: to its sphere's centre, once in order at most the
        // one's before it
        struct item_t
        {
            f32 dist2 = 0.0f;
            u32 slot = 0;
            u32 meshlet = 0;
            u32 instance = 0;
            u32 light = NO_LIGHT;
            vec3 center;
        };
        // a wide flat meshlet: a plane the order goes by
        struct pane_t
        {
            vec3 center;
            vec3 normal;
            f32 radius = 0.0f;
            // its radius by its distance, squared
            f32 wide = 0.0f;
            u32 slot = 0;
            u32 meshlet = 0;
        };
        struct instance_t
        {
            pipelines::pipeline_h pipeline;
            bool two_sided = false;
            // TAU_INSTANCE_CLIPPED: its plane, else none
            vec4 clip = {0.0f, 0.0f, 0.0f, 1.0f};
            // its meshlets' for add_surfaces, while collect holds the tables
            const gpu::Instance* row = nullptr;
            std::span<const vec4> spheres;
            std::span<const u32> cones;
            vec4 box;
            f32 scale = 1.0f;
            // a thin part's thin axis in the world, else 0
            vec3 thin;
        };
        // consecutive entries of one instance and pipeline: a draw, a workgroup per entry
        struct run_t
        {
            u32 slot = 0;
            pipelines::pipeline_h pipeline;
            u32 first = 0;
            u32 count = 0;
            // list_t::surfaces
            u32 surface = 0;
            // a clipped instance's plane: its own parameters
            bool clipped = false;
            vec4 clip = {0.0f, 0.0f, 0.0f, 1.0f};
        };
        // a list's entries far to near (a meshlet | TAU_TRANSPARENT_BACK for its back faces), their runs (the pass
        // carries them), the surfaces its particles are sorted against (none without particles)
        struct list_t
        {
            std::array<vec4, 11> planes;
            u32 plane_count = 0;
            std::vector<gpu::TransparentEntry> entries;
            std::vector<run_t> runs;
            std::vector<gpu::ParticleSurface> surfaces;
            u32 drawn = 0;
            u32 meshlets = 0;
        };
        // a view's build: its own list, then one per view region (regions::list's order)
        std::vector<item_t> g_items;
        std::vector<instance_t> g_instances;
        std::vector<pane_t> g_panes;
        // the order's panes: at most, their radius at least (m), and as a share of their distance
        constexpr size_t MOST_PANES = 96;
        constexpr f32 MIN_PANE = 0.25f;
        constexpr f32 WIDE_PANE = 0.02f;
        std::vector<list_t> g_lists;
        // where an item's distance falls behind the one before it
        struct gap_t
        {
            f32 ratio = 0.0f;
            u32 item = 0;
        };
        std::vector<gap_t> g_gaps;
        // past each surface's last item
        std::vector<u32> g_ends;

        // the GI at the vertices of the instances drawn (transparent_light.slang), a block of meshlets each: kept while
        // they are drawn, blended over LIGHT_HISTORY s (the probes change in steps)
        constexpr const char* LIGHT_NAME = "TransparentLight";
        constexpr f32 LIGHT_HISTORY = 0.2f;
        // a wider meshlet (m): too few vertices for its light, the froxels' instead
        constexpr f32 LIGHT_RADIUS = 0.5f;
        // meshlets at most (3 KB each); frames unseen until a block is given away, a meshlet's light old
        constexpr u32 LIGHT_MOST = 4096;
        constexpr u32 BLOCK_FRAMES = 120;
        constexpr u32 LIGHT_FRAMES = 8;
        struct block_t
        {
            u32 part = 0;
            u32 first = 0;
            u32 count = 0;
            u64 used = 0;
        };
        struct lights_t
        {
            // by the instance's scene and slot
            std::map<std::pair<const render_scene_t*, u32>, block_t> blocks;
            // per meshlet of the buffer the frame its light is from, 0: none
            std::array<u64, LIGHT_MOST> seen = {};
            // the frame that found no room
            u64 full = ~0ull;
            // frame::noise_frame, fewer than before: started over (measure::start)
            u32 noise_frame = 0;
            // this build's: the meshlets to light
            std::vector<gpu::TransparentLightEntry> updates;
            graph::buffer_h buffer;
        };
        lights_t g_lights;
        pipelines::pipeline_h g_light;
        struct light_pass_t
        {
            VkDeviceAddress entries = 0;
            graph::buffer_h light;
            u32 count = 0;
            u32 view_hash = 0;
        };

        // its runs after it (graph::pass_list)
        struct pass_t
        {
            frame::world_targets_t::lights_t lights;
            VkDeviceAddress entries = 0;
            // a view region's: its exit, its pixel count skipping the draws when empty
            vec4 clip = {0.0f, 0.0f, 0.0f, 1.0f};
            graph::buffer_h predicate;
            u32 region = 0;
            u32 view_hash = 0;
            bool fog = false;
            particles::sprites_t sprites;
            graph::image_h depth;
            graph::buffer_h light;
        };

        struct copy_t
        {
            graph::image_h from;
            graph::image_h to;
            VkExtent2D extent{};
        };

        // an instance's block; none: no room
        block_t* find_block(const render_scene_t* scene, u32 slot, u32 part, u32 meshlets)
        {
            const u64 frame = frame::frame_number();
            auto& blocks = g_lights.blocks;
            const auto known = blocks.find({scene, slot});
            if (known != blocks.end())
            {
                block_t& b = known->second;
                b.used = frame;
                if (b.part == part && b.count == meshlets) { return &b; }
                blocks.erase(known);
            }
            if (meshlets > LIGHT_MOST || g_lights.full == frame) { return nullptr; }
            std::erase_if(blocks, [&](const auto& b) { return b.second.used + BLOCK_FRAMES < frame; });
            std::vector<std::pair<u32, u32>> taken;
            for (const auto& [key, b] : blocks) { taken.push_back({b.first, b.count}); }
            std::sort(taken.begin(), taken.end());
            u32 at = 0;
            for (const auto& [first, count] : taken)
            {
                if (first - at >= meshlets) { break; }
                at = first + count;
            }
            if (at + meshlets > LIGHT_MOST)
            {
                g_lights.full = frame;
                return nullptr;
            }
            std::fill_n(g_lights.seen.begin() + at, meshlets, 0ull);
            return &(blocks[{scene, slot}] = {part, at, meshlets, frame});
        }

        // a meshlet's light, brought up to date once a frame
        u32 light_of(const block_t& b, u32 slot, u32 meshlet)
        {
            const u64 frame = frame::frame_number();
            u64& seen = g_lights.seen[b.first + meshlet];
            if (seen != frame)
            {
                const bool fresh = seen == 0 || seen + LIGHT_FRAMES < frame;
                g_lights.updates.push_back({slot, meshlet, b.first + meshlet, fresh ? 1u : 0u});
                seen = frame;
            }
            return b.first + meshlet;
        }

        void record_light(const graph::record_ctx_t& rc, const void* data)
        {
            const light_pass_t& p = *static_cast<const light_pass_t*>(data);
            if (!pipelines::bind(rc, g_light, frame::view_globals_offset(p.view_hash))) { return; }
            const gpu::TransparentLightParams params = {
                .entries = p.entries,
                .light = graph::address(*rc.graph, p.light),
                .blend = std::min(frame::history_dt() / LIGHT_HISTORY, 1.0f),
            };
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, p.count, 1, 1);
        }

        // the GI at this build's meshlets, before the lists that draw them
        void add_light(graph::graph_t& g, const frame::world_targets_t& w, u32 view_hash)
        {
            if (g_lights.blocks.empty()) { return; }
            g_lights.buffer = graph::persistent_buffer(
                g, LIGHT_NAME, {u64(LIGHT_MOST) * TAU_MESHLET_MAX_VERTICES * sizeof(gpu::TransparentVertexLight)});
            if (graph::restarted(g, g_lights.buffer))
            {
                for (gpu::TransparentLightEntry& e : g_lights.updates) { e.fresh = 1; }
                for (u64& seen : g_lights.seen) { seen = seen == frame::frame_number() ? seen : 0; }
            }
            if (g_lights.updates.empty()) { return; }
            const light_pass_t d = {
                .entries = upload_frame_data(g_lights.updates.data(),
                                             g_lights.updates.size() * sizeof(gpu::TransparentLightEntry)),
                .light = g_lights.buffer,
                .count = static_cast<u32>(g_lights.updates.size()),
                .view_hash = view_hash,
            };
            const graph::pass_h pass = graph::add_pass(g, "TransparentLight", &record_light, d);
            graph::use(g, pass, g_lights.buffer, graph::access_e::STORAGE_READ_WRITE);
            frame::use_tables(g, pass, w);
            gi::use(g, pass, w);
        }

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            gpu::TransparentParams params = {
                .lights = light_grid::refs(*rc.graph, p.lights),
                .fog = p.fog ? 1u : 0u,
                .light = p.light.valid() ? graph::address(*rc.graph, p.light) : 0,
                .clip = p.clip,
                .object_clip = {0.0f, 0.0f, 0.0f, 1.0f},
            };
            const VkDeviceAddress address = upload_frame_data(&params, sizeof(params));
            const u32 globals = frame::view_globals_offset(p.view_hash);
            regions::begin_if_seen(rc, p.predicate, p.region);
            pipelines::pipeline_h bound;
            const VkDeviceAddress sprites = p.sprites.pieces != 0 ? particles::upload(rc, p.sprites, p.depth) : 0;
            u32 piece = 0;
            for (const run_t& r : graph::pass_list<pass_t, run_t>(data))
            {
                // the particles behind its surface
                for (; piece < p.sprites.pieces && piece <= r.surface; piece++)
                {
                    particles::draw(rc, p.sprites, sprites, piece);
                    bound = {};
                }
                if (!(r.pipeline == bound))
                {
                    if (!pipelines::bind(rc, r.pipeline, globals)) { continue; }
                    // the mesh or vertex shader culls the side an entry does not draw
                    pipelines::set_raster(rc.cmd, pipelines::raster_mode_e::TWO_SIDED);
                    bound = r.pipeline;
                }
                VkDeviceAddress run_params = address;
                if (r.clipped)
                {
                    params.object_clip = r.clip;
                    run_params = upload_frame_data(&params, sizeof(params));
                }
                for (u32 at = 0; at < r.count; at += g_max_groups)
                {
                    pipelines::push(rc.cmd, {run_params,
                                             p.entries + VkDeviceAddress(r.first + at) * sizeof(gpu::TransparentEntry),
                                             r.slot, 0});
                    pipelines::draw_groups(rc.cmd, std::min(r.count - at, g_max_groups), 1);
                }
            }
            for (; piece < p.sprites.pieces; piece++) { particles::draw(rc, p.sprites, sprites, piece); }
            regions::end_if_seen(rc, p.region);
        }

        void record_copy(const graph::record_ctx_t& rc, const void* data)
        {
            const copy_t& c = *static_cast<const copy_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const VkImageCopy region = {
                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .extent = {c.extent.width, c.extent.height, 1},
            };
            vkCmdCopyImage(rc.cmd, graph::image(g, c.from), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, graph::image(g, c.to),
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        }

        // the class's kernel, the plain one without a class; invalid: not built
        pipelines::pipeline_h pipeline_of(u32 material_class, u32 switches)
        {
            if (material_class >= TAU_MATERIAL_CLASS_MAX) { return pipelines::kernel(g_plain, switches); }
            return pipelines::kernel(classes::shaded(material_class) ? g_shaded : g_class, switches, material_class);
        }

        vec3 to_world_normal(const gpu::Instance& inst, const vec3& v)
        {
            vec3 out;
            for (i32 r = 0; r < 3; r++)
            {
                const vec4& n = inst.normal.rows[r];
                out[r] = n.x * v.x + n.y * v.y + n.z * v.z;
            }
            const f32 len = length(out);
            return len > 0.0f ? out * (1.0f / len) : vec3{0.0f, 0.0f, 0.0f};
        }

        // the axis a part is less than a tenth as thick along as along the others, in the world; else 0
        vec3 thin_axis(const gpu::Instance& inst, const vec3& half)
        {
            constexpr f32 THIN = 0.1f;
            const vec4* m = inst.world.rows;
            vec3 size;
            for (i32 i = 0; i < 3; i++) { size[i] = half[i] * length(vec3{m[0][i], m[1][i], m[2][i]}); }
            const i32 a = size.x <= size.y && size.x <= size.z ? 0 : size.y <= size.z ? 1 : 2;
            if (size[a] > THIN * std::min(size[(a + 1) % 3], size[(a + 2) % 3])) { return {0.0f, 0.0f, 0.0f}; }
            vec3 axis = {0.0f, 0.0f, 0.0f};
            axis[a] = 1.0f;
            return to_world_normal(inst, axis);
        }

        // the normal of a flat meshlet, of a pane's (both its sides in one) or of a thin part's (else 0)
        vec3 flat_normal(const instance_t& in, u32 meshlet)
        {
            if (meshlet >= in.cones.size()) { return {0.0f, 0.0f, 0.0f}; }
            const u32 cone = in.cones[meshlet];
            const auto part = [&](u32 shift) { return static_cast<f32>(static_cast<i8>(cone >> shift)); };
            // within ~2 degrees, the cone's rounding aside
            constexpr f32 FLAT = 6.0f;
            // no cone: the axis is a pane's (mesh_meshlet_t::cone)
            constexpr f32 PANE = 127.0f;
            const vec3 axis = {part(0), part(8), part(16)};
            if ((part(24) > FLAT && part(24) != PANE) || dot(axis, axis) == 0.0f) { return in.thin; }
            return to_world_normal(*in.row, axis);
        }

        // a meshlet's sphere in the world, its flat_normal
        gpu::ParticleSurface surface_of(const item_t& it)
        {
            const instance_t& in = g_instances[it.instance];
            gpu::ParticleSurface out = {};
            out.center = it.center;
            out.radius = (it.meshlet < in.spheres.size() ? in.spheres[it.meshlet] : in.box).w * in.scale;
            out.distance = std::sqrt(it.dist2);
            out.normal = flat_normal(in, it.meshlet);
            return out;
        }

        // the items first .. last far to near: what lies behind a pane before it, what lies in front after it, pane by
        // pane from `pane` on; what no pane divides by the distance (ties by slot and meshlet: the same order every
        // run). Their centres' distances alone would swap a wide pane with what it covers as the camera moves; this
        // order changes only as the camera passes a pane's plane, where the pane is seen edge-on
        void order(const vec3& eye, size_t first, size_t last, size_t pane)
        {
            using it_t = std::vector<item_t>::iterator;
            const auto at = [](size_t i) { return g_items.begin() + static_cast<std::ptrdiff_t>(i); };
            for (; pane < g_panes.size() && last - first > 1; pane++)
            {
                const pane_t& p = g_panes[pane];
                const f32 side = dot(p.normal, eye - p.center);
                const it_t behind = std::partition(at(first), at(last), [&](const item_t& i)
                                                   { return dot(p.normal, i.center - p.center) * side < 0.0f; });
                const it_t self = std::partition(behind, at(last), [&](const item_t& i)
                                                 { return i.slot == p.slot && i.meshlet == p.meshlet; });
                order(eye, first, static_cast<size_t>(behind - g_items.begin()), pane + 1);
                first = static_cast<size_t>(self - g_items.begin());
            }
            std::sort(at(first), at(last),
                      [](const item_t& a, const item_t& b)
                      {
                          if (a.dist2 != b.dist2) { return a.dist2 > b.dist2; }
                          return a.slot != b.slot ? a.slot < b.slot : a.meshlet < b.meshlet;
                      });
        }

        // a into b when both lie in one plane: a window's meshlets
        bool merge_flat(gpu::ParticleSurface& a, const gpu::ParticleSurface& b)
        {
            constexpr f32 SAME_NORMAL = 0.999f;
            const vec3 between = b.center - a.center;
            const f32 reach = std::max(a.radius, b.radius);
            if (std::abs(dot(a.normal, b.normal)) < SAME_NORMAL || std::abs(dot(between, a.normal)) > 0.05f * reach)
            {
                return false;
            }
            const f32 apart = length(between);
            if (apart + b.radius <= a.radius) { return true; }
            const f32 radius = std::max(0.5f * (apart + a.radius + b.radius), b.radius);
            if (apart > 0.0f) { a.center = a.center + between * ((radius - a.radius) / apart); }
            a.radius = radius;
            return true;
        }

        // the sorted items as the surfaces the particles go between, each a meshlet; past the limit the ones closest
        // behind each other are one, by its plane or else its distance alone
        void add_surfaces(list_t& out)
        {
            constexpr u32 MOST = TAU_PARTICLE_PIECES - 1;
            const u32 count = static_cast<u32>(g_items.size());
            g_ends.clear();
            if (count <= MOST)
            {
                for (u32 i = 1; i <= count; i++) { g_ends.push_back(i); }
            }
            else
            {
                g_gaps.clear();
                for (u32 i = 1; i < count; i++)
                {
                    g_gaps.push_back({g_items[i - 1].dist2 / std::max(g_items[i].dist2, 1e-12f), i});
                }
                std::nth_element(g_gaps.begin(), g_gaps.begin() + (MOST - 1), g_gaps.end(),
                                 [](const gap_t& a, const gap_t& b)
                                 { return a.ratio != b.ratio ? a.ratio > b.ratio : a.item < b.item; });
                for (u32 i = 0; i < MOST - 1; i++) { g_ends.push_back(g_gaps[i].item); }
                std::sort(g_ends.begin(), g_ends.end());
                g_ends.push_back(count);
            }
            u32 first = 0;
            for (const u32 end : g_ends)
            {
                gpu::ParticleSurface s = surface_of(g_items[first]);
                for (u32 i = first + 1; i < end; i++)
                {
                    if (!merge_flat(s, surface_of(g_items[i])))
                    {
                        s.radius = 0.0f;
                        break;
                    }
                }
                s.distance = 0.5f * (std::sqrt(g_items[first].dist2) + std::sqrt(g_items[end - 1].dist2));
                out.surfaces.push_back(s);
                first = end;
            }
        }

        // what collect holds while it reads the scene, in scene.cpp's order
        struct tables_t
        {
            table::locked_t<const table::table_t> instances;
            geometry::parts_lock_t parts;
            materials::rows_lock_t materials;
        };

        // an instance's level-0 meshlets inside planes into g_items, its wide flat ones into g_panes
        void add_items(const render_scene_t& scene, const tables_t& tables, u32 slot, const vec3& eye,
                       std::span<const vec4> planes, u32 switches, bool with_light)
        {
            const gpu::Instance& inst = *tables.instances.row<gpu::Instance>(0, slot);
            if ((inst.flags & TAU_INSTANCE_REMOVED) != 0) { return; }
            const geometry::part_cull_t part = tables.parts.cull(inst.part);
            if (part.level0_meshlets == 0) { return; }
            const gpu::MaterialRow row = tables.materials.row(inst.material);
            if ((row.flags & TAU_MATERIAL_DOMAIN_MASK) != TAU_MATERIAL_DOMAIN_TRANSPARENT) { return; }

            // the world box of the part's box
            const vec4* m = inst.world.rows;
            const vec3 center = (part.aabb_min + part.aabb_max) * 0.5f;
            const vec3 half = (part.aabb_max - part.aabb_min) * 0.5f;
            vec3 lo, hi;
            for (i32 r = 0; r < 3; r++)
            {
                const f32 c = m[r].x * center.x + m[r].y * center.y + m[r].z * center.z + m[r].w;
                const f32 e = std::abs(m[r].x) * half.x + std::abs(m[r].y) * half.y + std::abs(m[r].z) * half.z;
                lo[r] = c - e;
                hi[r] = c + e;
            }
            // out of view, but wide: its panes still divide the others, or turning away would change their order
            const bool visible = box_in_planes(planes, lo, hi);
            const vec3 to_box = (lo + hi) * 0.5f - eye;
            if (!visible && length(hi - lo) < WIDE_PANE * length(to_box)) { return; }
            const pipelines::pipeline_h pipeline = pipeline_of(row.material_class, switches);
            if (pipelines::get(pipeline) == VK_NULL_HANDLE) { return; }

            // the spheres in world space (radius by the largest axis scale); none kept: the part's box
            const std::span<const vec4> spheres = tables.parts.spheres(inst.part);
            f32 scale = 0.0f;
            for (i32 c = 0; c < 3; c++)
            {
                scale = std::max(scale, m[0][c] * m[0][c] + m[1][c] * m[1][c] + m[2][c] * m[2][c]);
            }
            scale = std::sqrt(scale);
            const bool clipped = (inst.flags & TAU_INSTANCE_CLIPPED) != 0;
            const vec4 clip = clipped ? *tables.instances.row<vec4>(3, slot) : vec4(0.0f, 0.0f, 0.0f, 1.0f);
            const instance_t in = {
                pipeline,
                (row.flags & TAU_MATERIAL_DOUBLE_SIDED) != 0,
                clip,
                &inst,
                spheres,
                tables.parts.cones(inst.part),
                {center.x, center.y, center.z, length(half)},
                scale,
                thin_axis(inst, half)
            };
            const u32 instance = static_cast<u32>(g_instances.size());
            const size_t before = g_items.size();
            block_t* block = nullptr;
            bool no_block = !with_light;
            for (u32 i = 0; i < part.level0_meshlets; i++)
            {
                const vec4 s = i < spheres.size() ? spheres[i] : vec4{center.x, center.y, center.z, length(half)};
                const vec3 c = {m[0].x * s.x + m[0].y * s.y + m[0].z * s.z + m[0].w,
                                m[1].x * s.x + m[1].y * s.y + m[1].z * s.z + m[1].w,
                                m[2].x * s.x + m[2].y * s.y + m[2].z * s.z + m[2].w};
                const f32 r = s.w * scale;
                if (clip.x * c.x + clip.y * c.y + clip.z * c.z + clip.w < -r) { continue; }
                const vec3 to = c - eye;
                const f32 dist2 = dot(to, to);
                if (r >= MIN_PANE && r * r >= WIDE_PANE * WIDE_PANE * dist2)
                {
                    const vec3 normal = flat_normal(in, i);
                    if (dot(normal, normal) > 0.0f)
                    {
                        g_panes.push_back({c, normal, r, r * r / std::max(dist2, 1e-6f), slot, i});
                    }
                }
                if (!visible || !sphere_in_planes(planes, c, r)) { continue; }
                u32 light = NO_LIGHT;
                if (r <= LIGHT_RADIUS && !no_block)
                {
                    if (!block) { block = find_block(&scene, slot, inst.part, part.level0_meshlets); }
                    no_block = block == nullptr;
                    if (block) { light = light_of(*block, slot, i); }
                }
                g_items.push_back({dist2, slot, i, instance, light, c});
            }
            if (g_items.size() != before) { g_instances.push_back(in); }
        }

        // g_items far to near from eye (order), g_panes the ones that divided them
        void sort_items(const vec3& eye)
        {
            // the widest in the view are kept; the widest in the world go first: they divide the most, and in one order
            // from everywhere
            if (g_panes.size() > MOST_PANES)
            {
                std::nth_element(g_panes.begin(), g_panes.begin() + MOST_PANES, g_panes.end(),
                                 [](const pane_t& a, const pane_t& b) { return a.wide > b.wide; });
                g_panes.resize(MOST_PANES);
            }
            std::sort(g_panes.begin(), g_panes.end(),
                      [](const pane_t& a, const pane_t& b)
                      {
                          if (a.radius != b.radius) { return a.radius > b.radius; }
                          return a.slot != b.slot ? a.slot < b.slot : a.meshlet < b.meshlet;
                      });
            order(eye, 0, g_items.size(), 0);
            // the particles between go by the distances: never more than what is drawn before
            for (size_t i = 1; i < g_items.size(); i++)
            {
                g_items[i].dist2 = std::min(g_items[i].dist2, g_items[i - 1].dist2);
            }
        }

        // g_items as entries, each double-sided one's back faces before its front faces, in runs of one instance and
        // pipeline (and surface: with_surfaces)
        void add_runs(list_t& out, bool with_surfaces)
        {
            u32 surface = 0;
            for (u32 i = 0; i < g_items.size(); i++)
            {
                const item_t& it = g_items[i];
                const instance_t& in = g_instances[it.instance];
                while (with_surfaces && i >= g_ends[surface]) { surface++; }
                if (out.runs.empty() || out.runs.back().slot != it.slot || !(out.runs.back().pipeline == in.pipeline) ||
                    out.runs.back().surface != surface)
                {
                    const bool clipped = in.clip.x != 0.0f || in.clip.y != 0.0f || in.clip.z != 0.0f;
                    out.runs.push_back(
                        {it.slot, in.pipeline, static_cast<u32>(out.entries.size()), 0, surface, clipped, in.clip});
                }
                if (in.two_sided) { out.entries.push_back({it.meshlet | TAU_TRANSPARENT_BACK, it.light}); }
                out.entries.push_back({it.meshlet, it.light});
                out.runs.back().count += in.two_sided ? 2 : 1;
            }
        }

        // the scene's transparent instances inside the list's planes: its entries and runs, its surfaces
        void collect(render_scene_t& scene, const vec3& eye, u32 switches, bool with_surfaces, bool with_light,
                     list_t& out)
        {
            g_items.clear();
            g_instances.clear();
            g_panes.clear();
            const tables_t tables = {table::lock(std::as_const(scene.instances)), geometry::lock_parts(),
                                     materials::lock_rows()};
            for (const u32 slot : scene.transparent)
            {
                add_items(scene, tables, slot, eye, {out.planes.data(), out.plane_count}, switches, with_light);
            }
            sort_items(eye);
            if (with_surfaces) { add_surfaces(out); }
            add_runs(out, with_surfaces);
            out.drawn = static_cast<u32>(g_instances.size());
            out.meshlets = static_cast<u32>(g_items.size());
        }

        // a list's particles, then its draws over v.scene_color against depth (the view's, or a region's own: its
        // camera, exit and grids)
        void add_draws(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t, const list_t& list,
                       pass_t data, bool full, bool with_particles, stats_t& view_stats)
        {
            using graph::access_e;
            data.lights = w.lights;
            const u32 region = data.region;
            if (region != 0 && region <= TAU_REGIONS_MAX && t.region_grids[region - 1].lights.valid())
            {
                data.lights.grid = t.region_grids[region - 1].lights;
                data.lights.center = t.region_grids[region - 1].center;
            }
            if (with_particles)
            {
                data.sprites = particles::add(g, w, t,
                                              {
                                                  .view_hash = data.view_hash,
                                                  .region = region,
                                                  .planes = {list.planes.data(), list.plane_count},
                                                  .clip = data.clip,
                                                  .surfaces = list.surfaces,
                                                  .lights = data.lights,
                                                  .full = full,
                                                  .fogged = data.fog
                });
            }
            const bool glass = !list.runs.empty();
            const bool sprites = data.sprites.pieces != 0;
            if (!glass && !sprites) { return; }
            // with regions every list draws against a depth of its own
            if (!(data.depth == t.scene_depth)) { regions::add_depth(g, t, region, data.depth); }
            if (sprites) { particles::add_layers(g, t, data.sprites, data.depth); }

            const char* name = region != 0 ? (glass ? "RegionTransparency" : "RegionParticles")
                                           : (glass ? "Transparency" : "Particles");
            if (glass)
            {
                data.entries =
                    upload_frame_data(list.entries.data(), list.entries.size() * sizeof(gpu::TransparentEntry));
            }
            const graph::pass_h pass = graph::add_pass(g, name, &record, data, std::span<const run_t>(list.runs));
            graph::use(g, pass, t.scene_color, access_e::COLOR_READ_WRITE);
            graph::use(g, pass, data.depth, access_e::DEPTH_READ);
            if (sprites) { particles::use(g, pass, data.sprites, data.depth); }
            if (data.predicate.valid()) { graph::use(g, pass, data.predicate, access_e::CONDITIONAL); }
            if (!glass) { return; }
            if (data.light.valid()) { graph::use(g, pass, data.light, access_e::STORAGE_READ); }
            if (region != 0) { volumetrics::use_region_grid(g, pass); }
            frame::use_tables(g, pass, w);
            light_grid::use(g, pass, data.lights);
            dir_light_shadows::use(g, pass, t.dir_light);
            light_shadows::use(g, pass, w.local_shadows);
            sky::use(g, pass, w.sky);
            gi::use(g, pass, w);
            reflection_probes::use(g, pass, w);
            volumetrics::use(g, pass, t);

            view_stats.drawn += list.drawn;
            view_stats.meshlets += list.meshlets;
            view_stats.regions += region != 0 ? 1 : 0;
            if (!list.surfaces.empty()) { view_stats.merged += list.meshlets - static_cast<u32>(list.surfaces.size()); }
            for (const run_t& r : list.runs) { view_stats.draws += (r.count + g_max_groups - 1) / g_max_groups; }
        }

        // before the first pass that blends over the opaque image: t.scene_color becomes a target of its own: the lit
        // image stays the reuse source, the fogged one stays where the anti-aliasing reads it; true: copied
        bool own_target(graph::graph_t& g, frame::view_targets_t& t, bool fogged)
        {
            using graph::access_e;
            const bool keep_opaque = aa::reads_opaque(t.view.aa_mode);
            if (t.composite || (fogged && !keep_opaque)) { return false; }
            const VkExtent2D extent = graph::extent(g, t.scene_color);
            const graph::image_h out =
                graph::create_image(g, "SceneComposite",
                                    {.format = graph::format(g, t.scene_color),
                                     .width = extent.width,
                                     .height = extent.height,
                                     .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT});
            const graph::pass_h pass =
                graph::add_pass(g, "SceneCopy", &record_copy, copy_t{t.scene_color, out, extent});
            graph::use(g, pass, t.scene_color, access_e::TRANSFER_SRC);
            graph::use(g, pass, out, access_e::TRANSFER_DST, graph::load_e::DONT_CARE);
            if (keep_opaque) { t.opaque_color = t.scene_color; }
            t.scene_color = out;
            t.composite = true;
            return true;
        }
    } // namespace

    void init()
    {
        g_plain = pipelines::find_family(SHADER_PATH, "fs_transparent_plain", {"full", "untested"});
        g_class = pipelines::find_family(SHADER_PATH, "fs_transparent", {"full", "untested"});
        g_shaded = pipelines::find_family(SHADER_PATH, "fs_transparent_shaded", {"full", "untested"});
        g_light = pipelines::find(LIGHT_PATH, "cs_transparent_light");
        g_max_groups = pipelines::max_groups();
    }

    void shutdown()
    {
        g_plain = {};
        g_class = {};
        g_shaded = {};
        g_items = {};
        g_instances = {};
        g_panes = {};
        g_lists = {};
        g_gaps = {};
        g_ends = {};
        g_light = {};
        g_lights = {};
        g_stats.clear();
    }

    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t, render_scene_t* scene,
               bool fogged)
    {
        const frame::render_view_t& view = t.view;
        stats_t& view_stats = g_stats.get(view.name_hash);
        view_stats = {};
        const bool with_particles = particles::any(t);
        if (!t.scene_color.valid() || !t.scene_depth.valid()) { return; }
        view_stats.listed = scene ? static_cast<u32>(scene->transparent.size()) : 0;
        const bool glass = view_stats.listed != 0 && t.settings->debug.lighting.transparency;
        if (!glass && !with_particles) { return; }
        ZoneScoped;
        const bool full = (w.lights.count > 0 && volumetrics::lights_in_medium()) || volumetrics::dense_media() ||
                          t.fog.lights.valid();
        const bool untested = light_shadows::untested_in_view(w, view.name_hash);
        const u32 switches = (full ? 1u : 0u) | (untested ? 2u : 0u);
        g_lights.updates.clear();
        g_lights.buffer = {};
        // runs repeat from measure::start on
        if (frame::noise_frame() < g_lights.noise_frame) { g_lights.blocks.clear(); }
        g_lights.noise_frame = frame::noise_frame();
        const bool with_light = w.gi.irradiance.valid() && pipelines::get(g_light) != VK_NULL_HANDLE;
        // the view's list, then its regions': each through its pyramid (the exit, the surface's edges) from its camera
        const std::span<const regions::region_t> region_list =
            t.regions.count > 0 ? regions::list() : std::span<const regions::region_t>{};
        g_lists.resize(1 + region_list.size());
        bool any = with_particles;
        for (size_t i = 0; i < g_lists.size(); i++)
        {
            const regions::region_t* r = i > 0 ? &region_list[i - 1] : nullptr;
            list_t& list = g_lists[i];
            list.entries.clear();
            list.runs.clear();
            list.surfaces.clear();
            const frame::render_view_t& from = r ? r->view : view;
            frustum_planes(from.view_proj, list.planes.data());
            if (r) { std::copy_n(r->planes, 5, list.planes.data() + 6); }
            list.plane_count = r ? 11 : 6;
            if (glass) { collect(*scene, from.position, switches, with_particles, with_light, list); }
            any = any || !list.runs.empty();
        }
        if (!any) { return; }

        view_stats.copied = own_target(g, t, fogged);
        if (glass) { add_light(g, w, view.name_hash); }
        const graph::buffer_h light = g_lights.buffer;

        // with regions every list draws against a depth of its own: the deepest level first, the view's last
        graph::image_h depth = t.scene_depth;
        if (!region_list.empty())
        {
            const VkExtent2D extent = graph::extent(g, t.scene_depth);
            VkClearValue nearest = {};
            nearest.depthStencil.depth = 1.0f;
            depth = graph::create_image(g, "RegionDepth",
                                        {.format = graph::format(g, t.scene_depth),
                                         .width = extent.width,
                                         .height = extent.height,
                                         .clear = nearest});
            for (u32 level = regions::levels(); level >= 1; level--)
            {
                for (size_t i = 0; i < region_list.size(); i++)
                {
                    const regions::region_t& r = region_list[i];
                    if (r.level != level) { continue; }
                    // particles only where the last read back found pixels: a region that comes into sight a few
                    // frames late, one out of it costs nothing
                    add_draws(g, w, t, g_lists[1 + i],
                              {.clip = r.planes[0],
                               .predicate = t.regions.counts,
                               .region = r.id,
                               .view_hash = r.view_hash,
                               .fog = fogged,
                               .depth = depth,
                               .light = light},
                              full, with_particles && regions::pixels(r.view_hash) != 0, view_stats);
                }
            }
        }
        add_draws(g, w, t, g_lists[0], {.view_hash = view.name_hash, .fog = fogged, .depth = depth, .light = light},
                  full, with_particles, view_stats);
    }

    stats_t stats(u32 view_hash)
    {
        const stats_t* s = g_stats.find(view_hash);
        return s ? *s : stats_t{};
    }

    void write_stats(u32 view_hash, stats::sink_t& out)
    {
        const stats_t* s = g_stats.find(view_hash);
        if (!s || s->listed == 0) { return; }
        out.line("transparent: {} instances, {} drawn, {} meshlets in {} draws{}{}{}", s->listed, s->drawn, s->meshlets,
                 s->draws,
                 s->merged != 0 ? fmt::format(", {} too many to sort particles between", s->merged) : std::string(),
                 s->regions != 0 ? fmt::format(", {} view regions drawing theirs", s->regions) : std::string(),
                 s->copied ? ", image under them copied" : "");
    }
} // namespace tau::renderer::transparency
