#include "regions.h"

#include "tau/hash.h"
#include "tau/render/history.h"
#include "tau/render/rebase.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/stats.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/readback.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <string>
#include <vector>

namespace tau::renderer::regions
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/regions.slang";
        // the region image's ids and the mask's shared counters
        constexpr u32 MAX_REGIONS = TAU_REGIONS_MAX;
        // the exit plane pushed out: the exit's own mesh (drawn in its z = 0 plane) stays behind it
        constexpr f32 EXIT_OFFSET = 1e-3f;
        // the view's finest light grid cascade's reach from its camera: a region camera past it gets grids of its own
        constexpr f32 FINE_GRID_REACH = TAU_LIGHT_GRID_BASE_CELL * 0.5f * f32(TAU_WORLD_GRID_DIM);

        pipelines::pipeline_h g_mask;
        pipelines::pipeline_h g_args;
        pipelines::pipeline_h g_reset;
        pipelines::pipeline_h g_normals;
        pipelines::pipeline_h g_depth;
        std::vector<region_t> g_list;
        u32 g_levels = 0;
        // the drawn regions' keys (view_hash) and to_world by id - 1: this frame's, last frame's (ViewRegion.prev_id's
        // source)
        std::vector<u32> g_keys;
        std::vector<u32> g_prev_keys;
        std::vector<mat4> g_worlds;
        std::vector<mat4> g_prev_worlds;
        // the main view rebased this frame (history.h): last frame's camera carried by g_carry
        bool g_carried = false;
        mat4 g_carry;
        // last frame's region ids no region continues after a rebase
        constexpr u8 REBASE_NONE = 254;
        // a rebased region continues last frame's region whose to_world is this close (a moving link's step)
        constexpr f32 MATCH_TURN = 0.05f;
        constexpr f32 MATCH_DISTANCE = 0.5f;

        // the regions' pixel counts read back (a frame or two late): the keys each copy's slots hold, the newest
        // count per key
        readback::persistent_t g_counts_readback;
        std::vector<u32> g_counts_keys[MAX_FRAMES_IN_FLIGHT];
        std::vector<std::pair<u32, u32>> g_pixels;

        void collect_counts()
        {
            u32 slot = 0;
            const auto* counts = static_cast<const gpu::RegionCount*>(readback::take(g_counts_readback, &slot));
            if (!counts) { return; }
            g_pixels.clear();
            const std::vector<u32>& keys = g_counts_keys[slot];
            for (size_t i = 0; i < keys.size(); i++) { g_pixels.push_back({keys[i], counts[i].count}); }
        }

        void record_counts_readback(const graph::record_ctx_t& rc, const void* data)
        {
            const graph::buffer_h counts = *static_cast<const graph::buffer_h*>(data);
            readback::record(rc.cmd, g_counts_readback, graph::buffer(*rc.graph, counts));
        }

        struct pass_t
        {
            gpu::RegionParams params{};
            graph::image_h vis;
            graph::image_h ids;
            graph::image_h normal;
            graph::image_h depth;
            graph::buffer_h clusters;
            graph::buffer_h counts;
            u32 view_hash = 0;
            VkExtent2D extent{};
        };

        gpu::RegionParams resolved(const graph::graph_t& g, const pass_t& p)
        {
            gpu::RegionParams o = p.params;
            o.clusters = p.clusters.valid() ? graph::address(g, p.clusters) : 0;
            o.counts = p.counts.valid() ? graph::address(g, p.counts) : 0;
            o.vis = p.vis.valid() ? graph::storage_id(g, p.vis) : 0;
            o.ids = graph::storage_id(g, p.ids);
            o.normal = p.normal.valid() ? graph::storage_id(g, p.normal) : 0;
            o.depth = p.depth.valid() ? graph::sampled_id(g, p.depth) : 0;
            return o;
        }

        void record_compute(const graph::record_ctx_t& rc, const void* data, pipelines::pipeline_h pipeline,
                            u32 groups_x, u32 groups_y)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const gpu::RegionParams params = resolved(*rc.graph, p);
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, groups_x, groups_y, 1);
        }

        void record_mask(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            record_compute(rc, data, g_mask, (p.extent.width + 7) / 8, (p.extent.height + 7) / 8);
        }

        void record_args(const graph::record_ctx_t& rc, const void* data) { record_compute(rc, data, g_args, 1, 1); }

        void record_normals(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            record_compute(rc, data, g_normals, (p.extent.width + 7) / 8, (p.extent.height + 7) / 8);
        }

        void record_reset(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const gpu::RegionParams params = resolved(*rc.graph, p);
            if (!pipelines::bind(rc, g_reset, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDraw(rc.cmd, 3, 1, 0, 0);
        }

        void record_depth(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const gpu::RegionParams params = resolved(*rc.graph, p);
            if (!pipelines::bind(rc, g_depth, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            begin_if_seen(rc, p.counts, p.params.first);
            vkCmdDraw(rc.cmd, 6, 1, 0, 0);
            end_if_seen(rc, p.params.first);
        }

        void record_counts_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const graph::buffer_h counts = *static_cast<const graph::buffer_h*>(data);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, counts), 0, VK_WHOLE_SIZE, 0);
        }

        void record_ids_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const graph::image_h ids = *static_cast<const graph::image_h*>(data);
            const VkClearColorValue zero = {};
            const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(rc.cmd, graph::image(*rc.graph, ids), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1,
                                 &range);
        }

        // in front of the surface, inside the camera's frustum and the parent's pyramid (null: none)
        bool sees(const scene_view_link_t& l, const vec3& cam, const mat4& view_proj, const vec4* pyramid)
        {
            if (dot(cam - l.center, l.normal) <= 0.0f) { return false; }
            u32 out[5] = {};
            for (const vec3& c : l.corners)
            {
                const vec4 h = view_proj * vec4(c, 1.0f);
                out[0] += h.x < -h.w ? 1u : 0u;
                out[1] += h.x > h.w ? 1u : 0u;
                out[2] += h.y < -h.w ? 1u : 0u;
                out[3] += h.y > h.w ? 1u : 0u;
                out[4] += h.w <= 0.0f ? 1u : 0u;
            }
            for (const u32 o : out)
            {
                if (o == 4) { return false; }
            }
            if (!pyramid) { return true; }
            for (u32 k = 0; k < 6; k++)
            {
                u32 behind = 0;
                for (const vec3& c : l.corners) { behind += dot(pyramid[k].xyz(), c) + pyramid[k].w < 0.0f ? 1u : 0u; }
                if (behind == 4) { return false; }
            }
            return true;
        }

        // the far side seen from cam (far side coordinates) through the link carried by through: the exit plane (pushed
        // out), then the four edges; the sixth open
        void pyramid(const scene_view_link_t& l, const mat4& through, const vec3& cam, vec4 out[6])
        {
            const vec3 n = normalize(transform_dir(through, l.normal * -1.0f));
            const vec3 c = transform_point(through, l.center);
            out[0] = vec4(n, -dot(n, c) - EXIT_OFFSET);
            vec3 far[4];
            for (u32 i = 0; i < 4; i++) { far[i] = transform_point(through, l.corners[i]); }
            // the edges face the rectangle's middle (the link's origin can lie on an edge: its side flipped with
            // the camera's slightest move)
            const vec3 middle = (far[0] + far[1] + far[2] + far[3]) * 0.25f;
            for (u32 i = 0; i < 4; i++)
            {
                vec3 e = cross(far[i] - cam, far[(i + 1) % 4] - cam);
                const f32 len = length(e);
                e = len > 1e-12f ? e * (1.0f / len) : vec3();
                if (dot(e, middle - cam) < 0.0f) { e = e * -1.0f; }
                out[1 + i] = vec4(e, -dot(e, cam));
            }
            out[5] = vec4(0.0f, 0.0f, 0.0f, 1.0f);
        }

        u32 region_hash(u64 key, u32 parent_hash)
        {
            u64 h = hash_bytes64("view region"_h64, &key, sizeof(key));
            h = hash_bytes64(h, &parent_hash, sizeof(parent_hash));
            return static_cast<u32>(h ^ (h >> 32));
        }

        // the region last frame (its id; 0: the view's own) whose to_world matches world, none: -1
        i32 match(const mat4& world)
        {
            i32 best = -1;
            f32 best_distance = MATCH_DISTANCE;
            for (size_t j = 0; j <= g_prev_worlds.size(); j++)
            {
                const mat4 prev = j == 0 ? mat4() : g_prev_worlds[j - 1];
                bool turned = false;
                for (i32 c = 0; c < 3 && !turned; c++)
                {
                    for (i32 r = 0; r < 3; r++) { turned = turned || std::fabs(prev[c][r] - world[c][r]) > MATCH_TURN; }
                }
                const f32 distance = length(translation_of(prev) - translation_of(world));
                if (turned || distance > best_distance) { continue; }
                best = static_cast<i32>(j);
                best_distance = distance;
            }
            return best;
        }

        // the level-1 region this frame that continues last frame's view carried by carry (backwards into its link:
        // its to_world undoes the carry), none: -1
        i32 continued(const mat4& carry)
        {
            for (const region_t& r : g_list)
            {
                if (r.level != 1) { continue; }
                const mat4 m = r.to_world * carry;
                bool turned = false;
                for (i32 c = 0; c < 3 && !turned; c++)
                {
                    for (i32 k = 0; k < 3; k++)
                    {
                        turned = turned || std::fabs(m[c][k] - (c == k ? 1.0f : 0.0f)) > MATCH_TURN;
                    }
                }
                if (!turned && length(translation_of(m)) <= MATCH_DISTANCE) { return static_cast<i32>(r.id); }
            }
            return -1;
        }

        struct candidate_t
        {
            u32 parent = 0;
            u32 link = 0;
            f32 distance = 0.0f;
        };
    } // namespace

    void init()
    {
        g_mask = pipelines::find(SHADER_PATH, "cs_region_mask");
        g_args = pipelines::find(SHADER_PATH, "cs_region_args");
        g_reset = pipelines::find(SHADER_PATH, "fs_region_reset");
        g_normals = pipelines::find(SHADER_PATH, "cs_region_normals");
        g_depth = pipelines::find(SHADER_PATH, "fs_region_depth");
    }

    void shutdown()
    {
        g_mask = g_args = g_reset = g_normals = g_depth = {};
        g_list.clear();
        g_levels = 0;
        g_keys.clear();
        g_prev_keys.clear();
        g_worlds.clear();
        g_prev_worlds.clear();
        g_carried = false;
        g_counts_readback.reset();
        for (std::vector<u32>& k : g_counts_keys) { k.clear(); }
        g_pixels.clear();
    }

    void plan(const frame::render_view_t& main, const render_scene_t* scene, const view_settings_t& set, u32 slots,
              u64 frame_number, const mat4* carry)
    {
        collect_counts();
        g_prev_keys.swap(g_keys);
        g_keys.clear();
        g_prev_worlds.swap(g_worlds);
        g_worlds.clear();
        g_list.clear();
        g_levels = 0;
        // a rebase continues the view from the region it was carried out of (its pixels last frame showed this frame's
        // world), or as the region it was carried back into (backwards through a link: last frame's view is this
        // frame's region, decided once the regions are planned); neither: a cut
        g_carried = false;
        const bool out_of = carry && match(*carry) > 0;
        if (out_of)
        {
            g_carried = true;
            g_carry = *carry;
        }
        const auto settle = [&]()
        {
            if (!carry || out_of) { return; }
            if (continued(*carry) > 0)
            {
                g_carried = true;
                g_carry = *carry;
            }
            else
            {
                history::cut(main.name_hash);
            }
        };
        if (!scene || scene->view_links.empty() || set.level != view_level_e::FULL)
        {
            settle();
            return;
        }
        const std::vector<scene_view_link_t>& links = scene->view_links;
        const u32 depth = static_cast<u32>(std::clamp(set.graphics.view_links.max_depth, 1, i32(TAU_REGION_DEPTH_MAX)));
        const u32 budget =
            std::min({static_cast<u32>(std::max(set.graphics.view_links.max_regions, 1)), MAX_REGIONS, slots});
        if (budget == 0)
        {
            settle();
            return;
        }
        std::vector<candidate_t> found;
        size_t level_start = 0;
        for (u32 level = 1; level <= depth && g_list.size() < budget; level++)
        {
            // the parents: the view itself, then the last level's regions
            found.clear();
            const size_t level_end = g_list.size();
            const size_t parents = level == 1 ? 1 : level_end - level_start;
            for (size_t k = 0; k < parents; k++)
            {
                const region_t* parent = level == 1 ? nullptr : &g_list[level_start + k];
                const frame::render_view_t& cam = parent ? parent->view : main;
                for (u32 i = 0; i < links.size(); i++)
                {
                    if (!sees(links[i], cam.position, cam.view_proj, parent ? parent->planes : nullptr)) { continue; }
                    found.push_back({parent ? parent->id : 0u, i, length(links[i].center - cam.position)});
                }
            }
            std::stable_sort(found.begin(), found.end(),
                             [](const candidate_t& a, const candidate_t& b) { return a.distance < b.distance; });
            for (const candidate_t& c : found)
            {
                if (g_list.size() >= budget) { break; }
                const scene_view_link_t& l = links[c.link];
                const region_t* parent = c.parent != 0 ? &g_list[c.parent - 1] : nullptr;
                region_t r;
                r.id = static_cast<u32>(g_list.size()) + 1;
                r.parent = c.parent;
                r.level = level;
                r.view_hash = region_hash(l.key, parent ? parent->view_hash : main.name_hash);
                r.to_world = parent ? l.through * parent->to_world : l.through;
                r.prev_to_world = parent ? l.prev_through * parent->prev_to_world : l.prev_through;
                r.first_slot = l.first_slot;
                r.slot_count = l.slot_count;
                r.view = main;
                r.view.name_hash = r.view_hash;
                r.view.label = "View region";
                r.view.view = main.view * inverse(r.to_world);
                r.view.view_proj = main.projection * r.view.view;
                r.view.position = transform_point(r.to_world, main.position);
                r.view.camera_key = 0;
                pyramid(l, l.through, r.view.position, r.planes);
                // the parent's world carried back into the view's camera space
                const mat4 back = parent ? inverse(parent->to_world) : mat4();
                const vec3 n = normalize(transform_dir(back, l.normal));
                r.plane = vec4(n, -dot(n, transform_point(back, l.center)));
                const history::history_t h =
                    history::begin({.view_hash = r.view_hash,
                                    .extent = main.extent,
                                    .position = r.view.position,
                                    .forward = -vec3(r.view.view[0][2], r.view.view[1][2], r.view.view[2][2]),
                                    .camera_key = 0,
                                    .scene = scene->generation},
                                   frame_number);
                r.cut = h.cut;
                r.grids = set.graphics.view_links.region_grids && pixels(r.view_hash) != 0 &&
                          length(r.view.position - main.position) > FINE_GRID_REACH;
                g_list.push_back(r);
                g_levels = level;
            }
            level_start = level_end;
            if (g_list.size() == level_end) { break; }
        }
        settle();
    }

    std::span<const region_t> list() { return g_list; }

    u32 levels() { return g_levels; }

    void begin(graph::graph_t& g, frame::view_targets_t& t, bool drawn)
    {
        t.regions = {};
        drawn = drawn && !g_list.empty();
        if (!drawn && g_prev_keys.empty()) { return; }
        const VkExtent2D extent = graph::extent(g, t.scene_depth);
        const history::pair_t ids =
            history::persistent_pair(g, t.history, "RegionIds",
                                     {.format = VK_FORMAT_R8_UINT,
                                      .width = extent.width,
                                      .height = extent.height,
                                      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT});
        t.regions.ids = ids.current;
        t.regions.prev = ids.valid && !g_prev_keys.empty() ? ids.previous : graph::image_h{};
        // rebased: the region carried out of becomes the view's own (0), the view's own last frame the region that
        // continues it (its id, else none), the rest keep their ids (the table's prev_id below)
        u8 lut[MAX_REGIONS + 1];
        for (u32 i = 0; i <= MAX_REGIONS; i++) { lut[i] = static_cast<u8>(i); }
        const bool carried = g_carried && t.main && t.history.rebased && t.regions.prev.valid();
        if (carried)
        {
            const i32 from = match(g_carry);
            const i32 into = from > 0 ? -1 : continued(g_carry);
            lut[0] = from > 0 ? static_cast<u8>(from) : (into > 0 ? static_cast<u8>(into) : REBASE_NONE);
            if (from > 0) { lut[from] = 0; }
            rebase::add_ids(g, t, t.regions.prev, lut);
        }
        if (!drawn)
        {
            const graph::pass_h clear = graph::add_pass(g, "RegionIdsClear", &record_ids_clear, ids.current);
            graph::use(g, clear, ids.current, graph::access_e::TRANSFER_DST, graph::load_e::DONT_CARE);
            return;
        }
        t.regions.count = static_cast<u32>(g_list.size());
        // every slot: the readback copies a fixed size
        t.regions.counts = graph::create_buffer(g, "RegionCounts", {u64(MAX_REGIONS) * sizeof(gpu::RegionCount)});
        const graph::pass_h clear = graph::add_pass(g, "RegionCountsClear", &record_counts_clear, t.regions.counts);
        graph::use(g, clear, t.regions.counts, graph::access_e::TRANSFER_DST);
        std::vector<gpu::ViewRegion> table(g_list.size());
        for (size_t i = 0; i < g_list.size(); i++)
        {
            table[i].to_world = to_mat3x4(g_list[i].to_world);
            table[i].to_view = to_mat3x4(inverse(g_list[i].to_world));
            table[i].prev_to_view = to_mat3x4(inverse(g_list[i].prev_to_world));
            if (const gpu::GlobalData* globals = frame::find_view_globals(g_list[i].view_hash))
            {
                table[i].view_proj = globals->view_proj;
                table[i].prev_view_proj = globals->prev_view_proj;
                table[i].camera_pos = globals->camera_pos;
            }
            table[i].plane = g_list[i].plane;
            table[i].parent = g_list[i].parent;
            table[i].level = g_list[i].level;
            // the same chain of links last frame: its id then (ids follow the distances, two links can swap);
            // rebased: the region last frame its view carried along matches (as the lut renumbered it)
            const auto prev = std::find(g_prev_keys.begin(), g_prev_keys.end(), g_list[i].view_hash);
            table[i].prev_id =
                prev != g_prev_keys.end() ? static_cast<u32>(prev - g_prev_keys.begin()) + 1 : TAU_REGION_NEW;
            if (carried)
            {
                const i32 j = match(g_list[i].prev_to_world * g_carry);
                table[i].prev_id = j >= 0 ? lut[j] : TAU_REGION_NEW;
            }
            g_keys.push_back(g_list[i].view_hash);
            g_worlds.push_back(g_list[i].to_world);
        }
        t.regions.table = upload_frame_data(table.data(), table.size() * sizeof(gpu::ViewRegion));
    }

    void add_mask(graph::graph_t& g, const frame::view_targets_t& t, u32 level, graph::buffer_h clusters)
    {
        if (!t.regions.ids.valid()) { return; }
        std::vector<gpu::RegionLink> links;
        u32 first = ~0u;
        u32 last = 0;
        for (const region_t& r : g_list)
        {
            if (r.level != level) { continue; }
            links.push_back({r.parent, r.first_slot, r.slot_count, r.id});
            first = std::min(first, r.id);
            last = std::max(last, r.id);
        }
        if (links.empty()) { return; }
        pass_t p;
        p.params.links = upload_frame_data(links.data(), links.size() * sizeof(gpu::RegionLink));
        p.params.link_count = static_cast<u32>(links.size());
        p.params.first = level == 1 ? 0u : first;
        p.params.last = last;
        p.params.region_count = t.regions.count;
        p.vis = t.vis;
        p.ids = t.regions.ids;
        p.clusters = clusters;
        p.counts = t.regions.counts;
        p.view_hash = t.view.name_hash;
        p.extent = graph::extent(g, t.regions.ids);
        graph::pass_h pass = graph::add_pass(g, "RegionMask", &record_mask, p);
        graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
        graph::use(g, pass, clusters, graph::access_e::STORAGE_READ);
        graph::use(g, pass, t.regions.ids,
                   level == 1 ? graph::access_e::STORAGE_WRITE : graph::access_e::STORAGE_READ_WRITE);
        graph::use(g, pass, t.regions.counts, graph::access_e::STORAGE_READ_WRITE);
        // the level's classify dispatches over their rectangles
        p.params.first = first;
        pass = graph::add_pass(g, "RegionArgs", &record_args, p);
        graph::use(g, pass, t.regions.counts, graph::access_e::STORAGE_READ_WRITE);
    }

    void add_reset(graph::graph_t& g, const frame::view_targets_t& t, u32 level)
    {
        if (!t.regions.ids.valid()) { return; }
        u32 first = ~0u;
        u32 last = 0;
        for (const region_t& r : g_list)
        {
            if (r.level != level) { continue; }
            first = std::min(first, r.id);
            last = std::max(last, r.id);
        }
        if (first > last) { return; }
        pass_t p;
        p.params.first = first;
        p.params.last = last;
        p.ids = t.regions.ids;
        p.view_hash = t.view.name_hash;
        const graph::pass_h pass = graph::add_pass(g, "RegionReset", &record_reset, p);
        graph::use(g, pass, t.regions.ids, graph::access_e::STORAGE_READ);
        graph::use(g, pass, t.vis, graph::access_e::COLOR_WRITE, graph::load_e::LOAD);
        graph::use(g, pass, t.scene_depth, graph::access_e::DEPTH_WRITE, graph::load_e::LOAD);
    }

    void add_normals(graph::graph_t& g, const frame::view_targets_t& t)
    {
        if (t.regions.count == 0 || !t.gbuffer.normal.valid()) { return; }
        pass_t p;
        p.params.regions = t.regions.table;
        p.params.region_count = t.regions.count;
        p.vis = t.vis;
        p.ids = t.regions.ids;
        p.normal = t.gbuffer.normal;
        p.view_hash = t.view.name_hash;
        p.extent = graph::extent(g, t.regions.ids);
        const graph::pass_h pass = graph::add_pass(g, "RegionNormals", &record_normals, p);
        graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
        graph::use(g, pass, t.regions.ids, graph::access_e::STORAGE_READ);
        graph::use(g, pass, t.gbuffer.normal, graph::access_e::STORAGE_READ_WRITE);

        // the pixel counts, every level's mask done
        if (!g_counts_readback.valid())
        {
            readback::create(g_counts_readback, u64(MAX_REGIONS) * sizeof(gpu::RegionCount), "readback: region counts");
        }
        g_counts_keys[g.frame_slot] = g_keys;
        const graph::pass_h rb = graph::add_pass(g, "RegionCountsReadback", &record_counts_readback, t.regions.counts,
                                                 graph::PASS_SIDE_EFFECT);
        graph::use(g, rb, t.regions.counts, graph::access_e::TRANSFER_SRC);
    }

    u32 pixels(u32 view_hash)
    {
        for (const auto& [key, count] : g_pixels)
        {
            if (key == view_hash) { return count; }
        }
        return ~0u;
    }

    void write_stats(u32, stats::sink_t& out)
    {
        if (g_list.empty()) { return; }
        std::string counts;
        u32 empty = 0;
        for (const region_t& r : g_list)
        {
            const u32 n = pixels(r.view_hash);
            counts += std::format("{}{}", counts.empty() ? "" : " ", n == ~0u ? std::string("?") : std::to_string(n));
            if (n == 0) { empty++; }
        }
        out.line("view regions: {} planned in {} level(s), {} without pixels; pixels per region (last read) {}",
                 g_list.size(), g_levels, empty, counts);
    }

    void add_depth(graph::graph_t& g, const frame::view_targets_t& t, u32 region, graph::image_h out)
    {
        if (!t.regions.ids.valid()) { return; }
        pass_t p;
        p.params.first = region;
        p.ids = t.regions.ids;
        p.counts = region != 0 ? t.regions.counts : graph::buffer_h{};
        p.depth = t.scene_depth;
        p.view_hash = t.view.name_hash;
        const graph::pass_h pass = graph::add_pass(g, "RegionDepth", &record_depth, p);
        graph::use(g, pass, t.regions.ids, graph::access_e::STORAGE_READ);
        graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
        if (region != 0)
        {
            graph::use(g, pass, t.regions.counts, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.regions.counts, graph::access_e::CONDITIONAL);
        }
        graph::use(g, pass, out, graph::access_e::DEPTH_WRITE,
                   region != 0 ? graph::load_e::CLEAR : graph::load_e::DONT_CARE);
    }

    u32 predicate_offset(u32 region) { return (region - 1) * u32(sizeof(gpu::RegionCount)); }

    void begin_if_seen(const graph::record_ctx_t& rc, graph::buffer_h counts, u32 region)
    {
        if (region == 0) { return; }
        const VkConditionalRenderingBeginInfoEXT cond = {
            .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
            .buffer = graph::buffer(*rc.graph, counts),
            .offset = predicate_offset(region),
        };
        vkCmdBeginConditionalRenderingEXT(rc.cmd, &cond);
    }

    void end_if_seen(const graph::record_ctx_t& rc, u32 region)
    {
        if (region != 0) { vkCmdEndConditionalRenderingEXT(rc.cmd); }
    }

    bool active(const frame::view_targets_t& t) { return t.regions.ids.valid(); }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
    {
        if (t.regions.ids.valid()) { graph::use(g, pass, t.regions.ids, graph::access_e::STORAGE_READ); }
        if (t.regions.prev.valid()) { graph::use(g, pass, t.regions.prev, graph::access_e::STORAGE_READ); }
    }

    void fill_globals(const graph::graph_t& g, const frame::view_targets_t& t, gpu::GlobalData& globals)
    {
        if (!t.regions.ids.valid()) { return; }
        globals.regions = t.regions.table;
        globals.region_ids = graph::storage_id(g, t.regions.ids);
        globals.prev_region_ids = t.regions.prev.valid() ? graph::storage_id(g, t.regions.prev) : TAU_BINDLESS_NONE;
    }
} // namespace tau::renderer::regions
