#include "volumetrics.h"

#include "tau/hash.h"
#include "tau/profiling.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/fog_sim.h"
#include "tau/render/gi.h"
#include "tau/render/history.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/regions.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/stats.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/force_field.h"
#include "tau/world.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

namespace tau::renderer::volumetrics
{
    namespace
    {
        constexpr const char* FROXELS = "engine://assets/shaders/froxels.slang";
        constexpr const char* APPLY = "engine://assets/shaders/fog_apply.slang";
        constexpr const char* LIGHTS = "engine://assets/shaders/fog_lights.slang";
        constexpr const char* DENSE = "engine://assets/shaders/fog_dense.slang";
        constexpr const char* DENSE_DENSITY = "FogDenseDensity";
        constexpr const char* DENSE_BRICKS = "FogDenseBricks";
        constexpr const char* DENSE_DIR_T = "FogDenseDirLightT";
        constexpr const char* DENSE_LIGHT_T[TAU_FOG_DENSE_LIGHT_GRIDS] = {"FogDenseLightT0", "FogDenseLightT1",
                                                                          "FogDenseLightT2", "FogDenseLightT3"};
        // the share of density, the bricks' largest, the grids' transmittance
        constexpr VkFormat DENSE_FORMAT = VK_FORMAT_R16_SFLOAT;
        // the fine noise's drift (evolution): upwards
        constexpr vec3 EVOLUTION_DIR = {0.0f, 1.0f, 0.0f};
        // the noise tiles every this many cells
        constexpr f64 NOISE_PERIOD = 256.0;
        static_assert(TAU_FOG_DENSE_LIGHT_GRIDS == sizeof(gpu::FogDenseVolume::light_slots) / sizeof(u32));
        constexpr const char* DENSE_LIGHT = "FogDenseLight";
        constexpr const char* HISTORY = "Froxels";
        constexpr const char* SOURCE = "FroxelSource";
        constexpr const char* REGION_HISTORY = "FroxelsRegion";
        constexpr const char* REGION_COLUMNS = "FroxelRegions";
        constexpr const char* REGION_SOURCE = "FroxelRegionSource";
        constexpr VkFormat FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
        // the history's blend per frame at least: 50 frames
        constexpr f32 MIN_BLEND = 0.02f;
        // the froxels run on for this many frames after the last medium left the view (their images are freed after)
        constexpr u32 UNSEEN_FRAMES = 30;
        // a simulated volume out of view is baked once in this many of its steps, for the GI's rays
        constexpr u32 UNSEEN_STEPS = 8;
        // a volume counts as seen from this far outside the view on (metres), its cells settled when it shows
        constexpr f32 SEEN_MARGIN = 1.0f;

        // switches: the medium (the local lights through it), the dense volumes (the scene holds some), the virtual
        // grid (regions); the light pass by its first slice, reaching back to the camera, too
        pipelines::family_h g_gi;
        pipelines::family_h g_light;
        pipelines::family_h g_integrate;
        pipelines::pipeline_h g_columns;
        pipelines::pipeline_h g_dilate;
        // switch: the march's dense volumes
        pipelines::family_h g_lights;
        pipelines::family_h g_lights_history;
        // switches: the volumes past the grid (TAU_FOG_BEYOND_VOLUMES), the view's regions
        pipelines::family_h g_apply;
        pipelines::pipeline_h g_bake;
        pipelines::pipeline_h g_bake_simulated;
        pipelines::pipeline_h g_bricks;
        pipelines::pipeline_h g_grid;
        pipelines::family_h g_march;
        pipelines::family_h g_dense_history;
        // switches: the view has regions, the first slice alone (g_light's)
        pipelines::family_h g_dense_light;

        // a dense volume's textures (density, bricks) and grids (its lights' transmittance through it)
        struct dense_images_t
        {
            graph::image_h density;
            graph::image_h bricks;
            graph::image_h dir_t;
            graph::image_h light_t[TAU_FOG_DENSE_LIGHT_GRIDS];
        };

        enum class dense_job_e : u8
        {
            BAKE,
            BAKE_SIMULATED,
            BRICKS,
            GRID,
            KINDS,
        };

        // a dispatch of the dense passes: the params but the image ids, which are taken when recorded
        struct dense_job_t
        {
            dense_job_e kind = dense_job_e::BAKE;
            gpu::FogDenseBakeParams params = {};
            graph::image_h out;
            graph::image_h in;
            // a simulated volume's bake
            graph::image_h walls;
            // its dense slot; a grid's light grid, ~0u: the directional light's
            u32 slot = 0;
            u32 grid = ~0u;
        };
        // this frame's, from begin
        struct frame_t
        {
            bool medium = false;
            // the GI in the medium and its source; lit: the light scattered in it, integrated (a medium the grid
            // holds is in view: not where the march takes all of it)
            bool grid = false;
            bool lit = false;
            gpu::FogData data = {};
            std::vector<gpu::FogVolume> volumes;
            // per light slot, FogData.light_media
            std::vector<u32> light_media;
            // the slots of the lights scattering per pixel (fog_lights.slang) in the main view
            std::vector<u32> pixel_lights;
            // the dense volumes (FogData.dense, the scene's order), their images, per light slot the dense volumes
            // it reaches (FogData.light_dense), this frame's dense dispatches
            std::vector<gpu::FogDenseVolume> dense;
            std::vector<dense_images_t> dense_images;
            std::vector<u32> light_dense;
            std::vector<dense_job_t> dense_jobs;
            // a dense volume touches the main view's frustum
            bool dense_in_view = false;
            bool lights_in_medium = false;
            // the world's local lights and their shadows (FogData.lights; none: off)
            frame::world_targets_t::lights_t lights;
            frame::world_targets_t::local_shadows_t local_shadows;
            u32 view_hash = 0;
            VkExtent2D extent{};
            // the history's: valid (last frame's at the same dims), its blend
            bool hist_valid = false;
            f32 blend = 1.0f;
            u32 flags = 0;
            graph::image_h hist_in;
            // the froxels' GI source as written this frame (build)
            graph::image_h source;
            // the virtual grid (the main view's regions): its integrated froxels and GI SH; the FogData its pixels and
            // the regions' views read (0 until fill_globals, none without it)
            graph::image_h region_integrated;
            graph::image_h region_sh[3];
            // the GI's rays from region pixels (alpha: the world a cell was lit in), persistent: the GI's world passes
            // read last frame's for the far sides (region_prev: it holds last frame's)
            graph::image_h region_source;
            bool region_prev = false;
            VkDeviceAddress region_address = 0;
            // data's lists uploaded (fill_globals' first view)
            bool lists = false;
            // the uploaded FogData of the grid's view and of the others (the medium only), 0 until fill_globals
            VkDeviceAddress address = 0;
            VkDeviceAddress medium_address = 0;
        };
        frame_t g_frame;

        // what last frame left
        struct state_t
        {
            // the view whose grid is allocated, 0: none
            u32 view_hash = 0;
            u32 dims[3] = {};
            u64 frame = ~0ull;
            // the source holds that frame's, the virtual grid's source too
            bool source = false;
            bool region_source = false;
            u32 history_frames = 0;
            // frames since a medium was last in view, one in the grid; ~0u: never
            u32 unseen = ~0u;
            u32 unlit = ~0u;
            // last frame's per-pixel lights' and march's scale
            u32 pixel_scale = 2;
            u32 dense_scale = 2;
            // where the slices of the march's light ended
            f32 dense_far = 0.0f;
        };
        state_t g_state;
        stats_t g_stats;

        // a dense volume's resources, following the scene's volume by key
        struct dense_slot_t
        {
            // 0: free
            u64 key = 0;
            // the bake's inputs and offsets as last baked; 0: never
            u64 hash = 0;
            vec3 wind_offset = {};
            vec3 detail_offset = {};
            // a simulated one's steps since
            u32 behind = 0;
            // the directional light's direction its grid was built for
            vec3 dir = {};
            bool dir_built = false;
            // a local light's grid: its slot (~0u: none), position and radius as built
            struct light_grid_t
            {
                u32 slot = ~0u;
                vec4 key = {};
                bool built = false;
            } lights[TAU_FOG_DENSE_LIGHT_GRIDS];
        };
        std::vector<dense_slot_t> g_dense;
        // dense_begin's lists, kept for their memory
        struct dense_scratch_t
        {
            struct pick_t
            {
                u32 slot;
                f32 weight;
            };
            // per volume its slot, per slot whether a volume has it
            std::vector<u32> slots;
            std::vector<u8> kept;
            std::vector<pick_t> picks;
            std::vector<u32> fresh;
            std::vector<u32> read;
            std::vector<dense_job_t> jobs;
        };
        dense_scratch_t g_scratch;
        // the dense volumes' clock (seconds, while animated)
        f64 g_dense_time = 0.0;
        u64 g_media_version = 1;

        graph::image_desc_t grid_desc(u32 x, u32 y, u32 z)
        {
            return {.format = FORMAT,
                    .width = x,
                    .height = y,
                    .depth = z,
                    .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
        }

        u32 gi_dim(u32 n) { return (n + TAU_FROXEL_GI_DIV - 1) / TAU_FROXEL_GI_DIV; }

        // a sphere touching the view's frustum, no view: true
        bool seen(const frame::render_view_t* view, vec3 c, f32 r)
        { return !view || sphere_in_planes(open_frustum_planes(view->view_proj), c, r); }

        // seen by the view or through its regions' links (their cameras' frusta), no view: true
        bool seen_through(const frame::render_view_t* view, vec3 c, f32 r)
        {
            if (seen(view, c, r)) { return true; }
            for (const regions::region_t& region : regions::list())
            {
                if (seen(&region.view, c, r)) { return true; }
            }
            return false;
        }

        // the box lo..hi reaches into the view's frustum or a region's
        bool box_seen(const frame::render_view_t& view, vec3 lo, vec3 hi)
        {
            if (box_in_planes(open_frustum_planes(view.view_proj), lo, hi)) { return true; }
            for (const regions::region_t& region : regions::list())
            {
                if (box_in_planes(open_frustum_planes(region.view.view_proj), lo, hi)) { return true; }
            }
            return false;
        }

        // some volume in the view reaches farther than far from its camera (its box's farthest corner: the view
        // depth lies below the distance)
        bool beyond_far(const std::vector<gpu::FogVolume>& volumes, const frame::render_view_t& view, f32 far)
        {
            for (const gpu::FogVolume& v : volumes)
            {
                const vec3 c = (v.aabb_lo + v.aabb_hi) * 0.5f;
                const vec3 h = (v.aabb_hi - v.aabb_lo) * 0.5f;
                f32 d2 = 0.0f;
                for (i32 a = 0; a < 3; a++)
                {
                    const f32 d = std::abs(c[a] - view.position[a]) + h[a];
                    d2 += d * d;
                }
                if (d2 > far * far && seen(&view, c, length(h))) { return true; }
            }
            return false;
        }

        // the squared distance from p to the box lo..hi
        f32 box_distance2(const vec3& p, const vec3& lo, const vec3& hi)
        {
            f32 d2 = 0.0f;
            for (i32 a = 0; a < 3; a++)
            {
                const f32 d = p[a] - std::clamp(p[a], lo[a], hi[a]);
                d2 += d * d;
            }
            return d2;
        }

        // each light slot's volumes and dense volumes: those whose bounds its range sphere reaches (every point it
        // lights lies inside it, so the segment towards it crosses no other). Returns the lights among them the view
        // can see lit: their sphere touches its frustum
        u32 light_media(const render_scene_t& scene, const frame::render_view_t* view, std::vector<u32>& out,
                        std::vector<u32>& dense)
        {
            u32 in_view = 0;
            const auto lights = table::lock(scene.lights);
            out.assign(std::max(lights.slots(), 1u), 0u);
            dense.assign(std::max(lights.slots(), 1u), 0u);
            for (u32 slot = 0; slot < lights.slots(); slot++)
            {
                const gpu::Light& l = *lights.row<gpu::Light>(0, slot);
                if (!(l.range > 0.0f)) { continue; }
                const f32 r2 = l.range * l.range;
                for (u32 i = 0; i < scene.fog_volumes.size(); i++)
                {
                    const gpu::FogVolume& v = scene.fog_volumes[i];
                    if (box_distance2(l.position, v.aabb_lo, v.aabb_hi) <= r2) { out[slot] |= 1u << std::min(i, 31u); }
                }
                for (u32 i = 0; i < scene.dense_volumes.size(); i++)
                {
                    const gpu::FogDenseVolume& v = scene.dense_volumes[i].gpu;
                    if (box_distance2(l.position, v.aabb_lo, v.aabb_hi) <= r2) { dense[slot] |= 1u << i; }
                }
                if ((out[slot] != 0 || dense[slot] != 0) && seen_through(view, l.position, l.range)) { in_view++; }
            }
            return in_view;
        }

        // the lights scattering per pixel (opted in, or all): scattering at all, their range touching the view's
        // frustum or a region's and reaching into the medium (the height fog: everywhere, else a volume: light_media; a
        // dense volume only while the march does not take them: light_dense); slots below the grid's count (0: local
        // lights off)
        void pixel_lights(const render_scene_t& scene, const frame::render_view_t& view, bool height, bool all,
                          bool dense, u32 count, std::vector<u32>& out)
        {
            out.clear();
            const auto lights = table::lock(scene.lights);
            for (u32 slot = 0; slot < std::min(lights.slots(), count); slot++)
            {
                const gpu::Light& l = *lights.row<gpu::Light>(0, slot);
                const gpu::LightShape& shape = *lights.row<gpu::LightShape>(1, slot);
                if (!(l.range > 0.0f) || !(shape.volumetric > 0.0f)) { continue; }
                if (!all && (l.flags & TAU_LIGHT_VOLUMETRIC_PIXEL) == 0) { continue; }
                const bool media = (slot < g_frame.light_media.size() && g_frame.light_media[slot] != 0) ||
                                   (dense && slot < g_frame.light_dense.size() && g_frame.light_dense[slot] != 0);
                if (!height && !media) { continue; }
                if (!seen_through(&view, l.position, l.range)) { continue; }
                out.push_back(slot);
            }
        }

        // the columns' cell count at 16:9 (160: 160 x 90) at any aspect, split by it; at most a cell per 4 px
        void grid_xy(u32 columns, VkExtent2D extent, u32& x, u32& y)
        {
            const f64 c = static_cast<f64>(columns);
            const f64 cells = c * std::round(c * 9.0 / 16.0);
            const f64 aspect = static_cast<f64>(extent.width) / static_cast<f64>(extent.height);
            const auto axis = [](f64 v, u32 pixels)
            { return std::clamp(static_cast<u32>(std::lround(v)), 1u, std::min(512u, (pixels + 3) / 4)); };
            x = axis(std::sqrt(cells * aspect), extent.width);
            y = axis(std::sqrt(cells / aspect), extent.height);
        }

        void release_slot_image(graph::graph_t& g, const char* name, u32 slot)
        {
            if (graph::persistent_alive(g, name, slot)) { graph::release_persistent(g, name, slot); }
        }

        void release_dense_slot(graph::graph_t& g, u32 slot)
        {
            release_slot_image(g, DENSE_DENSITY, slot);
            release_slot_image(g, DENSE_BRICKS, slot);
            release_slot_image(g, DENSE_DIR_T, slot);
            for (const char* name : DENSE_LIGHT_T) { release_slot_image(g, name, slot); }
            fog_sim::release(g, slot);
            g_dense[slot] = {};
        }

        void release_dense(graph::graph_t& g)
        {
            for (u32 i = 0; i < g_dense.size(); i++)
            {
                if (g_dense[i].key != 0) { release_dense_slot(g, i); }
            }
            g_dense.clear();
        }

        void release(graph::graph_t& g)
        {
            if (g_state.view_hash == 0) { return; }
            const u32 key = g_state.view_hash;
            if (graph::persistent_alive(g, SOURCE, key)) { graph::release_persistent(g, SOURCE, key); }
            if (graph::persistent_alive(g, REGION_SOURCE, key)) { graph::release_persistent(g, REGION_SOURCE, key); }
            g_state = {};
        }

        struct pass_t
        {
            frame::world_targets_t::lights_t lights;
            graph::image_h hist_in;
            graph::image_h lit;
            graph::image_h integrated;
            graph::image_h gi_sh[3];
            graph::image_h source;
            // the GI passes'
            graph::image_h depth;
            // the dense march's light: where its slices end, last frame's
            f32 dense_far = 0.0f;
            f32 dense_far_prev = 0.0f;
            f32 blend = 1.0f;
            u32 flags = 0;
            bool medium = false;
            // the scene holds dense volumes
            bool dense = false;
            u32 dims[3] = {};
            u32 view_hash = 0;
            // the virtual grid's passes: its column map and last frame's, the main grid's lit froxels and GI SH (a
            // cell before its column's first surface copies them), the virtual GI SH the light pass reads
            bool regions = false;
            graph::image_h columns;
            graph::image_h prev_columns;
            graph::image_h main_lit;
            graph::image_h main_sh[3];
            graph::image_h sh[3];
        };

        // the ids a pass uses (0: none)
        gpu::FroxelRegionParams region_params(const graph::graph_t& g, const pass_t& d)
        {
            const auto storage = [&g](graph::image_h h) { return h.valid() ? graph::storage_id(g, h) : 0u; };
            gpu::FroxelRegionParams r = {};
            r.columns = storage(d.columns);
            r.prev_columns = storage(d.prev_columns);
            r.main_lit = storage(d.main_lit);
            for (u32 c = 0; c < 3; c++)
            {
                r.main_sh[c] = storage(d.main_sh[c]);
                r.sh[c] = d.sh[c].valid() ? graph::sampled_id(g, d.sh[c]) : 0u;
            }
            return r;
        }

        void dispatch(const graph::record_ctx_t& rc, pipelines::pipeline_h pipeline, const pass_t& d, u32 x, u32 y,
                      u32 z)
        {
            const graph::graph_t& g = *rc.graph;
            gpu::FroxelParams p = {};
            if (d.lights.count > 0) { p.lights = light_grid::refs(g, d.lights); }
            p.hist_in = graph::sampled_id(g, d.hist_in);
            p.hist_out = graph::storage_id(g, d.lit);
            // the passes share these: one a view culls has no id
            const auto id = [&g](graph::image_h h) { return graph::realized(g, h) ? graph::storage_id(g, h) : 0u; };
            p.integrated = id(d.integrated);
            for (u32 c = 0; c < 3; c++) { p.sh_out[c] = id(d.gi_sh[c]); }
            p.source_out = id(d.source);
            p.blend = d.blend;
            p.flags = d.flags;
            p.depth = graph::sampled_id(g, d.depth);
            p.dense_far = d.dense_far;
            p.dense_far_prev = d.dense_far_prev;
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(d.view_hash), upload_params(p))) { return; }
            VkDeviceAddress region = 0;
            if (d.regions)
            {
                const gpu::FroxelRegionParams r = region_params(g, d);
                region = upload_frame_data(&r, sizeof(r));
            }
            pipelines::push(rc.cmd, {0, region, 0, 0});
            vkCmdDispatch(rc.cmd, (x + TAU_FROXEL_GROUP - 1) / TAU_FROXEL_GROUP,
                          (y + TAU_FROXEL_GROUP - 1) / TAU_FROXEL_GROUP, z);
        }

        void record_gi(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const u32 switches = (d.medium ? 1u : 0u) | (d.dense ? 2u : 0u) | (d.regions ? 4u : 0u);
            dispatch(rc, pipelines::kernel(g_gi, switches), d, gi_dim(d.dims[0]), gi_dim(d.dims[1]), gi_dim(d.dims[2]));
        }

        // the dense march's light: columns coarser than the froxels'
        u32 dense_light_dim(u32 columns) { return (columns + TAU_FROXEL_DENSE_DIV - 1) / TAU_FROXEL_DENSE_DIV; }

        void record_dense_light(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const u32 x = dense_light_dim(d.dims[0]);
            const u32 y = dense_light_dim(d.dims[1]);
            dispatch(rc, pipelines::kernel(g_dense_light, d.regions ? 1u : 0u), d, x, y, d.dims[2]);
            dispatch(rc, pipelines::kernel(g_dense_light, d.regions ? 3u : 2u), d, x, y, 1);
        }

        void record_light(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            const u32 switches = (d.medium ? 1u : 0u) | (d.dense ? 2u : 0u) | (d.regions ? 4u : 0u);
            dispatch(rc, pipelines::kernel(g_light, switches), d, d.dims[0], d.dims[1], d.dims[2]);
            dispatch(rc, pipelines::kernel(g_light, switches | 8u), d, d.dims[0], d.dims[1], 1);
        }

        void record_integrate(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& d = *static_cast<const pass_t*>(data);
            dispatch(rc, pipelines::kernel(g_integrate, d.regions ? 1u : 0u), d, d.dims[0], d.dims[1], 1);
        }

        // the virtual grid's column passes: a group per column (cs_froxel_columns), a thread (cs_froxel_dilate)
        struct columns_t
        {
            graph::image_h raw;
            graph::image_h columns;
            u32 dims[2] = {};
            u32 view_hash = 0;
            bool dilate = false;
        };

        void record_columns(const graph::record_ctx_t& rc, const void* data)
        {
            const columns_t& d = *static_cast<const columns_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::FroxelRegionParams p = {};
            p.raw = graph::storage_id(g, d.raw);
            p.columns = d.dilate ? graph::storage_id(g, d.columns) : 0u;
            if (!pipelines::bind(rc, d.dilate ? g_dilate : g_columns, frame::view_globals_offset(d.view_hash)))
            {
                return;
            }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const u32 x = d.dilate ? (d.dims[0] + 7) / 8 : d.dims[0];
            const u32 y = d.dilate ? (d.dims[1] + 7) / 8 : d.dims[1];
            vkCmdDispatch(rc.cmd, x, y, 1);
        }

        // a half-res pass's images: its value and depth (persistent), before their history
        struct half_res_names_t
        {
            const char* value;
            const char* depth;
            const char* raw;
            const char* raw_depth;
        };
        constexpr half_res_names_t LIGHTS_IMAGES = {"FogLights", "FogLightsDepth", "FogLightsRaw", "FogLightsRawDepth"};
        constexpr half_res_names_t DENSE_IMAGES = {"FogDense", "FogDenseDepth", "FogDenseRaw", "FogDenseRawDepth"};

        // a half-res pass (fog_block in tau_fog.slang): its raw value and depth images, then blended with their
        // histories
        struct half_res_t
        {
            graph::image_h depth; // the scene depth: the blocks' guides
            graph::image_h hist_in;
            graph::image_h hist_depth_in;
            graph::image_h raw;
            graph::image_h raw_depth;
            graph::image_h out;
            graph::image_h depth_out;
            u32 scale = 2;
            u32 size[2] = {};
            // the raw images': size, or with quads a texel of every 2x2 a frame (fog_quad_texel)
            u32 raw_size[2] = {};
            // towards this frame's, 1: no history
            f32 blend = 1.0f;
        };

        half_res_t half_res_history(graph::graph_t& g, const frame::view_targets_t& t, u32 scale,
                                    const half_res_names_t& names, VkFormat depth_format, bool quads)
        {
            half_res_t h;
            h.depth = t.scene_depth;
            h.scale = scale;
            const VkExtent2D de = graph::extent(g, t.scene_depth);
            h.size[0] = (de.width + scale - 1) / scale;
            h.size[1] = (de.height + scale - 1) / scale;
            for (u32 a = 0; a < 2; a++) { h.raw_size[a] = quads ? (h.size[a] + 1) / 2 : h.size[a]; }
            const auto desc = [](VkFormat f, const u32* size) -> graph::image_desc_t
            {
                return {.format = f,
                        .width = size[0],
                        .height = size[1],
                        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
            };
            const history::pair_t hist =
                history::persistent_pair(g, t.history, names.value, desc(VK_FORMAT_R16G16B16A16_SFLOAT, h.size));
            const history::pair_t hist_depth =
                history::persistent_pair(g, t.history, names.depth, desc(depth_format, h.size));
            h.raw = graph::create_image(g, names.raw, desc(VK_FORMAT_R16G16B16A16_SFLOAT, h.raw_size));
            // quads: their guide and region beside the depth
            const VkFormat raw_format = quads ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R16G16_SFLOAT;
            h.raw_depth = graph::create_image(g, names.raw_depth, desc(raw_format, h.raw_size));
            h.out = hist.current;
            h.depth_out = hist_depth.current;
            const f32 seconds = t.settings->graphics.volumetrics.history;
            if (hist.valid && hist_depth.valid && seconds > 0.0f)
            {
                h.hist_in = hist.previous;
                h.hist_depth_in = hist_depth.previous;
                h.blend = std::clamp(frame::history_dt() / seconds, MIN_BLEND, 1.0f);
            }
            return h;
        }

        // the raw images written
        void use_raw(graph::graph_t& g, graph::pass_h pass, const half_res_t& h)
        {
            graph::use(g, pass, h.depth, graph::access_e::SAMPLED);
            graph::use(g, pass, h.raw, graph::access_e::STORAGE_WRITE);
            graph::use(g, pass, h.raw_depth, graph::access_e::STORAGE_WRITE);
        }

        // the raw images and the histories read, the images written
        void use_history(graph::graph_t& g, graph::pass_h pass, const half_res_t& h)
        {
            graph::use(g, pass, h.depth, graph::access_e::SAMPLED);
            graph::use(g, pass, h.raw, graph::access_e::STORAGE_READ);
            graph::use(g, pass, h.raw_depth, graph::access_e::STORAGE_READ);
            if (h.hist_in.valid())
            {
                graph::use(g, pass, h.hist_in, graph::access_e::SAMPLED);
                graph::use(g, pass, h.hist_depth_in, graph::access_e::SAMPLED);
            }
            graph::use(g, pass, h.out, graph::access_e::STORAGE_WRITE);
            graph::use(g, pass, h.depth_out, graph::access_e::STORAGE_WRITE);
        }

        // the params' shared fields (gpu::FogLightsParams, gpu::FogDenseParams)
        template <typename P>
        void set_raw(P& p, const graph::graph_t& g, const half_res_t& h)
        {
            p.depth = graph::sampled_id(g, h.depth);
            p.raw = graph::storage_id(g, h.raw);
            p.raw_depth = graph::storage_id(g, h.raw_depth);
            p.scale = h.scale;
            p.size = {h.size[0], h.size[1]};
        }

        template <typename P>
        void set_history(P& p, const graph::graph_t& g, const half_res_t& h)
        {
            set_raw(p, g, h);
            p.hist_in = graph::sampled_id(g, h.hist_in);
            p.hist_depth_in = h.hist_in.valid() ? graph::sampled_id(g, h.hist_depth_in) : 0u;
            p.out = graph::storage_id(g, h.out);
            p.depth_out = graph::storage_id(g, h.depth_out);
            p.blend = h.blend;
        }

        // a half-res pass's texels blended into their history: a pass of its own, its clamp reads across groups
        struct history_pass_t
        {
            half_res_t h;
            u32 view_hash = 0;
            // the dense march's, else the per-pixel lights'
            bool dense = false;
            // the view has regions this frame or last (the regions kernel); the lights' texels' regions
            bool regions = false;
            graph::image_h region;
        };

        void record_history(const graph::record_ctx_t& rc, const void* data)
        {
            const history_pass_t& d = *static_cast<const history_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            u32 params = 0;
            if (d.dense)
            {
                gpu::FogDenseParams p = {};
                set_history(p, g, d.h);
                params = upload_params(p);
            }
            else
            {
                gpu::FogLightsParams p = {};
                set_history(p, g, d.h);
                if (d.region.valid()) { p.region_out = graph::storage_id(g, d.region); }
                params = upload_params(p);
            }
            const pipelines::pipeline_h kernel =
                pipelines::kernel(d.dense ? g_dense_history : g_lights_history, d.regions ? 1u : 0u);
            if (!pipelines::bind(rc, kernel, frame::view_globals_offset(d.view_hash), params)) { return; }
            const u32 group = d.dense ? TAU_FOG_DENSE_GROUP : TAU_FOG_LIGHTS_GROUP;
            vkCmdDispatch(rc.cmd, (d.h.size[0] + group - 1) / group, (d.h.size[1] + group - 1) / group, 1);
        }

        void add_history(graph::graph_t& g, const frame::view_targets_t& t, const char* name, const history_pass_t& d)
        {
            const graph::pass_h pass = graph::add_pass(g, name, &record_history, d);
            use_history(g, pass, d.h);
            if (d.regions) { regions::use(g, pass, t); }
            if (d.region.valid()) { graph::use(g, pass, d.region, graph::access_e::STORAGE_WRITE); }
        }

        struct lights_t
        {
            frame::world_targets_t::lights_t lights;
            half_res_t h;
            u32 samples = 8;
            u32 view_hash = 0;
            // the per-pixel lights' slots
            VkDeviceAddress list = 0;
            u32 count = 0;
            // the scene holds dense volumes (fog_lights.slang's dense kernel)
            bool dense = false;
            // the view has regions this frame or last (the regions kernel)
            bool regions = false;
        };

        void record_lights(const graph::record_ctx_t& rc, const void* data)
        {
            const lights_t& d = *static_cast<const lights_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::LightRefs refs = light_grid::refs(g, d.lights);
            gpu::FogLightsParams p = {};
            p.lights = refs.lights;
            p.shapes = refs.shapes;
            p.list = d.list;
            p.count = d.count;
            set_raw(p, g, d.h);
            p.samples = d.samples;
            if (!pipelines::bind(rc, pipelines::kernel(g_lights, (d.dense ? 1u : 0u) | (d.regions ? 2u : 0u)),
                                 frame::view_globals_offset(d.view_hash), upload_params(p)))
            {
                return;
            }
            // a region's texels read the virtual grid
            pipelines::push(rc.cmd, {0, d.regions ? g_frame.region_address : 0, 0, 0});
            vkCmdDispatch(rc.cmd, (d.h.size[0] + TAU_FOG_LIGHTS_GROUP - 1) / TAU_FOG_LIGHTS_GROUP,
                          (d.h.size[1] + TAU_FOG_LIGHTS_GROUP - 1) / TAU_FOG_LIGHTS_GROUP, 1);
        }

        struct apply_t
        {
            graph::image_h in;
            graph::image_h out;
            graph::image_h depth;
            u32 view = 0;
            VkExtent2D extent{};
            u32 view_hash = 0;
            bool volumes = false;
            // the view's region pixels read the virtual grid
            bool regions = false;
        };

        void record_apply(const graph::record_ctx_t& rc, const void* data)
        {
            const apply_t& d = *static_cast<const apply_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::FogApplyParams p = {.in_color = graph::storage_id(g, d.in),
                                           .out_color = graph::storage_id(g, d.out),
                                           .depth = graph::sampled_id(g, d.depth),
                                           .view = d.view};
            if (!pipelines::bind(rc, pipelines::kernel(g_apply, (d.volumes ? 1u : 0u) | (d.regions ? 2u : 0u)),
                                 frame::view_globals_offset(d.view_hash), upload_params(p)))
            {
                return;
            }
            pipelines::push(rc.cmd, {0, d.regions ? g_frame.region_address : 0, 0, 0});
            vkCmdDispatch(rc.cmd, (d.extent.width + 7) / 8, (d.extent.height + 7) / 8, 1);
        }
        // its jobs after it (graph::pass_list)
        struct dense_pass_t
        {
            dense_job_e kind = dense_job_e::BAKE;
            u32 view_hash = 0;
        };

        void record_dense(const graph::record_ctx_t& rc, const void* data)
        {
            const dense_pass_t& d = *static_cast<const dense_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const pipelines::pipeline_h pipelines[] = {g_bake, g_bake_simulated, g_bricks, g_grid};
            static_assert(std::size(pipelines) == static_cast<size_t>(dense_job_e::KINDS));
            const pipelines::pipeline_h pipeline = pipelines[static_cast<size_t>(d.kind)];
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(d.view_hash))) { return; }
            for (const dense_job_t& job : graph::pass_list<dense_pass_t, dense_job_t>(data))
            {
                gpu::FogDenseBakeParams p = job.params;
                p.out = graph::storage_id(g, job.out);
                p.density = graph::sampled_id(g, job.in);
                p.walls = job.walls.valid() ? graph::sampled_id(g, job.walls) : 0u;
                pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
                const bool bake = d.kind == dense_job_e::BAKE || d.kind == dense_job_e::BAKE_SIMULATED;
                const gpu::uint3 n = bake ? p.dims : p.out_dims;
                constexpr u32 G = TAU_FOG_DENSE_BAKE_GROUP;
                vkCmdDispatch(rc.cmd, (n.x + G - 1) / G, (n.y + G - 1) / G, (n.z + G - 1) / G);
            }
        }

        graph::image_desc_t dense_desc(u32 x, u32 y, u32 z)
        {
            return {.format = DENSE_FORMAT,
                    .width = x,
                    .height = y,
                    .depth = z,
                    .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
        }

        // a light's grid's texels per axis: the voxels / div, at least 8 (the voxels where fewer), at most most
        u32 grid_dim(u32 n, u32 div, u32 most) { return std::clamp((n + div - 1) / div, std::min(n, 8u), most); }

        // the offsets modulo the noise's period, in noise cells
        vec3 wrap_offset(const vec3& velocity, f64 time, f32 frequency)
        {
            vec3 o;
            for (i32 a = 0; a < 3; a++)
            {
                o[a] = static_cast<f32>(
                    std::fmod(static_cast<f64>(velocity[a]) * time * static_cast<f64>(frequency), NOISE_PERIOD));
            }
            return o;
        }

        // the light reaching into a dense volume that matters most for its grids: the brighter and the nearer
        f32 light_weight(const gpu::Light& l, const gpu::FogDenseVolume& v)
        {
            const f32 lum = 0.2126f * l.color.x + 0.7152f * l.color.y + 0.0722f * l.color.z;
            return lum / std::max(box_distance2(l.position, v.aabb_lo, v.aabb_hi), 0.25f);
        }

        // the dense volumes' slots follow the scene's by key: baked when new, changed or animated, their grids built
        // when the volume was baked or their light changed; this frame's dispatches into g_frame.dense_jobs
        void dense_begin(graph::graph_t& g, const frame::world_targets_t& w, const render_scene_t& scene,
                         const world_t* world, const frame::render_view_t& view)
        {
            const view_settings_t& set = *w.settings;
            const frame::lighting_inputs_t& lighting = *w.lighting;
            using graph::access_e;
            const volumetric_settings_t& s = set.graphics.volumetrics;
            if (scene.dense_volumes.empty())
            {
                release_dense(g);
                return;
            }
            if (set.debug.volumetrics.dense_animate) { g_dense_time += static_cast<f64>(frame::frame_dt()); }
            const u32 n = static_cast<u32>(scene.dense_volumes.size());
            auto& [slots, kept, picks, fresh, read, jobs] = g_scratch;
            slots.assign(n, ~0u);
            kept.assign(g_dense.size(), 0);
            for (u32 i = 0; i < n; i++)
            {
                const u64 key = scene.dense_volumes[i].key;
                u32 slot = ~0u;
                u32 free = ~0u;
                for (u32 k = 0; k < g_dense.size(); k++)
                {
                    if (g_dense[k].key == key && !kept[k]) { slot = k; }
                    if (g_dense[k].key == 0 && free == ~0u) { free = k; }
                }
                if (slot == ~0u)
                {
                    if (free == ~0u)
                    {
                        free = static_cast<u32>(g_dense.size());
                        g_dense.emplace_back();
                        kept.push_back(0);
                    }
                    slot = free;
                    g_dense[slot] = {};
                    g_dense[slot].key = key;
                }
                kept[slot] = 1;
                slots[i] = slot;
            }
            for (u32 k = 0; k < g_dense.size(); k++)
            {
                if (!kept[k] && g_dense[k].key != 0) { release_dense_slot(g, k); }
            }

            const std::span<const gpu::ForceField> fields =
                world ? force_field_system::fields(world->registry) : std::span<const gpu::ForceField>{};
            const auto lights = table::lock(scene.lights);
            const u32 grids = s.dense_light_grids;
            const bool dir_light = lighting.dir_light;
            g_frame.dense.resize(n);
            g_frame.dense_images.assign(n, {});
            bool changed = false;
            for (u32 i = 0; i < n; i++)
            {
                const render_scene_t::dense_volume_t& in = scene.dense_volumes[i];
                dense_slot_t& st = g_dense[slots[i]];
                gpu::FogDenseVolume& out = g_frame.dense[i];
                dense_images_t& im = g_frame.dense_images[i];
                out = in.gpu;
                out.dir_light_t = 0;
                std::fill_n(out.light_slots, TAU_FOG_DENSE_LIGHT_GRIDS, ~0u);
                std::fill_n(out.light_t, TAU_FOG_DENSE_LIGHT_GRIDS, 0u);
                const bool shown = seen_through(&view, (in.gpu.aabb_lo + in.gpu.aabb_hi) * 0.5f,
                                                length(in.gpu.aabb_hi - in.gpu.aabb_lo) * 0.5f);
                g_frame.dense_in_view = g_frame.dense_in_view || shown;

                const u32 slot = slots[i];
                fog_sim::state_t sim;
                u32 dims[3] = {in.dims[0], in.dims[1], in.dims[2]};
                u64 hash = in.hash;
                if (in.simulation.on)
                {
                    sim =
                        fog_sim::add(g, scene, in, slot, s, fields, view.position, set.debug.volumetrics.dense_animate);
                    st.behind += sim.stepped ? 1u : 0u;
                    f32 coarser = 0.0f;
                    for (u32& n_voxels : dims)
                    {
                        const u32 full = n_voxels;
                        const f32 scaled = std::round(static_cast<f32>(full) / std::max(s.sim_voxel_scale, 0.1f));
                        n_voxels = static_cast<u32>(std::clamp(scaled, 2.0f, static_cast<f32>(TAU_FOG_SIM_MAX_VOXELS)));
                        coarser = std::max(coarser, static_cast<f32>(full) / static_cast<f32>(n_voxels));
                    }
                    out.dims = {dims[0], dims[1], dims[2]};
                    out.voxel *= coarser;
                    hash = hash_bytes64(hash, dims, sizeof(dims));
                }
                const bool alive =
                    graph::persistent_alive(g, DENSE_DENSITY, slot) && graph::persistent_alive(g, DENSE_BRICKS, slot);
                im.density = graph::persistent_image(g, DENSE_DENSITY, dense_desc(dims[0], dims[1], dims[2]), slot);
                const u32 bd[3] = {(dims[0] + TAU_FOG_DENSE_BRICK - 1) / TAU_FOG_DENSE_BRICK,
                                   (dims[1] + TAU_FOG_DENSE_BRICK - 1) / TAU_FOG_DENSE_BRICK,
                                   (dims[2] + TAU_FOG_DENSE_BRICK - 1) / TAU_FOG_DENSE_BRICK};
                im.bricks = graph::persistent_image(g, DENSE_BRICKS, dense_desc(bd[0], bd[1], bd[2]), slot);
                g_stats.dense_bytes += 2ull * (u64(dims[0]) * dims[1] * dims[2] + u64(bd[0]) * bd[1] * bd[2]);

                // the bake: new, changed or its noise moved
                const bool noise = in.frequency > 0.0f && in.amount > 0.0f;
                const f64 time = in.simulation.on ? sim.time : g_dense_time;
                const vec3 wind = noise ? wrap_offset(in.wind, time, in.frequency) : vec3{};
                const vec3 detail = noise ? wrap_offset(EVOLUTION_DIR * in.evolution, time, in.frequency) : vec3{};
                bool bake = !alive || st.hash != hash;
                // a simulated one moves on with its steps alone
                if (in.simulation.on) { bake = bake || (st.behind > 0 && shown) || st.behind >= UNSEEN_STEPS; }
                else
                {
                    bake = bake || std::memcmp(&st.wind_offset, &wind, sizeof(vec3)) != 0 ||
                           std::memcmp(&st.detail_offset, &detail, sizeof(vec3)) != 0;
                }
                gpu::FogDenseBakeParams base = {};
                for (i32 r = 0; r < 3; r++)
                {
                    base.local_to_world[r] = {in.box_to_world[0][r], in.box_to_world[1][r], in.box_to_world[2][r],
                                              in.box_to_world[3][r]};
                }
                base.dims = {dims[0], dims[1], dims[2]};
                base.volume = i;
                if (bake)
                {
                    dense_job_t job;
                    job.kind = dense_job_e::BAKE;
                    job.slot = slot;
                    job.params = base;
                    job.params.wind_offset = wind;
                    job.params.frequency = in.frequency;
                    job.params.detail_offset = detail;
                    job.params.amount = in.amount;
                    job.params.shape = in.shape;
                    job.params.edge = in.edge;
                    job.params.coverage = in.coverage;
                    job.params.detail = in.detail;
                    job.params.height_gradient = in.height_gradient;
                    job.params.octaves = in.octaves;
                    job.out = im.density;
                    if (in.simulation.on)
                    {
                        job.kind = dense_job_e::BAKE_SIMULATED;
                        job.in = fog_sim::density(g, slot);
                        job.walls = fog_sim::walls(g, slot);
                        job.params.cells = fog_sim::cells(slot);
                        st.behind = 0;
                    }
                    g_frame.dense_jobs.push_back(job);
                    job.kind = dense_job_e::BRICKS;
                    job.walls = {};
                    job.params = base;
                    job.params.out_dims = {bd[0], bd[1], bd[2]};
                    job.out = im.bricks;
                    job.in = im.density;
                    g_frame.dense_jobs.push_back(job);
                    st.hash = hash;
                    st.wind_offset = wind;
                    st.detail_offset = detail;
                    g_stats.dense_baked++;
                    changed = true;
                }

                // the directional light's grid
                if (dir_light)
                {
                    const u32 gd[3] = {grid_dim(dims[0], TAU_FOG_DENSE_DIR_DIV, TAU_FOG_DENSE_DIR_TEXELS),
                                       grid_dim(dims[1], TAU_FOG_DENSE_DIR_DIV, TAU_FOG_DENSE_DIR_TEXELS),
                                       grid_dim(dims[2], TAU_FOG_DENSE_DIR_DIV, TAU_FOG_DENSE_DIR_TEXELS)};
                    const bool grid_alive = graph::persistent_alive(g, DENSE_DIR_T, slot);
                    im.dir_t = graph::persistent_image(g, DENSE_DIR_T, dense_desc(gd[0], gd[1], gd[2]), slot);
                    g_stats.dense_bytes += 2ull * gd[0] * gd[1] * gd[2];
                    const vec3 dir = lighting.dir_light_direction;
                    if (bake || !grid_alive || !st.dir_built || std::memcmp(&st.dir, &dir, sizeof(vec3)) != 0)
                    {
                        dense_job_t job;
                        job.kind = dense_job_e::GRID;
                        job.slot = slot;
                        job.params = base;
                        job.params.light = ~0u;
                        job.params.out_dims = {gd[0], gd[1], gd[2]};
                        job.out = im.dir_t;
                        job.in = im.density;
                        g_frame.dense_jobs.push_back(job);
                        st.dir = dir;
                        st.dir_built = true;
                        g_stats.dense_grids++;
                        changed = true;
                    }
                }
                else
                {
                    st.dir_built = false;
                    release_slot_image(g, DENSE_DIR_T, slot);
                }

                // the local lights reaching it that matter most keep or get a grid
                picks.clear();
                for (u32 l = 0; l < lights.slots() && grids > 0; l++)
                {
                    if (l >= g_frame.light_dense.size() || (g_frame.light_dense[l] & (1u << i)) == 0) { continue; }
                    const gpu::Light& light = *lights.row<gpu::Light>(2, l);
                    picks.push_back({l, light_weight(light, in.gpu)});
                }
                std::sort(picks.begin(), picks.end(), [](const auto& a, const auto& b) { return a.weight > b.weight; });
                if (picks.size() > grids) { picks.resize(grids); }
                bool taken[TAU_FOG_DENSE_LIGHT_GRIDS] = {};
                fresh.clear();
                for (const auto& pk : picks)
                {
                    bool has = false;
                    for (u32 k = 0; k < TAU_FOG_DENSE_LIGHT_GRIDS; k++)
                    {
                        if (st.lights[k].slot == pk.slot)
                        {
                            taken[k] = has = true;
                            break;
                        }
                    }
                    if (!has) { fresh.push_back(pk.slot); }
                }
                for (u32 k = 0; k < TAU_FOG_DENSE_LIGHT_GRIDS; k++)
                {
                    if (taken[k]) { continue; }
                    st.lights[k] = {};
                    if (!fresh.empty())
                    {
                        st.lights[k].slot = fresh.back();
                        fresh.pop_back();
                        taken[k] = true;
                    }
                    else
                    {
                        release_slot_image(g, DENSE_LIGHT_T[k], slot);
                    }
                }
                for (u32 k = 0; k < TAU_FOG_DENSE_LIGHT_GRIDS; k++)
                {
                    dense_slot_t::light_grid_t& lg = st.lights[k];
                    if (lg.slot == ~0u) { continue; }
                    const gpu::Light& light = *lights.row<gpu::Light>(0, lg.slot);
                    const u32 gd[3] = {grid_dim(dims[0], TAU_FOG_DENSE_LIGHT_DIV, TAU_FOG_DENSE_LIGHT_TEXELS),
                                       grid_dim(dims[1], TAU_FOG_DENSE_LIGHT_DIV, TAU_FOG_DENSE_LIGHT_TEXELS),
                                       grid_dim(dims[2], TAU_FOG_DENSE_LIGHT_DIV, TAU_FOG_DENSE_LIGHT_TEXELS)};
                    const char* name = DENSE_LIGHT_T[k];
                    const bool grid_alive = graph::persistent_alive(g, name, slot);
                    im.light_t[k] = graph::persistent_image(g, name, dense_desc(gd[0], gd[1], gd[2]), slot);
                    g_stats.dense_bytes += 2ull * gd[0] * gd[1] * gd[2];
                    // what the grid's segments depend on: the light's position and emitting sphere
                    const vec4 key = {light.position.x, light.position.y, light.position.z, light.radius};
                    if (bake || !grid_alive || !lg.built || std::memcmp(&lg.key, &key, sizeof(vec4)) != 0)
                    {
                        dense_job_t job;
                        job.kind = dense_job_e::GRID;
                        job.slot = slot;
                        job.grid = k;
                        job.params = base;
                        job.params.light = lg.slot;
                        job.params.light_pos = light.position;
                        job.params.light_radius = light.radius;
                        job.params.out_dims = {gd[0], gd[1], gd[2]};
                        job.out = im.light_t[k];
                        job.in = im.density;
                        g_frame.dense_jobs.push_back(job);
                        lg.key = key;
                        lg.built = true;
                        g_stats.dense_grids++;
                        changed = true;
                    }
                    out.light_slots[k] = lg.slot;
                }
            }
            if (changed) { g_media_version++; }
            g_stats.dense = n;

            // the simulation, the bakes, then their bricks, then the grids (each reads its volume's density)
            fog_sim::build(g, w, view.name_hash);
            static constexpr const char* NAMES[] = {"FogDenseBake", "FogSimBake", "FogDenseBricks", "FogDenseGrids"};
            static_assert(std::size(NAMES) == static_cast<size_t>(dense_job_e::KINDS));
            for (size_t k = 0; k < std::size(NAMES); k++)
            {
                const dense_pass_t data = {static_cast<dense_job_e>(k), view.name_hash};
                jobs.clear();
                for (const dense_job_t& job : g_frame.dense_jobs)
                {
                    if (job.kind == data.kind) { jobs.push_back(job); }
                }
                if (jobs.empty()) { continue; }
                const graph::pass_h pass =
                    graph::add_pass(g, NAMES[k], &record_dense, data, std::span<const dense_job_t>(jobs));
                read.clear();
                for (const dense_job_t& job : jobs)
                {
                    graph::use(g, pass, job.out, access_e::STORAGE_WRITE);
                    if (job.walls.valid()) { graph::use(g, pass, job.walls, access_e::SAMPLED); }
                    // a volume's grids read its density once
                    if (job.in.valid() && std::find(read.begin(), read.end(), job.in.index) == read.end())
                    {
                        graph::use(g, pass, job.in, access_e::SAMPLED);
                        read.push_back(job.in.index);
                    }
                }
            }
        }

        // the per-pixel lights and the dense march, once built (fog_pixel_lights, fog_dense_at)
        void use_per_pixel(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
        {
            if (t.fog.lights.valid())
            {
                graph::use(g, pass, t.fog.lights, graph::access_e::SAMPLED);
                graph::use(g, pass, t.fog.lights_depth, graph::access_e::SAMPLED);
            }
            if (t.fog.dense_scatter.valid())
            {
                graph::use(g, pass, t.fog.dense_scatter, graph::access_e::SAMPLED);
                graph::use(g, pass, t.fog.dense_depth, graph::access_e::SAMPLED);
            }
        }

        // the rays' (FogData.lights, fog_dir_source)
        void use_lights(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& main)
        {
            dir_light_shadows::use(g, pass, main.dir_light);
            light_grid::use(g, pass, g_frame.lights);
            light_shadows::use(g, pass, g_frame.local_shadows);
        }

        bool is_view(frame::debug_view_e view)
        { return view == frame::debug_view_e::FOG_INSCATTER || view == frame::debug_view_e::FOG_TRANSMITTANCE; }
    } // namespace

    void init()
    {
        g_gi = pipelines::find_family(FROXELS, "cs_froxel_gi", {"medium", "dense", "regions"});
        g_light = pipelines::find_family(FROXELS, "cs_froxel_light", {"medium", "dense", "regions", "first"});
        g_integrate = pipelines::find_family(FROXELS, "cs_froxel_integrate", {"regions"});
        g_columns = pipelines::find(FROXELS, "cs_froxel_columns");
        g_dilate = pipelines::find(FROXELS, "cs_froxel_dilate");
        g_lights = pipelines::find_family(LIGHTS, "cs_fog_lights", {"dense", "regions"});
        g_lights_history = pipelines::find_family(LIGHTS, "cs_fog_lights_history", {"regions"});
        g_apply = pipelines::find_family(APPLY, "cs_fog_apply", {"volumes", "regions"});
        g_bake = pipelines::find(DENSE, "cs_dense_bake");
        g_bake_simulated = pipelines::find(DENSE, "cs_dense_bake_simulated");
        g_bricks = pipelines::find(DENSE, "cs_dense_bricks");
        g_grid = pipelines::find(DENSE, "cs_dense_grid");
        g_march = pipelines::find_family(DENSE, "cs_dense_march", {"regions"});
        g_dense_history = pipelines::find_family(DENSE, "cs_dense_history", {"regions"});
        g_dense_light = pipelines::find_family(FROXELS, "cs_froxel_dense", {"regions", "first"});
        fog_sim::init();
    }

    void shutdown()
    {
        g_gi = {};
        g_light = {};
        g_integrate = {};
        g_columns = {};
        g_dilate = {};
        g_lights = {};
        g_lights_history = {};
        g_apply = {};
        g_bake = {};
        g_bake_simulated = {};
        g_bricks = {};
        g_grid = {};
        g_march = {};
        g_dense_history = {};
        g_dense_light = {};
        g_frame = {};
        g_state = {};
        g_stats = {};
        g_dense.clear();
        g_scratch = {};
        g_dense_time = 0.0;
        fog_sim::shutdown();
    }

    void restart()
    {
        g_dense_time = 0.0;
        fog_sim::restart();
    }

    void begin_frame()
    {
        // the lists keep their memory
        frame_t last = std::exchange(g_frame, {});
        const auto keep = [](auto& to, auto& from)
        {
            from.clear();
            to = std::move(from);
        };
        keep(g_frame.volumes, last.volumes);
        keep(g_frame.light_media, last.light_media);
        keep(g_frame.pixel_lights, last.pixel_lights);
        keep(g_frame.dense, last.dense);
        keep(g_frame.dense_images, last.dense_images);
        keep(g_frame.light_dense, last.light_dense);
        keep(g_frame.dense_jobs, last.dense_jobs);
        g_stats = {};
        fog_sim::begin_frame();
    }

    void begin(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t,
               const render_scene_t* scene)
    {
        const frame::render_view_t* view = &t.view;
        t.fog = {};
        const volumetric_settings_t& s = w.settings->graphics.volumetrics;
        const volumetric_debug_t& debug = w.settings->debug.volumetrics;
        if (!scene || !s.enabled ||
            (scene->environment.fog_density <= 0.0f && scene->fog_volumes.empty() && scene->dense_volumes.empty()))
        {
            release(g);
            release_dense(g);
            return;
        }
        ZoneScoped;
        const scene_environment_t& env = scene->environment;
        g_frame.medium = true;
        g_frame.volumes = scene->fog_volumes;
        // the medium kernels where some light the view sees lit reaches into it (the height fog: everywhere); the
        // per-pixel lights clip their rays to the volumes they reach
        u32 in_view = 0;
        const bool has_view = view && view->extent.width > 0 && view->extent.height > 0;
        // without a view no dense volume is baked: the medium leaves them out this frame
        const bool dense = has_view && !scene->dense_volumes.empty();
        if ((s.light_transmittance || s.per_pixel != volumetric_pixel_e::OFF) && (!scene->fog_volumes.empty() || dense))
        {
            in_view = light_media(*scene, has_view ? view : nullptr, g_frame.light_media, g_frame.light_dense);
        }
        if (!dense) { g_frame.light_dense.clear(); }
        for (u32 i = 0; i < std::max(g_frame.light_media.size(), g_frame.light_dense.size()); i++)
        {
            const bool media = i < g_frame.light_media.size() && g_frame.light_media[i] != 0;
            const bool dense_media = i < g_frame.light_dense.size() && g_frame.light_dense[i] != 0;
            g_stats.lights_in_volumes += media || dense_media ? 1u : 0u;
        }
        g_frame.lights_in_medium = s.light_transmittance && (env.fog_density > 0.0f || in_view > 0);
        g_stats.lights_in_medium = g_frame.lights_in_medium;
        if (debug.local_lights)
        {
            g_frame.lights = w.lights;
            g_frame.local_shadows = w.local_shadows;
        }
        gpu::FogData& d = g_frame.data;
        d.albedo = env.fog_albedo;
        d.density = env.fog_density;
        d.emission = env.fog_emission;
        d.falloff = env.fog_falloff;
        d.base_height = env.fog_base_height;
        d.anisotropy = env.fog_anisotropy;
        d.volume_count = static_cast<u32>(g_frame.volumes.size());
        d.dir_light_volumetric = debug.dir_light ? scene->dir_light.volumetric : 0.0f;
        d.flags = (debug.gi_rays ? TAU_FOG_RAYS : 0u) | (s.beyond ? TAU_FOG_BEYOND : 0u) |
                  (s.smooth ? TAU_FOG_SMOOTH : 0u) | (s.light_transmittance ? TAU_FOG_LIGHT_T : 0u);
        g_stats.medium = true;
        g_stats.volumes = d.volume_count;
        if (!has_view)
        {
            release(g);
            return;
        }
        dense_begin(g, w, *scene, t.world, *view);
        d.dense_count = static_cast<u32>(g_frame.dense.size());

        // what the view shows of the medium: nothing, no froxels
        bool lit = env.fog_density > 0.0f || is_view(t.debug_view) || (g_frame.dense_in_view && !s.dense_per_pixel);
        const vec3 margin = {SEEN_MARGIN, SEEN_MARGIN, SEEN_MARGIN};
        for (size_t i = 0; i < g_frame.volumes.size() && !lit; i++)
        {
            const gpu::FogVolume& v = g_frame.volumes[i];
            lit = box_seen(*view, v.aabb_lo - margin, v.aabb_hi + margin);
        }
        const auto since = [](u32& frames, bool seen)
        {
            frames = seen ? 0u : (frames < UNSEEN_FRAMES ? frames + 1 : ~0u);
            return frames != ~0u;
        };
        lit = since(g_state.unlit, lit);
        if (!since(g_state.unseen, lit || g_frame.dense_in_view))
        {
            release(g);
            return;
        }
        // the virtual grid's cells before their first surface copy the lit ones
        lit = lit || t.regions.count > 0;

        u32 x = 0;
        u32 y = 0;
        grid_xy(s.columns, view->extent, x, y);
        const u32 z = s.slices;
        if (g_state.view_hash != 0 && g_state.view_hash != view->name_hash) { release(g); }
        const bool same = g_state.view_hash == view->name_hash && g_state.dims[0] == x && g_state.dims[1] == y &&
                          g_state.dims[2] == z;
        const u64 now = frame::frame_number();
        const bool consecutive = same && g_state.frame + 1 == now;

        history::pair_t hist;
        if (lit) { hist = history::persistent_pair(g, t.history, HISTORY, grid_desc(x, y, z)); }
        t.fog.lit = hist.current;
        t.fog.source = graph::persistent_image(g, SOURCE, grid_desc(gi_dim(x), gi_dim(y), gi_dim(z)), view->name_hash);
        if (t.regions.count > 0)
        {
            g_frame.region_source =
                graph::persistent_image(g, REGION_SOURCE, grid_desc(gi_dim(x), gi_dim(y), gi_dim(z)), view->name_hash);
        }
        t.fog.grid = true;
        g_frame.grid = true;
        g_frame.lit = lit;
        g_frame.view_hash = view->name_hash;
        g_frame.extent = view->extent;
        // a cut, a load, a resize, a rebase (the cells behind the surface the camera was carried through held the
        // near world's fog): the history and last frame's sources start over
        g_frame.hist_valid = consecutive && t.history.valid && !t.history.rebased;
        g_frame.blend = s.history > 0.0f ? std::clamp(frame::history_dt() / s.history, MIN_BLEND, 1.0f) : 1.0f;
        if (hist.valid && !t.history.rebased && s.history > 0.0f) { g_frame.hist_in = hist.previous; }
        g_frame.flags = (debug.dir_light ? TAU_FROXEL_DIR_LIGHT : 0u) | (debug.local_lights ? TAU_FROXEL_LOCAL : 0u) |
                        (debug.gi ? TAU_FROXEL_GI : 0u);
        // the lights scattering per pixel leave the froxels' light pass (their GI source keeps them)
        if (s.per_pixel != volumetric_pixel_e::OFF && debug.local_lights)
        {
            pixel_lights(*scene, *view, env.fog_density > 0.0f, s.per_pixel == volumetric_pixel_e::ALL,
                         !s.dense_per_pixel, w.lights.count, g_frame.pixel_lights);
        }
        if (!g_frame.pixel_lights.empty())
        {
            g_frame.flags |= s.per_pixel == volumetric_pixel_e::ALL ? TAU_FROXEL_SKIP_LOCAL : TAU_FROXEL_SKIP_OPTED;
        }
        g_stats.pixel_lights = static_cast<u32>(g_frame.pixel_lights.size());
        // last frame's source only where its history holds (not after a cut or a load)
        d.flags |= TAU_FOG_GRID | (consecutive && g_state.source && g_frame.hist_valid ? TAU_FOG_SOURCE_PREV : 0u);
        g_frame.region_prev =
            g_frame.region_source.valid() && consecutive && g_state.region_source && g_frame.hist_valid;
        d.dims = {x, y, z};
        d.near = TAU_FROXEL_NEAR;
        d.far = std::max(env.fog_distance * s.distance_scale, 2.0f * TAU_FROXEL_NEAR);
        // a volume seen through a link: the regions' cameras
        bool beyond = s.beyond && beyond_far(g_frame.volumes, *view, d.far);
        for (const regions::region_t& r : regions::list())
        {
            beyond = beyond || (s.beyond && beyond_far(g_frame.volumes, r.view, d.far));
        }
        if (beyond) { d.flags |= TAU_FOG_BEYOND_VOLUMES; }

        g_state.history_frames = g_frame.hist_in.valid() ? g_state.history_frames + 1 : 0;
        g_state.view_hash = view->name_hash;
        g_state.dims[0] = x;
        g_state.dims[1] = y;
        g_state.dims[2] = z;
        g_state.frame = now;
        g_state.source = false;
        g_state.region_source = false;

        const u64 voxels = u64(x) * y * z;
        const u64 gi_voxels = u64(gi_dim(x)) * gi_dim(y) * gi_dim(z);
        g_stats.grid = true;
        g_stats.dims[0] = x;
        g_stats.dims[1] = y;
        g_stats.dims[2] = z;
        g_stats.history_frames = g_state.history_frames;
        g_stats.bytes = ((lit ? 2 * voxels : 0) + gi_voxels) * 8;
        g_stats.far = d.far;
    }

    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t)
    {
        using graph::access_e;
        if (!t.fog.grid) { return; }
        ZoneScoped;
        const u32* dims = &g_frame.data.dims.x;
        if (g_frame.lit)
        {
            t.fog.integrated = graph::create_image(g, "FroxelIntegrated", grid_desc(dims[0], dims[1], dims[2]));
        }
        for (u32 c = 0; c < 3; c++)
        {
            static constexpr const char* NAMES[3] = {"FroxelGiR", "FroxelGiG", "FroxelGiB"};
            t.fog.gi_sh[c] =
                graph::create_image(g, NAMES[c], grid_desc(gi_dim(dims[0]), gi_dim(dims[1]), gi_dim(dims[2])));
        }

        pass_t d;
        d.lights = w.lights;
        std::copy_n(dims, 3, d.dims);
        d.view_hash = g_frame.view_hash;
        d.hist_in = g_frame.hist_in;
        d.lit = t.fog.lit;
        d.integrated = t.fog.integrated;
        std::copy_n(t.fog.gi_sh, 3, d.gi_sh);
        d.source = t.fog.source;
        d.blend = g_frame.hist_in.valid() ? g_frame.blend : 1.0f;
        d.flags = g_frame.flags;
        d.medium = g_frame.lights_in_medium && w.lights.count > 0;
        d.dense = !g_frame.dense.empty();

        // the medium's light: the GI's probes and the sky, the lights and their shadows
        const auto lighting = [&](graph::pass_h pass)
        {
            frame::use_tables(g, pass, w);
            gi::use(g, pass, w);
            sky::use(g, pass, w.sky);
            light_grid::use(g, pass, w.lights);
            frame::use_region_grids(g, pass, t);
            dir_light_shadows::use(g, pass, t.dir_light);
            light_shadows::use(g, pass, w.local_shadows);
            use_media(g, pass);
        };
        pass_t gi_pass = d;
        gi_pass.depth = t.scene_depth;
        graph::pass_h pass = graph::add_pass(g, "FroxelGI", &record_gi, gi_pass);
        lighting(pass);
        if (gi_pass.depth.valid()) { graph::use(g, pass, gi_pass.depth, access_e::SAMPLED); }
        for (const graph::image_h im : t.fog.gi_sh) { graph::use(g, pass, im, access_e::STORAGE_WRITE); }
        graph::use(g, pass, t.fog.source, access_e::STORAGE_WRITE);
        g_state.source = true;
        g_frame.source = t.fog.source;
        if (!g_frame.lit) { return; }

        pass = graph::add_pass(g, "FroxelLight", &record_light, d);
        lighting(pass);
        for (const graph::image_h im : t.fog.gi_sh) { graph::use(g, pass, im, access_e::SAMPLED); }
        if (g_frame.hist_in.valid()) { graph::use(g, pass, g_frame.hist_in, access_e::SAMPLED); }
        graph::use(g, pass, t.fog.lit, access_e::STORAGE_WRITE);

        pass = graph::add_pass(g, "FroxelIntegrate", &record_integrate, d);
        graph::use(g, pass, t.fog.lit, access_e::STORAGE_READ);
        graph::use(g, pass, t.fog.integrated, access_e::STORAGE_WRITE);
        if (t.regions.count == 0) { return; }

        // the virtual grid: the fog as the main camera sees it through the view's regions, in their columns
        const graph::image_desc_t map_desc = {
            .format = VK_FORMAT_R8_UINT, .width = dims[0], .height = dims[1], .usage = VK_IMAGE_USAGE_STORAGE_BIT};
        const history::pair_t columns = history::persistent_pair(g, t.history, REGION_COLUMNS, map_desc);
        const history::pair_t hist =
            history::persistent_pair(g, t.history, REGION_HISTORY, grid_desc(dims[0], dims[1], dims[2]));
        columns_t c;
        c.raw = graph::create_image(g, "FroxelColumns", map_desc);
        c.columns = columns.current;
        c.dims[0] = dims[0];
        c.dims[1] = dims[1];
        c.view_hash = g_frame.view_hash;
        pass = graph::add_pass(g, "FroxelColumns", &record_columns, c);
        regions::use(g, pass, t);
        graph::use(g, pass, c.raw, access_e::STORAGE_WRITE);
        c.dilate = true;
        pass = graph::add_pass(g, "FroxelColumnsDilate", &record_columns, c);
        graph::use(g, pass, c.raw, access_e::STORAGE_READ);
        graph::use(g, pass, c.columns, access_e::STORAGE_WRITE);

        g_frame.region_integrated =
            graph::create_image(g, "FroxelRegionIntegrated", grid_desc(dims[0], dims[1], dims[2]));
        for (u32 k = 0; k < 3; k++)
        {
            static constexpr const char* NAMES[3] = {"FroxelRegionGiR", "FroxelRegionGiG", "FroxelRegionGiB"};
            g_frame.region_sh[k] =
                graph::create_image(g, NAMES[k], grid_desc(gi_dim(dims[0]), gi_dim(dims[1]), gi_dim(dims[2])));
        }
        const volumetric_settings_t& s = w.settings->graphics.volumetrics;
        pass_t r = d;
        r.regions = true;
        r.columns = columns.current;
        r.lit = hist.current;
        r.integrated = g_frame.region_integrated;
        std::copy_n(g_frame.region_sh, 3, r.gi_sh);
        r.source = {};
        r.hist_in = {};
        r.blend = 1.0f;
        if (hist.valid && columns.valid && !t.history.rebased && s.history > 0.0f)
        {
            r.hist_in = hist.previous;
            r.prev_columns = columns.previous;
            r.blend = g_frame.blend;
        }

        pass_t gi = r;
        gi.source = g_frame.region_source;
        gi.depth = t.scene_depth;
        std::copy_n(t.fog.gi_sh, 3, gi.main_sh);
        pass = graph::add_pass(g, "FroxelRegionGI", &record_gi, gi);
        lighting(pass);
        if (gi.depth.valid()) { graph::use(g, pass, gi.depth, access_e::SAMPLED); }
        graph::use(g, pass, c.columns, access_e::STORAGE_READ);
        for (const graph::image_h im : t.fog.gi_sh) { graph::use(g, pass, im, access_e::STORAGE_READ); }
        for (const graph::image_h im : g_frame.region_sh) { graph::use(g, pass, im, access_e::STORAGE_WRITE); }
        graph::use(g, pass, g_frame.region_source, access_e::STORAGE_WRITE);
        g_state.region_source = true;

        pass_t light = r;
        light.main_lit = t.fog.lit;
        std::copy_n(g_frame.region_sh, 3, light.sh);
        pass = graph::add_pass(g, "FroxelRegionLight", &record_light, light);
        lighting(pass);
        graph::use(g, pass, c.columns, access_e::STORAGE_READ);
        if (light.prev_columns.valid()) { graph::use(g, pass, light.prev_columns, access_e::STORAGE_READ); }
        graph::use(g, pass, t.fog.lit, access_e::STORAGE_READ);
        for (const graph::image_h im : g_frame.region_sh) { graph::use(g, pass, im, access_e::SAMPLED); }
        if (light.hist_in.valid()) { graph::use(g, pass, light.hist_in, access_e::SAMPLED); }
        graph::use(g, pass, light.lit, access_e::STORAGE_WRITE);

        pass = graph::add_pass(g, "FroxelRegionIntegrate", &record_integrate, r);
        graph::use(g, pass, c.columns, access_e::STORAGE_READ);
        graph::use(g, pass, r.lit, access_e::STORAGE_READ);
        graph::use(g, pass, r.integrated, access_e::STORAGE_WRITE);
        const u64 voxels = u64(dims[0]) * dims[1] * dims[2];
        g_stats.region_bytes = (3 * voxels + 4 * u64(gi_dim(dims[0])) * gi_dim(dims[1]) * gi_dim(dims[2])) * 8 +
                               2 * u64(dims[0]) * dims[1];
    }

    void commit(const graph::graph_t& g)
    {
        for (const dense_job_t& job : g_frame.dense_jobs)
        {
            if (!graph::failed(g, job.out)) { continue; }
            // baked again next frame, its grids with it
            dense_slot_t& st = g_dense[job.slot];
            if (job.kind != dense_job_e::GRID) { st.hash = 0; }
            else if (job.grid == ~0u) { st.dir_built = false; }
            else
            {
                st.lights[job.grid].built = false;
            }
        }
        g_frame.dense_jobs.clear();
        fog_sim::commit(g);
        if (g_frame.source.valid() && graph::failed(g, g_frame.source)) { g_state.source = false; }
        if (g_frame.region_source.valid() && graph::failed(g, g_frame.region_source)) { g_state.region_source = false; }
        g_frame.source = {};
    }

    bool lights_in_medium() { return g_frame.lights_in_medium; }

    bool dense_media() { return !g_frame.dense.empty(); }

    bool gi_rays() { return g_frame.medium && (g_frame.data.flags & TAU_FOG_RAYS) != 0; }

    bool region_source_prev() { return g_frame.region_prev && (g_frame.data.flags & TAU_FOG_RAYS) != 0; }

    void fill_globals(const graph::graph_t& g, const frame::view_targets_t& t, gpu::GlobalData& globals)
    {
        if (!g_frame.medium || !t.settings->graphics.volumetrics.enabled) { return; }
        gpu::FogData& base = g_frame.data;
        if (!g_frame.lists)
        {
            g_frame.lists = true;
            base.lights = light_grid::refs(g, g_frame.lights);
            if (!g_frame.volumes.empty())
            {
                base.volumes =
                    upload_frame_buffer(g_frame.volumes.data(), g_frame.volumes.size() * sizeof(gpu::FogVolume))
                        .address;
            }
            if (!g_frame.light_media.empty())
            {
                base.light_media =
                    upload_frame_buffer(g_frame.light_media.data(), g_frame.light_media.size() * sizeof(u32)).address;
            }
            if (!g_frame.dense.empty())
            {
                // the textures' ids as compiled
                for (u32 i = 0; i < g_frame.dense.size(); i++)
                {
                    gpu::FogDenseVolume& v = g_frame.dense[i];
                    const dense_images_t& im = g_frame.dense_images[i];
                    v.density_tex = graph::sampled_id(g, im.density);
                    v.bricks = graph::sampled_id(g, im.bricks);
                    v.dir_light_t = graph::sampled_id(g, im.dir_t);
                    for (u32 k = 0; k < TAU_FOG_DENSE_LIGHT_GRIDS; k++)
                    {
                        v.light_t[k] = graph::sampled_id(g, im.light_t[k]);
                    }
                }
                base.dense =
                    upload_frame_buffer(g_frame.dense.data(), g_frame.dense.size() * sizeof(gpu::FogDenseVolume))
                        .address;
                if (!g_frame.light_dense.empty())
                {
                    base.light_dense =
                        upload_frame_buffer(g_frame.light_dense.data(), g_frame.light_dense.size() * sizeof(u32))
                            .address;
                }
            }
        }

        // the grid's view: its froxels, per-pixel lights and march; the others: the medium only
        const bool grid = t.fog.grid && t.fog.gi_sh[0].valid();
        VkDeviceAddress& address = grid ? g_frame.address : g_frame.medium_address;
        if (address == 0)
        {
            gpu::FogData d = base;
            if (!grid)
            {
                d.flags &= ~(TAU_FOG_GRID | TAU_FOG_SOURCE_PREV);
                if (!g_frame.dense.empty()) { d.flags |= TAU_FOG_DENSE_GRID; }
            }
            else
            {
                // the march takes the dense volumes, else the grid
                if (!g_frame.dense.empty())
                {
                    if (graph::realized(g, t.fog.dense_scatter))
                    {
                        d.flags |= TAU_FOG_DENSE_MARCH;
                        d.dense_scatter = graph::sampled_id(g, t.fog.dense_scatter);
                        d.dense_depth = graph::sampled_id(g, t.fog.dense_depth);
                        d.dense_scale = g_state.dense_scale;
                    }
                    else
                    {
                        d.flags |= TAU_FOG_DENSE_GRID;
                    }
                }
                // a view that reads no grid culls its passes, the source can stay for the GI's rays: 0, none
                const auto id = [&g](graph::image_h h) { return graph::realized(g, h) ? graph::sampled_id(g, h) : 0u; };
                d.integrated = id(t.fog.integrated);
                d.source = id(t.fog.source);
                d.region_source = g_frame.region_prev ? id(g_frame.region_source) : 0u;
                for (u32 c = 0; c < 3; c++) { d.gi_sh[c] = id(t.fog.gi_sh[c]); }
                if (graph::realized(g, t.fog.lights))
                {
                    d.flags |= TAU_FOG_PIXEL_LIGHTS;
                    d.lights_inscatter = graph::sampled_id(g, t.fog.lights);
                    d.lights_depth = graph::sampled_id(g, t.fog.lights_depth);
                    d.lights_scale = g_state.pixel_scale;
                }
                // with view regions their texels' regions (fog_apply's)
                const auto storage = [&g](graph::image_h h)
                { return graph::realized(g, h) ? graph::storage_id(g, h) : 0u; };
                d.lights_region = storage(t.fog.lights_region);
                // the regions' pixels and views: the virtual grid in place of the grid (its source alone where no fog
                // is drawn: the screen GI's rays)
                if (graph::realized(g, g_frame.region_integrated) || graph::realized(g, g_frame.region_source))
                {
                    gpu::FogData r = d;
                    r.integrated = id(g_frame.region_integrated);
                    for (u32 c = 0; c < 3; c++) { r.gi_sh[c] = id(g_frame.region_sh[c]); }
                    r.source = id(g_frame.region_source);
                    g_frame.region_address = upload_frame_buffer(&r, sizeof(r)).address;
                }
            }
            address = upload_frame_buffer(&d, sizeof(d)).address;
        }
        globals.fog = address;
    }

    VkDeviceAddress region_fog() { return g_frame.region_address; }

    void use_media(graph::graph_t& g, graph::pass_h pass)
    {
        for (const dense_images_t& im : g_frame.dense_images)
        {
            graph::use(g, pass, im.density, graph::access_e::SAMPLED);
            graph::use(g, pass, im.bricks, graph::access_e::SAMPLED);
            if (im.dir_t.valid()) { graph::use(g, pass, im.dir_t, graph::access_e::SAMPLED); }
            for (const graph::image_h h : im.light_t)
            {
                if (h.valid()) { graph::use(g, pass, h, graph::access_e::SAMPLED); }
            }
        }
    }

    u64 media_version() { return g_media_version; }

    void use_grid(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
    {
        use_media(g, pass);
        if (t.fog.grid && t.fog.integrated.valid()) { graph::use(g, pass, t.fog.integrated, graph::access_e::SAMPLED); }
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
    {
        use_grid(g, pass, t);
        if (!t.fog.grid || !t.fog.gi_sh[0].valid()) { return; }
        graph::use(g, pass, t.fog.source, graph::access_e::SAMPLED);
        for (const graph::image_h im : t.fog.gi_sh) { graph::use(g, pass, im, graph::access_e::SAMPLED); }
        use_per_pixel(g, pass, t);
    }

    void use_region_grid(graph::graph_t& g, graph::pass_h pass)
    {
        if (!g_frame.region_integrated.valid()) { return; }
        graph::use(g, pass, g_frame.region_integrated, graph::access_e::SAMPLED);
        for (const graph::image_h im : g_frame.region_sh) { graph::use(g, pass, im, graph::access_e::SAMPLED); }
    }

    void use_rays(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t, bool regions)
    {
        use(g, pass, t);
        use_lights(g, pass, t);
        if (regions && g_frame.region_source.valid())
        {
            graph::use(g, pass, g_frame.region_source, graph::access_e::SAMPLED);
        }
    }

    void use_source(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
    {
        use_media(g, pass);
        use_lights(g, pass, t);
        if (t.fog.source.valid()) { graph::use(g, pass, t.fog.source, graph::access_e::SAMPLED); }
        if (g_frame.region_prev) { graph::use(g, pass, g_frame.region_source, graph::access_e::SAMPLED); }
    }

    namespace
    {
        // a half-res pass's texels' regions
        graph::image_desc_t region_desc(const half_res_t& h)
        {
            return {.format = VK_FORMAT_R8_UINT,
                    .width = h.size[0],
                    .height = h.size[1],
                    .usage = VK_IMAGE_USAGE_STORAGE_BIT};
        }

        // a half-res pass with view regions: the region images, the virtual grid (none the frame after the last
        // region)
        void use_regions(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t& t)
        {
            regions::use(g, pass, t);
            frame::use_region_grids(g, pass, t);
            if (g_frame.region_integrated.valid())
            {
                graph::use(g, pass, g_frame.region_integrated, graph::access_e::SAMPLED);
            }
        }

        struct march_t
        {
            frame::world_targets_t::lights_t lights;
            half_res_t h;
            u32 steps = 64;
            u32 flags = 0;
            u32 view_hash = 0;
            // the local lights and the GI for it
            graph::image_h light;
            f32 light_far = 0.0f;
            // the view has regions this frame or last (the regions kernel)
            bool regions = false;
        };

        void record_march(const graph::record_ctx_t& rc, const void* data)
        {
            const march_t& d = *static_cast<const march_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::FogDenseParams p = {};
            if (d.lights.count > 0) { p.lights = light_grid::refs(g, d.lights); }
            set_raw(p, g, d.h);
            p.steps = d.steps;
            p.flags = d.flags;
            p.light = graph::sampled_id(g, d.light);
            p.light_far = d.light_far;
            if (!pipelines::bind(rc, pipelines::kernel(g_march, d.regions ? 1u : 0u),
                                 frame::view_globals_offset(d.view_hash), upload_params(p)))
            {
                return;
            }
            // a region's texels read the virtual grid
            pipelines::push(rc.cmd, {0, d.regions ? g_frame.region_address : 0, 0, 0});
            vkCmdDispatch(rc.cmd, (d.h.raw_size[0] + TAU_FOG_DENSE_GROUP - 1) / TAU_FOG_DENSE_GROUP,
                          (d.h.raw_size[1] + TAU_FOG_DENSE_GROUP - 1) / TAU_FOG_DENSE_GROUP, 1);
        }

        // the view depth the farthest dense volume in view ends at, in steps: the cells stay where they are for long
        f32 dense_far(const frame::render_view_t& view)
        {
            const mat4& m = view.view_proj;
            const vec3 forward = {m[0][3], m[1][3], m[2][3]};
            f32 far = 4.0f * TAU_FROXEL_NEAR;
            for (const gpu::FogDenseVolume& v : g_frame.dense)
            {
                const vec3 c = (v.aabb_lo + v.aabb_hi) * 0.5f;
                const vec3 half = (v.aabb_hi - v.aabb_lo) * 0.5f;
                if (!seen(&view, c, length(half))) { continue; }
                far = std::max(far, dot(forward, c) + m[3][3] + std::abs(forward.x) * half.x +
                                        std::abs(forward.y) * half.y + std::abs(forward.z) * half.z);
            }
            return std::exp2(std::ceil(std::log2(far) * 2.0f) * 0.5f);
        }

        // the local lights and the GI for the march
        graph::image_h dense_light(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t,
                                   u32 view_hash)
        {
            using graph::access_e;
            const u32* dims = &g_frame.data.dims.x;
            const history::pair_t hist = history::persistent_pair(
                g, t.history, DENSE_LIGHT, grid_desc(dense_light_dim(dims[0]), dense_light_dim(dims[1]), dims[2]));
            pass_t d;
            d.lights = w.lights;
            std::copy_n(dims, 3, d.dims);
            d.view_hash = view_hash;
            d.lit = hist.current;
            d.depth = t.scene_depth;
            d.flags = g_frame.flags;
            d.regions = regions::active(t);
            d.dense_far = dense_far(t.view);
            d.dense_far_prev = g_state.dense_far > 0.0f ? g_state.dense_far : d.dense_far;
            g_state.dense_far = d.dense_far;
            if (hist.valid && !t.history.rebased && g_frame.blend < 1.0f)
            {
                d.hist_in = hist.previous;
                // twice as fast as the others: the march's own history comes on top, a moving lamp's glow would trail
                d.blend = std::min(2.0f * g_frame.blend, 1.0f);
            }
            const graph::pass_h pass = graph::add_pass(g, "FogDenseLight", &record_dense_light, d);
            use(g, pass, t);
            frame::use_tables(g, pass, w);
            light_grid::use(g, pass, w.lights);
            light_shadows::use(g, pass, w.local_shadows);
            if (d.regions) { regions::use(g, pass, t); }
            graph::use(g, pass, d.depth, access_e::SAMPLED);
            if (d.hist_in.valid()) { graph::use(g, pass, d.hist_in, access_e::SAMPLED); }
            graph::use(g, pass, d.lit, access_e::STORAGE_WRITE);
            g_stats.march_bytes += 2ull * dense_light_dim(dims[0]) * dense_light_dim(dims[1]) * dims[2] * 8;
            return d.lit;
        }

        // the dense volumes' march into t.fog.dense_scatter / dense_depth
        void march(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t, u32 view_hash)
        {
            using graph::access_e;
            const volumetric_settings_t& s = t.settings->graphics.volumetrics;
            march_t d;
            // (in-scatter less what it hides, transmittance), (the block's depth, the extinction's mean and spread)
            d.h = half_res_history(g, t, s.dense_scale, DENSE_IMAGES, VK_FORMAT_R16G16B16A16_SFLOAT, true);
            d.steps = s.dense_steps;
            d.flags = g_frame.flags;
            d.lights = w.lights;
            d.view_hash = view_hash;
            d.regions = regions::active(t);
            d.light = dense_light(g, w, t, view_hash);
            d.light_far = g_state.dense_far;
            const graph::pass_h pass = graph::add_pass(g, "FogDense", &record_march, d);
            graph::use(g, pass, d.light, access_e::SAMPLED);
            use(g, pass, t);
            frame::use_tables(g, pass, w);
            light_grid::use(g, pass, w.lights);
            dir_light_shadows::use(g, pass, t.dir_light);
            light_shadows::use(g, pass, w.local_shadows);
            use_raw(g, pass, d.h);
            if (d.regions)
            {
                use_regions(g, pass, t);
                // the virtual grid's, built only while regions show (a frame after the last reads last frame's ids
                // alone)
                for (const graph::image_h im : g_frame.region_sh)
                {
                    if (im.valid()) { graph::use(g, pass, im, access_e::SAMPLED); }
                }
            }
            add_history(g, t, "FogDenseHistory",
                        {.h = d.h, .view_hash = view_hash, .dense = true, .regions = d.regions, .region = {}});
            t.fog.dense_scatter = d.h.out;
            t.fog.dense_depth = d.h.depth_out;
            g_state.dense_scale = d.h.scale;
            g_stats.march_bytes += 2ull * d.h.size[0] * d.h.size[1] * (8 + 8);
        }

        // the per-pixel lights into t.fog.lights / lights_depth
        void pixel(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t, u32 view_hash)
        {
            using graph::access_e;
            const volumetric_settings_t& s = t.settings->graphics.volumetrics;
            lights_t d;
            // (the in-scatter, the block's depth), (its mean depth and spread)
            d.h = half_res_history(g, t, s.per_pixel_scale, LIGHTS_IMAGES, VK_FORMAT_R16G16_SFLOAT, false);
            d.samples = s.per_pixel_samples;
            d.lights = w.lights;
            d.view_hash = view_hash;
            d.list =
                upload_frame_buffer(g_frame.pixel_lights.data(), g_frame.pixel_lights.size() * sizeof(u32)).address;
            d.count = static_cast<u32>(g_frame.pixel_lights.size());
            d.dense = !g_frame.dense.empty();
            d.regions = regions::active(t);
            const graph::pass_h pass = graph::add_pass(g, "FogLights", &record_lights, d);
            // the grid's transmittance; the dense part computed here from the medium, not read from the march
            use_grid(g, pass, t);
            frame::use_tables(g, pass, w);
            light_grid::use(g, pass, w.lights);
            light_shadows::use(g, pass, w.local_shadows);
            use_raw(g, pass, d.h);
            if (d.regions) { use_regions(g, pass, t); }
            graph::image_h region;
            if (d.regions) { region = graph::create_image(g, "FogLightsRegions", region_desc(d.h)); }
            add_history(g, t, "FogLightsHistory",
                        {.h = d.h, .view_hash = view_hash, .dense = false, .regions = d.regions, .region = region});
            t.fog.lights = d.h.out;
            t.fog.lights_depth = d.h.depth_out;
            t.fog.lights_region = region;
            g_state.pixel_scale = d.h.scale;
            // the history pair, with view regions the texels' regions
            g_stats.pixel_bytes = (2ull * (8 + 4) + (d.regions ? 1 : 0)) * d.h.size[0] * d.h.size[1];
        }
    } // namespace

    bool apply(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t)
    {
        const u32 view_hash = t.view.name_hash;
        const frame::debug_view_e view = t.debug_view;
        using graph::access_e;
        if (!t.fog.grid || !t.scene_color.valid() || view_hash != g_frame.view_hash) { return false; }
        ZoneScoped;
        if (t.settings->graphics.volumetrics.dense_per_pixel && g_frame.dense_in_view && t.scene_depth.valid())
        {
            march(g, w, t, view_hash);
        }
        if (!g_frame.pixel_lights.empty() && t.scene_depth.valid()) { pixel(g, w, t, view_hash); }
        const VkExtent2D extent = graph::extent(g, t.scene_color);
        const graph::image_h out =
            graph::create_image(g, "FogApplied",
                                {.format = graph::format(g, t.scene_color),
                                 .width = extent.width,
                                 .height = extent.height,
                                 .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT});
        apply_t d;
        d.in = t.scene_color;
        d.out = out;
        d.depth = t.scene_depth;
        d.view = is_view(view) ? static_cast<u32>(view) : 0u;
        d.extent = extent;
        d.view_hash = view_hash;
        d.volumes = (g_frame.data.flags & TAU_FOG_BEYOND_VOLUMES) != 0u;
        d.regions = t.regions.count > 0 && g_frame.region_integrated.valid();
        const graph::pass_h pass = graph::add_pass(g, "FogApply", &record_apply, d);
        graph::use(g, pass, t.scene_color, access_e::STORAGE_READ);
        graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
        sky::use(g, pass, w.sky);
        use_grid(g, pass, t);
        use_per_pixel(g, pass, t);
        if (d.regions)
        {
            graph::use(g, pass, g_frame.region_integrated, access_e::SAMPLED);
            regions::use(g, pass, t);
            if (t.fog.lights_region.valid()) { graph::use(g, pass, t.fog.lights_region, access_e::STORAGE_READ); }
        }
        graph::use(g, pass, out, access_e::STORAGE_WRITE);
        t.scene_color = out;
        return true;
    }

    stats_t stats() { return g_stats; }

    void write_stats(u32, stats::sink_t& out)
    {
        const stats_t& s = g_stats;
        if (!s.medium) { return; }
        if (!s.grid)
        {
            out.line("fog: {} volumes, none in view", s.volumes);
            return;
        }
        constexpr f64 MB = 1024.0 * 1024.0;
        out.line(
            "fog: {} volumes, grid {}x{}x{} to {:.1f} m, history {} frames, {:.1f} MB, {} lights reach a volume{}, {} "
            "lights per pixel ({:.1f} MB)",
            s.volumes, s.dims[0], s.dims[1], s.dims[2], s.far, s.history_frames, static_cast<f64>(s.bytes) / MB,
            s.lights_in_volumes, s.lights_in_medium ? " (the lights through the medium)" : "", s.pixel_lights,
            static_cast<f64>(s.pixel_bytes) / MB);
        if (s.region_bytes > 0)
        {
            out.line("fog through view links: a virtual grid, {:.1f} MB", static_cast<f64>(s.region_bytes) / MB);
        }
        if (s.dense > 0)
        {
            out.line("dense fog: {} volumes, {:.1f} MB, last frame {} baked / {} grids, march {:.1f} MB", s.dense,
                     static_cast<f64>(s.dense_bytes) / MB, s.dense_baked, s.dense_grids,
                     static_cast<f64>(s.march_bytes) / MB);
        }
        const fog_sim::stats_t sim = fog_sim::stats();
        if (sim.volumes > 0)
        {
            out.line("simulated fog: {} volumes, {} cells, {:.1f} MB, last frame {} steps", sim.volumes, sim.cells,
                     static_cast<f64>(sim.bytes) / MB, sim.steps);
        }
    }
} // namespace tau::renderer::volumetrics
