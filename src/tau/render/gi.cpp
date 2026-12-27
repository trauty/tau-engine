#include "gi.h"

#include "tau/hash.h"
#include "tau/profiling.h"
#include "tau/render/classes.h"
#include "tau/render/decals.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/geometry.h"
#include "tau/render/hit_light.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/materials.h"
#include "tau/render/measure.h"
#include "tau/render/regions.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/stats.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/readback.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <span>
#include <vector>

namespace tau::renderer::gi
{
    namespace
    {
        constexpr const char* PROBES_PATH = "engine://assets/shaders/gi_probes.slang";
        constexpr const char* CACHE_PATH = "engine://assets/shaders/gi_cache.slang";
        constexpr const char* OVERLAY_PATH = "engine://assets/shaders/gi_overlay.slang";
        constexpr const char* PROBE_STATE_NAME = "GiProbeState";
        constexpr const char* CACHE_NAME = "GiCache";
        constexpr const char* CLAIMS_NAME = "GiCacheClaims";
        constexpr const char* WANTED_NAME = "GiCacheWanted";
        constexpr const char* IRRADIANCE_NAME = "GiProbeIrradiance";
        constexpr const char* VISIBILITY_NAME = "GiProbeVisibility";
        constexpr const char* VOLUME_IRRADIANCE_NAME = "GiVolumeIrradiance";
        constexpr const char* VOLUME_VISIBILITY_NAME = "GiVolumeVisibility";
        constexpr const char* VOLUME_STATE_NAME = "GiVolumeState";
        constexpr u32 PROBES = TAU_GI_CASCADES * TAU_GI_PROBES_PER_CASCADE;
        constexpr i32 HALF_DIM = TAU_GI_PROBE_DIM / 2;
        // a far side's volume (add_far_sides): its region's view_hash below (scene volumes: a guid, an id with bit 63)
        constexpr u64 FAR_SIDE_KEY = 1ull << 62;
        // the world exposure's EV at most (either sign)
        constexpr i32 WORLD_EV_LIMIT = 40;
        // a boost starts the probes' hysteresis and the cache's blend here
        constexpr f32 BOOST_HYSTERESIS = 0.5f;
        constexpr f32 BOOST_BLEND = 1.0f;
        // region boxes padded by this for the merge cost (flat boxes have no volume)
        constexpr f32 REGION_PAD = TAU_GI_CACHE_BASE_CELL;
        // a light's change is followed for this many times the boost frames: its bounces settle one after the other,
        // in a closed bright room over some 25 shades of every cell
        constexpr u32 LIGHT_LIFE = 6;

        pipelines::pipeline_h g_rescale_atlas;
        pipelines::pipeline_h g_rescale_cache;
        pipelines::pipeline_h g_rescale_volume;
        pipelines::pipeline_h g_reset;
        pipelines::pipeline_h g_sweep;
        pipelines::pipeline_h g_trace;
        pipelines::pipeline_h g_wanted_trace;
        // the budget: requests ranked, the threshold, the jobs
        pipelines::pipeline_h g_rank;
        pipelines::pipeline_h g_select;
        pipelines::pipeline_h g_accept;
        pipelines::pipeline_h g_args;
        pipelines::pipeline_h g_bin;
        pipelines::pipeline_h g_shade_plain;
        pipelines::pipeline_h g_view;
        // switches: fog, the rays go through a medium (volumetrics::gi_rays); far_sides, that of a far side's probes
        // and cache cells from its region's virtual grid (GiData.anchor_regions)
        pipelines::family_h g_bounce;
        pipelines::family_h g_update;
        pipelines::pipeline_h g_overlay_probes;
        pipelines::pipeline_h g_overlay_rays;
        pipelines::pipeline_h g_overlay_volume_probes;
        pipelines::family_h g_shade;
        // a shaded class's: its shade()
        pipelines::family_h g_shade_shaded;

        // the cascades around the main view and their update schedule
        struct cascades_t
        {
            gpu::GiCascade cascades[TAU_GI_CASCADES] = {};
            gpu::int4 prev_origin[TAU_GI_CASCADES] = {};
            f32 spacing = 0.0f;
            // the next update's place in the ray directions' sequence
            u32 next_ray[TAU_GI_CASCADES] = {};
            u32 schedule = 0;
            u32 trace_sets[TAU_GI_TRACE_SETS] = {};
            u32 trace_count = 0;
            u32 rays = 1;
            // frames between a cascade's updates
            u32 update_interval[TAU_GI_CASCADES] = {};
            // the cascades updated and read
            u32 count = TAU_GI_CASCADES;
        };

        // a box where something changed, and the cache frame of its last change
        struct region_t
        {
            vec3 lo;
            vec3 hi;
            u32 frame = 0;
            // frames it is followed for
            u32 life = 0;
        };

        // a local volume's slot: its resources are keyed by the slot, kept while its entity lives (by key: Play / Stop
        // and hot reload keep them)
        struct volume_slot_t
        {
            // render_scene_t::gi_volume_t's key, 0: free
            u64 key = 0;
            mat4 world;
            u32 dims[3] = {};
            // its state is cleared this frame
            bool clear = true;
            // started or moved since its last trace: its age counts double in the pick
            bool pending = true;
            // a far side's (add_far_sides): traced at most every other frame, as cascade 0
            bool far_side = false;
            // frames since its last trace
            u32 age = 0;
            // as cascades_t's
            u32 next_ray = 0;
            u32 update_interval = 0;
            // its moves since its last trace in spacings, the data kept
            f32 moved = 0.0f;
            // its update this frame follows them as much (0..1)
            f32 follow = 0.0f;
            gpu::GiVolume gpu = {};
        };

        struct state_t
        {
            cascades_t c;
            // what the world data was built for: another scene or a load starts it over
            u64 generation = 0;
            bool active = false;
            // the world data ran before: a later start counts as a cut
            bool ran = false;
            // frames the world passes ran
            u32 frame = 0;
            // the world exposure is 2^world_ev
            i32 world_ev = 0;
            // the boost's frames left (a partial lighting change: a fraction of them); after a cut every cascade is
            // updated as often meanwhile
            f32 boost = 0.0f;
            bool boost_cut = false;
            // the lighting inputs the world data last saw: a change boosts it everywhere, by its size
            frame::lighting_inputs_t lighting;
            region_t regions[TAU_GI_REGIONS];
            u32 region_count = 0;
            std::vector<volume_slot_t> volumes;
            // the last slot traced: ties go on after it
            u32 volume_cursor = 0;
            // this frame's passes, [first_pass, end_pass)
            bool built = false;
            u32 first_pass = 0;
            u32 end_pass = 0;
        };

        // a live volume this frame, in GiData.volumes order
        struct volume_frame_t
        {
            u32 slot = 0;
            u32 probes = 0;
            graph::image_h irradiance;
            graph::image_h visibility;
            graph::buffer_h state;
        };

        // this frame's, for fill_globals
        struct frame_t
        {
            bool valid = false;
            // the views the cache's cells follow: the main view's position, the far sides' cameras (add_far_sides)
            vec4 anchors[TAU_GI_ANCHORS] = {};
            u32 anchor_count = 0;
            // byte i: anchor i's view region (GiData.anchor_regions)
            u32 anchor_regions = 0;
            // per cache shade, 0: the probes' bounce (or none)
            u32 bounce_rays = 0;
            f32 world_exposure = 1.0f;
            u32 budget = 0;
            // the main view's gather tiles (GiData.wanted), 0: none
            u32 wanted = 0;
            u32 wanted_age = TAU_GI_WANTED_AGE;
            // the probes' part of the hit records, bytes
            u64 probe_hits = 0;
            u32 shadowed_lights = 0;
            u32 class_bins = 0;
            u32 decal_gi = 0;
            bool bounce = true;
            f32 hysteresis = TAU_GI_PROBE_HYSTERESIS;
            f32 blend = TAU_GI_CACHE_BLEND;
            // GiData's address once uploaded this frame
            u64 address = 0;
            std::vector<volume_frame_t> volumes;
            // index into volumes, ~0u: none traced
            u32 volume_traced = ~0u;
            // the traced sets, the volume's last
            gpu::GiProbeSetParams sets[TAU_GI_TRACE_SETS + 1] = {};
        };

        state_t g_state;
        frame_t g_frame;
        // the counters' head per frame, for the stats
        readback::persistent_t g_readback;
        stats_t g_stats;
        // measure::start: the next build resets
        bool g_restart = false;

        // snapped windows around center; the frame's sets to trace with the next rays each: cascade 0 every other
        // update (weighted, else all in turn), the others in turn. True: every probe starts over (another spacing or
        // cascade count)
        bool update_cascades(cascades_t& c, const vec3& center, f32 base_spacing, const gi_settings_t& s, bool freeze,
                             bool weighted0)
        {
            const u32 count = s.cascades;
            const bool spacing_changed = base_spacing != c.spacing || count != c.count;
            c.spacing = base_spacing;
            for (u32 i = 0; i < TAU_GI_CASCADES; i++)
            {
                gpu::GiCascade& gc = c.cascades[i];
                c.prev_origin[i] = {gc.origin.x, gc.origin.y, gc.origin.z, 0};
                gc.spacing = base_spacing * static_cast<f32>(1u << i);
                gc.origin = {static_cast<i32>(std::floor(center.x / gc.spacing)) - HALF_DIM,
                             static_cast<i32>(std::floor(center.y / gc.spacing)) - HALF_DIM,
                             static_cast<i32>(std::floor(center.z / gc.spacing)) - HALF_DIM};
                // every slot holds another world probe: all start over
                if (spacing_changed)
                {
                    c.prev_origin[i] = {gc.origin.x + (1 << 20), gc.origin.y + (1 << 20), gc.origin.z + (1 << 20), 0};
                }
            }

            c.trace_count = 0;
            c.count = count;
            if (freeze) { return spacing_changed; }
            const u32 per = s.cascades_per_frame;
            const bool weighted = weighted0 && count > 1;
            for (u32 i = 0; i < TAU_GI_CASCADES; i++)
            {
                const u32 steps = weighted ? (i == 0 ? 2u : 2u * (count - 1)) : count;
                c.update_interval[i] = std::max((steps + per - 1) / per, 1u);
            }
            c.rays = s.probe_rays;
            for (u32 k = 0; k < per; k++)
            {
                const u32 n = c.schedule++;
                const u32 cascade = weighted ? ((n & 1u) == 0 ? 0u : 1u + (n >> 1) % (count - 1)) : n % count;
                c.trace_sets[c.trace_count++] = cascade;
                c.cascades[cascade].first_ray = c.next_ray[cascade];
                c.next_ray[cascade] += c.rays;
            }
            return spacing_changed;
        }

        bool overlaps(const region_t& r, const vec3& lo, const vec3& hi)
        {
            return r.lo.x <= hi.x && lo.x <= r.hi.x && r.lo.y <= hi.y && lo.y <= r.hi.y && r.lo.z <= hi.z &&
                   lo.z <= r.hi.z;
        }

        void join(region_t& r, const region_t& b)
        {
            for (i32 k = 0; k < 3; k++)
            {
                r.lo[k] = std::min(r.lo[k], b.lo[k]);
                r.hi[k] = std::max(r.hi[k], b.hi[k]);
            }
            r.frame = std::max(r.frame, b.frame);
            r.life = std::max(r.life, b.life);
        }

        f32 padded_volume(const region_t& r)
        {
            const vec3 d = r.hi - r.lo;
            return (d.x + REGION_PAD) * (d.y + REGION_PAD) * (d.z + REGION_PAD);
        }

        // one lives in another's box on its own where it is much smaller or gone sooner: joined, it would keep the
        // whole box from settling
        bool joins(const region_t& r, const region_t& in)
        { return overlaps(r, in.lo, in.hi) && r.life <= in.life && padded_volume(in) >= 0.25f * padded_volume(r); }

        // joins one it overlaps, else a free slot, else the pair (of the live ones and it) whose union grows least
        void add_region(state_t& st, const region_t& in)
        {
            for (u32 i = 0; i < st.region_count; i++)
            {
                if (joins(st.regions[i], in))
                {
                    join(st.regions[i], in);
                    return;
                }
            }
            if (st.region_count < TAU_GI_REGIONS)
            {
                st.regions[st.region_count++] = in;
                return;
            }
            region_t all[TAU_GI_REGIONS + 1];
            std::copy_n(st.regions, TAU_GI_REGIONS, all);
            all[TAU_GI_REGIONS] = in;
            u32 best_a = 0, best_b = 1;
            f32 best = INFINITY;
            for (u32 a = 0; a <= TAU_GI_REGIONS; a++)
            {
                for (u32 b = a + 1; b <= TAU_GI_REGIONS; b++)
                {
                    region_t u = all[a];
                    join(u, all[b]);
                    const f32 cost = padded_volume(u) - padded_volume(all[a]) - padded_volume(all[b]);
                    if (cost < best)
                    {
                        best = cost;
                        best_a = a;
                        best_b = b;
                    }
                }
            }
            join(all[best_a], all[best_b]);
            all[best_b] = all[TAU_GI_REGIONS];
            std::copy_n(all, TAU_GI_REGIONS, st.regions);
        }

        void release_volume(graph::graph_t& g, u32 slot)
        {
            for (const char* name : {VOLUME_IRRADIANCE_NAME, VOLUME_VISIBILITY_NAME, VOLUME_STATE_NAME})
            {
                if (graph::persistent_alive(g, name, slot)) { graph::release_persistent(g, name, slot); }
            }
        }

        // the grid [0, dims] to world through the unit cube
        void derive_volume(volume_slot_t& v)
        {
            mat4 grid_cube;
            for (i32 k = 0; k < 3; k++)
            {
                grid_cube[k][k] = 1.0f / static_cast<f32>(v.dims[k]);
                grid_cube[3][k] = -0.5f;
            }
            const mat4 to_world = v.world * grid_cube;
            const mat4 to_grid = inverse(to_world);
            gpu::GiVolume& r = v.gpu;
            for (i32 row = 0; row < 3; row++)
            {
                r.world_to_grid[row] = {to_grid[0][row], to_grid[1][row], to_grid[2][row], to_grid[3][row]};
                r.grid_to_world[row] = {to_world[0][row], to_world[1][row], to_world[2][row], to_world[3][row]};
            }
            r.dims = {v.dims[0], v.dims[1], v.dims[2]};
            r.spacing = std::max({length(to_world[0].xyz()), length(to_world[1].xyz()), length(to_world[2].xyz())});
        }

        // the largest move of a volume box's corners from one world matrix to the other
        f32 corner_move(const mat4& a, const mat4& b)
        {
            f32 m = 0.0f;
            for (u32 c = 0; c < 8; c++)
            {
                const vec3 p = {(c & 1) ? 0.5f : -0.5f, (c & 2) ? 0.5f : -0.5f, (c & 4) ? 0.5f : -0.5f};
                m = std::max(m, length(transform_point(a, p) - transform_point(b, p)));
            }
            return m;
        }

        // the slots follow the volumes by key (wanted's from far_sides on: the far sides'): a new or regridded one, one
        // moved a spacing or more in a frame (and all on a reset) starts over, a smaller move keeps the data; gone ones
        // free their resources
        void sync_volumes(graph::graph_t& g, state_t& st, std::span<const render_scene_t::gi_volume_t> wanted,
                          size_t far_sides, bool reset)
        {
            std::vector<u8> seen(st.volumes.size(), 0);
            for (size_t w = 0; w < wanted.size(); w++)
            {
                const render_scene_t::gi_volume_t& in = wanted[w];
                u32 slot = ~0u;
                u32 free = ~0u;
                for (u32 i = 0; i < st.volumes.size(); i++)
                {
                    if (st.volumes[i].key == in.key && !seen[i]) { slot = i; }
                    if (st.volumes[i].key == 0 && free == ~0u) { free = i; }
                }
                if (slot == ~0u)
                {
                    if (free == ~0u)
                    {
                        free = static_cast<u32>(st.volumes.size());
                        st.volumes.emplace_back();
                        seen.push_back(0);
                    }
                    slot = free;
                    st.volumes[slot] = {};
                    st.volumes[slot].key = in.key;
                    // traced next, about
                    st.volumes[slot].age = static_cast<u32>(wanted.size());
                }
                seen[slot] = 1;
                volume_slot_t& v = st.volumes[slot];
                v.far_side = w >= far_sides;
                const bool regrid = !std::equal(v.dims, v.dims + 3, in.dims);
                if (regrid || std::memcmp(&v.world, &in.world, sizeof(mat4)) != 0)
                {
                    const f32 move = regrid || v.clear ? 0.0f : corner_move(v.world, in.world);
                    if (regrid || v.clear || move >= v.gpu.spacing) { v.clear = true; }
                    else
                    {
                        v.moved += move / v.gpu.spacing;
                    }
                    v.pending = true;
                    v.world = in.world;
                    std::copy_n(in.dims, 3, v.dims);
                    derive_volume(v);
                }
                if (reset) { v.clear = v.pending = true; }
                if (v.clear) { v.moved = 0.0f; }
            }
            for (u32 i = 0; i < st.volumes.size(); i++)
            {
                if (seen[i] || st.volumes[i].key == 0) { continue; }
                st.volumes[i].key = 0;
                release_volume(g, i);
            }
        }

        // the finest of count cascade levels whose window around center (snapped as update_cascades does) holds pos a
        // probe in from its faces (as cascade_at), count: none
        u32 level_holding(const vec3& center, f32 base_spacing, u32 count, const vec3& pos)
        {
            const f32 lo = 1.0f, hi = static_cast<f32>(TAU_GI_PROBE_DIM - 1);
            for (u32 i = 0; i < count; i++)
            {
                const f32 sp = base_spacing * static_cast<f32>(1u << i);
                const vec3 p = {pos.x / sp - std::floor(center.x / sp) + HALF_DIM,
                                pos.y / sp - std::floor(center.y / sp) + HALF_DIM,
                                pos.z / sp - std::floor(center.z / sp) + HALF_DIM};
                if (p.x >= lo && p.y >= lo && p.z >= lo && p.x <= hi && p.y <= hi && p.z <= hi) { return i; }
            }
            return count;
        }

        // the far sides of the main view's links (regions.h) the cascades around it hold only coarser than their own
        // camera would: a volume each at the level that camera reads its exit at (the main view's own rule), a full
        // window of probes square to the exit from a cell behind it on, its camera an anchor of the cache; none where
        // the box reaches into the main cascades' window of that level (a volume wins inside it: the main view's own
        // surroundings stay theirs). At most max_count (and TAU_GI_ANCHORS - 1), levels in order; past the volume the
        // far side reads the cascades. anchor_regions: byte i anchor i's region where the world passes read the far
        // sides' fog (volumetrics::region_source_prev)
        void add_far_sides(const vec3& center, f32 base_spacing, u32 count, u32 max_count, bool region_fog,
                           std::vector<render_scene_t::gi_volume_t>& out, vec4 (&anchors)[TAU_GI_ANCHORS],
                           u32& anchor_count, u32& anchor_regions)
        {
            const u32 end = 1 + std::min(max_count, TAU_GI_ANCHORS - 1);
            for (const regions::region_t& r : regions::list())
            {
                if (anchor_count >= end) { break; }
                const vec3 cam = r.view.position;
                const vec3 n = r.planes[0].xyz();
                // the camera's foot on the exit
                const vec3 foot = cam - n * (dot(n, cam) + r.planes[0].w);
                const u32 level = level_holding(cam, base_spacing, count, foot);
                if (level >= level_holding(center, base_spacing, count, foot)) { continue; }
                const f32 size = base_spacing * static_cast<f32>(1u << level) * static_cast<f32>(TAU_GI_PROBE_DIM);
                const vec3 a =
                    normalize(cross(n, std::fabs(n.y) < 0.9f ? vec3(0.0f, 1.0f, 0.0f) : vec3(1.0f, 0.0f, 0.0f)));
                const vec3 b = cross(n, a);
                const vec3 mid = foot + n * (size * (0.5f - 1.0f / static_cast<f32>(TAU_GI_PROBE_DIM)));
                const f32 sp = size / static_cast<f32>(TAU_GI_PROBE_DIM);
                bool overlaps = true;
                for (i32 k = 0; k < 3 && overlaps; k++)
                {
                    const f32 half = 0.5f * size * (std::fabs(a[k]) + std::fabs(b[k]) + std::fabs(n[k]));
                    const f32 lo = (std::floor(center[k] / sp) - HALF_DIM) * sp;
                    overlaps = mid[k] + half > lo && mid[k] - half < lo + size;
                }
                if (overlaps) { continue; }
                render_scene_t::gi_volume_t v;
                v.key = FAR_SIDE_KEY | r.view_hash;
                v.world[0] = vec4(a * size, 0.0f);
                v.world[1] = vec4(b * size, 0.0f);
                v.world[2] = vec4(n * size, 0.0f);
                v.world[3] = vec4(mid, 1.0f);
                std::fill_n(v.dims, 3, static_cast<u32>(TAU_GI_PROBE_DIM));
                out.push_back(v);
                if (region_fog) { anchor_regions |= r.id << (8 * anchor_count); }
                anchors[anchor_count++] = vec4(cam, 1.0f);
            }
        }

        // the most overdue volume: frames since its trace, doubled for a pending one (none starves), a far side's not
        // the frame after its trace; ties in turn
        u32 next_volume(state_t& st)
        {
            const u32 n = static_cast<u32>(st.volumes.size());
            u32 best = ~0u;
            u64 best_score = 0;
            for (u32 k = 1; k <= n; k++)
            {
                const u32 i = (st.volume_cursor + k) % n;
                const volume_slot_t& v = st.volumes[i];
                if (v.key == 0 || (v.far_side && v.age == 0 && !v.pending)) { continue; }
                const u64 score = (static_cast<u64>(v.age) + 1) * (v.pending ? 2 : 1);
                if (best == ~0u || score > best_score)
                {
                    best = i;
                    best_score = score;
                }
            }
            if (best != ~0u) { st.volume_cursor = best; }
            return best;
        }

        // the class's cache kernel: its shade() for a shaded class
        pipelines::pipeline_h shade_kernel(u32 cls)
        { return pipelines::kernel(classes::shaded(cls) ? g_shade_shaded : g_shade, 0, cls); }

        // a class with its own shade kernel gets its own bin
        u32 class_bins()
        {
            u32 bins = 0;
            const u32 count = std::min(classes::count(), TAU_MATERIAL_CLASS_MAX);
            for (u32 cls = 0; cls < count; cls++)
            {
                if (pipelines::get(shade_kernel(cls)) != VK_NULL_HANDLE) { bins |= 1u << cls; }
            }
            return bins;
        }

        struct clear_pass_t
        {
            graph::buffer_h probe_state;
            graph::buffer_h cache;
            graph::buffer_h claims;
            graph::image_h irradiance;
            graph::image_h visibility;
        };

        void record_buffer_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const graph::buffer_h h = *static_cast<const graph::buffer_h*>(data);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, h), 0, VK_WHOLE_SIZE, 0);
        }

        void record_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const clear_pass_t& p = *static_cast<const clear_pass_t*>(data);
            for (const graph::buffer_h h : {p.probe_state, p.cache, p.claims})
            {
                vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, h), 0, VK_WHOLE_SIZE, 0);
            }
            const VkClearColorValue zero = {};
            const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            for (const graph::image_h h : {p.irradiance, p.visibility})
            {
                vkCmdClearColorImage(rc.cmd, graph::image(*rc.graph, h), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1,
                                     &range);
            }
        }

        // a volume starting over: an update whose rays all miss the cache keeps the texel, so nothing of the slot's
        // last life (another placement, world exposure, or recycled memory) may stay
        struct volume_clear_pass_t
        {
            graph::buffer_h state;
            graph::image_h irradiance;
            graph::image_h visibility;
        };

        void record_volume_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const volume_clear_pass_t& p = *static_cast<const volume_clear_pass_t*>(data);
            vkCmdFillBuffer(rc.cmd, graph::buffer(*rc.graph, p.state), 0, VK_WHOLE_SIZE, 0);
            const VkClearColorValue zero = {};
            const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            for (const graph::image_h h : {p.irradiance, p.visibility})
            {
                vkCmdClearColorImage(rc.cmd, graph::image(*rc.graph, h), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1,
                                     &range);
            }
        }

        void record_counters_clear(const graph::record_ctx_t& rc, const void* data)
        {
            const VkBuffer b = graph::buffer(*rc.graph, *static_cast<const graph::buffer_h*>(data));
            // the requests' dispatch y and z 1 (disjoint fills: no barrier between them)
            constexpr u64 ARGS_YZ = (TAU_GI_COUNTER_REQUEST_ARGS + 1) * 4ull;
            vkCmdFillBuffer(rc.cmd, b, 0, ARGS_YZ, 0);
            vkCmdFillBuffer(rc.cmd, b, ARGS_YZ, 8, 1);
            vkCmdFillBuffer(rc.cmd, b, ARGS_YZ + 8, VK_WHOLE_SIZE, 0);
        }

        void record_stats(const graph::record_ctx_t& rc, const void* data)
        { readback::record(rc.cmd, g_readback, graph::buffer(*rc.graph, *static_cast<const graph::buffer_h*>(data))); }

        // the newest completed copy of the counters' head
        void collect_stats(u32 budget)
        {
            const u32* w = static_cast<const u32*>(readback::take(g_readback));
            if (!w) { return; }
            stats_t& s = g_stats;
            s.cache_requests = w[TAU_GI_COUNTER_REQUESTS];
            s.cache_jobs = std::min(w[0], budget);
            s.cache_dropped = w[TAU_GI_COUNTER_DROPPED];
            s.cache_live = w[TAU_GI_COUNTER_LIVE] * TAU_GI_CACHE_SWEEP;
            s.cache_wanted = w[TAU_GI_COUNTER_WANTED];
            s.cache_frames++;
            if (s.cache_requests > budget) { s.cache_over++; }
            s.cache_peak = std::max(s.cache_peak, s.cache_requests);
            s.cache_dropped_total += s.cache_dropped;
        }

        enum class kind_e : u8
        {
            RESCALE,
            RESET,
            SWEEP,
            TRACE,
            RANK,
            SELECT,
            ACCEPT,
            ARGS,
            BIN,
            BOUNCE,
            SHADE,
            UPDATE,
        };

        struct dispatch_pass_t
        {
            kind_e kind = kind_e::RESET;
            u32 view_hash = 0;
            u32 trace_count = 0;
            u32 rays = 0;
            u32 class_bins = 0;
            // RESCALE: the world exposure's step in EV
            i32 shift = 0;
            graph::buffer_h counters;
            // the traced volume's probes (0: none) as trace set trace_count; RESCALE: the volumes and their largest
            // atlas
            u32 volume_probes = 0;
            u32 volume_count = 0;
            u32 volume_atlas_w = 0;
            u32 volume_atlas_h = 0;
            // BOUNCE, UPDATE: their kernels' switches: the rays through fog, 2: far sides' too
            u32 fog = 0;
            // TRACE: the screen's rays (GiData.wanted)
            u32 wanted = 0;
        };

        void record_dispatch(const graph::record_ctx_t& rc, const void* data)
        {
            const dispatch_pass_t& p = *static_cast<const dispatch_pass_t*>(data);
            const u32 globals = frame::view_globals_offset(p.view_hash);
            switch (p.kind)
            {
            case kind_e::RESCALE:
            {
                // the atlas and the cache are disjoint: one pass
                const gpu::PushConstants push = {0, 0, static_cast<u32>(p.shift), 0};
                if (pipelines::bind(rc, g_rescale_atlas, globals))
                {
                    pipelines::push(rc.cmd, push);
                    vkCmdDispatch(rc.cmd, (TAU_GI_ATLAS_WIDTH + 7) / 8, (TAU_GI_ATLAS_HEIGHT + 7) / 8, 1);
                }
                if (pipelines::bind(rc, g_rescale_cache, globals))
                {
                    pipelines::push(rc.cmd, push);
                    vkCmdDispatch(rc.cmd, TAU_GI_CACHE_ENTRIES / 64, 1, 1);
                }
                if (p.volume_count > 0 && pipelines::bind(rc, g_rescale_volume, globals))
                {
                    for (u32 v = 0; v < p.volume_count; v++)
                    {
                        pipelines::push(rc.cmd, {0, 0, static_cast<u32>(p.shift), v});
                        vkCmdDispatch(rc.cmd, (p.volume_atlas_w + 7) / 8, (p.volume_atlas_h + 7) / 8, 1);
                    }
                }
                break;
            }
            case kind_e::RESET:
                if (!pipelines::bind(rc, g_reset, globals)) { return; }
                vkCmdDispatch(rc.cmd, (PROBES + 63) / 64, 1, 1);
                break;
            case kind_e::SWEEP:
                if (!pipelines::bind(rc, g_sweep, globals)) { return; }
                vkCmdDispatch(rc.cmd, TAU_GI_CACHE_ENTRIES / TAU_GI_CACHE_SWEEP / 64, 1, 1);
                break;
            case kind_e::TRACE:
            {
                // each set writes its own probes' records and state
                for (u32 k = 0; k < p.trace_count + (p.volume_probes > 0 ? 1 : 0); k++)
                {
                    const gpu::GiProbeSetParams& set = g_frame.sets[k];
                    if (!pipelines::bind(rc, g_trace, globals, upload_params(set))) { return; }
                    vkCmdDispatch(rc.cmd, (set.probes * set.rays + TAU_GI_TRACE_GROUP - 1) / TAU_GI_TRACE_GROUP, 1, 1);
                }
                if (p.wanted > 0 && pipelines::bind(rc, g_wanted_trace, globals))
                {
                    vkCmdDispatch(rc.cmd, (p.wanted + TAU_GI_TRACE_GROUP - 1) / TAU_GI_TRACE_GROUP, 1, 1);
                }
                break;
            }
            case kind_e::RANK:
            case kind_e::SELECT:
            {
                if (!pipelines::bind(rc, p.kind == kind_e::RANK ? g_rank : g_select, globals)) { return; }
                // only over the budget
                const VkBuffer counters = graph::buffer(*rc.graph, p.counters);
                const VkConditionalRenderingBeginInfoEXT over = {
                    .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
                    .buffer = counters,
                    .offset = TAU_GI_COUNTER_OVER * 4,
                };
                vkCmdBeginConditionalRenderingEXT(rc.cmd, &over);
                if (p.kind == kind_e::RANK)
                {
                    vkCmdDispatchIndirect(rc.cmd, counters, TAU_GI_COUNTER_REQUEST_ARGS * 4);
                }
                else
                {
                    vkCmdDispatch(rc.cmd, 1, 1, 1);
                }
                vkCmdEndConditionalRenderingEXT(rc.cmd);
                break;
            }
            case kind_e::ACCEPT:
                if (!pipelines::bind(rc, g_accept, globals)) { return; }
                vkCmdDispatchIndirect(rc.cmd, graph::buffer(*rc.graph, p.counters), TAU_GI_COUNTER_REQUEST_ARGS * 4);
                break;
            case kind_e::ARGS:
                if (!pipelines::bind(rc, g_args, globals)) { return; }
                vkCmdDispatch(rc.cmd, 1, 1, 1);
                break;
            case kind_e::BIN:
            case kind_e::BOUNCE:
                // a thread per job
                if (!pipelines::bind(rc, p.kind == kind_e::BIN ? g_bin : pipelines::kernel(g_bounce, p.fog), globals))
                {
                    return;
                }
                vkCmdDispatchIndirect(rc.cmd, graph::buffer(*rc.graph, p.counters), 4);
                break;
            case kind_e::SHADE:
            {
                // the bins hold disjoint entries (each job claimed its own): no barriers between them
                const VkBuffer args = graph::buffer(*rc.graph, p.counters);
                for (u32 bin = 0; bin < TAU_GI_BINS; bin++)
                {
                    const bool plain = bin == TAU_GI_PLAIN_BIN;
                    if (!plain && (p.class_bins >> bin & 1u) == 0) { continue; }
                    const pipelines::pipeline_h h = plain ? g_shade_plain : shade_kernel(bin);
                    if (!pipelines::bind(rc, h, globals)) { continue; }
                    pipelines::push(rc.cmd, {0, 0, bin, 0});
                    vkCmdDispatchIndirect(rc.cmd, args, (TAU_GI_BIN_FIRST + bin * TAU_GI_BIN_WORDS) * 4);
                }
                break;
            }
            case kind_e::UPDATE:
            {
                const pipelines::pipeline_h h = pipelines::kernel(g_update, p.fog);
                // the sets are distinct cascades and the volume: disjoint probes and tiles
                for (u32 k = 0; k < p.trace_count + (p.volume_probes > 0 ? 1 : 0); k++)
                {
                    const gpu::GiProbeSetParams& set = g_frame.sets[k];
                    if (!pipelines::bind(rc, h, globals, upload_params(set))) { return; }
                    vkCmdDispatch(rc.cmd, set.probes, 1, 1);
                }
                break;
            }
            }
        }

        struct view_pass_t
        {
            graph::image_h color;
            graph::image_h normal;
            graph::image_h depth;
            u32 view_hash = 0;
            u32 view = 0;
        };

        void record_view(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& p = *static_cast<const view_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::GiViewParams params = {
                .color = graph::storage_id(g, p.color),
                .normal = graph::storage_id(g, p.normal),
                .depth = graph::sampled_id(g, p.depth),
                .view = p.view,
            };
            if (!pipelines::bind(rc, g_view, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_buffer(&params, sizeof(params)).address, 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, p.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        struct overlay_pass_t
        {
            u32 view_hash = 0;
            bool probes = false;
            // the probes' cascade + 1, 0: all
            u32 cascade = 0;
            // TAU_GI_OVERLAY_HITS / MISSES
            u32 rays = 0;
            u32 ray_count = 0;
            // the local volumes' dots (with all cascades shown): their count, the most probes of one
            u32 volume_count = 0;
            u32 volume_probes = 0;
        };

        void record_overlay(const graph::record_ctx_t& rc, const void* data)
        {
            const overlay_pass_t& p = *static_cast<const overlay_pass_t*>(data);
            u32 globals = 0;
            if (!frame::find_overlay_globals_offset(p.view_hash, globals)) { return; }
            if (p.probes && pipelines::bind(rc, g_overlay_probes, globals))
            {
                pipelines::push(rc.cmd, {0, 0, p.cascade, 0});
                vkCmdDraw(rc.cmd, PROBES * 6, 1, 0, 0);
            }
            if (p.volume_count > 0 && pipelines::bind(rc, g_overlay_volume_probes, globals))
            {
                for (u32 v = 0; v < p.volume_count; v++)
                {
                    pipelines::push(rc.cmd, {0, 0, v, 0});
                    vkCmdDraw(rc.cmd, p.volume_probes * 6, 1, 0, 0);
                }
            }
            if (p.rays != 0 && pipelines::bind(rc, g_overlay_rays, globals))
            {
                pipelines::push(rc.cmd, {0, 0, p.rays, 0});
                vkCmdDraw(rc.cmd, TAU_GI_PROBES_PER_CASCADE * p.ray_count * 6, 1, 0, 0);
            }
        }

        // the probe overlay onto the main view's output, after post
        void build_overlay(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t,
                           ecs::registry_t&)
        {
            const gi_debug_t& s = t.settings->debug.gi;
            if (!g_frame.valid || !t.final_output.valid() || !t.scene_depth.valid()) { return; }
            overlay_pass_t data = {
                .view_hash = t.view.name_hash,
                .probes = s.overlay_probes,
                .cascade = s.overlay_cascade < 0 ? 0u : static_cast<u32>(s.overlay_cascade) + 1u,
                .rays = (s.overlay_hits ? TAU_GI_OVERLAY_HITS : 0u) | (s.overlay_misses ? TAU_GI_OVERLAY_MISSES : 0u),
                .ray_count = g_state.c.rays,
            };
            if (data.probes && data.cascade == 0)
            {
                data.volume_count = static_cast<u32>(g_frame.volumes.size());
                for (const volume_frame_t& v : g_frame.volumes)
                {
                    data.volume_probes = std::max(data.volume_probes, v.probes);
                }
            }
            // the hit records are this frame's
            if (g_state.c.trace_count == 0) { data.rays = 0; }
            if (!data.probes && data.rays == 0) { return; }
            // before the pass: an upscaled view's copy is a pass of its own
            const graph::image_h depth = frame::output_depth(g, t);
            const graph::pass_h pass = graph::add_pass(g, "GiOverlay", &record_overlay, data);
            graph::use(g, pass, t.final_output, graph::access_e::COLOR_READ_WRITE);
            graph::use(g, pass, depth, graph::access_e::DEPTH_READ);
            graph::use(g, pass, w.gi.probe_state, graph::access_e::STORAGE_READ);
            for (u32 v = 0; v < data.volume_count; v++)
            {
                graph::use(g, pass, g_frame.volumes[v].state, graph::access_e::STORAGE_READ);
            }
            if (data.rays != 0) { graph::use(g, pass, w.gi.hits, graph::access_e::STORAGE_READ); }
        }
    } // namespace

    void init()
    {
        g_rescale_atlas = pipelines::find(PROBES_PATH, "cs_gi_rescale_atlas");
        g_rescale_cache = pipelines::find(PROBES_PATH, "cs_gi_rescale_cache");
        g_rescale_volume = pipelines::find(PROBES_PATH, "cs_gi_rescale_volume");
        g_reset = pipelines::find(PROBES_PATH, "cs_gi_probe_reset");
        g_sweep = pipelines::find(PROBES_PATH, "cs_gi_cache_sweep");
        g_trace = pipelines::find(PROBES_PATH, "cs_gi_probe_trace");
        g_wanted_trace = pipelines::find(PROBES_PATH, "cs_gi_wanted_trace");
        g_rank = pipelines::find(CACHE_PATH, "cs_gi_cache_rank");
        g_select = pipelines::find(CACHE_PATH, "cs_gi_cache_select");
        g_accept = pipelines::find(CACHE_PATH, "cs_gi_cache_accept");
        g_args = pipelines::find(CACHE_PATH, "cs_gi_cache_args");
        g_bin = pipelines::find(CACHE_PATH, "cs_gi_cache_bin");
        g_bounce = pipelines::find_family(CACHE_PATH, "cs_gi_cache_bounce", {"fog", "far_sides"});
        g_shade = pipelines::find_family(CACHE_PATH, "cs_gi_cache_shade");
        g_shade_shaded = pipelines::find_family(CACHE_PATH, "cs_gi_cache_shade_shaded");
        g_shade_plain = pipelines::find(CACHE_PATH, "cs_gi_cache_shade_plain");
        g_view = pipelines::find(CACHE_PATH, "cs_gi_cache_view");
        g_update = pipelines::find_family(PROBES_PATH, "cs_gi_probe_update", {"fog", "far_sides"});
        g_overlay_probes = pipelines::find(OVERLAY_PATH, "fs_gi_overlay_probes");
        g_overlay_rays = pipelines::find(OVERLAY_PATH, "fs_gi_overlay_rays");
        g_overlay_volume_probes = pipelines::find(OVERLAY_PATH, "fs_gi_overlay_volume_probes");
        frame::register_producer("GiOverlay", FEATURE_ORDER_OVERLAY, &build_overlay);
    }

    void restart() { g_restart = true; }

    void shutdown()
    {
        g_rescale_atlas = {};
        g_rescale_cache = {};
        g_rescale_volume = {};
        g_reset = {};
        g_sweep = {};
        g_trace = {};
        g_wanted_trace = {};
        g_rank = {};
        g_select = {};
        g_accept = {};
        g_args = {};
        g_bin = {};
        g_bounce = {};
        g_shade = {};
        g_shade_shaded = {};
        g_shade_plain = {};
        g_view = {};
        g_update = {};
        g_overlay_probes = {};
        g_overlay_rays = {};
        g_overlay_volume_probes = {};
        g_state = {};
        g_frame = {};
        g_stats = {};
        g_readback.reset();
        g_restart = false;
    }

    void build(graph::graph_t& g, frame::world_targets_t& w, const frame::view_targets_t& main,
               const render_scene_t* scene, f32 exposure)
    {
        const vec3& center = main.view.position;
        const bool cut = main.history.cut || main.history.relocated;
        g_frame = {};
        g_stats.active = false;
        g_stats.traced_sets = 0;
        g_stats.regions = 0;
        g_stats.volumes = 0;
        g_stats.far_sides = 0;
        g_stats.volume_traced = ~0u;
        const gi_settings_t& s = w.settings->graphics.gi;
        const render_debug_t& debug = w.settings->debug;
        if (!s.enabled)
        {
            // no world data kept
            for (const char* name : {PROBE_STATE_NAME, CACHE_NAME, WANTED_NAME, IRRADIANCE_NAME, VISIBILITY_NAME})
            {
                if (graph::persistent_alive(g, name)) { graph::release_persistent(g, name); }
            }
            for (u32 i = 0; i < g_state.volumes.size(); i++) { release_volume(g, i); }
            g_state.volumes.clear();
        }
        if (!scene || !s.enabled || !scene::traceable(*scene))
        {
            g_state.active = false;
            return;
        }
        ZoneScoped;

        // another scene, a load, the GI back on, its data freed meanwhile, or a measurement's start
        const bool restart = g_restart;
        g_restart = false;
        const bool reset = restart || !g_state.active || scene->generation != g_state.generation ||
                           !graph::persistent_alive(g, PROBE_STATE_NAME) || !graph::persistent_alive(g, CACHE_NAME) ||
                           !graph::persistent_alive(g, CLAIMS_NAME) || !graph::persistent_alive(g, IRRADIANCE_NAME) ||
                           !graph::persistent_alive(g, VISIBILITY_NAME);
        // every start but the first fills the cascades at a cut's rate
        const bool cut_now = cut || (reset && g_state.ran);
        g_state.active = true;
        g_state.ran = true;
        g_state.generation = scene->generation;
        if (reset)
        {
            g_stats.resets++;
            g_state.region_count = 0;
        }
        if (restart)
        {
            // the cache's counts from the measurement's start
            g_stats.cache_frames = g_stats.cache_over = g_stats.cache_peak = g_stats.cache_dropped_total = 0;
            g_state.c = {};
            // another seed, another part of the sequence
            const u32 first_ray = measure::get().noise_seed * 0x632BE5ABu;
            for (u32& r : g_state.c.next_ray) { r = first_ray; }
            g_state.frame = 0;
            g_state.volume_cursor = 0;
            for (volume_slot_t& v : g_state.volumes)
            {
                v.age = 0;
                v.next_ray = first_ray;
            }
            g_state.boost = 0.0f;
            g_state.boost_cut = false;
        }
        const f32 spacing = std::max(scene->environment.probe_spacing * s.spacing_scale, 0.01f);
        vec4 anchors[TAU_GI_ANCHORS] = {vec4(center, 1.0f)};
        u32 anchor_count = 1;
        u32 anchor_regions = 0;
        std::vector<render_scene_t::gi_volume_t> wanted = scene->gi_volumes;
        add_far_sides(center, spacing, s.cascades, s.far_sides, volumetrics::region_source_prev(), wanted, anchors,
                      anchor_count, anchor_regions);
        g_stats.far_sides = anchor_count - 1;
        sync_volumes(g, g_state, wanted, scene->gi_volumes.size(), reset);

        // the world exposure: the view's nearest power of two at a start, stepped there once the view is past the
        // dead zone
        i32 shift = 0;
        const f32 view_ev = std::log2(exposure);
        if (std::isfinite(view_ev))
        {
            const i32 nearest = std::clamp(static_cast<i32>(std::lround(view_ev)), -WORLD_EV_LIMIT, WORLD_EV_LIMIT);
            if (reset) { g_state.world_ev = nearest; }
            else if (std::fabs(view_ev - static_cast<f32>(g_state.world_ev)) > WORLD_EV_DEAD_ZONE)
            {
                shift = nearest - g_state.world_ev;
            }
        }
        if (shift != 0)
        {
            g_state.world_ev += shift;
            g_stats.world_steps++;
        }
        g_stats.world_ev = g_state.world_ev;

        cascades_t& c = g_state.c;
        // the local volumes: their data lost meanwhile starts them over; one traced per frame (next_volume)
        u32 live = 0;
        for (u32 i = 0; i < g_state.volumes.size(); i++)
        {
            volume_slot_t& v = g_state.volumes[i];
            if (v.key == 0) { continue; }
            live++;
            for (const char* name : {VOLUME_IRRADIANCE_NAME, VOLUME_VISIBILITY_NAME, VOLUME_STATE_NAME})
            {
                if (!graph::persistent_alive(g, name, i)) { v.clear = v.pending = true; }
            }
        }
        const u32 traced_slot = !debug.gi.freeze && live > 0 ? next_volume(g_state) : ~0u;
        for (u32 i = 0; i < g_state.volumes.size(); i++)
        {
            volume_slot_t& v = g_state.volumes[i];
            v.follow = 0.0f;
            if (v.key == 0) { continue; }
            if (i != traced_slot)
            {
                v.age = std::min(v.age + 1, 0xFFFFFFu);
                continue;
            }
            v.follow = std::min(v.moved, 1.0f);
            v.moved = 0.0f;
            v.age = 0;
            v.pending = false;
            v.gpu.first_ray = v.next_ray;
            v.next_ray += s.probe_rays;
        }
        // the boost as it was: a cut's schedule starts the frame after it
        const bool weighted0 = !(g_state.boost > 0.0f && g_state.boost_cut);
        const bool restarted = update_cascades(c, center, spacing, s, debug.gi.freeze, weighted0);

        // the boost: probes and cache entries follow at once, easing back to their hysteresis; a smaller lighting
        // change starts lower on the same ramp (a slow drift keeps them near their hysteresis)
        const f32 light_change = frame::lighting_change(g_state.lighting, *w.lighting);
        g_state.lighting = *w.lighting;
        const f32 boost_frames = static_cast<f32>(s.boost_frames);
        if (reset || restarted || light_change >= 1.0f || cut_now)
        {
            g_state.boost = boost_frames;
            g_state.boost_cut = cut_now;
            if (s.boost_frames > 0) { g_stats.boosts++; }
        }
        else if (light_change * boost_frames > g_state.boost)
        {
            g_state.boost = light_change * boost_frames;
            g_state.boost_cut = false;
            g_stats.eased++;
        }
        f32 hysteresis = TAU_GI_PROBE_HYSTERESIS;
        f32 blend = TAU_GI_CACHE_BLEND;
        if (g_state.boost > 0.0f)
        {
            const f32 bt = g_state.boost / std::max(boost_frames, 1.0f);
            hysteresis += (BOOST_HYSTERESIS - hysteresis) * bt;
            blend += (BOOST_BLEND - blend) * bt;
            g_state.boost = std::max(g_state.boost - 1.0f, 0.0f);
        }
        g_stats.boost = static_cast<u32>(std::ceil(g_state.boost));

        // the regions: expired ones go, this frame's changes join (a settled mover only when it is not smaller than
        // the finest spacing); the cache frame this frame is frame + 1
        const u32 now = g_state.frame + 1;
        const u32 life = std::max(s.boost_frames, 1u);
        const u32 light_life = life * LIGHT_LIFE;
        u32 kept = 0;
        for (u32 i = 0; i < g_state.region_count; i++)
        {
            const region_t r = g_state.regions[i];
            if (now - r.frame < r.life) { g_state.regions[kept++] = r; }
        }
        g_state.region_count = kept;
        if (!reset && s.boost_frames > 0)
        {
            for (const render_scene_t::gi_change_t& change : scene->gi_changes)
            {
                if (change.size > 0.0f && change.size < spacing) { continue; }
                const f32 reach = emitter_reach(change.power, exposure);
                const vec3 r = {reach, reach, reach};
                const bool lights = change.light || change.power > 0.0f;
                add_region(g_state, {change.lo - r, change.hi + r, now, lights ? light_life : life});
                g_stats.region_changes++;
            }
        }
        g_stats.regions = g_state.region_count;

        using graph::access_e;
        frame::world_targets_t::gi_t& b = w.gi;
        b.light_change = light_change;
        b.probe_state = graph::persistent_buffer(g, PROBE_STATE_NAME, {PROBES * 4ull});
        b.cache = graph::persistent_buffer(g, CACHE_NAME, {TAU_GI_CACHE_ENTRIES * 16ull});
        b.claims = graph::persistent_buffer(g, CLAIMS_NAME, {TAU_GI_CACHE_ENTRIES * 4ull});
        // read and written every frame, or only read (no update): one usage
        const VkImageUsageFlags atlas_usage =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        b.irradiance = graph::persistent_image(g, IRRADIANCE_NAME,
                                               {.format = VK_FORMAT_R32_UINT,
                                                .width = TAU_GI_ATLAS_WIDTH,
                                                .height = TAU_GI_ATLAS_HEIGHT,
                                                .usage = atlas_usage,
                                                .sampled_alias = true});
        b.visibility = graph::persistent_image(g, VISIBILITY_NAME,
                                               {.format = VK_FORMAT_R16G16_SFLOAT,
                                                .width = TAU_GI_ATLAS_WIDTH,
                                                .height = TAU_GI_ATLAS_HEIGHT,
                                                .usage = atlas_usage});
        std::vector<volume_frame_t> volumes;
        volumes.reserve(live);
        u32 volume_traced = ~0u;
        u32 atlas_w = 0;
        u32 atlas_h = 0;
        for (u32 i = 0; i < g_state.volumes.size(); i++)
        {
            volume_slot_t& v = g_state.volumes[i];
            if (v.key == 0) { continue; }
            const u32 n = v.dims[0] * v.dims[1] * v.dims[2];
            const u32 width = std::min(n, TAU_GI_VOLUME_TILES_X) * TAU_GI_PROBE_TILE;
            const u32 height = (n + TAU_GI_VOLUME_TILES_X - 1) / TAU_GI_VOLUME_TILES_X * TAU_GI_PROBE_TILE;
            atlas_w = std::max(atlas_w, width);
            atlas_h = std::max(atlas_h, height);
            volume_frame_t f = {.slot = i, .probes = n};
            f.irradiance = graph::persistent_image(g, VOLUME_IRRADIANCE_NAME,
                                                   {.format = VK_FORMAT_R32_UINT,
                                                    .width = width,
                                                    .height = height,
                                                    .usage = atlas_usage,
                                                    .sampled_alias = true},
                                                   i);
            f.visibility = graph::persistent_image(
                g, VOLUME_VISIBILITY_NAME,
                {.format = VK_FORMAT_R16G16_SFLOAT, .width = width, .height = height, .usage = atlas_usage}, i);
            f.state = graph::persistent_buffer(g, VOLUME_STATE_NAME, {n * 4ull}, i);
            v.update_interval = v.far_side ? std::max(live, 2u) : live;
            if (i == traced_slot) { volume_traced = static_cast<u32>(volumes.size()); }
            volumes.push_back(f);
        }

        const u32 budget = s.cache_budget;
        collect_stats(budget);
        g_stats.cache_budget = budget;
        const u32 volume_probes = volume_traced != ~0u ? volumes[volume_traced].probes : 0u;
        const u64 traced = (std::max(c.trace_count, 1u) * u64(TAU_GI_PROBES_PER_CASCADE) + volume_probes) * c.rays;
        const u32 bounce_rays = debug.gi.cache_bounce ? std::min(s.bounce_rays, TAU_GI_BOUNCE_MAX_RAYS) : 0u;
        // a ray per tile of the main view's gather; only with bounce rays: the probes' light leaks where none sees
        u32 wanted_rays = 0;
        if (debug.gi.screen_cells && bounce_rays > 0 && main.scene_depth.valid())
        {
            const VkExtent2D extent = graph::extent(g, main.scene_depth);
            const u32 tile = s.gather_scale * TAU_GI_WANTED_TILE;
            wanted_rays = std::min(((extent.width + tile - 1) / tile) * ((extent.height + tile - 1) / tile),
                                   TAU_GI_CLAIM_JOB_MASK - 1u - TAU_GI_WANTED_JOBS);
            b.wanted = graph::persistent_buffer(g, WANTED_NAME, {wanted_rays * 16ull});
        }
        else if (graph::persistent_alive(g, WANTED_NAME)) { graph::release_persistent(g, WANTED_NAME); }
        // the probes' records, then the screen's rays': a record and a direction each
        b.hits = graph::create_buffer(g, "GiProbeHits", {traced * 16 + wanted_rays * 20ull});
        // an entry per hit at most
        b.requests = graph::create_buffer(g, "GiCacheRequests", {(traced + wanted_rays) * 4});
        b.counters = graph::create_buffer(g, "GiCacheCounters", {TAU_GI_COUNTER_WORDS * 4});
        b.jobs = graph::create_buffer(g, "GiCacheJobs", {budget * 8ull});
        b.job_bin = graph::create_buffer(g, "GiCacheJobBin", {budget * 4ull});
        b.job_order = graph::create_buffer(g, "GiCacheJobOrder", {budget * 4ull});
        b.bounce = bounce_rays > 0 ? graph::create_buffer(g, "GiCacheBounce", {budget * 4ull}) : graph::buffer_h{};

        g_frame = {
            .valid = true,
            .bounce_rays = bounce_rays,
            .world_exposure = std::ldexp(1.0f, g_state.world_ev),
            .budget = budget,
            .wanted = wanted_rays,
            .wanted_age =
                g_state.boost > 0.0f || g_state.region_count > 0 ? TAU_GI_WANTED_AGE_CHANGED : TAU_GI_WANTED_AGE,
            .probe_hits = traced * 16,
            .shadowed_lights = w.lighting->shadowed_lights,
            .class_bins = class_bins(),
            .decal_gi = w.lighting->decal_lights ? 1u : 0u,
            .bounce = debug.gi.cache_bounce,
            .hysteresis = hysteresis,
            .blend = blend,
            .volumes = std::move(volumes),
            .volume_traced = volume_traced,
        };
        std::copy_n(anchors, anchor_count, g_frame.anchors);
        g_frame.anchor_count = anchor_count;
        g_frame.anchor_regions = anchor_regions;

        const u32 view_hash = w.main_view;
        g_state.built = true;
        g_state.first_pass = graph::pass_count(g);
        if (reset)
        {
            const graph::pass_h pass =
                graph::add_pass(g, "GiClear", &record_clear,
                                clear_pass_t{b.probe_state, b.cache, b.claims, b.irradiance, b.visibility});
            for (const graph::buffer_h h : {b.probe_state, b.cache, b.claims})
            {
                graph::use(g, pass, h, access_e::TRANSFER_DST);
            }
            for (const graph::image_h h : {b.irradiance, b.visibility})
            {
                graph::use(g, pass, h, access_e::TRANSFER_DST);
            }
        }
        // another size or nothing kept: no rays yet; a start: the last world's
        if (b.wanted.valid() && (reset || graph::restarted(g, b.wanted)))
        {
            graph::use(g, graph::add_pass(g, "GiCacheWantedClear", &record_buffer_clear, b.wanted), b.wanted,
                       access_e::TRANSFER_DST);
        }
        for (const volume_frame_t& f : g_frame.volumes)
        {
            volume_slot_t& v = g_state.volumes[f.slot];
            if (!v.clear) { continue; }
            v.clear = false;
            g_stats.volume_starts++;
            const graph::pass_h pass = graph::add_pass(g, "GiVolumeClear", &record_volume_clear,
                                                       volume_clear_pass_t{f.state, f.irradiance, f.visibility});
            graph::use(g, pass, f.state, access_e::TRANSFER_DST);
            for (const graph::image_h h : {f.irradiance, f.visibility})
            {
                graph::use(g, pass, h, access_e::TRANSFER_DST);
            }
        }
        dispatch_pass_t d = {.view_hash = view_hash,
                             .trace_count = c.trace_count,
                             .rays = c.rays,
                             .class_bins = g_frame.class_bins,
                             .counters = b.counters,
                             .volume_probes = volume_probes,
                             .wanted = wanted_rays};
        if (volumetrics::gi_rays()) { d.fog = g_frame.anchor_regions != 0 ? 3u : 1u; }
        const volume_frame_t* traced_volume =
            g_frame.volume_traced != ~0u ? &g_frame.volumes[g_frame.volume_traced] : nullptr;

        // before every reader and writer of the frame
        if (shift != 0)
        {
            d.kind = kind_e::RESCALE;
            d.shift = shift;
            d.volume_count = static_cast<u32>(g_frame.volumes.size());
            d.volume_atlas_w = atlas_w;
            d.volume_atlas_h = atlas_h;
            const graph::pass_h pass = graph::add_pass(g, "GiRescale", &record_dispatch, d);
            graph::use(g, pass, b.cache, access_e::STORAGE_READ_WRITE);
            graph::use(g, pass, b.irradiance, access_e::STORAGE_READ_WRITE);
            for (const volume_frame_t& f : g_frame.volumes)
            {
                graph::use(g, pass, f.irradiance, access_e::STORAGE_READ_WRITE);
            }
            d.shift = 0;
            d.volume_count = 0;
        }

        const graph::pass_h clear = graph::add_pass(g, "GiCacheClear", &record_counters_clear, b.counters);
        graph::use(g, clear, b.counters, access_e::TRANSFER_DST);

        d.kind = kind_e::RESET;
        graph::use(g, graph::add_pass(g, "GiProbeReset", &record_dispatch, d), b.probe_state,
                   access_e::STORAGE_READ_WRITE);

        g_stats.active = true;
        g_stats.rays = c.rays;
        g_stats.spacing = spacing;
        g_stats.volumes = static_cast<u32>(g_frame.volumes.size());
        g_stats.volume_traced = traced_slot;
        if (c.trace_count > 0)
        {
            d.kind = kind_e::SWEEP;
            const graph::pass_h sweep = graph::add_pass(g, "GiCacheSweep", &record_dispatch, d);
            for (const graph::buffer_h h : {b.cache, b.counters})
            {
                graph::use(g, sweep, h, access_e::STORAGE_READ_WRITE);
            }

            d.kind = kind_e::TRACE;
            const graph::pass_h trace = graph::add_pass(g, "GiProbeTrace", &record_dispatch, d);
            for (const graph::buffer_h h : {b.probe_state, b.cache, b.counters, b.claims})
            {
                graph::use(g, trace, h, access_e::STORAGE_READ_WRITE);
            }
            for (const graph::buffer_h h : {b.hits, b.requests}) { graph::use(g, trace, h, access_e::STORAGE_WRITE); }
            if (b.wanted.valid()) { graph::use(g, trace, b.wanted, access_e::STORAGE_READ_WRITE); }
            if (traced_volume) { graph::use(g, trace, traced_volume->state, access_e::STORAGE_READ_WRITE); }
            frame::use_tables(g, trace, w);

            // the budget over the requests: over it, ranked by priority and the threshold; the jobs at or above it
            d.kind = kind_e::RANK;
            const graph::pass_h rank = graph::add_pass(g, "GiCacheRank", &record_dispatch, d);
            graph::use(g, rank, b.counters, access_e::CONDITIONAL);
            graph::use(g, rank, b.counters, access_e::INDIRECT);
            graph::use(g, rank, b.counters, access_e::STORAGE_READ_WRITE);
            for (const graph::buffer_h h : {b.requests, b.claims, b.cache})
            {
                graph::use(g, rank, h, access_e::STORAGE_READ);
            }
            d.kind = kind_e::SELECT;
            const graph::pass_h select = graph::add_pass(g, "GiCacheSelect", &record_dispatch, d);
            graph::use(g, select, b.counters, access_e::CONDITIONAL);
            graph::use(g, select, b.counters, access_e::STORAGE_READ_WRITE);
            d.kind = kind_e::ACCEPT;
            const graph::pass_h accept = graph::add_pass(g, "GiCacheAccept", &record_dispatch, d);
            graph::use(g, accept, b.counters, access_e::INDIRECT);
            for (const graph::buffer_h h : {b.counters, b.claims, b.cache})
            {
                graph::use(g, accept, h, access_e::STORAGE_READ_WRITE);
            }
            for (const graph::buffer_h h : {b.requests, b.hits}) { graph::use(g, accept, h, access_e::STORAGE_READ); }
            for (const graph::buffer_h h : {b.jobs, b.job_bin}) { graph::use(g, accept, h, access_e::STORAGE_WRITE); }
            frame::use_tables(g, accept, w);

            d.kind = kind_e::ARGS;
            graph::use(g, graph::add_pass(g, "GiCacheArgs", &record_dispatch, d), b.counters,
                       access_e::STORAGE_READ_WRITE);
            if (stats::enabled())
            {
                if (!g_readback.valid())
                {
                    readback::create(g_readback, TAU_GI_COUNTER_HEAD * 4, "readback: GI cache stats");
                }
                const graph::pass_h pass =
                    graph::add_pass(g, "GiStats", &record_stats, b.counters, graph::PASS_SIDE_EFFECT);
                graph::use(g, pass, b.counters, access_e::TRANSFER_SRC);
            }

            d.kind = kind_e::BIN;
            const graph::pass_h bin = graph::add_pass(g, "GiCacheBin", &record_dispatch, d);
            graph::use(g, bin, b.counters, access_e::INDIRECT);
            graph::use(g, bin, b.counters, access_e::STORAGE_READ);
            graph::use(g, bin, b.job_bin, access_e::STORAGE_READ);
            graph::use(g, bin, b.job_order, access_e::STORAGE_WRITE);

            // the bounce's rays from each job's hit: last frame's cache and probes, read before the shade writes
            if (b.bounce.valid())
            {
                d.kind = kind_e::BOUNCE;
                const graph::pass_h bounce = graph::add_pass(g, "GiCacheBounce", &record_dispatch, d);
                graph::use(g, bounce, b.counters, access_e::INDIRECT);
                for (const graph::buffer_h h : {b.counters, b.jobs, b.hits})
                {
                    graph::use(g, bounce, h, access_e::STORAGE_READ);
                }
                graph::use(g, bounce, b.bounce, access_e::STORAGE_WRITE);
                hit_light::use(g, bounce, w, main);
                // the rays through the fog: last frame's source function
                volumetrics::use_source(g, bounce, main);
            }

            d.kind = kind_e::SHADE;
            const graph::pass_h shade = graph::add_pass(g, "GiCacheShade", &record_dispatch, d);
            graph::use(g, shade, b.counters, access_e::INDIRECT);
            for (const graph::buffer_h h : {b.counters, b.jobs, b.job_order, b.hits})
            {
                graph::use(g, shade, h, access_e::STORAGE_READ);
            }
            if (b.bounce.valid()) { graph::use(g, shade, b.bounce, access_e::STORAGE_READ); }
            graph::use(g, shade, b.cache, access_e::STORAGE_READ_WRITE);
            // the probes' bounce (bounce_rays 0): last frame's probes (updated below), the sky outside them
            hit_light::use(g, shade, w, main);

            d.kind = kind_e::UPDATE;
            const graph::pass_h update = graph::add_pass(g, "GiProbeUpdate", &record_dispatch, d);
            graph::use(g, update, b.probe_state, access_e::STORAGE_READ_WRITE);
            // the rays through the fog: last frame's source function
            volumetrics::use_source(g, update, main);
            for (const graph::buffer_h h : {b.hits, b.cache}) { graph::use(g, update, h, access_e::STORAGE_READ); }
            for (const graph::image_h h : {b.irradiance, b.visibility})
            {
                graph::use(g, update, h, access_e::STORAGE_READ_WRITE);
            }
            if (traced_volume)
            {
                graph::use(g, update, traced_volume->state, access_e::STORAGE_READ_WRITE);
                graph::use(g, update, traced_volume->irradiance, access_e::STORAGE_READ_WRITE);
                graph::use(g, update, traced_volume->visibility, access_e::STORAGE_READ_WRITE);
            }
            frame::use_tables(g, update, w);
            g_stats.traced_sets = c.trace_count;
        }
        g_state.end_pass = graph::pass_count(g);
        g_state.frame++;
    }

    void commit(const graph::graph_t& g)
    {
        if (!g_state.built) { return; }
        g_state.built = false;
        // its world data no longer matches the state (a rescale, a clear, a scroll did not run): started over
        if (graph::failed(g, g_state.first_pass, g_state.end_pass)) { g_state.active = false; }
    }

    namespace
    {
        // traced set k: a cascade, or the traced volume; visibility: its atlas
        gpu::GiProbeSetParams probe_set(const gpu::GiData& d, u32 k, const gpu::GiVolume* volume, u32 visibility)
        {
            gpu::GiProbeSetParams p = {.hits = d.hits,
                                       .set = k,
                                       .rays = d.rays,
                                       .visibility = visibility,
                                       .hysteresis = g_frame.hysteresis,
                                       .world_exposure = d.world_exposure,
                                       .region_count = d.region_count,
                                       .frame = d.frame};
            if (volume)
            {
                const volume_slot_t& slot = g_state.volumes[g_frame.volumes[g_frame.volume_traced].slot];
                std::copy_n(volume->grid_to_world, 3, p.grid_to_world);
                p.spacing = volume->spacing;
                p.dims = volume->dims;
                p.cascade = ~0u;
                p.state = volume->state;
                p.probes = volume->dims.x * volume->dims.y * volume->dims.z;
                p.first_ray = volume->first_ray;
                p.update_interval = slot.update_interval;
                p.follow = slot.follow;
                p.irradiance = volume->irr_storage;
                return p;
            }
            const u32 cascade = d.trace_sets[k];
            const gpu::GiCascade& c = d.cascades[cascade];
            p.origin = c.origin;
            p.spacing = c.spacing;
            p.cascade = cascade;
            p.state = d.probe_state + u64(cascade) * TAU_GI_PROBES_PER_CASCADE * sizeof(u32);
            p.probes = TAU_GI_PROBES_PER_CASCADE;
            p.first_ray = c.first_ray;
            p.update_interval = g_state.c.update_interval[cascade];
            p.irradiance = d.irr_storage;
            return p;
        }
    } // namespace

    void fill_globals(const graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& main,
                      gpu::GlobalData& globals)
    {
        if (!g_frame.valid || !w.gi.cache.valid()) { return; }
        if (g_frame.address == 0)
        {
            const cascades_t& c = g_state.c;
            const frame::world_targets_t::gi_t& b = w.gi;
            gpu::GiData d = {};
            std::copy_n(c.cascades, TAU_GI_CASCADES, d.cascades);
            std::copy_n(c.prev_origin, TAU_GI_CASCADES, d.prev_origin);
            d.probe_state = graph::address(g, b.probe_state);
            d.hits = graph::address(g, b.hits);
            d.cache = graph::address(g, b.cache);
            d.counters = graph::address(g, b.counters);
            d.jobs = graph::address(g, b.jobs);
            d.job_bin = graph::address(g, b.job_bin);
            d.job_order = graph::address(g, b.job_order);
            d.claims = graph::address(g, b.claims);
            d.requests = graph::address(g, b.requests);
            d.world_exposure = g_frame.world_exposure;
            d.lights = light_grid::steady_refs(g, w.lights);
            d.decals = main.decals.count > 0 ? decals::refs(g, main.decals) : gpu::DecalRefs{};
            std::copy_n(g_frame.anchors, TAU_GI_ANCHORS, d.anchors);
            d.anchor_count = g_frame.anchor_count;
            d.anchor_regions = g_frame.anchor_regions;
            d.bounce_rays = g_frame.bounce_rays;
            if (b.bounce.valid()) { d.bounce = graph::address(g, b.bounce); }
            if (b.wanted.valid())
            {
                d.wanted = graph::address(g, b.wanted);
                d.wanted_hits = d.hits + g_frame.probe_hits;
                d.wanted_count = g_frame.wanted;
            }
            d.wanted_age = g_frame.wanted_age;
            // the frame the passes ran in (build counted it already)
            d.frame = g_state.frame - 1;
            d.cache_budget = g_frame.budget;
            d.shadowed_lights = g_frame.shadowed_lights;
            d.flags = g_frame.bounce ? TAU_GI_BOUNCE : 0u;
            d.rays = c.rays;
            std::copy_n(c.trace_sets, TAU_GI_TRACE_SETS, d.trace_sets);
            d.trace_count = c.trace_count;
            d.class_bins = g_frame.class_bins;
            d.decal_gi = g_frame.decal_gi;
            d.irr_sampled = graph::sampled_id(g, b.irradiance);
            d.irr_storage = graph::storage_id(g, b.irradiance);
            d.vis_sampled = graph::sampled_id(g, b.visibility);
            d.cascade_count = c.count;
            d.cache_blend = g_frame.blend;
            // the frame the passes ran in is g_state.frame - 1: its cache frame g_state.frame
            const u32 now = g_state.frame;
            d.region_count = g_state.region_count;
            for (u32 i = 0; i < g_state.region_count; i++)
            {
                const region_t& r = g_state.regions[i];
                const f32 age = static_cast<f32>(now - r.frame) / static_cast<f32>(r.life);
                d.region_lo[i] = vec4(r.lo, std::max(1.0f - age, 0.0f));
                d.region_hi[i] = vec4(r.hi, std::bit_cast<f32>(r.frame));
            }
            std::vector<gpu::GiVolume> records;
            records.reserve(g_frame.volumes.size());
            for (const volume_frame_t& f : g_frame.volumes)
            {
                gpu::GiVolume r = g_state.volumes[f.slot].gpu;
                r.state = graph::address(g, f.state);
                r.irr_sampled = graph::sampled_id(g, f.irradiance);
                r.irr_storage = graph::storage_id(g, f.irradiance);
                r.vis_sampled = graph::sampled_id(g, f.visibility);
                records.push_back(r);
            }
            if (!records.empty())
            {
                d.volumes = upload_frame_buffer(records.data(), records.size() * sizeof(gpu::GiVolume)).address;
            }
            d.volume_count = static_cast<u32>(records.size());
            d.volume_traced = g_frame.volume_traced;
            g_frame.address = upload_frame_buffer(&d, sizeof(d)).address;
            for (u32 k = 0; k < c.trace_count; k++)
            {
                g_frame.sets[k] = probe_set(d, k, nullptr, graph::storage_id(g, b.visibility));
            }
            if (g_frame.volume_traced != ~0u)
            {
                const volume_frame_t& f = g_frame.volumes[g_frame.volume_traced];
                g_frame.sets[c.trace_count] =
                    probe_set(d, c.trace_count, &records[g_frame.volume_traced], graph::storage_id(g, f.visibility));
            }
        }
        globals.gi = g_frame.address;
    }

    f32 emitter_reach(f32 power, f32 exposure)
    {
        // face-on, off a grey wall: a fiftieth of the picture's middle grey (pre-exposed lux)
        constexpr f32 VISIBLE = 0.03f;
        constexpr f32 MAX_REACH = 64.0f;
        const f32 light = power * exposure;
        // no exposure yet
        if (!(light > 0.0f)) { return 0.0f; }
        return std::min(std::sqrt(light / VISIBLE), MAX_REACH);
    }

    f32 world_exposure() { return g_frame.valid ? g_frame.world_exposure : 0.0f; }

    u32 cascade_at(const vec3& pos)
    {
        if (!g_frame.valid) { return TAU_GI_CASCADES; }
        const cascades_t& c = g_state.c;
        for (u32 i = 0; i < c.count; i++)
        {
            const gpu::GiCascade& gc = c.cascades[i];
            const vec3 p = pos / gc.spacing - vec3(static_cast<f32>(gc.origin.x), static_cast<f32>(gc.origin.y),
                                                   static_cast<f32>(gc.origin.z));
            const f32 lo = 1.0f, hi = static_cast<f32>(TAU_GI_PROBE_DIM - 1);
            if (p.x >= lo && p.y >= lo && p.z >= lo && p.x <= hi && p.y <= hi && p.z <= hi) { return i; }
        }
        return TAU_GI_CASCADES;
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t& w)
    {
        // the sky fallback: outside the cascades, while they fade in, the GI off
        if (w.sky.sh.valid()) { graph::use(g, pass, w.sky.sh, graph::access_e::STORAGE_READ); }
        const frame::world_targets_t::gi_t& gi = w.gi;
        if (!gi.irradiance.valid()) { return; }
        graph::use(g, pass, gi.irradiance, graph::access_e::SAMPLED);
        graph::use(g, pass, gi.visibility, graph::access_e::SAMPLED);
        graph::use(g, pass, gi.probe_state, graph::access_e::STORAGE_READ);
        for (const volume_frame_t& f : g_frame.volumes)
        {
            graph::use(g, pass, f.irradiance, graph::access_e::SAMPLED);
            graph::use(g, pass, f.visibility, graph::access_e::SAMPLED);
            graph::use(g, pass, f.state, graph::access_e::STORAGE_READ);
        }
    }

    namespace
    {
        bool is_view(frame::debug_view_e view)
        {
            using e = frame::debug_view_e;
            return view == e::GI_CACHE_CELLS || view == e::GI_CACHE_RADIANCE || view == e::GI_IRRADIANCE ||
                   view == e::GI_PROBE_IRRADIANCE || view == e::GI_PROBE_VISIBILITY || view == e::GI_VOLUMES;
        }
    } // namespace

    void view(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t)
    {
        const u32 view_hash = t.view.name_hash;
        const frame::debug_view_e view = t.debug_view;
        if (!is_view(view) || !t.scene_color.valid() || !t.gbuffer.normal.valid()) { return; }
        const view_pass_t data = {t.scene_color, t.gbuffer.normal, t.scene_depth, view_hash, static_cast<u32>(view)};
        const graph::pass_h pass = graph::add_pass(g, "GiView", &record_view, data);
        graph::use(g, pass, t.scene_color, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, t.gbuffer.normal, graph::access_e::STORAGE_READ);
        graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
        if (w.gi.cache.valid())
        {
            graph::use(g, pass, w.gi.cache, graph::access_e::STORAGE_READ);
            use(g, pass, w);
            sky::use(g, pass, w.sky);
        }
    }

    stats_t stats() { return g_stats; }

    void write_stats(u32, stats::sink_t& out)
    {
        const stats_t& s = g_stats;
        if (!s.active) { return; }
        out.line(
            "gi: world exposure 2^{}, {} steps, {} resets, {} boosts, {} region changes, {} volumes ({} far sides), {} "
            "eased frames",
            s.world_ev, s.world_steps, s.resets, s.boosts, s.region_changes, s.volumes, s.far_sides, s.eased);
        if (s.cache_frames > 0)
        {
            out.line("gi cache: {} requests, {} shaded (budget {}), {} dropped; over budget {} of {} frames, peak {} "
                     "requests, {} dropped; about {} live cells; {} rays of the screen's",
                     s.cache_requests, s.cache_jobs, s.cache_budget, s.cache_dropped, s.cache_over, s.cache_frames,
                     s.cache_peak, s.cache_dropped_total, s.cache_live, s.cache_wanted);
        }
    }
} // namespace tau::renderer::gi
