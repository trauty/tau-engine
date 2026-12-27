#include "dir_light_shadows.h"

#include "tau/render/geometry_cull.h"
#include "tau/render/history.h"
#include "tau/render/regions.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/stats.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace tau::renderer::dir_light_shadows
{
    namespace
    {
        constexpr const char* SHADOWS_PATH = "engine://assets/shaders/dir_light_shadows.slang";
        pipelines::pipeline_h g_opaque;
        pipelines::family_h g_masked;
        pipelines::pipeline_h g_clipped;
        pipelines::pipeline_h g_view;
        pipelines::pipeline_h g_minmax;

        constexpr u32 CASCADES = TAU_DIR_LIGHT_CASCADES;
        // the map reaches this far past its cascade (share of the reach): what the camera may move before it is drawn
        // again
        constexpr f32 FIT_MARGIN = 0.15f;
        // and this many texels: a lookup's reach, the centre's snapping
        constexpr f32 FIT_PAD = TAU_DIR_LIGHT_MINMAX_REACH + 2.0f;
        // a cascade whose casters changed is drawn every so many frames
        constexpr u32 INTERVAL[CASCADES] = {1, 1, 1, 2, 4, 4, 8, 8};
        constexpr u32 PHASE[CASCADES] = {0, 0, 0, 1, 0, 2, 0, 4};
        // a cascade is fitted to the light's new direction once a shadow this far (m) from its caster is half a texel
        // off, and at the latest after an 18th of the disc the sun shows: far casters' shadows step by a small part of
        // their penumbra (10 cm 200 m away). A little apart per cascade, so they are not all drawn in one frame
        constexpr f32 TURN_REACH = 20.0f;
        constexpr f32 TURN_MAX = 5e-4f;
        // plants in the wind are drawn every so many frames
        constexpr u32 SWAY_INTERVAL[CASCADES] = {2, 2, 4, 4, 8, 8, 8, 8};
        constexpr u32 SWAY_PHASE[CASCADES] = {0, 1, 1, 3, 0, 2, 4, 4};
        // a cascade is drawn anew at 1 of what the camera and the light may move, one a frame already from here on
        constexpr f32 DUE_EARLY = 0.85f;
        // a light without a size: the depth range still ends
        constexpr f32 MIN_TAN = 0.002f;
        // the atlas's rows
        constexpr u32 ROWS = 2;

        // of a cascade's map, uv
        struct rect_t
        {
            vec2 lo = {1.0f, 1.0f};
            vec2 hi = {0.0f, 0.0f};

            bool empty() const { return lo.x >= hi.x || lo.y >= hi.y; }
            bool whole() const { return lo.x <= 0.0f && lo.y <= 0.0f && hi.x >= 1.0f && hi.y >= 1.0f; }
        };
        constexpr rect_t WHOLE = {
            {0.0f, 0.0f},
            {1.0f, 1.0f}
        };
        // more changed casters than this: the whole map, unlooked at
        constexpr size_t MAX_CHANGES = 1024;

        // the parts of a cascade's map to draw again: a few rects, so casters far apart do not redraw all between them
        struct stale_t
        {
            rect_t rects[TAU_DIR_LIGHT_RECTS];
            u32 count = 0;

            bool whole() const { return count == 1 && rects[0].whole(); }
            void all()
            {
                rects[0] = WHOLE;
                count = 1;
            }
            // merged where that draws hardly more, else where it grows the least
            void add(const rect_t& r)
            {
                if (r.empty()) { return; }
                const auto area = [](const rect_t& a) { return (a.hi.x - a.lo.x) * (a.hi.y - a.lo.y); };
                u32 best = 0;
                f32 growth = 1e30f;
                rect_t merged;
                for (u32 i = 0; i < count; i++)
                {
                    const rect_t& a = rects[i];
                    const rect_t both = {
                        {std::min(a.lo.x, r.lo.x), std::min(a.lo.y, r.lo.y)},
                        {std::max(a.hi.x, r.hi.x), std::max(a.hi.y, r.hi.y)}
                    };
                    const f32 g = area(both) - area(a);
                    if (g >= growth) { continue; }
                    growth = g;
                    best = i;
                    merged = both;
                }
                if (count > 0 && (count == TAU_DIR_LIGHT_RECTS || growth <= 1.5f * area(r))) { rects[best] = merged; }
                else
                {
                    rects[count++] = r;
                }
            }
        };

        // a cascade as last drawn
        struct drawn_t
        {
            mat4 view_proj;
            vec3 center;
            vec3 direction;
            f32 half = 0.0f;
            f32 texel = 0.0f;
            f32 depth = 0.0f;
            f32 tan = 0.0f;
            // around the casters that changed since
            stale_t stale;
        };

        // a view's cascades: what its atlas and pyramid hold
        struct view_state_t
        {
            drawn_t cascades[CASCADES];
            f32 last_lod_texels = -1.0f;
            bool reset = true;
            // the pyramid holds every cascade as the atlas does: reduced in each frame the cascades rendered
            bool minmax_current = false;
            // this frame's passes, [first_pass, end_pass); the pyramid's among them
            bool built = false;
            bool minmax_built = false;
            u32 first_pass = 0;
            u32 end_pass = 0;
            // the casters the cascades hold (render_scene_t.derives); also catches changes in frames that
            // built no cascades
            const render_scene_t* casters_scene = nullptr;
            u64 derives = 0;
            u64 frame = 0;
        };
        history::view_map_t<view_state_t> g_views;

        // the view regions' atlases by slot: a chain of links keeps its slot while it builds; another takes the slot
        // longest unused (a fresh state: its cascades start over), else a new one. Keys apart from the views' hashes;
        // the state here, not in g_views (it drops what history does not know)
        struct slot_t
        {
            u32 owner = 0;
            u64 used = 0;
            view_state_t state;
        };
        std::vector<slot_t> g_slots;
        // main view frames
        u64 g_slot_frame = 0;
        constexpr u64 SLOT_KEEP_FRAMES = 120;

        u32 slot_key(size_t slot) { return 0x6d2b79f5u ^ (static_cast<u32>(slot + 1) * 0x9e3779b9u); }

        // the main view's region sets this frame, their atlases' bytes, the regions without pixels left out; atlases
        // that started empty since start
        struct stats_t
        {
            u32 region_sets = 0;
            u64 region_bytes = 0;
            u32 skipped = 0;
            u64 atlases_created = 0;
            // since start: the main view's frames, how often each cascade was drawn (every view's, the regions')
            u64 frames = 0;
            u64 drawn[CASCADES] = {};
        } g_stats;

        struct draw_pass_t
        {
            graph::buffer_h counters;
            graph::buffer_h clusters;
            graph::buffer_h clips;
            VkDeviceAddress buckets = 0;
            u32 capacity[TAU_CULL_BUCKETS] = {};
            u32 mesh_groups_x = 0;
            u32 cascade = 0;
            u32 res = 0;
            // its tile's corner in the atlas
            u32 x = 0;
            u32 y = 0;
            // to clear, atlas texels
            VkClearRect rects[TAU_DIR_LIGHT_RECTS] = {};
            u32 rect_count = 0;
            u32 view_hash = 0;
        };

        struct minmax_pass_t
        {
            graph::image_h atlas;
            graph::image_h minmax;
            u32 view_hash = 0;
            // x | y << 16 in blocks of TAU_SHADOW_MINMAX_TILE
            VkDeviceAddress blocks = 0;
            u32 count = 0;
        };

        struct view_pass_t
        {
            graph::image_h normal;
            graph::image_h depth;
            graph::image_h color;
            u32 view_hash = 0;
        };

        // the clear of the stale rects, then the casters that touch them: past the rects those draw what is there
        // already (a plant in the wind may lie a little beside itself until its next turn)
        void record_draw(const graph::record_ctx_t& rc, const void* data)
        {
            const draw_pass_t& d = *static_cast<const draw_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const i32 x = static_cast<i32>(d.x);
            const i32 y = static_cast<i32>(d.y);
            const VkViewport vp = {
                static_cast<f32>(x), static_cast<f32>(y), static_cast<f32>(d.res), static_cast<f32>(d.res), 0.0f, 1.0f};
            const VkRect2D scissor = {
                {x,     y    },
                {d.res, d.res}
            };
            vkCmdSetViewport(rc.cmd, 0, 1, &vp);
            vkCmdSetScissor(rc.cmd, 0, 1, &scissor);

            // a hardware clear keeps the depth compression a drawn clear loses
            const VkClearAttachment clear = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, {.depthStencil = {1.0f, 0}}};
            vkCmdClearAttachments(rc.cmd, 1, &clear, d.rect_count, d.rects);

            const u32 globals = frame::view_globals_offset(d.view_hash);

            const gpu::VisParams params = {
                .clusters = graph::address(g, d.clusters),
                .counters = graph::address(g, d.counters),
                .buckets = d.buckets,
                .mesh_groups_x = d.mesh_groups_x,
                .cascade = d.cascade,
            };
            const VkDeviceAddress params_address = upload_frame_data(&params, sizeof(params));
            geometry_cull::draw_buckets(rc, {
                                                .opaque = g_opaque,
                                                .masked = g_masked,
                                                .clipped = g_clipped,
                                                .clips = graph::address(g, d.clips),
                                                .counters = d.counters,
                                                .params = params_address,
                                                .capacity = d.capacity,
                                                .globals = globals,
                                            });
        }

        void record_minmax(const graph::record_ctx_t& rc, const void* data)
        {
            const minmax_pass_t& m = *static_cast<const minmax_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const VkExtent2D size = graph::extent(g, m.atlas);
            gpu::ShadowMinMaxParams p = {
                .blocks = m.blocks,
                .inv_atlas = {1.0f / static_cast<f32>(size.width), 1.0f / static_cast<f32>(size.height)},
                .block_count = m.count,
                .atlas = graph::sampled_id(g, m.atlas),
                .levels = TAU_DIR_LIGHT_MINMAX_LEVELS,
            };
            for (u32 l = 0; l < TAU_DIR_LIGHT_MINMAX_LEVELS; l++) { p.out[l] = graph::storage_id(g, m.minmax, l); }
            if (!pipelines::bind(rc, g_minmax, frame::view_globals_offset(m.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, std::min(m.count, TAU_SHADOW_MINMAX_ROW),
                          (m.count + TAU_SHADOW_MINMAX_ROW - 1) / TAU_SHADOW_MINMAX_ROW, 1);
        }

        void record_view(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& v = *static_cast<const view_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::GbufferViewParams p = {};
            p.normal = graph::storage_id(g, v.normal);
            p.color = graph::storage_id(g, v.color);
            p.view = TAU_DEBUG_VIEW_SHADOW_CASCADES;
            p.depth = graph::sampled_id(g, v.depth);
            if (!pipelines::bind(rc, g_view, frame::view_globals_offset(v.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, v.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        // across the light (x, y) and towards it (z)
        struct axes_t
        {
            vec3 x, y, z;

            vec3 of(const vec3& v) const { return {dot(x, v), dot(y, v), dot(z, v)}; }
            // a box's half size along them
            vec3 extent(const vec3& e) const
            {
                const auto along = [&e](const vec3& a)
                { return std::fabs(a.x) * e.x + std::fabs(a.y) * e.y + std::fabs(a.z) * e.z; };
                return {along(x), along(y), along(z)};
            }
        };

        vec3 up_for(const vec3& to_light)
        { return std::fabs(to_light.y) > 0.99f ? vec3{1.0f, 0.0f, 0.0f} : vec3{0.0f, 1.0f, 0.0f}; }

        // look_at_rh's
        axes_t light_axes(const vec3& to_light)
        {
            const vec3 ahead = to_light * -1.0f;
            const vec3 x = normalize(cross(ahead, up_for(to_light)));
            return {x, cross(x, ahead), to_light};
        }

        // a changed caster's box into the cascade's stale rects; geometry_cull.slang's test for its casters
        void add_stale(drawn_t& d, const axes_t& axes, const vec3& lo, const vec3& hi)
        {
            const vec3 e = (hi - lo) * 0.5f;
            if (std::max({e.x, e.y, e.z}) < d.texel) { return; }
            const vec3 p = axes.of((lo + hi) * 0.5f - d.center);
            const vec3 h = axes.extent(e);
            if (std::fabs(p.x) - h.x > d.half || std::fabs(p.y) - h.y > d.half || p.z + h.z < -d.half) { return; }
            // the texels it touches
            const f32 scale = 0.5f / d.half;
            const f32 pad = 2.0f * d.texel;
            d.stale.add({
                {std::max((p.x - h.x - pad) * scale + 0.5f, 0.0f), std::max((p.y - h.y - pad) * scale + 0.5f, 0.0f)},
                {std::min((p.x + h.x + pad) * scale + 0.5f, 1.0f), std::min((p.y + h.y + pad) * scale + 0.5f, 1.0f)}
            });
        }

        // where the cascades' casters changed since they were drawn; plants only in cascades with points as near as
        // sways
        void find_stale(view_state_t& vs, const render_scene_t& rs, std::span<const f32> reaches, f32 sways)
        {
            // the last derive's boxes: older changes are lost
            const bool lost = &rs != vs.casters_scene || rs.derives > vs.derives + 1;
            if (!lost && rs.derives == vs.derives) { return; }
            for (u32 c = 0; c < reaches.size(); c++)
            {
                drawn_t& d = vs.cascades[c];
                // not drawn yet
                if (d.half == 0.0f) { continue; }
                if (lost || rs.caster_boxes.size() > MAX_CHANGES) { d.stale.all(); }
                const axes_t axes = light_axes(d.direction);
                const auto add = [&](const auto& boxes)
                {
                    for (const auto& b : boxes)
                    {
                        if (d.stale.whole()) { return; }
                        add_stale(d, axes, b.lo, b.hi);
                    }
                };
                add(rs.caster_boxes);
                if ((c == 0 || reaches[c - 1] < sways) && vs.frame % SWAY_INTERVAL[c] == SWAY_PHASE[c])
                {
                    add(rs.sways.boxes);
                }
            }
        }

        // the cascades' reaches: each twice the last one's, up to the shadow distance, the first at most the setting's
        u32 cascade_reaches(const render_scene_t& rs, const shadow_settings_t& s, f32 (&out)[CASCADES])
        {
            const f32 last = std::max(rs.environment.shadow_distance * s.distance_scale, 1.0f);
            const f32 steps = std::ceil(std::log2(last / std::max(s.first_cascade, 0.1f)) - 1e-3f);
            const u32 count = static_cast<u32>(std::clamp(steps, 0.0f, static_cast<f32>(CASCADES - 1))) + 1;
            for (u32 c = 0; c < count; c++)
            {
                out[c] = std::ldexp(last, static_cast<i32>(c + 1) - static_cast<i32>(count));
            }
            return count;
        }

        // cascade c is everything around the eye up to its reach. So a point's cascade and its texels depend on its
        // distance alone, not on where the camera looks or what else is in view. The ones to draw (a bit each): not
        // drawn yet, the eye moved out of the margin, the light turned enough to show; where a caster in it changed.
        // light_tan: of the light's angular radius. nearest: nothing that reads them lies nearer
        u32 fit(view_state_t& vs, const render_scene_t& rs, std::span<const f32> reaches, u32 columns, const vec3& eye,
                f32 light_tan, f32 nearest, const shadow_settings_t& s, bool reset, gpu::DirLightCascades& out)
        {
            const u32 count = static_cast<u32>(reaches.size());
            const f32 res = static_cast<f32>(s.dir_light_resolution);
            const vec3 to_light = rs.dir_light.direction;
            if (reset) { std::ranges::fill(vs.cascades, drawn_t{}); }
            else
            {
                find_stale(vs, rs, reaches, s.sway_distance);
            }
            vs.casters_scene = &rs;
            vs.derives = rs.derives;

            // the scene's box seen from the eye: past its far corner nothing reads a cascade
            const bool empty = rs.bounds_min.x > rs.bounds_max.x;
            const vec3 mid = empty ? eye : (rs.bounds_min + rs.bounds_max) * 0.5f;
            const vec3 half_box = empty ? vec3{} : (rs.bounds_max - rs.bounds_min) * 0.5f;
            const vec3 off = mid - eye;
            const f32 farthest = length(vec3{std::fabs(off.x), std::fabs(off.y), std::fabs(off.z)} + half_box);
            // a caster is at most this far (m) from what it shadows: the longest way through the box towards the light
            f32 longest = 1e6f;
            for (i32 i = 0; i < 3; i++)
            {
                longest = std::min(longest, 2.0f * half_box[i] / std::max(std::fabs(to_light[i]), 1e-6f));
            }
            u32 last = 0;
            while (last + 1 < count && reaches[last] < farthest) { last++; }
            u32 first = 0;
            while (first < last && reaches[first] <= nearest) { first++; }

            const f32 tan = std::max(light_tan, MIN_TAN);
            const auto half_of = [&](u32 c)
            { return reaches[c] * (1.0f + FIT_MARGIN) / (1.0f - 2.0f * FIT_PAD / res); };
            // the widest penumbra a cascade's lookups reach (m)
            const auto widest_of = [&](u32 c) { return TAU_DIR_LIGHT_SHADOW_MAX_RADIUS * 2.0f * half_of(c) / res; };

            // how far each is from having to be drawn anew: 1
            f32 due[CASCADES] = {};
            bool forced = false;
            u32 early = CASCADES;
            for (u32 c = first; c <= last; c++)
            {
                const drawn_t& d = vs.cascades[c];
                if (d.half != half_of(c) || d.texel != 2.0f * d.half / res || d.tan != tan) { due[c] = 2.0f; }
                else
                {
                    const vec3 moved = light_axes(d.direction).of(eye - d.center);
                    // PCSS: edges too sharp for the second bound are rays', along the light as it is
                    const f32 step =
                        s.dir_light_filter == dir_light_filter_e::PCSS ? TURN_MAX : 0.5f * d.texel / TURN_REACH;
                    const f32 turn = std::min(step, TURN_MAX * (0.7f + 0.05f * static_cast<f32>(c)));
                    due[c] = std::max(std::max({std::fabs(moved.x), std::fabs(moved.y), std::fabs(moved.z)}) /
                                          (reaches[c] * FIT_MARGIN),
                                      length(to_light - d.direction) / turn);
                }
                forced = forced || due[c] > 1.0f;
                if (due[c] > DUE_EARLY && (early == CASCADES || due[c] > due[early])) { early = c; }
            }

            u32 draws = 0;
            out = {};
            out.eye = vec4(eye, 1.0f / (reaches[0] * reaches[0]));
            out.inv_atlas = {1.0f / (res * static_cast<f32>(columns)),
                             1.0f / (res * static_cast<f32>(count > 1 ? ROWS : 1))};
            out.first = first;
            out.last = last;
            for (u32 c = first; c <= last; c++)
            {
                drawn_t& d = vs.cascades[c];
                const bool anew = due[c] > 1.0f || (!forced && c == early);
                if (anew)
                {
                    const f32 half = half_of(c);
                    const f32 texel = 2.0f * half / res;
                    d.direction = to_light;
                    const axes_t axes = light_axes(d.direction);
                    // whole texels across the light: static edges stay put as the camera moves
                    vec3 at = axes.of(eye);
                    at.x = std::floor(at.x / texel) * texel;
                    at.y = std::floor(at.y / texel) * texel;
                    d.center = axes.x * at.x + axes.y * at.y + axes.z * at.z;
                    d.half = half;
                    d.texel = texel;
                    d.tan = tan;
                    // from the highest caster whose penumbra its lookups reach (higher ones lie on the near plane) to
                    // below the receivers: a 16-bit step stays a small part of a texel
                    const f32 top = dot(axes.z, mid - d.center) + axes.extent(half_box).z;
                    const f32 above =
                        std::max(half, std::min(top, half + std::min(longest, widest_of(c) / tan))) + 1.0f;
                    d.depth = above + half;
                    d.view_proj = ortho_rh_zo(-half, half, -half, half, 0.0f, d.depth) *
                                  look_at_rh(d.center + axes.z * above, d.center, up_for(d.direction));
                    d.stale.all();
                }
                gpu::DirLightCascade& o = out.cascades[c];
                if (d.stale.count != 0 && (anew || vs.frame % INTERVAL[c] == PHASE[c]))
                {
                    o.rect_count = d.stale.count;
                    // whole texels
                    const auto down = [res](f32 v) { return std::floor(v * res) / res; };
                    const auto up = [res](f32 v) { return std::ceil(v * res) / res; };
                    for (u32 i = 0; i < d.stale.count; i++)
                    {
                        const rect_t& r = d.stale.rects[i];
                        o.rects[i] = vec4(down(r.lo.x), down(r.lo.y), up(r.hi.x), up(r.hi.y));
                    }
                    d.stale.count = 0;
                    draws |= 1u << c;
                }
                o.view_proj = d.view_proj;
                const u32 row = c / columns;
                o.info = vec4(d.texel, d.depth, static_cast<f32>(c % columns) * res, static_cast<f32>(row) * res);
                o.reach =
                    std::clamp(tan * longest / d.texel + 1.5f, TAU_DIR_LIGHT_SHADOW_REACH, TAU_DIR_LIGHT_MINMAX_REACH);
                o.wide = c;
                while (o.wide < last && widest_of(o.wide) < tan * longest) { o.wide++; }
            }
            return draws;
        }

        struct maps_t
        {
            graph::image_h atlas;
            VkDeviceAddress cascades = 0;
            graph::image_h minmax;
        };

        // a set of cascades: the view's or a view region's (globals_hash its view_hash: the globals its cull and draws
        // bind); key: its atlas (a region's slot); nearest: fit's; cut: nothing it held stays
        bool build_maps(graph::graph_t& g, const view_settings_t& set, const render_scene_t& scene, f32 light_tan,
                        const vec3& eye, f32 nearest, u32 globals_hash, u32 key, bool cut, view_state_t& vs,
                        maps_t& out)
        {
            using graph::access_e;
            const shadow_settings_t& sh = set.graphics.shadows;
            // whole min / max tiles per cascade (settings::sanitize)
            const u32 res = sh.dir_light_resolution;
            f32 reach[CASCADES];
            const u32 count = cascade_reaches(scene, sh, reach);
            const u32 rows_y = count > 1 ? ROWS : 1;
            const u32 columns = (count + rows_y - 1) / rows_y;
            // contents and layout kept across frames: unchanged cascades are not drawn again; transfer for readbacks
            out.atlas = graph::persistent_image(g, "DirLightCascadeAtlas",
                                                {.format = VK_FORMAT_D16_UNORM,
                                                 .width = columns * res,
                                                 .height = rows_y * res,
                                                 .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT},
                                                key);
            const bool fresh = graph::restarted(g, out.atlas);
            if (fresh) { g_stats.atlases_created++; }

            const bool reset = cut || vs.reset || fresh || sh.lod_error_texels != vs.last_lod_texels;
            vs.last_lod_texels = sh.lod_error_texels;
            gpu::DirLightCascades rows;
            const u32 draws = fit(vs, scene, {reach, count}, columns, eye, light_tan, nearest, sh, reset, rows);
            out.cascades = upload_frame_data(&rows, sizeof(rows));

            vs.first_pass = graph::pass_count(g);
            geometry_cull::view_t cv;
            if (draws != 0 && !geometry_cull::begin_cascades(g, scene, set, globals_hash, cv))
            {
                vs.reset = true;
                return false;
            }
            vs.reset = false;
            for (u32 c = 0; c < CASCADES; c++)
            {
                if ((draws >> c & 1u) == 0) { continue; }
                g_stats.drawn[c]++;
                geometry_cull::cull_cascade(g, cv, c);
                draw_pass_t d;
                d.counters = cv.counters;
                d.clusters = cv.clusters;
                d.clips = cv.clips;
                d.buckets = cv.buckets;
                std::copy(std::begin(cv.bucket_capacity), std::end(cv.bucket_capacity), d.capacity);
                d.mesh_groups_x = cv.mesh_groups_x;
                d.cascade = c;
                d.res = res;
                d.x = c % columns * res;
                d.y = c / columns * res;
                d.rect_count = rows.cascades[c].rect_count;
                for (u32 i = 0; i < d.rect_count; i++)
                {
                    const vec4 r = rows.cascades[c].rects[i] * static_cast<f32>(res);
                    d.rects[i].rect.offset = {static_cast<i32>(d.x + std::lround(r.x)),
                                              static_cast<i32>(d.y + std::lround(r.y))};
                    d.rects[i].rect.extent = {static_cast<u32>(std::lround(r.z) - std::lround(r.x)),
                                              static_cast<u32>(std::lround(r.w) - std::lround(r.y))};
                    d.rects[i].layerCount = 1;
                }
                d.view_hash = globals_hash;
                const graph::pass_h pass = graph::add_pass(g, "DirLightCascadeDraw", &record_draw, d);
                graph::use(g, pass, out.atlas, access_e::DEPTH_WRITE, graph::load_e::LOAD);
                graph::use(g, pass, cv.counters, access_e::INDIRECT);
                graph::use(g, pass, cv.counters, access_e::STORAGE_READ);
                graph::use(g, pass, cv.clusters, access_e::STORAGE_READ);
                graph::use(g, pass, cv.instances, access_e::STORAGE_READ);
                graph::use(g, pass, cv.parts, access_e::STORAGE_READ);
                graph::use(g, pass, cv.materials, access_e::STORAGE_READ);
                graph::use(g, pass, cv.clips, access_e::STORAGE_READ);
            }

            // PCSS's early-out, where a cascade was drawn (a new pyramid, or one left out while the cascades rendered:
            // all of them)
            vs.minmax_built = sh.dir_light_filter == dir_light_filter_e::PCSS;
            if (!vs.minmax_built) { vs.minmax_current = false; }
            else
            {
                out.minmax = graph::persistent_image(g, "DirLightShadowMinMax",
                                                     {.format = VK_FORMAT_R32G32_SFLOAT,
                                                      .width = columns * res / TAU_DIR_LIGHT_MINMAX_CELL,
                                                      .height = rows_y * res / TAU_DIR_LIGHT_MINMAX_CELL,
                                                      .mips = TAU_DIR_LIGHT_MINMAX_LEVELS,
                                                      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
                                                     key);
                const bool all = !vs.minmax_current || graph::restarted(g, out.minmax);
                const u32 side = res / TAU_SHADOW_MINMAX_TILE;
                thread_local std::vector<u32> blocks;
                thread_local std::vector<u8> listed;
                blocks.clear();
                for (u32 c = rows.first; c <= rows.last; c++)
                {
                    if (!all && (draws >> c & 1u) == 0) { continue; }
                    // each block once, also where rects overlap
                    listed.assign(size_t(side) * side, 0);
                    const gpu::DirLightCascade& row = rows.cascades[c];
                    for (u32 i = 0; i < (all ? 1u : row.rect_count); i++)
                    {
                        const vec4 r = (all ? vec4(0.0f, 0.0f, 1.0f, 1.0f) : row.rects[i]) * static_cast<f32>(side);
                        for (u32 y = static_cast<u32>(r.y); y < static_cast<u32>(std::ceil(r.w)); y++)
                        {
                            for (u32 x = static_cast<u32>(r.x); x < static_cast<u32>(std::ceil(r.z)); x++)
                            {
                                if (std::exchange(listed[y * side + x], u8(1)) != 0) { continue; }
                                blocks.push_back((c % columns * side + x) | (c / columns * side + y) << 16);
                            }
                        }
                    }
                }
                minmax_pass_t mm;
                mm.atlas = out.atlas;
                mm.minmax = out.minmax;
                mm.view_hash = globals_hash;
                mm.count = static_cast<u32>(blocks.size());
                if (!blocks.empty()) { mm.blocks = upload_frame_data(blocks.data(), blocks.size() * sizeof(u32)); }
                if (mm.count != 0)
                {
                    const graph::pass_h pass = graph::add_pass(g, "DirLightShadowMinMax", &record_minmax, mm);
                    graph::use(g, pass, out.atlas, access_e::SAMPLED);
                    graph::use(g, pass, out.minmax, access_e::STORAGE_READ_WRITE);
                }
            }
            vs.built = true;
            vs.end_pass = graph::pass_count(g);
            return true;
        }
    } // namespace

    void init()
    {
        g_opaque = pipelines::find(SHADOWS_PATH, "ms_shadow");
        g_masked = pipelines::find_family(SHADOWS_PATH, "fs_shadow_masked");
        g_clipped = pipelines::find(SHADOWS_PATH, "fs_shadow_clipped");
        g_view = pipelines::find(SHADOWS_PATH, "cs_cascade_view");
        g_minmax = pipelines::find("engine://assets/shaders/shadow_minmax.slang", "cs_shadow_minmax");
    }

    void shutdown()
    {
        g_opaque = {};
        g_masked = {};
        g_clipped = {};
        g_view = {};
        g_minmax = {};
        g_views.clear();
        g_slots.clear();
        g_slot_frame = 0;
        g_stats = {};
    }

    void restart()
    {
        const auto start_over = [](view_state_t& vs)
        {
            vs.reset = true;
            vs.casters_scene = nullptr;
            vs.frame = 0;
        };
        g_views.for_each(start_over);
        for (slot_t& s : g_slots) { start_over(s.state); }
    }

    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t,
               const render_scene_t* scene)
    {
        const frame::render_view_t& view = t.view;
        const frame::debug_view_e debug_view = t.debug_view;
        using graph::access_e;
        t.dir_light = {};
        view_state_t& vs = g_views.get(view.name_hash);
        vs.built = false;
        vs.frame++;
        const view_settings_t& set = *t.settings;
        if (!scene || !w.lighting->dir_light || !w.lighting->dir_light_shadows ||
            !set.graphics.shadows.dir_light_maps || !t.scene_depth.valid())
        {
            return;
        }
        const shadow_settings_t& sh = set.graphics.shadows;
        const f32 light_cos = w.lighting->dir_light_cos;
        const f32 light_tan = std::sqrt(std::max(1.0f - light_cos * light_cos, 0.0f)) / std::max(light_cos, 1e-4f);
        maps_t own;
        if (!build_maps(g, set, *scene, light_tan, view.position, 0.0f, view.name_hash, view.name_hash,
                        !t.history.valid || t.history.relocated, vs, own))
        {
            return;
        }
        t.dir_light.atlas = own.atlas;
        t.dir_light.cascades = own.cascades;
        t.dir_light.minmax = own.minmax;

        // each region's own: around its camera, in its chain's slot; a region the last count read back
        // found empty builds none (its lookups miss: a ray)
        if (t.main)
        {
            g_stats.region_sets = 0;
            g_stats.region_bytes = 0;
            g_stats.skipped = 0;
            g_stats.frames++;
            g_slot_frame++;
        }
        if (sh.region_cascades && t.regions.count > 0)
        {
            std::array<size_t, TAU_REGIONS_MAX> slot_of;
            slot_of.fill(SIZE_MAX);
            const std::span<const regions::region_t> list = regions::list();
            for (const regions::region_t& r : list)
            {
                if (regions::pixels(r.view_hash) == 0) { continue; }
                for (size_t s = 0; s < g_slots.size(); s++)
                {
                    if (g_slots[s].owner == r.view_hash && g_slots[s].used != g_slot_frame)
                    {
                        slot_of[r.id - 1] = s;
                        g_slots[s].used = g_slot_frame;
                        break;
                    }
                }
            }
            for (const regions::region_t& r : list)
            {
                if (regions::pixels(r.view_hash) == 0)
                {
                    g_stats.skipped++;
                    continue;
                }
                size_t s = slot_of[r.id - 1];
                if (s == SIZE_MAX)
                {
                    s = g_slots.size();
                    for (size_t k = 0; k < g_slots.size(); k++)
                    {
                        if (g_slots[k].used != g_slot_frame &&
                            (s == g_slots.size() || g_slots[k].used < g_slots[s].used))
                        {
                            s = k;
                        }
                    }
                    if (s == g_slots.size()) { g_slots.push_back({}); }
                    g_slots[s] = {r.view_hash, g_slot_frame};
                }
                const u32 key = slot_key(s);
                view_state_t& rs = g_slots[s].state;
                rs.built = false;
                rs.frame++;
                maps_t m;
                // everything it shows lies past its surface, as far from its camera as from the view's
                const f32 nearest = dot(r.plane.xyz(), view.position) + r.plane.w;
                if (!build_maps(g, set, *scene, light_tan, r.view.position, nearest, r.view_hash, key,
                                !t.history.valid || r.cut, rs, m))
                {
                    continue;
                }
                t.dir_light.regions[r.id - 1] = {m.atlas, m.cascades, m.minmax};
                t.dir_light.region_count = std::max(t.dir_light.region_count, r.id);
                const VkExtent2D size = graph::extent(g, m.atlas);
                g_stats.region_sets++;
                g_stats.region_bytes += u64(size.width) * size.height * 2;
            }
        }
        // a slot idle for SLOT_KEEP_FRAMES gives its atlas back (its chain coming back later starts over)
        if (t.main)
        {
            for (size_t s = 0; s < g_slots.size(); s++)
            {
                slot_t& slot = g_slots[s];
                if (slot.owner == 0 || slot.used + SLOT_KEEP_FRAMES > g_slot_frame) { continue; }
                const u32 key = slot_key(s);
                graph::release_persistent(g, "DirLightCascadeAtlas", key);
                graph::release_persistent(g, "DirLightShadowMinMax", key);
                slot = {};
            }
        }

        if (debug_view == frame::debug_view_e::SHADOW_CASCADES && t.scene_color.valid())
        {
            const graph::pass_h pass =
                graph::add_pass(g, "DirLightCascadeView", &record_view,
                                view_pass_t{t.gbuffer.normal, t.scene_depth, t.scene_color, view.name_hash});
            graph::use(g, pass, t.scene_color, access_e::STORAGE_WRITE);
            graph::use(g, pass, t.gbuffer.normal, access_e::STORAGE_READ);
            graph::use(g, pass, t.scene_depth, access_e::SAMPLED);
            regions::use(g, pass, t);
            use(g, pass, t.dir_light);
        }
    }

    void commit(const graph::graph_t& g)
    {
        const auto settle = [&g](view_state_t& vs)
        {
            if (!std::exchange(vs.built, false)) { return; }
            // a cascade's draw did not run: every one again
            if (graph::failed(g, vs.first_pass, vs.end_pass))
            {
                vs.reset = true;
                vs.minmax_current = false;
                return;
            }
            if (vs.minmax_built) { vs.minmax_current = true; }
        };
        g_views.for_each(settle);
        for (slot_t& s : g_slots) { settle(s.state); }
    }

    void fill_globals(const graph::graph_t& g, const frame::view_targets_t& t, gpu::GlobalData& globals)
    {
        globals.dir_light_cascades = 0;
        globals.dir_light_atlas = 0;
        globals.dir_light_shadow_res = 0;
        globals.dir_light_flags &= ~(TAU_DIR_LIGHT_MAPS | TAU_DIR_LIGHT_REGION_MAPS);
        globals.region_dir_lights = 0;
        if (!t.dir_light.atlas.valid()) { return; }
        globals.dir_light_cascades = t.dir_light.cascades;
        globals.dir_light_atlas = graph::sampled_id(g, t.dir_light.atlas);
        globals.dir_light_shadow_res = t.settings->graphics.shadows.dir_light_resolution;
        globals.dir_light_flags |= TAU_DIR_LIGHT_MAPS;
        if (t.dir_light.region_count > 0)
        {
            gpu::RegionDirLight table[TAU_REGIONS_MAX] = {};
            for (u32 i = 0; i < t.dir_light.region_count; i++)
            {
                const frame::view_targets_t::dir_light_t::region_maps_t& m = t.dir_light.regions[i];
                if (!m.atlas.valid()) { continue; }
                table[i] = {m.cascades, graph::sampled_id(g, m.atlas),
                            m.minmax.valid() ? graph::sampled_id(g, m.minmax) : TAU_BINDLESS_NONE};
            }
            // a row per region this frame: shaders index by any region pixel's id, and one skipped (its count read
            // back empty) can still hold pixels
            const u32 rows = std::min<u32>(std::max(t.dir_light.region_count, t.regions.count), TAU_REGIONS_MAX);
            globals.region_dir_lights = upload_frame_data(table, rows * sizeof(gpu::RegionDirLight));
            globals.dir_light_flags |= TAU_DIR_LIGHT_REGION_MAPS;
        }
    }

    void fill_region_globals(const graph::graph_t& g, const frame::view_targets_t& t, u32 region,
                             gpu::GlobalData& globals)
    {
        if (region == 0 || region > t.dir_light.region_count) { return; }
        const frame::view_targets_t::dir_light_t::region_maps_t& m = t.dir_light.regions[region - 1];
        if (!m.atlas.valid()) { return; }
        globals.dir_light_cascades = m.cascades;
        globals.dir_light_atlas = graph::sampled_id(g, m.atlas);
    }

    void write_stats(u32, stats::sink_t& out)
    {
        std::string drawn;
        for (const u64 n : g_stats.drawn) { drawn += fmt::format("{}{}", drawn.empty() ? "" : " / ", n); }
        out.line("dir light cascades: drawn {} times in {} frames", drawn, g_stats.frames);
        if (g_slots.empty()) { return; }
        const auto held = std::ranges::count_if(g_slots, [](const slot_t& s) { return s.owner != 0; });
        out.line("dir light cascades: {} view region set(s) ({:.1f} MB of atlases), {} slot(s) held, {} region(s) "
                 "without pixels left out, {} atlases created since start",
                 g_stats.region_sets, static_cast<f64>(g_stats.region_bytes) / (1024.0 * 1024.0), held, g_stats.skipped,
                 g_stats.atlases_created);
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::view_targets_t::dir_light_t& dir_light)
    {
        if (!dir_light.atlas.valid()) { return; }
        graph::use(g, pass, dir_light.atlas, graph::access_e::SAMPLED);
        if (dir_light.minmax.valid()) { graph::use(g, pass, dir_light.minmax, graph::access_e::SAMPLED); }
        for (u32 i = 0; i < dir_light.region_count; i++)
        {
            const frame::view_targets_t::dir_light_t::region_maps_t& m = dir_light.regions[i];
            if (!m.atlas.valid()) { continue; }
            graph::use(g, pass, m.atlas, graph::access_e::SAMPLED);
            if (m.minmax.valid()) { graph::use(g, pass, m.minmax, graph::access_e::SAMPLED); }
        }
    }
} // namespace tau::renderer::dir_light_shadows
