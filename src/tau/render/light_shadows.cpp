#include "light_shadows.h"

#include "tau/hash.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/geometry_cull.h"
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
#include <span>
#include <utility>
#include <vector>

namespace tau::renderer::light_shadows
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/light_shadows.slang";
        constexpr const char* MINMAX_PATH = "engine://assets/shaders/shadow_minmax.slang";
        constexpr const char* ATLAS_NAME = "LocalShadowAtlas";
        constexpr const char* STATIC_NAME = "LocalShadowStatic";
        constexpr const char* MINMAX_NAME = "LocalShadowMinMax";
        constexpr u32 NONE = TAU_LIGHT_SHADOW_NONE;
        constexpr u32 GROUP_FACES = 6;
        // a light's shadow fades in / out over this (s)
        constexpr f32 FADE_S = 0.2f;
        // the score bonus of a light that holds tiles: a newcomer must be clearly better to take its place
        constexpr f32 KEEP = 1.5f;
        // an instance counts as moving this long after it last moved (s), drawn over the static tiles
        constexpr f32 MOVING_S = 2.0f;
        // a light's faces with plants in the wind render again this often
        constexpr u32 SWAY_UPDATES = 2;

        enum class group_e : u8
        {
            FREE,
            // one point, tube or rect light, a face per cube face
            CUBE,
            // up to 6 spot lights, a face each
            SPOTS,
        };

        struct group_t
        {
            group_e kind = group_e::FREE;
            u32 lights[GROUP_FACES] = {NONE, NONE, NONE, NONE, NONE, NONE};
        };

        struct light_state_t
        {
            u32 group = NONE;
            // a spot's face in its group
            u8 sub = 0;
            // bitmasks of faces: holding a current render; rendered since the light got its tiles (maybe stale);
            // whose static tile is current; whose atlas tile holds its current static casters alone (drawn there
            // while nothing moved, the static tile not)
            u8 done = 0;
            u8 valid = 0;
            u8 statics = 0;
            u8 direct = 0;
            bool selected = false;
            // its sphere touches the view's frustum (lights the view)
            bool candidate = false;
            // the share of its shadow that applies (Light.shadow_fade)
            f32 fade = 0.0f;
            f32 score = 0.0f;
            // frames since all its faces were last current
            u16 pending_age = 0;
            // what its faces were rendered for
            vec4 key = {};
            vec4 key_dir = {};
            u32 key_flags = 0;
        };

        struct instance_state_t
        {
            // seconds it still counts as moving; 0: static, in the static tiles
            f32 moving = 0.0f;
            // a caster as of the last update
            bool alive = false;
            // lo / hi: the box it was baked into the static tiles at
            bool known = false;
            u32 changed = 0;
            vec3 lo = {};
            vec3 hi = {};
            // where it was last seen (drawn into the faces around it)
            vec3 box_lo = {};
            vec3 box_hi = {};
        };

        // what a face of this frame does; nothing moving: no static atlas (DIRECT, COPY), else every face starts from
        // its static tile (STATIC, COPY, PROMOTE) with the moving casters over it
        enum class work_e : u8
        {
            // the static casters straight into the atlas
            DIRECT,
            // the static casters into the static atlas, then copied over
            STATIC,
            // the static tile copied over
            COPY,
            // the atlas tile (its static casters alone) copied into the static atlas first
            PROMOTE,
        };

        struct work_t
        {
            u32 light = 0;
            u32 face = 0;
            u32 tile = 0;
            work_e kind = work_e::DIRECT;

            bool static_casters() const { return kind == work_e::DIRECT || kind == work_e::STATIC; }
        };

        // a light's faces as before this frame's schedule: restored when the frame's passes did not run
        struct undo_t
        {
            u32 slot = 0;
            u8 done = 0;
            u8 valid = 0;
            u8 statics = 0;
            u8 direct = 0;
            f32 fade = 0.0f;
            u16 pending_age = 0;
        };

        struct layer_t
        {
            std::vector<u32> pairs;
            u32 meshlets[TAU_CULL_BUCKETS] = {};
            u64 batches = 0;

            void clear()
            {
                pairs.clear();
                std::fill(std::begin(meshlets), std::end(meshlets), 0u);
                batches = 0;
            }
        };

        struct state_t
        {
            bool active = false;
            // what the atlas holds
            u64 generation = 0;
            u32 res = 0;
            u32 tile = 0;
            u32 tiles_x = 0;
            u32 groups = 0;
            f32 scale = 1.0f;
            std::vector<group_t> group;
            std::vector<light_state_t> lights;
            std::vector<instance_state_t> instances;
            // the selected lights by score, this frame
            std::vector<u32> order;
            std::vector<u32> selected;
            std::vector<u32> moving;
            u32 cursor = 0;
            u32 updates = 0;
            // the static atlas holds tiles (made only once something moved)
            bool static_used = false;

            // this frame's faces and their casters
            std::vector<work_t> work;
            // build_pairs: the casters around a light
            std::vector<u32> near;
            std::vector<gpu::LightFace> faces;
            layer_t statics;
            layer_t dynamics;
            std::vector<VkClearRect> clears;
            std::vector<VkImageCopy> copies;
            std::vector<u32> blocks;
            std::vector<undo_t> undo;
            u32 cursor_before = 0;
            // build added this frame's passes, [first_pass, end_pass)
            bool built = false;
            u32 first_pass = 0;
            u32 end_pass = 0;
            bool instance_limit_reported = false;
            // shadowed lights with an untested share (Light.shadow_fade < 1) as published: anywhere, around the view
            u32 untested = 0;
            u32 untested_view = 0;
            // lights that cast, published without the atlas
            u32 unmapped = 0;

            stats_t stats;
        };
        state_t g_state;
        // measure::start: the next update resets
        bool g_restart = false;

        pipelines::pipeline_h g_opaque;
        pipelines::family_h g_masked;
        pipelines::pipeline_h g_clipped;
        pipelines::pipeline_h g_minmax;
        pipelines::pipeline_h g_view;

        bool is_spot(const gpu::Light& l) { return (l.flags & TAU_LIGHT_SPOT) != 0u; }

        bool sphere_box(const vec3& c, f32 r, const vec3& lo, const vec3& hi)
        {
            const vec3 q = {std::clamp(c.x, lo.x, hi.x) - c.x, std::clamp(c.y, lo.y, hi.y) - c.y,
                            std::clamp(c.z, lo.z, hi.z) - c.z};
            return dot(q, q) <= r * r;
        }

        // the faces a light renders: a spot 1, a point or tube 6, a rect the cube faces whose frustum reaches its
        // emitting side (the cube sits at its centre on its plane: an axis-aligned rect needs 5)
        u8 face_mask(const gpu::Light& l)
        {
            if (is_spot(l)) { return 1u; }
            if ((l.flags & TAU_LIGHT_RECT) == 0u) { return 63u; }
            const vec3 n = l.direction;
            const vec3 a = {std::abs(n.x), std::abs(n.y), std::abs(n.z)};
            u8 m = 0;
            for (u32 face = 0; face < GROUP_FACES; face++)
            {
                vec3 fwd = {};
                fwd[face >> 1] = (face & 1u) != 0u ? -1.0f : 1.0f;
                // the frustum's corners fwd +- right +- up (a margin for the filter border): its furthest reach along n
                const f32 lo = a.x + a.y + a.z - a[face >> 1];
                if (dot(fwd, n) + 1.1f * lo > 1e-4f) { m |= static_cast<u8>(1u << face); }
            }
            return m;
        }

        // tau_shadow.slang's light_face_basis / light_face_scale
        void face_basis(const gpu::Light& l, u32 face, vec3& fwd, vec3& right, vec3& up)
        {
            if (is_spot(l)) { fwd = l.direction; }
            else
            {
                fwd = {};
                fwd[face >> 1] = (face & 1u) != 0u ? -1.0f : 1.0f;
            }
            const vec3 ref =
                std::abs(fwd.y) < TAU_LIGHT_FACE_REF_LIMIT ? vec3{0.0f, 1.0f, 0.0f} : vec3{1.0f, 0.0f, 0.0f};
            right = normalize(cross(ref, fwd));
            up = cross(fwd, right);
        }

        f32 face_scale(const gpu::Light& l, f32 scale)
        {
            if (!is_spot(l)) { return scale; }
            const f32 c = -l.spot_offset / l.spot_scale;
            const f32 t = std::sqrt(std::max(1.0f - c * c, 0.0f)) / std::max(c, TAU_LIGHT_FACE_COS_MIN);
            return std::min(t, TAU_LIGHT_FACE_TAN_MAX) * scale;
        }

        // first tile: the cube's, or the spot's own
        u32 first_tile(const light_state_t& ls)
        {
            if (ls.group == NONE) { return NONE; }
            const bool spots = g_state.group[ls.group].kind == group_e::SPOTS;
            return ls.group * GROUP_FACES + (spots ? ls.sub : 0u);
        }

        void release_group(u32 slot)
        {
            light_state_t& ls = g_state.lights[slot];
            if (ls.group == NONE) { return; }
            group_t& gr = g_state.group[ls.group];
            for (u32& l : gr.lights)
            {
                if (l == slot) { l = NONE; }
            }
            if (std::all_of(std::begin(gr.lights), std::end(gr.lights), [](u32 l) { return l == NONE; }))
            {
                gr.kind = group_e::FREE;
            }
            ls.group = NONE;
            ls.fade = 0.0f;
        }

        // a free group (or a spot's place in one); false: the atlas is full
        bool assign_group(u32 slot, bool spot)
        {
            u32 found = NONE;
            u32 sub = 0;
            if (spot)
            {
                for (u32 gi = 0; gi < g_state.groups && found == NONE; gi++)
                {
                    const group_t& gr = g_state.group[gi];
                    if (gr.kind != group_e::SPOTS) { continue; }
                    for (u32 k = 0; k < GROUP_FACES; k++)
                    {
                        if (gr.lights[k] != NONE) { continue; }
                        found = gi;
                        sub = k;
                        break;
                    }
                }
            }
            for (u32 gi = 0; gi < g_state.groups && found == NONE; gi++)
            {
                if (g_state.group[gi].kind == group_e::FREE) { found = gi; }
            }
            if (found == NONE) { return false; }
            group_t& gr = g_state.group[found];
            gr.kind = spot ? group_e::SPOTS : group_e::CUBE;
            gr.lights[sub] = slot;
            light_state_t& ls = g_state.lights[slot];
            ls.group = found;
            ls.sub = static_cast<u8>(sub);
            ls.done = 0;
            ls.valid = 0;
            ls.statics = 0;
            ls.direct = 0;
            return true;
        }

        using rows_t = table::locked_t<table::table_t>;

        bool caster(const rows_t& instances, u32 slot, const gpu::CullRecord*& rec)
        {
            rec = instances.row<gpu::CullRecord>(2, slot);
            const gpu::Instance* inst = instances.row<gpu::Instance>(0, slot);
            return rec->bucket != TAU_CULL_BUCKET_NONE && rec->meshlets > 0 &&
                   (inst->flags & TAU_INSTANCE_NO_SHADOW) == 0u;
        }

        // the atlas holds nothing (a new one, another scene or layout): every light starts over, every instance is
        // baked where it stands
        void reset(render_scene_t& s, u32 res, u32 tile)
        {
            state_t& st = g_state;
            st.generation = s.generation;
            st.res = res;
            st.tile = tile;
            st.tiles_x = res / tile;
            st.groups = st.tiles_x * st.tiles_x / GROUP_FACES;
            st.scale = static_cast<f32>(tile) / static_cast<f32>(tile - 2 * TAU_LIGHT_SHADOW_BORDER);
            st.group.assign(st.groups, group_t{});
            st.lights.assign(st.lights.size(), light_state_t{});
            st.cursor = 0;
            st.updates = 0;
            st.static_used = false;
            st.moving.clear();
            st.stats.pending_max = 0;

            const rows_t instances = table::lock(s.instances);
            st.instances.assign(instances.slots(), instance_state_t{});
            for (u32 slot = 0; slot < instances.slots(); slot++)
            {
                const gpu::CullRecord* rec;
                instance_state_t& is = st.instances[slot];
                is.alive = caster(instances, slot, rec);
                is.known = is.alive;
                is.lo = is.box_lo = rec->aabb_min;
                is.hi = is.box_hi = rec->aabb_max;
            }
        }

        void invalidate(const vec3& lo, const vec3& hi, bool statics, const rows_t& lights)
        {
            for (const u32 slot : g_state.selected)
            {
                const gpu::Light& l = *lights.row<gpu::Light>(0, slot);
                if (!sphere_box(l.position, l.range, lo, hi)) { continue; }
                light_state_t& ls = g_state.lights[slot];
                ls.done = 0;
                if (statics)
                {
                    ls.statics = 0;
                    ls.direct = 0;
                }
            }
        }

        // the pyramid of one of the light's faces: its sides' normals, inwards
        struct face_sides_t
        {
            vec3 apex;
            vec3 sides[4];
        };

        face_sides_t face_sides(const gpu::Light& l, u32 face, f32 scale)
        {
            vec3 fwd, right, up;
            face_basis(l, face, fwd, right, up);
            const vec3 ahead = fwd * face_scale(l, scale);
            return {
                l.position, {ahead - right, ahead + right, ahead - up, ahead + up}
            };
        }

        bool box_in_face(const face_sides_t& f, const vec3& lo, const vec3& hi)
        {
            const vec3 c = (lo + hi) * 0.5f - f.apex;
            const vec3 e = (hi - lo) * 0.5f;
            for (const vec3& m : f.sides)
            {
                if (dot(m, c) + std::abs(m.x) * e.x + std::abs(m.y) * e.y + std::abs(m.z) * e.z < 0.0f)
                {
                    return false;
                }
            }
            return true;
        }

        // plants in the wind near the view move all the time: drawn over the static tiles, the faces that hold one
        // again every SWAY_UPDATES-th update, the lights by turns
        void track_plants(const render_scene_t& s, const rows_t& lights)
        {
            state_t& st = g_state;
            const u32 stamp = st.updates;
            for (const u32 slot : s.sways.swinging)
            {
                if (slot >= st.instances.size() || !st.instances[slot].alive) { continue; }
                instance_state_t& is = st.instances[slot];
                if (is.moving <= 0.0f)
                {
                    if (is.known) { invalidate(is.lo, is.hi, true, lights); }
                    is.known = false;
                    st.moving.push_back(slot);
                }
                is.moving = MOVING_S;
                is.changed = stamp;
            }
            if (s.sways.swinging.empty()) { return; }
            for (const u32 slot : st.selected)
            {
                light_state_t& ls = st.lights[slot];
                if (ls.done == 0 || (stamp + slot) % SWAY_UPDATES != 0) { continue; }
                const gpu::Light& l = *lights.row<gpu::Light>(0, slot);
                for (u32 face = 0; face < GROUP_FACES; face++)
                {
                    const u8 bit = static_cast<u8>(1u << face);
                    if ((ls.done & bit) == 0) { continue; }
                    const face_sides_t sides = face_sides(l, face, st.scale);
                    for (const u32 caster : s.sways.swinging)
                    {
                        if (caster >= st.instances.size() || !st.instances[caster].alive) { continue; }
                        const instance_state_t& is = st.instances[caster];
                        if (sphere_box(l.position, l.range, is.box_lo, is.box_hi) &&
                            box_in_face(sides, is.box_lo, is.box_hi))
                        {
                            ls.done = static_cast<u8>(ls.done & ~bit);
                            break;
                        }
                    }
                }
            }
        }

        // the casters that came, went or moved since the last update (rescanned: this frame's are in already); moving
        // ones settle after MOVING_S
        void track_instances(render_scene_t& s, const rows_t& lights, f32 dt, bool rescanned)
        {
            state_t& st = g_state;
            const rows_t instances = table::lock(s.instances);
            if (st.instances.size() < instances.slots()) { st.instances.resize(instances.slots()); }
            const u32 stamp = st.updates;
            for (const render_scene_t::caster_change_t& change : s.caster_changes)
            {
                if (rescanned) { break; }
                const u32 slot = change.slot;
                if (slot >= st.instances.size()) { continue; }
                instance_state_t& is = st.instances[slot];
                // a slot listed twice: moved wins
                const bool again = is.changed == stamp;
                if (again && !change.moved) { continue; }
                is.changed = stamp;
                const gpu::CullRecord* rec;
                const bool alive = caster(instances, slot, rec);
                if (!is.alive && alive)
                {
                    // came: baked where it appears
                    is.alive = true;
                    is.known = true;
                    is.moving = 0.0f;
                    is.lo = is.box_lo = rec->aabb_min;
                    is.hi = is.box_hi = rec->aabb_max;
                    invalidate(is.lo, is.hi, true, lights);
                }
                else if (is.alive && !alive)
                {
                    if (is.known) { invalidate(is.lo, is.hi, true, lights); }
                    if (is.moving > 0.0f) { invalidate(is.box_lo, is.box_hi, false, lights); }
                    is.alive = false;
                    is.known = false;
                    is.moving = 0.0f;
                }
                else if (alive && !change.moved)
                {
                    // re-materialed or its mask changed where it stands: the static tiles around it again
                    if (is.moving <= 0.0f) { invalidate(is.box_lo, is.box_hi, true, lights); }
                    else
                    {
                        invalidate(is.box_lo, is.box_hi, false, lights);
                    }
                }
                else if (alive && !(again && is.moving == MOVING_S))
                {
                    // starts moving: out of the static tiles it was baked into, drawn over them from now on; the faces
                    // where it was and where it is now render again
                    if (is.moving <= 0.0f)
                    {
                        if (is.known) { invalidate(is.lo, is.hi, true, lights); }
                        st.moving.push_back(slot);
                    }
                    is.known = false;
                    is.moving = MOVING_S;
                    invalidate(is.box_lo, is.box_hi, false, lights);
                    is.box_lo = rec->aabb_min;
                    is.box_hi = rec->aabb_max;
                    invalidate(is.box_lo, is.box_hi, false, lights);
                }
            }
            track_plants(s, lights);
            // came to rest: baked into the static tiles around it
            std::erase_if(st.moving,
                          [&](u32 slot)
                          {
                              instance_state_t& is = st.instances[slot];
                              if (is.moving <= 0.0f) { return true; }
                              if (is.changed == stamp) { return false; }
                              is.moving -= dt;
                              if (is.moving > 0.0f) { return false; }
                              is.moving = 0.0f;
                              if (is.alive)
                              {
                                  is.known = true;
                                  is.lo = is.box_lo;
                                  is.hi = is.box_hi;
                                  invalidate(is.lo, is.hi, true, lights);
                              }
                              return true;
                          });
        }

        // the lights around the view by score keep or get tiles; dropped ones fade out first
        void select(const rows_t& lights, const frame::render_view_t& view, f32 dt)
        {
            state_t& st = g_state;
            const auto light = [&](u32 slot) -> const gpu::Light& { return *lights.row<gpu::Light>(0, slot); };

            // a light's sphere must touch the view's frustum, or a region's far side through its surface (its camera
            // the view's carried across)
            const std::array<vec4, 5> planes = open_frustum_planes(view.view_proj);
            const std::span<const regions::region_t> far_sides = regions::list();

            st.order.clear();
            for (u32 slot = 0; slot < lights.slots(); slot++)
            {
                light_state_t& ls = st.lights[slot];
                ls.selected = false;
                ls.candidate = false;
                const gpu::Light& l = light(slot);
                if (l.range <= 0.0f || (l.flags & TAU_LIGHT_NO_SHADOW) != 0u) { continue; }
                // the nearest camera whose view the sphere touches
                f32 dist =
                    sphere_in_planes(planes, l.position, l.range) ? length(l.position - view.position) : INFINITY;
                for (const regions::region_t& r : far_sides)
                {
                    if (sphere_in_planes(r.planes, l.position, l.range))
                    {
                        dist = std::min(dist, length(l.position - r.view.position));
                    }
                }
                if (dist == INFINITY) { continue; }
                // brightness x (range / distance to the camera)^2: the lights whose sphere holds a camera light what
                // is around it, nearest first
                // at its average: one that flickers keeps its place
                const f32 lum = dot(lights.row<gpu::Light>(2, slot)->color, vec3{0.2126f, 0.7152f, 0.0722f});
                dist = std::max(dist, 0.5f);
                ls.score = lum * l.range * l.range / (dist * dist);
                if (ls.group != NONE) { ls.score *= KEEP; }
                ls.candidate = true;
                st.order.push_back(slot);
            }
            std::sort(st.order.begin(), st.order.end(),
                      [&](u32 a, u32 b)
                      {
                          const f32 sa = st.lights[a].score;
                          const f32 sb = st.lights[b].score;
                          return sa != sb ? sa > sb : a < b;
                      });
            st.stats.candidates = static_cast<u32>(st.order.size());

            // the best that fit: a cube light a group, a spot a sixth of one
            st.selected.clear();
            u32 cubes = 0;
            u32 spots = 0;
            for (const u32 slot : st.order)
            {
                const bool spot = is_spot(light(slot));
                const u32 c = cubes + (spot ? 0u : 1u);
                const u32 sp = spots + (spot ? 1u : 0u);
                if (c + (sp + GROUP_FACES - 1) / GROUP_FACES > st.groups) { continue; }
                cubes = c;
                spots = sp;
                st.lights[slot].selected = true;
                st.selected.push_back(slot);
            }

            // a dropped light keeps its tiles while its shadow fades out, then frees them; so does one that left
            const f32 step = dt / FADE_S;
            for (u32 gi = 0; gi < st.groups; gi++)
            {
                group_t& gr = st.group[gi];
                for (const u32 slot : gr.lights)
                {
                    if (slot == NONE) { continue; }
                    light_state_t& ls = st.lights[slot];
                    const gpu::Light* l = slot < lights.slots() ? &light(slot) : nullptr;
                    const bool gone = !l || l->range <= 0.0f || (l->flags & TAU_LIGHT_NO_SHADOW) != 0u ||
                                      is_spot(*l) != (gr.kind == group_e::SPOTS);
                    if (!gone && !ls.selected && ls.fade > 0.0f)
                    {
                        ls.fade = std::max(ls.fade - step, 0.0f);
                        continue;
                    }
                    if (gone || !ls.selected) { release_group(slot); }
                }
            }
            for (const u32 slot : st.selected)
            {
                if (st.lights[slot].group == NONE) { assign_group(slot, is_spot(light(slot))); }
            }

            // a light that moved or changed shape renders its faces again
            for (const u32 slot : st.selected)
            {
                const gpu::Light& l = light(slot);
                light_state_t& ls = st.lights[slot];
                const vec4 key = {l.position, l.range};
                const vec4 key_dir = {l.direction, is_spot(l) ? -l.spot_offset / l.spot_scale : 0.0f};
                const u32 key_flags = l.flags & (TAU_LIGHT_SPOT | TAU_LIGHT_AREA);
                const auto same = [](const vec4& a, const vec4& b)
                { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; };
                if (!same(key, ls.key) || !same(key_dir, ls.key_dir) || key_flags != ls.key_flags)
                {
                    ls.key = key;
                    ls.key_dir = key_dir;
                    ls.key_flags = key_flags;
                    ls.done = 0;
                    ls.statics = 0;
                    ls.direct = 0;
                }
            }
        }

        // this frame's faces: first the ones never rendered since their light got its tiles, best lights first; then
        // stale ones round-robin from where the last frame stopped, so with every light moving each is refreshed in
        // turn
        void schedule(const rows_t& lights, u32 budget, f32 dt)
        {
            state_t& st = g_state;
            const auto light = [&](u32 slot) -> const gpu::Light& { return *lights.row<gpu::Light>(0, slot); };
            const u32 n = static_cast<u32>(st.selected.size());
            const bool movers = !st.moving.empty();
            st.work.clear();
            st.cursor_before = st.cursor;
            const u32 start = n > 0 ? st.cursor % n : 0;
            for (u32 pass = 0; pass < 2; pass++)
            {
                for (u32 j = 0; j < n && st.work.size() < budget; j++)
                {
                    const u32 k = pass == 0 ? j : (start + j) % n;
                    const u32 slot = st.selected[k];
                    light_state_t& ls = st.lights[slot];
                    if (ls.group == NONE) { continue; }
                    const u8 full = face_mask(light(slot));
                    u8 todo = static_cast<u8>(full & (pass == 0 ? ~ls.valid : ~ls.done));
                    if (todo != 0)
                    {
                        st.undo.push_back({slot, ls.done, ls.valid, ls.statics, ls.direct, ls.fade, ls.pending_age});
                    }
                    for (u32 face = 0; face < GROUP_FACES && st.work.size() < budget; face++)
                    {
                        const u8 bit = static_cast<u8>(1u << face);
                        if ((todo & bit) == 0) { continue; }
                        const bool have_static = (ls.statics & bit) != 0;
                        const bool have_direct = (ls.direct & bit) != 0;
                        todo = static_cast<u8>(todo & ~bit);
                        ls.done |= bit;
                        ls.valid |= bit;
                        work_e kind;
                        if (!movers)
                        {
                            // the atlas tile already holds the static casters alone
                            if (have_direct) { continue; }
                            kind = have_static ? work_e::COPY : work_e::DIRECT;
                            if (kind == work_e::DIRECT) { ls.direct |= bit; }
                        }
                        else
                        {
                            kind = have_static ? work_e::COPY : have_direct ? work_e::PROMOTE : work_e::STATIC;
                            st.static_used = true;
                            ls.statics |= bit;
                            ls.direct = static_cast<u8>(ls.direct & ~bit);
                        }
                        st.work.push_back({slot, face, first_tile(ls) + face, kind});
                    }
                    if (pass == 1) { st.cursor = todo != 0 ? k : (k + 1) % n; }
                }
            }

            // rendered lights fade in
            const f32 step = dt / FADE_S;
            st.stats.pending = 0;
            st.stats.shadowed = 0;
            for (const u32 slot : st.selected)
            {
                light_state_t& ls = st.lights[slot];
                if (ls.group == NONE) { continue; }
                const u8 full = face_mask(light(slot));
                const bool current = (ls.done & full) == full;
                ls.pending_age = current ? 0 : static_cast<u16>(std::min<u32>(ls.pending_age + 1u, 65535u));
                st.stats.pending = std::max<u32>(st.stats.pending, ls.pending_age);
                if ((ls.valid & full) != full) { continue; }
                st.stats.shadowed++;
                ls.fade = std::min(ls.fade + step, 1.0f);
            }
            if (++st.updates > 240) { st.stats.pending_max = std::max(st.stats.pending_max, st.stats.pending); }
        }

        // Light.shadow_tile / shadow_fade: the first tile once every face was rendered, else none with fade 0
        // (untested: a ray or the tested lights' ratio); without the atlas none with fade 1 (a ray)
        void publish(render_scene_t& s, bool active)
        {
            state_t& st = g_state;
            st.untested = 0;
            st.untested_view = 0;
            st.unmapped = 0;
            const rows_t lights = table::lock(s.lights);
            for (u32 slot = 0; slot < lights.slots(); slot++)
            {
                gpu::Light* l = lights.row<gpu::Light>(0, slot);
                if (l->range <= 0.0f || (l->flags & TAU_LIGHT_NO_SHADOW) != 0u) { continue; }
                u32 tile = NONE;
                f32 fade = 1.0f;
                if (active)
                {
                    const light_state_t& ls = st.lights[slot];
                    const u8 full = face_mask(*l);
                    fade = 0.0f;
                    if (ls.group != NONE && (ls.valid & full) == full)
                    {
                        tile = first_tile(ls);
                        fade = ls.fade;
                    }
                    if (fade < 1.0f)
                    {
                        st.untested++;
                        if (ls.candidate) { st.untested_view++; }
                    }
                }
                else
                {
                    st.unmapped++;
                }
                if (l->shadow_tile == tile && l->shadow_fade == fade) { continue; }
                gpu::Light* steady = lights.row<gpu::Light>(2, slot);
                l->shadow_tile = steady->shadow_tile = tile;
                l->shadow_fade = steady->shadow_fade = fade;
                lights.mark_dirty(slot, true);
            }
        }

        // the casters of this frame's faces: the static ones of faces whose static tile renders, the moving ones of
        // every face (drawn over the copied static tile); in the light's range and the face's pyramid
        void build_pairs(render_scene_t& s)
        {
            ZoneScopedN("Light shadow casters");
            state_t& st = g_state;
            st.faces.clear();
            st.statics.clear();
            st.dynamics.clear();
            if (st.work.empty()) { return; }
            if (s.instances.slots > TAU_LIGHT_FACE_INSTANCE_MASK + 1u)
            {
                if (!std::exchange(st.instance_limit_reported, true))
                {
                    TAU_LOG_ERROR("RENDERER", "{} instance slots: local light shadows name at most {}",
                                  s.instances.slots, TAU_LIGHT_FACE_INSTANCE_MASK + 1u);
                }
                st.work.clear();
                return;
            }
            const rows_t lights = table::lock(s.lights);
            const rows_t instances = table::lock(s.instances);
            std::vector<u32>& near = st.near;
            u32 near_light = NONE;
            bool near_statics = false;
            for (u32 fi = 0; fi < st.work.size(); fi++)
            {
                const work_t& w = st.work[fi];
                st.faces.push_back({w.light, w.face, w.tile, 0});
                const gpu::Light& l = *lights.row<gpu::Light>(0, w.light);
                // the light's casters once per light (its faces are usually next to each other)
                if (w.light != near_light || (w.static_casters() && !near_statics))
                {
                    near.clear();
                    near_light = w.light;
                    near_statics = false;
                    for (u32 k = fi; k < st.work.size(); k++)
                    {
                        if (st.work[k].light == w.light && st.work[k].static_casters()) { near_statics = true; }
                    }
                    const auto add = [&](u32 slot)
                    {
                        const instance_state_t& is = st.instances[slot];
                        if (is.alive && sphere_box(l.position, l.range, is.box_lo, is.box_hi)) { near.push_back(slot); }
                    };
                    if (near_statics)
                    {
                        for (u32 slot = 0; slot < st.instances.size(); slot++) { add(slot); }
                    }
                    else
                    {
                        for (const u32 slot : st.moving) { add(slot); }
                    }
                }
                const face_sides_t sides = face_sides(l, w.face, st.scale);
                for (const u32 slot : near)
                {
                    const instance_state_t& is = st.instances[slot];
                    const bool moving = is.moving > 0.0f;
                    if (!moving && !w.static_casters()) { continue; }
                    if (!box_in_face(sides, is.box_lo, is.box_hi)) { continue; }
                    const gpu::CullRecord& rec = *instances.row<gpu::CullRecord>(2, slot);
                    layer_t& layer = moving ? st.dynamics : st.statics;
                    layer.pairs.push_back(slot | fi << TAU_LIGHT_FACE_SHIFT);
                    layer.meshlets[rec.bucket] += rec.meshlets;
                    layer.batches += (rec.meshlets + TAU_CULL_BATCH - 1) / TAU_CULL_BATCH;
                }
            }
        }

        struct draw_pass_t
        {
            graph::buffer_h counters;
            graph::buffer_h clusters;
            graph::buffer_h lights;
            graph::buffer_h clips;
            VkDeviceAddress buckets = 0;
            VkDeviceAddress faces = 0;
            u32 capacity[TAU_CULL_BUCKETS] = {};
            u32 mesh_groups_x = 0;
            u32 res = 0;
            u32 view_hash = 0;
            // the static layer clears its faces first
            bool clear = false;
            bool draw = false;
        };

        // regions [first, first + count) of state_t::copies
        struct copy_pass_t
        {
            graph::image_h from;
            graph::image_h to;
            u32 first = 0;
            u32 count = 0;
        };

        struct minmax_pass_t
        {
            graph::image_h atlas;
            graph::image_h minmax;
            VkDeviceAddress blocks = 0;
            u32 count = 0;
            u32 view_hash = 0;
        };

        struct view_pass_t
        {
            graph::image_h color;
            graph::image_h atlas;
            VkDeviceAddress states = 0;
            u32 tiles = 0;
            u32 view_hash = 0;
        };

        void record_draw(const graph::record_ctx_t& rc, const void* data)
        {
            const draw_pass_t& d = *static_cast<const draw_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const VkViewport vp = {0.0f, 0.0f, static_cast<f32>(d.res), static_cast<f32>(d.res), 0.0f, 1.0f};
            const VkRect2D scissor = {
                {0,     0    },
                {d.res, d.res}
            };
            vkCmdSetViewport(rc.cmd, 0, 1, &vp);
            vkCmdSetScissor(rc.cmd, 0, 1, &scissor);
            if (d.clear && !g_state.clears.empty())
            {
                const VkClearAttachment clear = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, {.depthStencil = {1.0f, 0}}};
                vkCmdClearAttachments(rc.cmd, 1, &clear, static_cast<u32>(g_state.clears.size()),
                                      g_state.clears.data());
            }
            if (!d.draw) { return; }

            const u32 globals = frame::view_globals_offset(d.view_hash);
            const gpu::LightShadowDrawParams params = {
                .clusters = graph::address(g, d.clusters),
                .counters = graph::address(g, d.counters),
                .buckets = d.buckets,
                .faces = d.faces,
                .lights = graph::address(g, d.lights),
                .mesh_groups_x = d.mesh_groups_x,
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

        void record_copy(const graph::record_ctx_t& rc, const void* data)
        {
            const copy_pass_t& c = *static_cast<const copy_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            vkCmdCopyImage(rc.cmd, graph::image(g, c.from), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, graph::image(g, c.to),
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, c.count, g_state.copies.data() + c.first);
        }

        void record_minmax(const graph::record_ctx_t& rc, const void* data)
        {
            const minmax_pass_t& m = *static_cast<const minmax_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::ShadowMinMaxParams p = {
                .blocks = m.blocks,
                .inv_atlas = {1.0f / static_cast<f32>(graph::extent(g, m.atlas).width),
                              1.0f / static_cast<f32>(graph::extent(g, m.atlas).height)},
                .block_count = m.count,
                .atlas = graph::sampled_id(g, m.atlas),
                .first_level = TAU_LIGHT_SHADOW_MINMAX_LEVEL,
                .levels = TAU_LIGHT_SHADOW_MINMAX_LEVEL + 1u,
            };
            p.out[0] = graph::storage_id(g, m.minmax);
            if (!pipelines::bind(rc, g_minmax, frame::view_globals_offset(m.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, m.count, 1, 1);
        }

        void record_view(const graph::record_ctx_t& rc, const void* data)
        {
            const view_pass_t& v = *static_cast<const view_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const gpu::LocalShadowViewParams p = {
                .states = v.states,
                .color = graph::storage_id(g, v.color),
                .tiles = v.tiles,
            };
            if (!pipelines::bind(rc, g_view, frame::view_globals_offset(v.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, v.color);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        // one layer's cull and draw into target; clear: the static layer clears its faces first
        void draw_layer(graph::graph_t& g, const render_scene_t& s, const view_settings_t& set, const layer_t& layer,
                        graph::image_h target, const char* name, u32 view_hash, VkDeviceAddress faces, bool clear)
        {
            using graph::access_e;
            geometry_cull::faces_t f;
            f.pairs = layer.pairs.empty() ? 0 : upload_frame_data(layer.pairs.data(), layer.pairs.size() * 4);
            f.pair_count = static_cast<u32>(layer.pairs.size());
            f.faces = faces;
            f.lights = scene::lights(s);
            std::copy(std::begin(layer.meshlets), std::end(layer.meshlets), f.meshlets);
            f.batches = layer.batches;
            geometry_cull::view_t cv;
            const bool any = geometry_cull::begin_faces(g, s, set, view_hash, f, cv);
            if (!any && !clear) { return; }
            if (any) { geometry_cull::cull_faces(g, cv); }

            draw_pass_t d;
            d.res = g_state.res;
            d.view_hash = view_hash;
            d.clear = clear;
            d.draw = any;
            if (any)
            {
                d.counters = cv.counters;
                d.clusters = cv.clusters;
                d.lights = cv.lights;
                d.clips = cv.clips;
                d.buckets = cv.buckets;
                d.faces = faces;
                std::copy(std::begin(cv.bucket_capacity), std::end(cv.bucket_capacity), d.capacity);
                d.mesh_groups_x = cv.mesh_groups_x;
            }
            const graph::pass_h pass = graph::add_pass(g, name, &record_draw, d);
            graph::use(g, pass, target, access_e::DEPTH_WRITE, graph::load_e::LOAD);
            if (!any) { return; }
            graph::use(g, pass, cv.counters, access_e::INDIRECT);
            graph::use(g, pass, cv.counters, access_e::STORAGE_READ);
            graph::use(g, pass, cv.clusters, access_e::STORAGE_READ);
            graph::use(g, pass, cv.instances, access_e::STORAGE_READ);
            graph::use(g, pass, cv.parts, access_e::STORAGE_READ);
            graph::use(g, pass, cv.materials, access_e::STORAGE_READ);
            graph::use(g, pass, cv.lights, access_e::STORAGE_READ);
            graph::use(g, pass, cv.clips, access_e::STORAGE_READ);
        }

        // per tile, for the debug view
        std::vector<u32> tile_states(const render_scene_t& s)
        {
            const state_t& st = g_state;
            std::vector<u32> out(size_t(st.tiles_x) * st.tiles_x, TAU_LOCAL_TILE_FREE);
            const auto lights = table::lock(s.lights);
            for (u32 gi = 0; gi < st.groups; gi++)
            {
                for (const u32 slot : st.group[gi].lights)
                {
                    if (slot == NONE || slot >= lights.slots()) { continue; }
                    const light_state_t& ls = st.lights[slot];
                    const u8 full = face_mask(*lights.row<gpu::Light>(0, slot));
                    const bool current = (ls.done & full) == full && (ls.valid & full) == full;
                    for (u32 face = 0; face < GROUP_FACES; face++)
                    {
                        if ((full & (1u << face)) == 0) { continue; }
                        u32 state = current ? TAU_LOCAL_TILE_CURRENT : TAU_LOCAL_TILE_PENDING;
                        if (current && ls.fade < 1.0f) { state = TAU_LOCAL_TILE_FADING; }
                        out[first_tile(ls) + face] = state;
                    }
                }
            }
            for (const work_t& w : st.work) { out[w.tile] = TAU_LOCAL_TILE_DRAWN; }
            return out;
        }
    } // namespace

    void init()
    {
        g_opaque = pipelines::find(SHADER_PATH, "ms_light_shadow");
        g_masked = pipelines::find_family(SHADER_PATH, "fs_light_shadow_masked");
        g_clipped = pipelines::find(SHADER_PATH, "fs_light_shadow_clipped");
        g_view = pipelines::find(SHADER_PATH, "cs_local_shadow_view");
        g_minmax = pipelines::find(MINMAX_PATH, "cs_shadow_minmax");
        g_state = {};
    }

    void shutdown()
    {
        g_opaque = {};
        g_masked = {};
        g_clipped = {};
        g_view = {};
        g_minmax = {};
        g_state = {};
        g_restart = false;
    }

    void restart() { g_restart = true; }

    void update(graph::graph_t& g, render_scene_t& s, const view_settings_t& set,
                const frame::lighting_inputs_t& lighting, const frame::render_view_t* view, f32 dt)
    {
        ZoneScopedN("Light shadows");
        state_t& st = g_state;
        st.work.clear();
        st.faces.clear();
        st.undo.clear();
        st.built = false;
        bool active = set.graphics.shadows.local_maps && lighting.local_lights && view != nullptr;
        if (active)
        {
            // any light that may cast
            const rows_t lights = table::lock(s.lights);
            active = false;
            for (u32 slot = 0; slot < lights.slots() && !active; slot++)
            {
                const gpu::Light& l = *lights.row<gpu::Light>(0, slot);
                active = l.range > 0.0f && (l.flags & TAU_LIGHT_NO_SHADOW) == 0u;
            }
        }
        if (!active)
        {
            if (st.active) { st.group.clear(); }
            st.active = false;
            st.stats = {};
            publish(s, false);
            return;
        }

        // a face of 256, 128 or 64 texels, the atlas a multiple of it (settings::sanitize)
        const u32 tile = set.graphics.shadows.local_tile;
        const u32 res = set.graphics.shadows.local_resolution;
        const bool rescan = g_restart || !st.active || st.generation != s.generation || st.res != res ||
                            st.tile != tile || !graph::persistent_alive(g, ATLAS_NAME) ||
                            !graph::persistent_alive(g, MINMAX_NAME) ||
                            (st.static_used && !graph::persistent_alive(g, STATIC_NAME));
        g_restart = false;
        if (rescan) { reset(s, res, tile); }
        st.active = true;
        if (st.lights.size() < s.lights.slots) { st.lights.resize(s.lights.slots); }

        {
            const rows_t lights = table::lock(s.lights);
            select(lights, *view, dt);
        }
        {
            const rows_t lights = table::lock(s.lights);
            track_instances(s, lights, dt, rescan);
        }
        {
            const rows_t lights = table::lock(s.lights);
            schedule(lights, set.graphics.shadows.local_face_budget, dt);
        }
        publish(s, true);
        build_pairs(s);

        st.stats.valid = true;
        st.stats.untested = st.untested_view;
        st.stats.untested_world = st.untested;
        st.stats.groups = st.groups;
        st.stats.faces = static_cast<u32>(st.work.size());
        st.stats.moving = static_cast<u32>(st.moving.size());
    }

    void build(graph::graph_t& g, frame::world_targets_t& w, const render_scene_t* scene)
    {
        const u32 view_hash = w.main_view;
        using graph::access_e;
        w.local_shadows = {};
        state_t& st = g_state;
        if (!scene || !st.active || st.generation != scene->generation) { return; }

        const u32 res = st.res;
        // the copies both ways: PROMOTE reads the atlas and writes the static atlas
        constexpr VkImageUsageFlags copy_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        w.local_shadows.atlas = graph::persistent_image(
            g, ATLAS_NAME,
            {.format = VK_FORMAT_D16_UNORM,
             .width = res,
             .height = res,
             .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | copy_usage});
        const graph::image_h statics =
            graph::persistent_image(g, STATIC_NAME,
                                    {.format = VK_FORMAT_D16_UNORM,
                                     .width = res,
                                     .height = res,
                                     .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | copy_usage});
        const u32 cells = res / TAU_LIGHT_SHADOW_MINMAX_CELL;
        w.local_shadows.minmax =
            graph::persistent_image(g, MINMAX_NAME,
                                    {.format = VK_FORMAT_R32G32_SFLOAT,
                                     .width = cells,
                                     .height = cells,
                                     .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT});
        // kept while no face renders, as long as a light's static tile holds its casters (a reset empties them all)
        if (st.static_used) { graph::keep_persistent(g, STATIC_NAME); }

        if (!st.work.empty())
        {
            st.built = true;
            st.first_pass = graph::pass_count(g);
            const VkDeviceAddress faces = upload_frame_data(st.faces.data(), st.faces.size() * sizeof(gpu::LightFace));
            const auto tile_rect = [&](u32 tile)
            {
                const i32 x = static_cast<i32>((tile % st.tiles_x) * st.tile);
                const i32 y = static_cast<i32>((tile / st.tiles_x) * st.tile);
                return VkRect2D{
                    {x,       y      },
                    {st.tile, st.tile}
                };
            };
            st.clears.clear();
            st.copies.clear();
            st.blocks.clear();
            const u32 per_tile = st.tile / TAU_SHADOW_MINMAX_TILE;
            const auto region = [&](const VkRect2D& r)
            {
                const VkImageSubresourceLayers layers = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                return VkImageCopy{
                    layers, {r.offset.x, r.offset.y, 0},
                     layers, {r.offset.x, r.offset.y, 0},
                     {st.tile,    st.tile,    1}
                };
            };
            // the promoted tiles' regions first, then the static tiles copied over
            for (const work_t& wk : st.work)
            {
                if (wk.kind == work_e::PROMOTE) { st.copies.push_back(region(tile_rect(wk.tile))); }
            }
            const u32 promotes = static_cast<u32>(st.copies.size());
            bool direct = false;
            for (const work_t& wk : st.work)
            {
                const VkRect2D r = tile_rect(wk.tile);
                if (wk.static_casters()) { st.clears.push_back({r, 0, 1}); }
                if (wk.kind == work_e::STATIC || wk.kind == work_e::COPY) { st.copies.push_back(region(r)); }
                direct = direct || wk.kind == work_e::DIRECT;
                const u32 bx = static_cast<u32>(r.offset.x) / TAU_SHADOW_MINMAX_TILE;
                const u32 by = static_cast<u32>(r.offset.y) / TAU_SHADOW_MINMAX_TILE;
                for (u32 y = 0; y < per_tile; y++)
                {
                    for (u32 x = 0; x < per_tile; x++) { st.blocks.push_back((bx + x) | (by + y) << 16); }
                }
            }

            // a promoted tile's static casters into the static atlas; the stale static tiles (into the atlas itself
            // while nothing moves); every other face from its static tile; the moving casters over them
            graph::pass_h pass;
            if (promotes > 0)
            {
                pass = graph::add_pass(g, "LocalShadowPromote", &record_copy,
                                       copy_pass_t{w.local_shadows.atlas, statics, 0, promotes});
                graph::use(g, pass, w.local_shadows.atlas, access_e::TRANSFER_SRC);
                graph::use(g, pass, statics, access_e::TRANSFER_DST);
            }
            if (!direct && !st.clears.empty())
            {
                draw_layer(g, *scene, *w.settings, st.statics, statics, "LocalShadowStatic", view_hash, faces, true);
            }
            const u32 copies = static_cast<u32>(st.copies.size()) - promotes;
            if (copies > 0)
            {
                pass = graph::add_pass(g, "LocalShadowCopy", &record_copy,
                                       copy_pass_t{statics, w.local_shadows.atlas, promotes, copies});
                graph::use(g, pass, statics, access_e::TRANSFER_SRC);
                graph::use(g, pass, w.local_shadows.atlas, access_e::TRANSFER_DST);
            }
            if (direct)
            {
                draw_layer(g, *scene, *w.settings, st.statics, w.local_shadows.atlas, "LocalShadowStatic", view_hash,
                           faces, true);
            }
            if (!st.dynamics.pairs.empty())
            {
                draw_layer(g, *scene, *w.settings, st.dynamics, w.local_shadows.atlas, "LocalShadowDynamic", view_hash,
                           faces, false);
            }

            minmax_pass_t m;
            m.atlas = w.local_shadows.atlas;
            m.minmax = w.local_shadows.minmax;
            m.blocks = upload_frame_data(st.blocks.data(), st.blocks.size() * 4);
            m.count = static_cast<u32>(st.blocks.size());
            m.view_hash = view_hash;
            pass = graph::add_pass(g, "LocalShadowMinMax", &record_minmax, m);
            graph::use(g, pass, w.local_shadows.atlas, access_e::SAMPLED);
            graph::use(g, pass, w.local_shadows.minmax, access_e::STORAGE_READ_WRITE);
            st.end_pass = graph::pass_count(g);
        }
    }

    void view(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& v,
              const render_scene_t* scene)
    {
        if (v.debug_view != frame::debug_view_e::LOCAL_SHADOWS || !v.scene_color.valid()) { return; }
        if (!scene || !w.local_shadows.atlas.valid()) { return; }
        const std::vector<u32> states = tile_states(*scene);
        view_pass_t p;
        p.color = v.scene_color;
        p.atlas = w.local_shadows.atlas;
        p.states = upload_frame_data(states.data(), states.size() * 4);
        p.tiles = g_state.tiles_x;
        p.view_hash = v.view.name_hash;
        const graph::pass_h pass = graph::add_pass(g, "LocalShadowView", &record_view, p);
        graph::use(g, pass, v.scene_color, graph::access_e::STORAGE_WRITE);
        graph::use(g, pass, w.local_shadows.atlas, graph::access_e::SAMPLED);
    }

    void commit(const graph::graph_t& g)
    {
        state_t& st = g_state;
        // nothing drawn (their tiles already held it), or drawn
        if (st.work.empty() || (st.built && !graph::failed(g, st.first_pass, st.end_pass)))
        {
            st.undo.clear();
            return;
        }
        // the same faces again next frame; the newest first, a light picked twice ends as before the frame
        for (auto it = st.undo.rbegin(); it != st.undo.rend(); ++it)
        {
            light_state_t& ls = st.lights[it->slot];
            ls.done = it->done;
            ls.valid = it->valid;
            ls.statics = it->statics;
            ls.direct = it->direct;
            ls.fade = it->fade;
            ls.pending_age = static_cast<u16>(std::min<u32>(it->pending_age + 1u, 65535u));
        }
        st.cursor = st.cursor_before;
        st.undo.clear();
        st.work.clear();
    }

    void fill_globals(const graph::graph_t& g, const frame::world_targets_t& w, gpu::GlobalData& globals)
    {
        globals.light_shadow_atlas = 0;
        globals.light_shadow_tile = 0;
        globals.light_shadow_tiles_x = 0;
        globals.light_shadow_scale = 1.0f;
        globals.light_shadow_minmax = 0;
        if (!w.local_shadows.atlas.valid()) { return; }
        globals.light_shadow_atlas = graph::sampled_id(g, w.local_shadows.atlas);
        globals.light_shadow_tile = g_state.tile;
        globals.light_shadow_tiles_x = g_state.tiles_x;
        globals.light_shadow_scale = g_state.scale;
        globals.light_shadow_minmax = graph::sampled_id(g, w.local_shadows.minmax);
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t::local_shadows_t& ls)
    {
        if (!ls.atlas.valid()) { return; }
        graph::use(g, pass, ls.atlas, graph::access_e::SAMPLED);
        graph::use(g, pass, ls.minmax, graph::access_e::SAMPLED);
    }

    stats_t stats() { return g_state.stats; }

    bool untested() { return g_state.untested > 0; }

    bool untested_around(const frame::world_targets_t& w, u32 view_hash)
    {
        if (!w.main) { return true; }
        return view_hash != w.main_view ? untested() : g_state.untested_view > 0;
    }

    bool untested_in_view(const frame::world_targets_t& w, u32 view_hash)
    { return (w.lights.flags & TAU_LIGHT_REFS_UNTESTED) != 0u && untested_around(w, view_hash); }

    bool rays_in_view(const frame::world_targets_t& w, u32 view_hash)
    {
        if (w.lights.count == 0) { return false; }
        // another world's lights: all without faces
        if (!w.main || g_state.unmapped > 0) { return true; }
        return untested_in_view(w, view_hash);
    }

    void write_stats(u32, stats::sink_t& out)
    {
        const stats_t& s = g_state.stats;
        if (!s.valid) { return; }
        out.line(
            "local shadows: {} lights shadowed of {} candidates (atlas holds {} groups), {} untested ({} anywhere), {} "
            "faces rendered last frame, oldest pending light {} frames now, {} at most, {} moving casters",
            s.shadowed, s.candidates, s.groups, s.untested, s.untested_world, s.faces, s.pending, s.pending_max,
            s.moving);
    }
} // namespace tau::renderer::light_shadows
