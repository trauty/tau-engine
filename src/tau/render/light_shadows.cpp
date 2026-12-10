#include "light_shadows.h"

#include "tau/hash.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/stats.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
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
        constexpr u32_t NONE = TAU_LIGHT_SHADOW_NONE;
        constexpr u32_t GROUP_FACES = 6;
        // a light's shadow fades in / out over this (s)
        constexpr f32 FADE_S = 0.2f;
        // the score bonus of a light that holds tiles: a newcomer must be clearly better to take its place
        constexpr f32 KEEP = 1.5f;
        // an instance counts as moving this long after it last moved (s), drawn over the static tiles
        constexpr f32 MOVING_S = 2.0f;

        enum class group_e : u8_t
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
            u32_t lights[GROUP_FACES] = {NONE, NONE, NONE, NONE, NONE, NONE};
        };

        struct light_state_t
        {
            u32_t group = NONE;
            // a spot's face in its group
            u8_t sub = 0;
            // bitmasks of faces: holding a current render; rendered since the light got its tiles (maybe stale);
            // whose static tile is current; whose atlas tile holds its current static casters alone (drawn there
            // while nothing moved, the static tile not)
            u8_t done = 0;
            u8_t valid = 0;
            u8_t statics = 0;
            u8_t direct = 0;
            bool selected = false;
            // the share of its shadow that applies (Light.shadow_fade)
            f32 fade = 0.0f;
            f32 score = 0.0f;
            // frames since all its faces were last current
            u16_t pending_age = 0;
            // what its faces were rendered for
            vec4 key = {};
            vec4 key_dir = {};
            u32_t key_flags = 0;
        };

        struct instance_state_t
        {
            // seconds it still counts as moving; 0: static, in the static tiles
            f32 moving = 0.0f;
            // a caster as of the last update
            bool alive = false;
            // lo / hi: the box it was baked into the static tiles at
            bool known = false;
            u32_t changed = 0;
            vec3 lo = {};
            vec3 hi = {};
            // where it was last seen (drawn into the faces around it)
            vec3 box_lo = {};
            vec3 box_hi = {};
        };

        // what a face of this frame does; nothing moving: no static atlas (DIRECT, COPY), else every face starts from
        // its static tile (STATIC, COPY, PROMOTE) with the moving casters over it
        enum class work_e : u8_t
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
            u32_t light = 0;
            u32_t face = 0;
            u32_t tile = 0;
            work_e kind = work_e::DIRECT;

            bool static_casters() const { return kind == work_e::DIRECT || kind == work_e::STATIC; }
        };

        // a light's faces as before this frame's schedule: restored when the frame's passes did not run
        struct undo_t
        {
            u32_t slot = 0;
            u8_t done = 0;
            u8_t valid = 0;
            u8_t statics = 0;
            u8_t direct = 0;
            f32 fade = 0.0f;
            u16_t pending_age = 0;
        };

        struct layer_t
        {
            std::vector<u32_t> pairs;
            u32_t meshlets[TAU_CULL_BUCKETS] = {};
            u64_t batches = 0;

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
            u64_t generation = 0;
            u32_t res = 0;
            u32_t tile = 0;
            u32_t tiles_x = 0;
            u32_t groups = 0;
            f32 scale = 1.0f;
            std::vector<group_t> group;
            std::vector<light_state_t> lights;
            std::vector<instance_state_t> instances;
            // the selected lights by score, this frame
            std::vector<u32_t> order;
            std::vector<u32_t> selected;
            std::vector<u32_t> moving;
            u32_t cursor = 0;
            u32_t updates = 0;
            // the static atlas holds tiles (made only once something moved)
            bool static_used = false;

            // this frame's faces and their casters
            std::vector<work_t> work;
            std::vector<gpu::LightFace> faces;
            layer_t statics;
            layer_t dynamics;
            std::vector<VkClearRect> clears;
            std::vector<VkImageCopy> copies;
            std::vector<u32_t> blocks;
            std::vector<undo_t> undo;
            u32_t cursor_before = 0;
            // build added this frame's passes, [first_pass, end_pass)
            bool built = false;
            u32_t first_pass = 0;
            u32_t end_pass = 0;
            bool instance_limit_reported = false;

            stats_t stats;
        };
        state_t g_state;
        // measure::start: the next update resets
        bool g_restart = false;

        pipelines::pipeline_h g_opaque;
        pipelines::class_pipelines_h g_masked;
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
        u8_t face_mask(const gpu::Light& l)
        {
            if (is_spot(l)) { return 1u; }
            if ((l.flags & TAU_LIGHT_RECT) == 0u) { return 63u; }
            const vec3 n = l.direction;
            const vec3 a = {std::abs(n.x), std::abs(n.y), std::abs(n.z)};
            u8_t m = 0;
            for (u32_t face = 0; face < GROUP_FACES; face++)
            {
                vec3 fwd = {};
                fwd[face >> 1] = (face & 1u) != 0u ? -1.0f : 1.0f;
                // the frustum's corners fwd +- right +- up (a margin for the filter border): its furthest reach along n
                const f32 lo = a.x + a.y + a.z - a[face >> 1];
                if (dot(fwd, n) + 1.1f * lo > 1e-4f) { m |= static_cast<u8_t>(1u << face); }
            }
            return m;
        }

        // tau_shadow.slang's light_face_basis / light_face_scale
        void face_basis(const gpu::Light& l, u32_t face, vec3& fwd, vec3& right, vec3& up)
        {
            if (is_spot(l)) { fwd = l.direction; }
            else
            {
                fwd = {};
                fwd[face >> 1] = (face & 1u) != 0u ? -1.0f : 1.0f;
            }
            const vec3 ref = std::abs(fwd.y) < 0.99f ? vec3{0.0f, 1.0f, 0.0f} : vec3{1.0f, 0.0f, 0.0f};
            right = normalize(cross(ref, fwd));
            up = cross(fwd, right);
        }

        f32 face_scale(const gpu::Light& l, f32 scale)
        {
            if (!is_spot(l)) { return scale; }
            const f32 c = -l.spot_offset / l.spot_scale;
            const f32 t = std::sqrt(std::max(1.0f - c * c, 0.0f)) / std::max(c, 0.2f);
            return std::min(t, 4.0f) * scale;
        }

        // first tile: the cube's, or the spot's own
        u32_t first_tile(const light_state_t& ls)
        {
            if (ls.group == NONE) { return NONE; }
            const bool spots = g_state.group[ls.group].kind == group_e::SPOTS;
            return ls.group * GROUP_FACES + (spots ? ls.sub : 0u);
        }

        void release_group(u32_t slot)
        {
            light_state_t& ls = g_state.lights[slot];
            if (ls.group == NONE) { return; }
            group_t& gr = g_state.group[ls.group];
            for (u32_t& l : gr.lights)
            {
                if (l == slot) { l = NONE; }
            }
            if (std::all_of(std::begin(gr.lights), std::end(gr.lights), [](u32_t l) { return l == NONE; }))
            {
                gr.kind = group_e::FREE;
            }
            ls.group = NONE;
            ls.fade = 0.0f;
        }

        // a free group (or a spot's place in one); false: the atlas is full
        bool assign_group(u32_t slot, bool spot)
        {
            u32_t found = NONE;
            u32_t sub = 0;
            if (spot)
            {
                for (u32_t gi = 0; gi < g_state.groups && found == NONE; gi++)
                {
                    const group_t& gr = g_state.group[gi];
                    if (gr.kind != group_e::SPOTS) { continue; }
                    for (u32_t k = 0; k < GROUP_FACES; k++)
                    {
                        if (gr.lights[k] != NONE) { continue; }
                        found = gi;
                        sub = k;
                        break;
                    }
                }
            }
            for (u32_t gi = 0; gi < g_state.groups && found == NONE; gi++)
            {
                if (g_state.group[gi].kind == group_e::FREE) { found = gi; }
            }
            if (found == NONE) { return false; }
            group_t& gr = g_state.group[found];
            gr.kind = spot ? group_e::SPOTS : group_e::CUBE;
            gr.lights[sub] = slot;
            light_state_t& ls = g_state.lights[slot];
            ls.group = found;
            ls.sub = static_cast<u8_t>(sub);
            ls.done = 0;
            ls.valid = 0;
            ls.statics = 0;
            ls.direct = 0;
            return true;
        }

        bool caster(const render_scene_t& s, u32_t slot, const gpu::CullRecord*& rec)
        {
            rec = static_cast<const gpu::CullRecord*>(table::row(const_cast<table::table_t&>(s.instances), 2, slot));
            const auto* inst =
                static_cast<const gpu::Instance*>(table::row(const_cast<table::table_t&>(s.instances), 0, slot));
            return rec->bucket != TAU_CULL_BUCKET_NONE && rec->meshlets > 0 &&
                   (inst->flags & TAU_INSTANCE_NO_SHADOW) == 0u;
        }

        // the atlas holds nothing (a new one, another scene or layout): every light starts over, every instance is
        // baked where it stands
        void reset(render_scene_t& s, u32_t res, u32_t tile)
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

            auto lock = table::lock(s.instances);
            st.instances.assign(s.instances.slots, instance_state_t{});
            for (u32_t slot = 0; slot < s.instances.slots; slot++)
            {
                const gpu::CullRecord* rec;
                instance_state_t& is = st.instances[slot];
                is.alive = caster(s, slot, rec);
                is.known = is.alive;
                is.lo = is.box_lo = rec->aabb_min;
                is.hi = is.box_hi = rec->aabb_max;
            }
        }

        void invalidate(const vec3& lo, const vec3& hi, bool statics, const table::table_t& lights)
        {
            for (const u32_t slot : g_state.selected)
            {
                const auto& l =
                    *static_cast<const gpu::Light*>(table::row(const_cast<table::table_t&>(lights), 0, slot));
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

        // the casters that came, went or moved since the last update (rescanned: this frame's are in already); moving
        // ones settle after MOVING_S
        void track_instances(render_scene_t& s, f32 dt, bool rescanned)
        {
            state_t& st = g_state;
            auto lock = table::lock(s.instances);
            if (st.instances.size() < s.instances.slots) { st.instances.resize(s.instances.slots); }
            const u32_t stamp = st.updates;
            for (const render_scene_t::caster_change_t& change : s.caster_changes)
            {
                if (rescanned) { break; }
                const u32_t slot = change.slot;
                if (slot >= st.instances.size()) { continue; }
                instance_state_t& is = st.instances[slot];
                // a slot listed twice: moved wins
                const bool again = is.changed == stamp;
                if (again && !change.moved) { continue; }
                is.changed = stamp;
                const gpu::CullRecord* rec;
                const bool alive = caster(s, slot, rec);
                if (!is.alive && alive)
                {
                    // came: baked where it appears
                    is.alive = true;
                    is.known = true;
                    is.moving = 0.0f;
                    is.lo = is.box_lo = rec->aabb_min;
                    is.hi = is.box_hi = rec->aabb_max;
                    invalidate(is.lo, is.hi, true, s.lights);
                }
                else if (is.alive && !alive)
                {
                    if (is.known) { invalidate(is.lo, is.hi, true, s.lights); }
                    if (is.moving > 0.0f) { invalidate(is.box_lo, is.box_hi, false, s.lights); }
                    is.alive = false;
                    is.known = false;
                    is.moving = 0.0f;
                }
                else if (alive && !change.moved)
                {
                    // re-materialed or its mask changed where it stands: the static tiles around it again
                    if (is.moving <= 0.0f) { invalidate(is.box_lo, is.box_hi, true, s.lights); }
                    else
                    {
                        invalidate(is.box_lo, is.box_hi, false, s.lights);
                    }
                }
                else if (alive && !(again && is.moving == MOVING_S))
                {
                    // starts moving: out of the static tiles it was baked into, drawn over them from now on; the faces
                    // where it was and where it is now render again
                    if (is.moving <= 0.0f)
                    {
                        if (is.known) { invalidate(is.lo, is.hi, true, s.lights); }
                        st.moving.push_back(slot);
                    }
                    is.known = false;
                    is.moving = MOVING_S;
                    invalidate(is.box_lo, is.box_hi, false, s.lights);
                    is.box_lo = rec->aabb_min;
                    is.box_hi = rec->aabb_max;
                    invalidate(is.box_lo, is.box_hi, false, s.lights);
                }
            }
            // came to rest: baked into the static tiles around it
            std::erase_if(st.moving,
                          [&](u32_t slot)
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
                                  invalidate(is.lo, is.hi, true, s.lights);
                              }
                              return true;
                          });
        }

        // the lights around the view by score keep or get tiles; dropped ones fade out first
        void select(render_scene_t& s, const frame::render_view_t& view, f32 dt)
        {
            state_t& st = g_state;
            const table::table_t& lights = s.lights;
            const auto light = [&](u32_t slot) -> const gpu::Light&
            { return *static_cast<const gpu::Light*>(table::row(const_cast<table::table_t&>(lights), 0, slot)); };

            // the view's side and near planes (reverse z): a light's sphere must touch them
            const mat4& m = view.view_proj;
            const auto row = [&](int r) { return vec4{m[0][r], m[1][r], m[2][r], m[3][r]}; };
            vec4 planes[5] = {row(3) + row(0), row(3) - row(0), row(3) + row(1), row(3) - row(1), row(3) - row(2)};
            for (vec4& p : planes) { p = p * (1.0f / std::max(length(p.xyz()), 1e-12f)); }

            st.order.clear();
            for (u32_t slot = 0; slot < lights.slots; slot++)
            {
                light_state_t& ls = st.lights[slot];
                ls.selected = false;
                const gpu::Light& l = light(slot);
                if (l.range <= 0.0f || (l.flags & TAU_LIGHT_NO_SHADOW) != 0u) { continue; }
                bool inside = true;
                for (const vec4& p : planes) { inside = inside && dot(p.xyz(), l.position) + p.w >= -l.range; }
                if (!inside) { continue; }
                // brightness x (range / distance to the centre)^2: the lights whose sphere holds the camera light what
                // is around it, nearest first
                const f32 lum = dot(l.color, vec3{0.2126f, 0.7152f, 0.0722f});
                const f32 dist = std::max(length(l.position - view.position), 0.5f);
                ls.score = lum * l.range * l.range / (dist * dist);
                if (ls.group != NONE) { ls.score *= KEEP; }
                st.order.push_back(slot);
            }
            std::sort(st.order.begin(), st.order.end(),
                      [&](u32_t a, u32_t b)
                      {
                          const f32 sa = st.lights[a].score;
                          const f32 sb = st.lights[b].score;
                          return sa != sb ? sa > sb : a < b;
                      });
            st.stats.candidates = static_cast<u32_t>(st.order.size());

            // the best that fit: a cube light a group, a spot a sixth of one
            st.selected.clear();
            u32_t cubes = 0;
            u32_t spots = 0;
            for (const u32_t slot : st.order)
            {
                const bool spot = is_spot(light(slot));
                const u32_t c = cubes + (spot ? 0u : 1u);
                const u32_t sp = spots + (spot ? 1u : 0u);
                if (c + (sp + GROUP_FACES - 1) / GROUP_FACES > st.groups) { continue; }
                cubes = c;
                spots = sp;
                st.lights[slot].selected = true;
                st.selected.push_back(slot);
            }

            // a dropped light keeps its tiles while its shadow fades out, then frees them; so does one that left
            const f32 step = dt / FADE_S;
            for (u32_t gi = 0; gi < st.groups; gi++)
            {
                group_t& gr = st.group[gi];
                for (const u32_t slot : gr.lights)
                {
                    if (slot == NONE) { continue; }
                    light_state_t& ls = st.lights[slot];
                    const gpu::Light* l = slot < lights.slots ? &light(slot) : nullptr;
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
            for (const u32_t slot : st.selected)
            {
                if (st.lights[slot].group == NONE) { assign_group(slot, is_spot(light(slot))); }
            }

            // a light that moved or changed shape renders its faces again
            for (const u32_t slot : st.selected)
            {
                const gpu::Light& l = light(slot);
                light_state_t& ls = st.lights[slot];
                const vec4 key = {l.position, l.range};
                const vec4 key_dir = {l.direction, is_spot(l) ? -l.spot_offset / l.spot_scale : 0.0f};
                const u32_t key_flags = l.flags & (TAU_LIGHT_SPOT | TAU_LIGHT_AREA);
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
        void schedule(render_scene_t& s, u32_t budget, f32 dt)
        {
            state_t& st = g_state;
            const table::table_t& lights = s.lights;
            const auto light = [&](u32_t slot) -> const gpu::Light&
            { return *static_cast<const gpu::Light*>(table::row(const_cast<table::table_t&>(lights), 0, slot)); };
            const u32_t n = static_cast<u32_t>(st.selected.size());
            const bool movers = !st.moving.empty();
            st.work.clear();
            st.cursor_before = st.cursor;
            const u32_t start = n > 0 ? st.cursor % n : 0;
            for (u32_t pass = 0; pass < 2; pass++)
            {
                for (u32_t j = 0; j < n && st.work.size() < budget; j++)
                {
                    const u32_t k = pass == 0 ? j : (start + j) % n;
                    const u32_t slot = st.selected[k];
                    light_state_t& ls = st.lights[slot];
                    if (ls.group == NONE) { continue; }
                    const u8_t full = face_mask(light(slot));
                    u8_t todo = static_cast<u8_t>(full & (pass == 0 ? ~ls.valid : ~ls.done));
                    if (todo != 0)
                    {
                        st.undo.push_back({slot, ls.done, ls.valid, ls.statics, ls.direct, ls.fade, ls.pending_age});
                    }
                    for (u32_t face = 0; face < GROUP_FACES && st.work.size() < budget; face++)
                    {
                        const u8_t bit = static_cast<u8_t>(1u << face);
                        if ((todo & bit) == 0) { continue; }
                        const bool have_static = (ls.statics & bit) != 0;
                        const bool have_direct = (ls.direct & bit) != 0;
                        todo = static_cast<u8_t>(todo & ~bit);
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
                            ls.direct = static_cast<u8_t>(ls.direct & ~bit);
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
            for (const u32_t slot : st.selected)
            {
                light_state_t& ls = st.lights[slot];
                if (ls.group == NONE) { continue; }
                const u8_t full = face_mask(light(slot));
                const bool current = (ls.done & full) == full;
                ls.pending_age = current ? 0 : static_cast<u16_t>(std::min<u32_t>(ls.pending_age + 1u, 65535u));
                st.stats.pending = std::max<u32_t>(st.stats.pending, ls.pending_age);
                if ((ls.valid & full) != full) { continue; }
                st.stats.shadowed++;
                ls.fade = std::min(ls.fade + step, 1.0f);
            }
            if (++st.updates > 240) { st.stats.pending_max = std::max(st.stats.pending_max, st.stats.pending); }
        }

        // Light.shadow_tile / shadow_fade: the first tile once every face was rendered, else none with fade 0 (the
        // tested lights' ratio); without the atlas none with fade 1 (a ray)
        void publish(render_scene_t& s, bool active)
        {
            table::table_t& lights = s.lights;
            auto lock = table::lock(lights);
            for (u32_t slot = 0; slot < lights.slots; slot++)
            {
                auto* l = static_cast<gpu::Light*>(table::row(lights, 0, slot));
                if (l->range <= 0.0f || (l->flags & TAU_LIGHT_NO_SHADOW) != 0u) { continue; }
                u32_t tile = NONE;
                f32 fade = 1.0f;
                if (active)
                {
                    const light_state_t& ls = g_state.lights[slot];
                    const u8_t full = face_mask(*l);
                    fade = 0.0f;
                    if (ls.group != NONE && (ls.valid & full) == full)
                    {
                        tile = first_tile(ls);
                        fade = ls.fade;
                    }
                }
                if (l->shadow_tile == tile && l->shadow_fade == fade) { continue; }
                l->shadow_tile = tile;
                l->shadow_fade = fade;
                table::mark_dirty(lights, slot, true);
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
            auto light_lock = table::lock(s.lights);
            auto lock = table::lock(s.instances);
            std::vector<u32_t> near;
            u32_t near_light = NONE;
            bool near_statics = false;
            for (u32_t fi = 0; fi < st.work.size(); fi++)
            {
                const work_t& w = st.work[fi];
                st.faces.push_back({w.light, w.face, w.tile, 0});
                const gpu::Light& l = *static_cast<const gpu::Light*>(table::row(s.lights, 0, w.light));
                // the light's casters once per light (its faces are usually next to each other)
                if (w.light != near_light || (w.static_casters() && !near_statics))
                {
                    near.clear();
                    near_light = w.light;
                    near_statics = false;
                    for (u32_t k = fi; k < st.work.size(); k++)
                    {
                        if (st.work[k].light == w.light && st.work[k].static_casters()) { near_statics = true; }
                    }
                    const auto add = [&](u32_t slot)
                    {
                        const instance_state_t& is = st.instances[slot];
                        if (is.alive && sphere_box(l.position, l.range, is.box_lo, is.box_hi)) { near.push_back(slot); }
                    };
                    if (near_statics)
                    {
                        for (u32_t slot = 0; slot < st.instances.size(); slot++) { add(slot); }
                    }
                    else
                    {
                        for (const u32_t slot : st.moving) { add(slot); }
                    }
                }
                vec3 fwd, right, up;
                face_basis(l, w.face, fwd, right, up);
                const f32 sf = face_scale(l, st.scale);
                const vec3 side[4] = {fwd * sf - right, fwd * sf + right, fwd * sf - up, fwd * sf + up};
                for (const u32_t slot : near)
                {
                    const instance_state_t& is = st.instances[slot];
                    const bool moving = is.moving > 0.0f;
                    if (!moving && !w.static_casters()) { continue; }
                    const vec3 c = (is.box_lo + is.box_hi) * 0.5f - l.position;
                    const vec3 e = (is.box_hi - is.box_lo) * 0.5f;
                    bool in = true;
                    for (const vec3& m : side)
                    {
                        in = in && dot(m, c) + std::abs(m.x) * e.x + std::abs(m.y) * e.y + std::abs(m.z) * e.z >= 0.0f;
                    }
                    if (!in) { continue; }
                    const auto& rec = *static_cast<const gpu::CullRecord*>(table::row(s.instances, 2, slot));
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
            VkDeviceAddress buckets = 0;
            VkDeviceAddress faces = 0;
            u32_t capacity[TAU_CULL_BUCKETS] = {};
            u32_t mesh_groups_x = 0;
            u32_t res = 0;
            u32_t view_hash = 0;
            // the static layer clears its faces first
            bool clear = false;
            bool draw = false;
        };

        // regions [first, first + count) of state_t::copies
        struct copy_pass_t
        {
            graph::image_h from;
            graph::image_h to;
            u32_t first = 0;
            u32_t count = 0;
        };

        struct minmax_pass_t
        {
            graph::image_h atlas;
            graph::image_h minmax;
            VkDeviceAddress blocks = 0;
            u32_t count = 0;
            u32_t view_hash = 0;
        };

        struct view_pass_t
        {
            graph::image_h color;
            graph::image_h atlas;
            VkDeviceAddress states = 0;
            u32_t tiles = 0;
            u32_t view_hash = 0;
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
                vkCmdClearAttachments(rc.cmd, 1, &clear, static_cast<u32_t>(g_state.clears.size()),
                                      g_state.clears.data());
            }
            if (!d.draw) { return; }

            const u32_t globals = frame::view_globals_offset(d.view_hash);
            const gpu::LightShadowDrawParams params = {
                .clusters = graph::address(g, d.clusters),
                .counters = graph::address(g, d.counters),
                .buckets = d.buckets,
                .faces = d.faces,
                .lights = graph::address(g, d.lights),
                .mesh_groups_x = d.mesh_groups_x,
            };
            const VkDeviceAddress params_address = upload_frame_data(&params, sizeof(params));
            const VkBuffer args = graph::buffer(g, d.counters);
            pipelines::pipeline_h bound;
            for (u32_t b = 0; b < TAU_CULL_BUCKETS; b++)
            {
                if (d.capacity[b] == 0) { continue; }
                const u32_t kind = b % TAU_CULL_KINDS;
                const pipelines::pipeline_h pipeline = kind == 0 ? g_opaque : pipelines::variant(g_masked, kind - 1);
                if (!(pipeline == bound))
                {
                    if (!pipelines::bind(rc, pipeline, globals)) { continue; }
                    bound = pipeline;
                }
                pipelines::push(rc.cmd, {params_address, 0, b, 0});
                vkCmdDrawMeshTasksIndirectEXT(rc.cmd, args, geometry_cull::draw_args_offset(0, b), 1, 12);
            }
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
                .atlas = graph::sampled_id(g, m.atlas),
                .atlas_res = graph::extent(g, m.atlas).width,
                // the 16-texel cells are the pyramid's level 1
                .first_level = 1,
                .levels = 2,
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
                        graph::image_h target, const char* name, u32_t view_hash, VkDeviceAddress faces, bool clear)
        {
            using graph::access_e;
            geometry_cull::faces_t f;
            f.pairs = layer.pairs.empty() ? 0 : upload_frame_data(layer.pairs.data(), layer.pairs.size() * 4);
            f.pair_count = static_cast<u32_t>(layer.pairs.size());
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
        }

        // per tile, for the debug view
        std::vector<u32_t> tile_states(const render_scene_t& s)
        {
            const state_t& st = g_state;
            std::vector<u32_t> out(std::size_t(st.tiles_x) * st.tiles_x, TAU_LOCAL_TILE_FREE);
            auto lock = table::lock(const_cast<table::table_t&>(s.lights));
            for (u32_t gi = 0; gi < st.groups; gi++)
            {
                for (const u32_t slot : st.group[gi].lights)
                {
                    if (slot == NONE || slot >= s.lights.slots) { continue; }
                    const light_state_t& ls = st.lights[slot];
                    const u8_t full = face_mask(
                        *static_cast<const gpu::Light*>(table::row(const_cast<table::table_t&>(s.lights), 0, slot)));
                    const bool current = (ls.done & full) == full && (ls.valid & full) == full;
                    for (u32_t face = 0; face < GROUP_FACES; face++)
                    {
                        if ((full & (1u << face)) == 0) { continue; }
                        u32_t state = current ? TAU_LOCAL_TILE_CURRENT : TAU_LOCAL_TILE_PENDING;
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
        g_masked = pipelines::find_classes(SHADER_PATH, "fs_light_shadow_masked");
        g_view = pipelines::find(SHADER_PATH, "cs_local_shadow_view");
        g_minmax = pipelines::find(MINMAX_PATH, "cs_shadow_minmax");
        g_state = {};
    }

    void shutdown()
    {
        g_opaque = {};
        g_masked = {};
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
            auto lock = table::lock(s.lights);
            active = false;
            for (u32_t slot = 0; slot < s.lights.slots && !active; slot++)
            {
                const auto& l = *static_cast<const gpu::Light*>(table::row(s.lights, 0, slot));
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
        const u32_t tile = set.graphics.shadows.local_tile;
        const u32_t res = set.graphics.shadows.local_resolution;
        const bool rescan = g_restart || !st.active || st.generation != s.generation || st.res != res ||
                            st.tile != tile || !graph::persistent_alive(g, ATLAS_NAME) ||
                            !graph::persistent_alive(g, MINMAX_NAME) ||
                            (st.static_used && !graph::persistent_alive(g, STATIC_NAME));
        g_restart = false;
        if (rescan) { reset(s, res, tile); }
        st.active = true;
        if (st.lights.size() < s.lights.slots) { st.lights.resize(s.lights.slots); }

        {
            auto lock = table::lock(s.lights);
            select(s, *view, dt);
        }
        {
            auto lock = table::lock(s.lights);
            track_instances(s, dt, rescan);
        }
        {
            auto lock = table::lock(s.lights);
            schedule(s, set.graphics.shadows.local_face_budget, dt);
        }
        publish(s, true);
        build_pairs(s);

        st.stats.valid = true;
        st.stats.groups = st.groups;
        st.stats.faces = static_cast<u32_t>(st.work.size());
        st.stats.moving = static_cast<u32_t>(st.moving.size());
    }

    void build(graph::graph_t& g, frame::world_targets_t& w, const render_scene_t* scene)
    {
        const u32_t view_hash = w.main_view;
        using graph::access_e;
        w.local_shadows = {};
        state_t& st = g_state;
        if (!scene || !st.active || st.generation != scene->generation) { return; }

        const u32_t res = st.res;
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
        const u32_t cells = res / TAU_LIGHT_SHADOW_MINMAX_CELL;
        w.local_shadows.minmax =
            graph::persistent_image(g, MINMAX_NAME,
                                    {.format = VK_FORMAT_R32G32_SFLOAT,
                                     .width = cells,
                                     .height = cells,
                                     .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT});
        // kept while no face renders
        graph::keep_persistent(g, STATIC_NAME);

        if (!st.work.empty())
        {
            st.built = true;
            st.first_pass = graph::pass_count(g);
            const VkDeviceAddress faces = upload_frame_data(st.faces.data(), st.faces.size() * sizeof(gpu::LightFace));
            const auto tile_rect = [&](u32_t tile)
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
            const u32_t per_tile = st.tile / TAU_SHADOW_MINMAX_TILE;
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
            const u32_t promotes = static_cast<u32_t>(st.copies.size());
            bool direct = false;
            for (const work_t& wk : st.work)
            {
                const VkRect2D r = tile_rect(wk.tile);
                if (wk.static_casters()) { st.clears.push_back({r, 0, 1}); }
                if (wk.kind == work_e::STATIC || wk.kind == work_e::COPY) { st.copies.push_back(region(r)); }
                direct = direct || wk.kind == work_e::DIRECT;
                const u32_t bx = static_cast<u32_t>(r.offset.x) / TAU_SHADOW_MINMAX_TILE;
                const u32_t by = static_cast<u32_t>(r.offset.y) / TAU_SHADOW_MINMAX_TILE;
                for (u32_t y = 0; y < per_tile; y++)
                {
                    for (u32_t x = 0; x < per_tile; x++) { st.blocks.push_back((bx + x) | (by + y) << 16); }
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
            const u32_t copies = static_cast<u32_t>(st.copies.size()) - promotes;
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
            m.count = static_cast<u32_t>(st.blocks.size());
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
        const std::vector<u32_t> states = tile_states(*scene);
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
            ls.pending_age = static_cast<u16_t>(std::min<u32_t>(it->pending_age + 1u, 65535u));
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

    void write_stats(u32_t, stats::sink_t& out)
    {
        const stats_t& s = g_state.stats;
        if (!s.valid) { return; }
        out.line(
            "local shadows: {} lights shadowed of {} candidates (atlas holds {} groups), {} faces rendered last frame, "
            "oldest pending light {} frames now, {} at most, {} moving casters",
            s.shadowed, s.candidates, s.groups, s.faces, s.pending, s.pending_max, s.moving);
    }
} // namespace tau::renderer::light_shadows
