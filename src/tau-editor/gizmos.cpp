#include "gizmos.h"

#include "tau-editor/editor_context.h"
#include "tau-editor/points.h"
#include "tau-editor/scene_view.h"
#include "tau/components/decal.h"
#include "tau/components/fog_volume.h"
#include "tau/components/irradiance_volume.h"
#include "tau/components/light.h"
#include "tau/components/profile_volume.h"
#include "tau/components/reflection_probe.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/physics/physics.h"
#include "tau/reflection.h"
#include "tau/render/frame.h"
#include "tau/render/overlay.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tau::editor::gizmos
{
    namespace
    {
        using renderer::overlay_batch_t;
        using renderer::overlay_shape_e;
        using scene_view::gizmo_e;

        constexpr vec4 LIGHT_COLOR = {1.0f, 0.85f, 0.3f, 1.0f};
        constexpr vec4 LIGHT_INNER_COLOR = {1.0f, 0.85f, 0.3f, 0.45f};
        constexpr vec4 DECAL_COLOR = {0.45f, 0.85f, 1.0f, 1.0f};
        constexpr vec4 GI_VOLUME_COLOR = {0.35f, 0.95f, 0.5f, 1.0f};
        // where the volume's blend into the cascades ends
        constexpr vec4 GI_VOLUME_BAND_COLOR = {0.2f, 0.5f, 0.28f, 1.0f};
        constexpr vec4 PROBE_COLOR = {0.4f, 0.75f, 1.0f, 1.0f};
        // where a probe's fade ends
        constexpr vec4 PROBE_BAND_COLOR = {0.22f, 0.4f, 0.55f, 1.0f};
        constexpr vec4 CAPTURE_COLOR = {1.0f, 0.85f, 0.3f, 1.0f};
        constexpr vec4 FOG_COLOR = {0.85f, 0.85f, 0.9f, 1.0f};
        // where the edge fade reaches full density
        constexpr vec4 FOG_EDGE_COLOR = {0.45f, 0.45f, 0.5f, 1.0f};
        constexpr vec4 PROFILE_COLOR = {0.95f, 0.5f, 0.85f, 1.0f};
        // where the blend ends
        constexpr vec4 PROFILE_BAND_COLOR = {0.5f, 0.28f, 0.45f, 1.0f};
        // the unit shapes' half size
        constexpr vec3 HALF_EXTENT = {0.5f, 0.5f, 0.5f};

        const editor_context_t* g_ctx = nullptr;
        overlay_batch_t g_batch;
        std::vector<ecs::entity_t> g_selected;

        mat4 columns(vec3 origin, vec3 x, vec3 y, vec3 z)
        {
            mat4 m;
            m[0] = {x.x, x.y, x.z, 0.0f};
            m[1] = {y.x, y.y, y.z, 0.0f};
            m[2] = {z.x, z.y, z.z, 0.0f};
            m[3] = {origin.x, origin.y, origin.z, 1.0f};
            return m;
        }

        mat4 scaled(const mat4& m, vec3 s)
        { return m * columns({}, {s.x, 0.0f, 0.0f}, {0.0f, s.y, 0.0f}, {0.0f, 0.0f, s.z}); }

        // ---- lights: in their frame without scale, shining along -Z

        struct frame_t
        {
            vec3 origin;
            vec3 right;
            vec3 up;
            vec3 forward;
        };

        frame_t frame_of(const mat4& m)
        { return {m[3].xyz(), normalize(m[0].xyz()), normalize(m[1].xyz()), -normalize(m[2].xyz())}; }

        void draw_light(ecs::registry_t& reg, ecs::entity_t entity, const light_t& light, overlay_batch_t& b)
        {
            const frame_t f = frame_of(transform_system::shown_world_matrix(reg, entity));
            // unit shapes in the light's space: x right, y up, -z forward
            const auto space = [&](vec3 at, vec3 s)
            { return columns(at, f.right * s.x, f.up * s.y, -f.forward * s.z); };
            switch (light.type)
            {
            case light_type_e::DIRECTIONAL:
            {
                constexpr f32 RADIUS = 0.4f;
                constexpr f32 LENGTH = 2.0f;
                b.add(overlay_shape_e::CIRCLE, space(f.origin, {RADIUS, RADIUS, RADIUS}), LIGHT_COLOR);
                for (const vec3 offset : {f.right, -f.right, f.up, -f.up})
                {
                    const vec3 start = f.origin + offset * RADIUS;
                    b.line(start, start + f.forward * LENGTH, LIGHT_COLOR);
                }
                break;
            }
            case light_type_e::POINT:
                b.add(overlay_shape_e::SPHERE, space(f.origin, {light.range, light.range, light.range}), LIGHT_COLOR);
                break;
            case light_type_e::SPOT:
            {
                const auto radius = [&](f32 angle) { return light.range * std::tan(radians(std::fmin(angle, 89.0f))); };
                const f32 outer = radius(light.outer_angle);
                const f32 inner = radius(light.inner_angle);
                b.add(overlay_shape_e::CONE, space(f.origin, {outer, outer, light.range}), LIGHT_COLOR);
                b.add(overlay_shape_e::CIRCLE, space(f.origin + f.forward * light.range, {inner, inner, 1.0f}),
                      LIGHT_INNER_COLOR);
                break;
            }
            case light_type_e::RECT:
                b.add(overlay_shape_e::SQUARE, space(f.origin, {light.size.x * 0.5f, light.size.y * 0.5f, 1.0f}),
                      LIGHT_COLOR);
                b.line(f.origin, f.origin + f.forward * 0.5f * std::fmax(light.size.x, light.size.y), LIGHT_COLOR);
                break;
            case light_type_e::TUBE:
            {
                const vec3 half = f.right * (light.size.x * 0.5f);
                const f32 radius = light.size.y;
                // the end circles in the up / forward plane
                for (const vec3 end : {f.origin - half, f.origin + half})
                {
                    b.add(overlay_shape_e::CIRCLE, columns(end, f.up * radius, f.forward * radius, f.right),
                          LIGHT_COLOR);
                }
                for (const vec3 offset : {f.up, -f.up, f.forward, -f.forward})
                {
                    b.line(f.origin - half + offset * radius, f.origin + half + offset * radius, LIGHT_COLOR);
                }
                break;
            }
            }
        }

        // ---- the unit cube's shapes: decals and volumes

        // metres out of each face, in the unit cube's space (the band's corners are round, drawn square)
        vec3 band(const mat4& m, f32 metres)
        {
            vec3 out = {0.5f, 0.5f, 0.5f};
            for (i32 k = 0; k < 3; k++)
            {
                const f32 len = length(m[k].xyz());
                out[k] += len > 0.0f ? std::max(metres, 0.0f) / len : 0.0f;
            }
            return out;
        }

        // the box +-half in the unit cube's space
        void box(overlay_batch_t& b, const mat4& m, vec3 half, vec4 color)
        { b.add(overlay_shape_e::BOX, scaled(m, half), color); }

        void draw_decal(ecs::registry_t& reg, ecs::entity_t entity, const decal_t&, overlay_batch_t& b)
        {
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            box(b, m, HALF_EXTENT, DECAL_COLOR);
            // the projection direction (-Z) with a head
            const vec3 from = transform_point(m, {0.0f, 0.0f, 0.5f});
            const vec3 to = transform_point(m, {0.0f, 0.0f, -0.5f});
            b.line(from, to, DECAL_COLOR);
            b.line(to, transform_point(m, {0.1f, 0.0f, -0.35f}), DECAL_COLOR);
            b.line(to, transform_point(m, {-0.1f, 0.0f, -0.35f}), DECAL_COLOR);
        }

        void draw_gi_volume(ecs::registry_t& reg, ecs::entity_t entity, const irradiance_volume_t& v,
                            overlay_batch_t& b)
        {
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            box(b, m, HALF_EXTENT, GI_VOLUME_COLOR);
            // one grid step out per axis
            const auto step = [](u32 n)
            {
                return TAU_GI_VOLUME_BLEND_BAND /
                       static_cast<f32>(std::clamp(n, TAU_GI_VOLUME_MIN_DIM, TAU_GI_VOLUME_MAX_DIM));
            };
            box(b, m, {0.5f + step(v.probes_x), 0.5f + step(v.probes_y), 0.5f + step(v.probes_z)},
                GI_VOLUME_BAND_COLOR);
        }

        void draw_probe(ecs::registry_t& reg, ecs::entity_t entity, const reflection_probe_t& p, overlay_batch_t& b)
        {
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            box(b, m, HALF_EXTENT, PROBE_COLOR);
            box(b, m, band(m, p.fade), PROBE_BAND_COLOR);
            // the capture point: a cross along the box's axes
            const mat4 space = points::space_matrix(reg, entity, reflection::point_space_e::LOCAL_UNSCALED);
            const vec3 capture = transform_point(space, p.capture_offset);
            constexpr f32 ARM = 0.25f;
            for (i32 k = 0; k < 3; k++)
            {
                const vec3 a = space[k].xyz() * ARM;
                b.line(capture - a, capture + a, CAPTURE_COLOR);
            }
        }

        void draw_fog(ecs::registry_t& reg, ecs::entity_t entity, const fog_volume_t& f, overlay_batch_t& b)
        {
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            const f32 inner = 0.5f * std::clamp(1.0f - f.edge, 0.0f, 1.0f);
            const overlay_shape_e shape =
                f.shape == fog_shape_e::ELLIPSOID ? overlay_shape_e::SPHERE : overlay_shape_e::BOX;
            b.add(shape, scaled(m, HALF_EXTENT), FOG_COLOR);
            if (f.edge > 0.0f) { b.add(shape, scaled(m, {inner, inner, inner}), FOG_EDGE_COLOR); }
        }

        // a global one covers everything: nothing to draw
        void draw_profile(ecs::registry_t& reg, ecs::entity_t entity, const profile_volume_t& v, overlay_batch_t& b)
        {
            if (v.is_global) { return; }
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            box(b, m, HALF_EXTENT, PROFILE_COLOR);
            if (v.blend_distance > 0.0f) { box(b, m, band(m, v.blend_distance), PROFILE_BAND_COLOR); }
        }

        // ---- the kinds: every one through the view, or one entity

        template <typename T, void (*DRAW)(ecs::registry_t&, ecs::entity_t, const T&, overlay_batch_t&)>
        void draw_all(ecs::registry_t& reg, overlay_batch_t& b)
        {
            for (auto [entity, component, transform] : reg.view<T, transform_t>().each())
            {
                DRAW(reg, entity, component, b);
            }
        }

        template <typename T, void (*DRAW)(ecs::registry_t&, ecs::entity_t, const T&, overlay_batch_t&)>
        void draw_one(ecs::registry_t& reg, ecs::entity_t entity, overlay_batch_t& b)
        {
            const T* component = reg.try_get<T>(entity);
            if (component && reg.all_of<transform_t>(entity)) { DRAW(reg, entity, *component, b); }
        }

        struct kind_t
        {
            gizmo_e gizmo;
            void (*all)(ecs::registry_t&, overlay_batch_t&);
            void (*one)(ecs::registry_t&, ecs::entity_t, overlay_batch_t&);
        };

        template <typename T, void (*DRAW)(ecs::registry_t&, ecs::entity_t, const T&, overlay_batch_t&)>
        constexpr kind_t kind(gizmo_e gizmo)
        { return {gizmo, &draw_all<T, DRAW>, &draw_one<T, DRAW>}; }

        constexpr kind_t KINDS[] = {
            kind<light_t, &draw_light>(gizmo_e::LIGHTS),
            kind<decal_t, &draw_decal>(gizmo_e::DECALS),
            kind<irradiance_volume_t, &draw_gi_volume>(gizmo_e::GI_VOLUMES),
            kind<reflection_probe_t, &draw_probe>(gizmo_e::REFLECTION_PROBES),
            kind<fog_volume_t, &draw_fog>(gizmo_e::FOG_VOLUMES),
            kind<profile_volume_t, &draw_profile>(gizmo_e::PROFILE_VOLUMES),
        };

        void build(renderer::graph::graph_t&, const renderer::frame::world_targets_t&,
                   const renderer::frame::view_targets_t& v, ecs::registry_t& reg)
        {
            if (v.main && g_ctx) { draw(reg, *g_ctx, v.view.name_hash); }
        }
    } // namespace

    void init(editor_context_t& ctx)
    {
        g_ctx = &ctx;
        // after the transform update, before the overlay
        renderer::frame::register_producer("EditorGizmos", renderer::FEATURE_ORDER_OVERLAY - 1, &build);
    }

    void draw(ecs::registry_t& reg, const editor_context_t& ctx, u32 view_hash)
    {
        g_selected.clear();
        for (const u64 guid : ctx.selection.keys())
        {
            const ecs::entity_t entity = guid_system::find(reg, guid);
            if (entity != ecs::NULL_ENTITY) { g_selected.push_back(entity); }
        }

        for (const kind_t& k : KINDS)
        {
            if (scene_view::shows(k.gizmo)) { k.all(reg, g_batch); }
            else
            {
                for (const ecs::entity_t entity : g_selected) { k.one(reg, entity, g_batch); }
            }
        }
        g_batch.submit(view_hash);

        if (scene_view::shows(gizmo_e::COLLIDERS)) { physics::draw_colliders(reg, view_hash); }
        else if (!g_selected.empty()) { physics::draw_colliders(reg, view_hash, g_selected); }
    }
} // namespace tau::editor::gizmos
