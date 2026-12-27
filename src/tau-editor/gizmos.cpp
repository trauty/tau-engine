#include "gizmos.h"

#include "tau-editor/editor_context.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/points.h"
#include "tau-editor/scene_view.h"
#include "tau/asset.h"
#include "tau/assets/mesh.h"
#include "tau/components/audio.h"
#include "tau/components/clip_plane.h"
#include "tau/components/decal.h"
#include "tau/components/fog_volume.h"
#include "tau/components/force_field.h"
#include "tau/components/irradiance_volume.h"
#include "tau/components/light.h"
#include "tau/components/profile_volume.h"
#include "tau/components/reflection_probe.h"
#include "tau/components/renderer.h"
#include "tau/components/transform.h"
#include "tau/components/view_link.h"
#include "tau/ecs.h"
#include "tau/physics/physics.h"
#include "tau/reflection.h"
#include "tau/render/frame.h"
#include "tau/render/overlay.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/force_field.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <string>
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
        constexpr vec4 FOG_SOURCE_COLOR = {0.7f, 0.8f, 1.0f, 1.0f};
        constexpr vec4 FOG_SOURCE_EDGE_COLOR = {0.37f, 0.43f, 0.55f, 1.0f};
        constexpr vec4 AIR_COLOR = {0.45f, 0.9f, 0.85f, 1.0f};
        // where the edge fade reaches the whole speed
        constexpr vec4 AIR_EDGE_COLOR = {0.24f, 0.48f, 0.45f, 1.0f};
        constexpr vec4 PROFILE_COLOR = {0.95f, 0.5f, 0.85f, 1.0f};
        // where the blend ends
        constexpr vec4 PROFILE_BAND_COLOR = {0.5f, 0.28f, 0.45f, 1.0f};
        constexpr vec4 LINK_COLOR = {0.7f, 0.55f, 1.0f, 1.0f};
        // where the far side seen through the surface lies at the exit
        constexpr vec4 LINK_EXIT_COLOR = {0.45f, 0.35f, 0.75f, 1.0f};
        // a link off or without an exit, a clip plane off
        constexpr vec4 OFF_COLOR = {0.45f, 0.45f, 0.5f, 1.0f};
        constexpr vec4 CLIP_COLOR = {1.0f, 0.5f, 0.35f, 1.0f};
        // from the clipped entity to its plane
        constexpr vec4 CLIP_LINE_COLOR = {0.55f, 0.3f, 0.22f, 1.0f};
        constexpr vec4 SOUND_COLOR = {0.4f, 0.9f, 0.85f, 0.5f};
        // not selected: hardly more than its edge
        constexpr vec4 SOUND_FAINT_COLOR = {0.4f, 0.9f, 0.85f, 0.12f};
        // up to where it is at full volume
        constexpr vec4 SOUND_RADIUS_COLOR = {0.22f, 0.5f, 0.47f, 1.0f};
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
            if (f.mode == fog_mode_e::SIMULATED)
            {
                box(b, m, HALF_EXTENT, FOG_COLOR);
                return;
            }
            b.add(shape, scaled(m, HALF_EXTENT), FOG_COLOR);
            if (f.edge > 0.0f) { b.add(shape, scaled(m, {inner, inner, inner}), FOG_EDGE_COLOR); }
        }

        void draw_fog_source(ecs::registry_t& reg, ecs::entity_t entity, const fog_source_t& f, overlay_batch_t& b)
        {
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            const f32 inner = 0.5f * std::clamp(1.0f - f.edge, 0.0f, 1.0f);
            const overlay_shape_e shape =
                f.shape == fog_shape_e::ELLIPSOID ? overlay_shape_e::SPHERE : overlay_shape_e::BOX;
            b.add(shape, scaled(m, HALF_EXTENT), FOG_SOURCE_COLOR);
            if (f.edge > 0.0f) { b.add(shape, scaled(m, {inner, inner, inner}), FOG_SOURCE_EDGE_COLOR); }
        }

        // the air at a few places in the shape (around the entity when it is everywhere), an arrow each: its way in a
        // quarter of a second, no longer than to the next one
        void draw_air(const gpu::ForceField& field, const mat4& box, overlay_batch_t& b)
        {
            constexpr i32 SIDE = 2;
            constexpr f32 SECONDS = 0.25f;
            constexpr f32 APART = 1.0f / static_cast<f32>(SIDE + 1);
            const vec3 size = scale_of(box) * APART;
            const f32 longest = std::max(0.9f * std::min({size.x, size.y, size.z}), 1e-3f);
            for (i32 i = 0; i < (2 * SIDE + 1) * (2 * SIDE + 1) * (2 * SIDE + 1); i++)
            {
                const i32 n = 2 * SIDE + 1;
                const vec3 q = vec3{static_cast<f32>(i % n - SIDE), static_cast<f32>(i / n % n - SIDE),
                                    static_cast<f32>(i / (n * n) - SIDE)} *
                               APART;
                const vec3 at = transform_point(box, q);
                f32 share = 0.0f;
                const vec3 air = force_field_system::air_velocity({&field, 1}, at, share) * share;
                const f32 speed = length(air);
                if (speed < 1e-3f) { continue; }
                const f32 len = std::min(speed * SECONDS, longest);
                const vec3 dir = air * (1.0f / speed);
                const vec3 side =
                    normalize(cross(dir, std::abs(dir.y) < 0.9f ? vec3{0.0f, 1.0f, 0.0f} : vec3{1.0f, 0.0f, 0.0f}));
                const vec3 from = at - dir * (0.5f * len);
                const vec3 tip = at + dir * (0.5f * len);
                b.line(from, tip, AIR_COLOR);
                b.line(tip, tip - dir * (0.3f * len) + side * (0.15f * len), AIR_COLOR);
                b.line(tip, tip - dir * (0.3f * len) - side * (0.15f * len), AIR_COLOR);
            }
        }

        void draw_force_field(ecs::registry_t& reg, ecs::entity_t entity, const force_field_t& f, overlay_batch_t& b)
        {
            // everywhere: arrows this far around the entity
            constexpr f32 AROUND = 3.0f;
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            const bool everywhere = f.shape == force_shape_e::EVERYWHERE;
            if (!everywhere)
            {
                const overlay_shape_e shape =
                    f.shape == force_shape_e::ELLIPSOID ? overlay_shape_e::SPHERE : overlay_shape_e::BOX;
                const f32 inner = 0.5f * std::clamp(1.0f - f.edge, 0.0f, 1.0f);
                b.add(shape, scaled(m, HALF_EXTENT), AIR_COLOR);
                if (f.edge > 0.0f) { b.add(shape, scaled(m, {inner, inner, inner}), AIR_EDGE_COLOR); }
            }
            if (std::ranges::find(g_selected, entity) == g_selected.end()) { return; }
            gpu::ForceField field;
            if (!force_field_system::describe(f, m, field)) { return; }
            const mat4 box = everywhere ? trs(translation_of(m), transform_system::shown_world_rotation(reg, entity),
                                              vec3{AROUND, AROUND, AROUND})
                                        : scaled(m, HALF_EXTENT);
            draw_air(field, box, b);
        }

        // a global one covers everything: nothing to draw
        void draw_profile(ecs::registry_t& reg, ecs::entity_t entity, const profile_volume_t& v, overlay_batch_t& b)
        {
            if (v.is_global) { return; }
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            box(b, m, HALF_EXTENT, PROFILE_COLOR);
            if (v.blend_distance > 0.0f) { box(b, m, band(m, v.blend_distance), PROFILE_BAND_COLOR); }
        }

        // ---- view links and clip planes: rectangles in a frame's z = 0 plane, their fronts (+Z) as arrows

        using rect_t = std::array<vec3, 4>;

        // the entity's plane rectangle (tau::plane_rect), world
        rect_t plane_rect(ecs::registry_t& reg, ecs::entity_t entity, const mat4& world)
        {
            const plane_rect_t r = tau::plane_rect(reg, entity);
            return {transform_point(world, {r.lo.x, r.lo.y, 0.0f}), transform_point(world, {r.hi.x, r.lo.y, 0.0f}),
                    transform_point(world, {r.hi.x, r.hi.y, 0.0f}), transform_point(world, {r.lo.x, r.hi.y, 0.0f})};
        }

        vec3 rect_center(const rect_t& r) { return (r[0] + r[1] + r[2] + r[3]) * 0.25f; }

        // the outline and an arrow out of the centre along front, a quarter of the diagonal long
        void draw_rect(overlay_batch_t& b, const rect_t& r, vec3 front, vec4 color)
        {
            for (u32 i = 0; i < 4; i++) { b.line(r[i], r[(i + 1) % 4], color); }
            const f32 len = std::max(0.25f * length(r[2] - r[0]), 0.05f);
            const vec3 side = normalize(r[1] - r[0]) * (0.15f * len);
            const vec3 from = rect_center(r);
            const vec3 tip = from + front * len;
            b.line(from, tip, color);
            b.line(tip, tip - front * (0.3f * len) + side, color);
            b.line(tip, tip - front * (0.3f * len) - side, color);
        }

        // the surface with its front; carried through the link, where its far side lies at the exit with the exit's
        // front, a line between them
        void draw_link(ecs::registry_t& reg, ecs::entity_t entity, const view_link_t& link, overlay_batch_t& b)
        {
            const mat4 world = transform_system::shown_world_matrix(reg, entity);
            const rect_t surface = plane_rect(reg, entity, world);
            const bool paired = reg.valid(link.exit) && reg.all_of<transform_t>(link.exit);
            draw_rect(b, surface, view_link_frame(world)[2].xyz(), link.enabled && paired ? LINK_COLOR : OFF_COLOR);
            if (!paired) { return; }

            const mat4 exit = transform_system::shown_world_matrix(reg, link.exit);
            const mat4 through = view_link_through(world, exit);
            rect_t far;
            for (u32 i = 0; i < 4; i++) { far[i] = transform_point(through, surface[i]); }
            const vec4 color = link.enabled ? LINK_EXIT_COLOR : OFF_COLOR;
            draw_rect(b, far, view_link_frame(exit)[2].xyz(), color);
            b.line(rect_center(surface), rect_center(far), color);
        }

        // the plane entity's rectangle with the side it keeps, a line to it from the clipped entity
        void draw_clip_plane(ecs::registry_t& reg, ecs::entity_t entity, const clip_plane_t& clip, overlay_batch_t& b)
        {
            if (!reg.valid(clip.plane) || !reg.all_of<transform_t>(clip.plane)) { return; }
            const mat4 world = transform_system::shown_world_matrix(reg, clip.plane);
            const rect_t r = plane_rect(reg, clip.plane, world);
            draw_rect(b, r, normalize(world[2].xyz()), clip.enabled ? CLIP_COLOR : OFF_COLOR);
            b.line(transform_system::shown_world_matrix(reg, entity)[3].xyz(), rect_center(r), CLIP_LINE_COLOR);
        }

        // ---- the inspector's notes: what keeps a link or a clip plane from working

        bool has_frame(ecs::registry_t& reg, ecs::entity_t entity)
        { return entity != ecs::NULL_ENTITY && reg.valid(entity) && reg.all_of<transform_t>(entity); }

        std::vector<std::string> link_notes(world_t& world, ecs::entity_t entity)
        {
            std::vector<std::string> out;
            ecs::registry_t& reg = world.registry;
            const view_link_t& link = reg.get<view_link_t>(entity);
            if (!has_frame(reg, link.exit)) { out.emplace_back("No exit: the surface shows its own material"); }
            const mesh_renderer_t* mr = reg.try_get<mesh_renderer_t>(entity);
            if (!mr || !mr->mesh)
            {
                out.emplace_back("No mesh: the link shows the far side on its mesh renderer's mesh");
                return out;
            }
            // still loading: nothing to say yet
            const mesh_t* mesh = assets::get(mr->mesh);
            if (!mesh) { return out; }
            f32 off = 0.0f;
            for (const mesh_part_t& p : mesh->parts)
            {
                off = std::max({off, std::abs(p.aabb_min.z), std::abs(p.aabb_max.z)});
            }
            off *= length(transform_system::shown_world_matrix(reg, entity)[2].xyz());
            if (off > 0.001f)
            {
                out.push_back(std::format("The mesh leaves its z = 0 plane by up to {:.1f} cm: the far side is cut at "
                                          "that plane, not at the mesh",
                                          off * 100.0f));
            }
            return out;
        }

        std::vector<std::string> clip_notes(world_t& world, ecs::entity_t entity)
        {
            if (has_frame(world.registry, world.registry.get<clip_plane_t>(entity).plane)) { return {}; }
            return {"No plane: nothing is clipped"};
        }

        void draw_sound(ecs::registry_t& reg, ecs::entity_t entity, const audio_source_t& source, overlay_batch_t& b)
        {
            if (!source.spatial) { return; }
            const vec3 at = translation_of(transform_system::shown_world_matrix(reg, entity));
            if (std::ranges::find(g_selected, entity) == g_selected.end())
            {
                b.ball(at, source.range, SOUND_FAINT_COLOR);
                return;
            }
            b.ball(at, source.range, SOUND_COLOR);
            b.ball(at, std::min(source.radius, source.range), SOUND_RADIUS_COLOR);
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
            kind<fog_source_t, &draw_fog_source>(gizmo_e::FOG_VOLUMES),
            kind<force_field_t, &draw_force_field>(gizmo_e::FORCE_FIELDS),
            kind<profile_volume_t, &draw_profile>(gizmo_e::PROFILE_VOLUMES),
            kind<view_link_t, &draw_link>(gizmo_e::VIEW_LINKS),
            kind<clip_plane_t, &draw_clip_plane>(gizmo_e::CLIP_PLANES),
            kind<audio_source_t, &draw_sound>(gizmo_e::SOUNDS),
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
        panels::add_component_notes(reflection::type_hash<view_link_t>(), &link_notes);
        panels::add_component_notes(reflection::type_hash<clip_plane_t>(), &clip_notes);
    }

    void draw(ecs::registry_t& reg, const editor_context_t& ctx, u32 view_hash)
    {
        const scene_view::gizmo_level_e level = scene_view::gizmo_level();
        if (level == scene_view::gizmo_level_e::NONE) { return; }

        g_selected.clear();
        for (const u64 guid : ctx.selection.keys())
        {
            const ecs::entity_t entity = guid_system::find(reg, guid);
            if (entity != ecs::NULL_ENTITY) { g_selected.push_back(entity); }
        }

        const auto every = [level](gizmo_e gizmo)
        { return level == scene_view::gizmo_level_e::KINDS && scene_view::shows(gizmo); };
        for (const kind_t& k : KINDS)
        {
            if (every(k.gizmo)) { k.all(reg, g_batch); }
            else
            {
                for (const ecs::entity_t entity : g_selected) { k.one(reg, entity, g_batch); }
            }
        }
        g_batch.submit(view_hash);

        if (every(gizmo_e::COLLIDERS)) { physics::draw_colliders(reg, view_hash); }
        else if (!g_selected.empty()) { physics::draw_colliders(reg, view_hash, g_selected); }
    }
} // namespace tau::editor::gizmos
