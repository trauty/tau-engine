#include "volume_gizmos.h"

#include "tau-editor/editor_context.h"
#include "tau-editor/scene_view.h"
#include "tau/components/fog_volume.h"
#include "tau/components/irradiance_volume.h"
#include "tau/components/profile_volume.h"
#include "tau/components/reflection_probe.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/render/overlay.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tau::editor::volume_gizmos
{
    namespace
    {
        constexpr vec4 COLOR = {0.35f, 0.95f, 0.5f, 1.0f};
        // where the volume's blend into the cascades ends
        constexpr vec4 BAND_COLOR = {0.2f, 0.5f, 0.28f, 1.0f};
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

        vec3 point(const mat4& m, vec3 p)
        {
            return {m[0][0] * p.x + m[1][0] * p.y + m[2][0] * p.z + m[3][0],
                    m[0][1] * p.x + m[1][1] * p.y + m[2][1] * p.z + m[3][1],
                    m[0][2] * p.x + m[1][2] * p.y + m[2][2] * p.z + m[3][2]};
        }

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

        // the 12 edges of the box +-half in the unit cube's space
        void box(std::vector<renderer::overlay_line_t>& out, const mat4& m, vec3 half, vec4 color)
        {
            for (u32 i = 0; i < 8; i++)
            {
                const vec3 a = {i & 1 ? half.x : -half.x, i & 2 ? half.y : -half.y, i & 4 ? half.z : -half.z};
                for (u32 bit : {1u, 2u, 4u})
                {
                    if (i & bit) { continue; }
                    const u32 j = i | bit;
                    const vec3 b = {j & 1 ? half.x : -half.x, j & 2 ? half.y : -half.y, j & 4 ? half.z : -half.z};
                    out.push_back({point(m, a), point(m, b), color});
                }
            }
        }

        // the ellipsoid of radii r inside the unit cube's space: a circle in each axis plane
        void ellipsoid(std::vector<renderer::overlay_line_t>& out, const mat4& m, f32 r, vec4 color)
        {
            constexpr u32 SEGMENTS = 48;
            for (u32 axis = 0; axis < 3; axis++)
            {
                const u32 a = (axis + 1) % 3;
                const u32 b = (axis + 2) % 3;
                vec3 prev = {};
                for (u32 i = 0; i <= SEGMENTS; i++)
                {
                    const f32 t = 6.2831853f * static_cast<f32>(i) / static_cast<f32>(SEGMENTS);
                    vec3 p = {};
                    p[a] = std::cos(t) * r;
                    p[b] = std::sin(t) * r;
                    const vec3 w = point(m, p);
                    if (i > 0) { out.push_back({prev, w, color}); }
                    prev = w;
                }
            }
        }
    } // namespace

    void draw(ecs::registry_t& reg, const editor_context_t& ctx, u32 view_hash)
    {
        // every one with the switch, else the selected
        const auto shown = [&](scene_view::gizmo_e gizmo, ecs::entity_t entity)
        { return scene_view::shows(gizmo) || ctx.selection.contains(guid_system::of(reg, entity)); };

        std::vector<renderer::overlay_line_t> out;
        for (auto [entity, v, transform] : reg.view<irradiance_volume_t, transform_t>().each())
        {
            if (!shown(scene_view::gizmo_e::GI_VOLUMES, entity)) { continue; }
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            box(out, m, {0.5f, 0.5f, 0.5f}, COLOR);
            // one grid step out per axis
            const auto step = [](u32 n)
            {
                return TAU_GI_VOLUME_BLEND_BAND /
                       static_cast<f32>(std::clamp(n, TAU_GI_VOLUME_MIN_DIM, TAU_GI_VOLUME_MAX_DIM));
            };
            box(out, m, {0.5f + step(v.probes_x), 0.5f + step(v.probes_y), 0.5f + step(v.probes_z)}, BAND_COLOR);
        }
        for (auto [entity, p, transform] : reg.view<reflection_probe_t, transform_t>().each())
        {
            if (!shown(scene_view::gizmo_e::REFLECTION_PROBES, entity)) { continue; }
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            box(out, m, {0.5f, 0.5f, 0.5f}, PROBE_COLOR);
            box(out, m, band(m, p.fade), PROBE_BAND_COLOR);
            vec3 capture = m[3].xyz();
            vec3 axes[3];
            for (i32 k = 0; k < 3; k++)
            {
                const f32 len = length(m[k].xyz());
                axes[k] = len > 0.0f ? m[k].xyz() * (1.0f / len) : vec3{};
                capture = capture + axes[k] * p.capture_offset[k];
            }
            // the capture point: a cross along the box's axes
            constexpr f32 ARM = 0.25f;
            for (const vec3& a : axes) { out.push_back({capture - a * ARM, capture + a * ARM, CAPTURE_COLOR}); }
        }
        for (auto [entity, f, transform] : reg.view<fog_volume_t, transform_t>().each())
        {
            if (!shown(scene_view::gizmo_e::FOG_VOLUMES, entity)) { continue; }
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            const f32 inner = 0.5f * std::clamp(1.0f - f.edge, 0.0f, 1.0f);
            if (f.shape == fog_shape_e::ELLIPSOID)
            {
                ellipsoid(out, m, 0.5f, FOG_COLOR);
                if (f.edge > 0.0f) { ellipsoid(out, m, inner, FOG_EDGE_COLOR); }
                continue;
            }
            box(out, m, {0.5f, 0.5f, 0.5f}, FOG_COLOR);
            if (f.edge > 0.0f) { box(out, m, {inner, inner, inner}, FOG_EDGE_COLOR); }
        }
        // a global one covers everything: nothing to draw
        for (auto [entity, v, transform] : reg.view<profile_volume_t, transform_t>().each())
        {
            if (v.is_global) { continue; }
            if (!shown(scene_view::gizmo_e::PROFILE_VOLUMES, entity)) { continue; }
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            box(out, m, {0.5f, 0.5f, 0.5f}, PROFILE_COLOR);
            if (v.blend_distance > 0.0f) { box(out, m, band(m, v.blend_distance), PROFILE_BAND_COLOR); }
        }
        if (!out.empty()) { renderer::submit_overlay_lines(view_hash, out, 1.5f, renderer::overlay_depth_e::ON_TOP); }
    }
} // namespace tau::editor::volume_gizmos
