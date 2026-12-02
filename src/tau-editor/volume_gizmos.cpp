#include "volume_gizmos.h"

#include "tau-editor/editor_context.h"
#include "tau/components/irradiance_volume.h"
#include "tau/components/reflection_probe.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/render/overlay.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include <algorithm>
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

        vec3 point(const mat4& m, vec3 p)
        {
            return {m[0][0] * p.x + m[1][0] * p.y + m[2][0] * p.z + m[3][0],
                    m[0][1] * p.x + m[1][1] * p.y + m[2][1] * p.z + m[3][1],
                    m[0][2] * p.x + m[1][2] * p.y + m[2][2] * p.z + m[3][2]};
        }

        // the 12 edges of the box +-half in the unit cube's space
        void box(std::vector<renderer::overlay_line_t>& out, const mat4& m, vec3 half, vec4 color)
        {
            for (u32_t i = 0; i < 8; i++)
            {
                const vec3 a = {i & 1 ? half.x : -half.x, i & 2 ? half.y : -half.y, i & 4 ? half.z : -half.z};
                for (u32_t bit : {1u, 2u, 4u})
                {
                    if (i & bit) { continue; }
                    const u32_t j = i | bit;
                    const vec3 b = {j & 1 ? half.x : -half.x, j & 2 ? half.y : -half.y, j & 4 ? half.z : -half.z};
                    out.push_back({point(m, a), point(m, b), color});
                }
            }
        }
    } // namespace

    void draw(ecs::registry_t& reg, const editor_context_t& ctx, u32_t view_hash)
    {
        std::vector<renderer::overlay_line_t> out;
        for (auto [entity, v, transform] : reg.view<irradiance_volume_t, transform_t>().each())
        {
            if (!ctx.show_gi_volumes && !ctx.selection.contains(guid_system::of(reg, entity))) { continue; }
            const mat4 m = transform_system::world_matrix(reg, entity);
            box(out, m, {0.5f, 0.5f, 0.5f}, COLOR);
            // one grid step out per axis
            const auto step = [](u32_t n)
            {
                return TAU_GI_VOLUME_BLEND_BAND /
                       static_cast<f32>(std::clamp(n, TAU_GI_VOLUME_MIN_DIM, TAU_GI_VOLUME_MAX_DIM));
            };
            box(out, m, {0.5f + step(v.probes_x), 0.5f + step(v.probes_y), 0.5f + step(v.probes_z)}, BAND_COLOR);
        }
        for (auto [entity, p, transform] : reg.view<reflection_probe_t, transform_t>().each())
        {
            if (!ctx.show_refl_probes && !ctx.selection.contains(guid_system::of(reg, entity))) { continue; }
            const mat4 m = transform_system::world_matrix(reg, entity);
            box(out, m, {0.5f, 0.5f, 0.5f}, PROBE_COLOR);
            // the fade in metres out of each face (its corners are round, drawn square)
            vec3 band = {0.5f, 0.5f, 0.5f};
            vec3 capture = m[3].xyz();
            vec3 axes[3];
            for (int k = 0; k < 3; k++)
            {
                const f32 len = length(m[k].xyz());
                axes[k] = len > 0.0f ? m[k].xyz() * (1.0f / len) : vec3{};
                band[k] += len > 0.0f ? std::max(p.fade, 0.0f) / len : 0.0f;
                capture = capture + axes[k] * p.capture_offset[k];
            }
            box(out, m, band, PROBE_BAND_COLOR);
            // the capture point: a cross along the box's axes
            constexpr f32 ARM = 0.25f;
            for (const vec3& a : axes) { out.push_back({capture - a * ARM, capture + a * ARM, CAPTURE_COLOR}); }
        }
        if (!out.empty()) { renderer::submit_overlay_lines(view_hash, out, 1.5f, renderer::overlay_depth_e::ON_TOP); }
    }
} // namespace tau::editor::volume_gizmos
