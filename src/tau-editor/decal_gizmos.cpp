#include "decal_gizmos.h"

#include "tau-editor/editor_context.h"
#include "tau-editor/scene_view.h"
#include "tau/components/decal.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/render/overlay.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include <vector>

namespace tau::editor::decal_gizmos
{
    namespace
    {
        constexpr vec4 COLOR = {0.45f, 0.85f, 1.0f, 1.0f};

        vec3 point(const mat4& m, vec3 p)
        {
            return {m[0][0] * p.x + m[1][0] * p.y + m[2][0] * p.z + m[3][0],
                    m[0][1] * p.x + m[1][1] * p.y + m[2][1] * p.z + m[3][1],
                    m[0][2] * p.x + m[1][2] * p.y + m[2][2] * p.z + m[3][2]};
        }
    } // namespace

    void draw(ecs::registry_t& reg, const editor_context_t& ctx, u32 view_hash)
    {
        std::vector<renderer::overlay_line_t> out;
        auto view = reg.view<decal_t, transform_t>();
        for (const ecs::entity_t entity : view)
        {
            if (!scene_view::shows(scene_view::gizmo_e::DECALS) &&
                !ctx.selection.contains(guid_system::of(reg, entity)))
            {
                continue;
            }
            const mat4 m = transform_system::shown_world_matrix(reg, entity);
            // the box's 12 edges
            for (u32 i = 0; i < 8; i++)
            {
                const vec3 a = {i & 1 ? 0.5f : -0.5f, i & 2 ? 0.5f : -0.5f, i & 4 ? 0.5f : -0.5f};
                for (u32 bit : {1u, 2u, 4u})
                {
                    if (i & bit) { continue; }
                    const u32 j = i | bit;
                    const vec3 b = {j & 1 ? 0.5f : -0.5f, j & 2 ? 0.5f : -0.5f, j & 4 ? 0.5f : -0.5f};
                    out.push_back({point(m, a), point(m, b), COLOR});
                }
            }
            // the projection direction (-Z) with a head
            const vec3 from = point(m, {0.0f, 0.0f, 0.5f});
            const vec3 to = point(m, {0.0f, 0.0f, -0.5f});
            out.push_back({from, to, COLOR});
            out.push_back({to, point(m, {0.1f, 0.0f, -0.35f}), COLOR});
            out.push_back({to, point(m, {-0.1f, 0.0f, -0.35f}), COLOR});
        }
        if (!out.empty()) { renderer::submit_overlay_lines(view_hash, out, 1.5f, renderer::overlay_depth_e::ON_TOP); }
    }
} // namespace tau::editor::decal_gizmos
