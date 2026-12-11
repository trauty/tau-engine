#include "tau/components/physics.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/physics/physics.h"
#include "tau/physics/shape.h"
#include "tau/render/overlay.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace tau::physics
{
    namespace
    {
        constexpr u32 CIRCLE_SEGMENTS = 32;

        vec4 srgb(f32 r, f32 g, f32 b, f32 a)
        {
            auto linear = [](f32 c)
            {
                c /= 255.0f;
                return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
            };
            return {linear(r), linear(g), linear(b), a};
        }

        vec4 color_of(const rigidbody_t* rb)
        {
            if (!rb) { return srgb(160, 160, 160, 0.6f); }
            if (rb->is_sensor) { return srgb(240, 220, 60, 1.0f); }
            switch (rb->type)
            {
            case body_type_e::STATIC: return srgb(90, 220, 110, 1.0f);
            case body_type_e::KINEMATIC: return srgb(80, 160, 255, 1.0f);
            case body_type_e::DYNAMIC: break;
            }
            return srgb(255, 150, 50, 1.0f);
        }

        // rotation + position without scale, the shape has it
        struct frame_t
        {
            vec3 origin;
            vec3 axes[3];
            vec3 scale;

            vec3 at(const vec3& p) const { return origin + axes[0] * p.x + axes[1] * p.y + axes[2] * p.z; }
        };

        frame_t frame_of(const mat4& world)
        {
            frame_t frame;
            frame.origin = translation_of(world);
            for (u32 i = 0; i < 3; i++)
            {
                const vec3 column = world[i].xyz();
                const f32 length = tau::length(column);
                frame.axes[i] = length > 0.0f ? column * (1.0f / length) : vec3{};
                (&frame.scale.x)[i] = length;
            }
            return frame;
        }

        struct lines_t
        {
            std::vector<renderer::overlay_line_t>& out;
            const frame_t& frame;
            vec4 color;

            void line(const vec3& a, const vec3& b) { out.push_back({frame.at(a), frame.at(b), color}); }

            void arc(const vec3& center, f32 radius, u32 u, u32 v, f32 from, f32 to)
            {
                const u32 segments =
                    std::max(1u, static_cast<u32>(CIRCLE_SEGMENTS * (to - from) / (2.0f * std::numbers::pi_v<f32>)));
                vec3 previous;
                for (u32 i = 0; i <= segments; i++)
                {
                    const f32 angle = from + (to - from) * static_cast<f32>(i) / static_cast<f32>(segments);
                    vec3 point = center;
                    (&point.x)[u] += std::cos(angle) * radius;
                    (&point.x)[v] += std::sin(angle) * radius;
                    if (i > 0) { line(previous, point); }
                    previous = point;
                }
            }

            void circle(const vec3& center, f32 radius, u32 u, u32 v)
            { arc(center, radius, u, v, 0.0f, 2.0f * std::numbers::pi_v<f32>); }
        };

        void add_box(lines_t& lines, const vec3& half, const vec3& center)
        {
            auto corner = [&](u32 i)
            {
                return center +
                       vec3{(i & 1) ? half.x : -half.x, (i & 2) ? half.y : -half.y, (i & 4) ? half.z : -half.z};
            };
            for (u32 i = 0; i < 8; i++)
            {
                for (u32 bit = 1; bit < 8; bit <<= 1)
                {
                    if (!(i & bit)) { lines.line(corner(i), corner(i | bit)); }
                }
            }
        }

        void add_sphere(lines_t& lines, f32 r, const vec3& center)
        {
            lines.circle(center, r, 0, 1);
            lines.circle(center, r, 0, 2);
            lines.circle(center, r, 1, 2);
        }

        void add_capsule(lines_t& lines, f32 r, f32 half, const vec3& center)
        {
            const vec3 top = center + vec3{0.0f, half, 0.0f};
            const vec3 bottom = center - vec3{0.0f, half, 0.0f};
            constexpr f32 pi = std::numbers::pi_v<f32>;

            lines.circle(top, r, 0, 2);
            lines.circle(bottom, r, 0, 2);
            lines.arc(top, r, 0, 1, 0.0f, pi);
            lines.arc(bottom, r, 0, 1, pi, 2.0f * pi);
            lines.arc(top, r, 2, 1, 0.0f, pi);
            lines.arc(bottom, r, 2, 1, pi, 2.0f * pi);
            lines.line(top + vec3{r, 0.0f, 0.0f}, bottom + vec3{r, 0.0f, 0.0f});
            lines.line(top - vec3{r, 0.0f, 0.0f}, bottom - vec3{r, 0.0f, 0.0f});
            lines.line(top + vec3{0.0f, 0.0f, r}, bottom + vec3{0.0f, 0.0f, r});
            lines.line(top - vec3{0.0f, 0.0f, r}, bottom - vec3{0.0f, 0.0f, r});
        }

        // the shape physics builds, in the shown pose
        void add_collider(ecs::registry_t& reg, ecs::entity_t entity, std::vector<renderer::overlay_line_t>& out)
        {
            const frame_t frame = frame_of(transform_system::shown_world_matrix(reg, entity));
            const detail::shape_t shape = detail::shape_of(reg, entity, frame.scale);
            lines_t lines{out, frame, color_of(reg.try_get<rigidbody_t>(entity))};
            switch (shape.kind)
            {
            case detail::shape_kind_e::BOX: add_box(lines, shape.half_extents, shape.offset); break;
            case detail::shape_kind_e::SPHERE: add_sphere(lines, shape.radius, shape.offset); break;
            case detail::shape_kind_e::CAPSULE:
                add_capsule(lines, shape.radius, shape.half_height, shape.offset);
                break;
            case detail::shape_kind_e::EMPTY: break;
            }
        }
    } // namespace

    void draw_colliders(ecs::registry_t& reg, u32 view_hash)
    {
        std::vector<renderer::overlay_line_t> out;
        for (const ecs::entity_t entity : reg.view<collider_t, transform_t>()) { add_collider(reg, entity, out); }
        // a rigidbody without a collider: the unit box
        for (const ecs::entity_t entity : reg.view<rigidbody_t, transform_t>(entt::exclude<collider_t>))
        {
            add_collider(reg, entity, out);
        }

        if (!out.empty()) { renderer::submit_overlay_lines(view_hash, out, 1.5f, renderer::overlay_depth_e::ON_TOP); }
    }
} // namespace tau::physics
