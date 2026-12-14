// clang-format off
#include <Jolt/Jolt.h>
// clang-format on
#include "tau/components/physics.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/physics/collision_mesh.h"
#include "tau/physics/physics.h"
#include "tau/physics/shape.h"
#include "tau/render/overlay.h"
#include "tau/systems/transform.h"

#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <algorithm>
#include <cmath>
#include <cstring>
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

        // null: a collider alone, a static body
        vec4 color_of(const rigidbody_t* rb, bool character)
        {
            if (character) { return srgb(200, 120, 255, 1.0f); }
            if (rb && rb->sensor) { return srgb(240, 220, 60, 1.0f); }
            switch (rb ? rb->type : body_type_e::STATIC)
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

        struct edge_t
        {
            vec3 a;
            vec3 b;
        };

        bool before(const vec3& a, const vec3& b) { return std::memcmp(&a, &b, sizeof(vec3)) < 0; }

        // mesh space, each edge once: a hull's faces, else every triangle
        void build_edges(collision_mesh_t& mesh)
        {
            std::vector<edge_t> all;
            const auto add = [&](const vec3& a, const vec3& b)
            { all.push_back(before(b, a) ? edge_t{b, a} : edge_t{a, b}); };
            const JPH::Shape& shape = *mesh.shape;
            const JPH::Vec3 com = shape.GetCenterOfMass();

            if (shape.GetSubType() == JPH::EShapeSubType::ConvexHull)
            {
                // points about the centre of mass
                const auto& hull = static_cast<const JPH::ConvexHullShape&>(shape);
                const auto point = [&](JPH::uint i)
                {
                    const JPH::Vec3 p = hull.GetPoint(i) + com;
                    return vec3{p.GetX(), p.GetY(), p.GetZ()};
                };
                std::vector<JPH::uint> face(hull.GetNumPoints());
                for (JPH::uint f = 0; f < hull.GetNumFaces(); f++)
                {
                    const JPH::uint n = hull.GetFaceVertices(f, static_cast<JPH::uint>(face.size()), face.data());
                    for (JPH::uint i = 0; i < n; i++) { add(point(face[i]), point(face[(i + 1) % n])); }
                }
            }
            else
            {
                constexpr int BATCH = 256;
                std::vector<JPH::Float3> v(BATCH * 3);
                JPH::Shape::GetTrianglesContext context;
                shape.GetTrianglesStart(context, JPH::AABox::sBiggest(), com, JPH::Quat::sIdentity(),
                                        JPH::Vec3::sOne());
                for (int n = 0; (n = shape.GetTrianglesNext(context, BATCH, v.data())) > 0;)
                {
                    for (int t = 0; t < n; t++)
                    {
                        const JPH::Float3* c = &v[static_cast<size_t>(t) * 3];
                        const vec3 p[3] = {
                            {c[0].x, c[0].y, c[0].z},
                            {c[1].x, c[1].y, c[1].z},
                            {c[2].x, c[2].y, c[2].z}
                        };
                        add(p[0], p[1]);
                        add(p[1], p[2]);
                        add(p[2], p[0]);
                    }
                }
            }

            std::sort(all.begin(), all.end(),
                      [](const edge_t& x, const edge_t& y) { return std::memcmp(&x, &y, sizeof(edge_t)) < 0; });
            const auto last = std::unique(all.begin(), all.end(), [](const edge_t& x, const edge_t& y)
                                          { return std::memcmp(&x, &y, sizeof(edge_t)) == 0; });
            mesh.edges.clear();
            mesh.edges.reserve(static_cast<size_t>(last - all.begin()) * 2);
            for (auto it = all.begin(); it != last; ++it)
            {
                mesh.edges.push_back(it->a);
                mesh.edges.push_back(it->b);
            }
        }

        void add_mesh(lines_t& lines, const collider_t& collider, const vec3& scale, const vec3& offset)
        {
            collision_mesh_t* mesh = assets::get(collider.mesh);
            if (!mesh || !mesh->shape) { return; }
            if (mesh->edges.empty()) { build_edges(*mesh); }
            lines.out.reserve(lines.out.size() + mesh->edges.size() / 2);
            for (size_t i = 0; i + 1 < mesh->edges.size(); i += 2)
            {
                lines.line(mesh->edges[i] * scale + offset, mesh->edges[i + 1] * scale + offset);
            }
        }

        // the shape physics builds, in the shown pose, coloured by its body; a character without colliders: its
        // capsule
        void add_collider(ecs::registry_t& reg, ecs::entity_t entity, std::vector<renderer::overlay_line_t>& out)
        {
            const frame_t frame = frame_of(transform_system::shown_world_matrix(reg, entity));
            const ecs::entity_t owner = detail::owner_of(reg, transform_system::links_view(reg), entity);
            const rigidbody_t* rb = owner != ecs::NULL_ENTITY ? reg.try_get<rigidbody_t>(owner) : nullptr;
            const bool character = !rb && owner != ecs::NULL_ENTITY;
            const body_type_e type = character ? body_type_e::DYNAMIC : rb ? rb->type : body_type_e::STATIC;
            const collider_t* collider = reg.try_get<collider_t>(entity);
            const detail::shape_t shape = collider
                                              ? detail::shape_of(reg, entity, frame.scale, type)
                                              : detail::shape_of(character ? &detail::character_capsule() : nullptr,
                                                                 detail::collider_off(reg, entity), frame.scale, type);
            lines_t lines{out, frame, color_of(rb, character)};
            switch (shape.kind)
            {
            case detail::shape_kind_e::BOX: add_box(lines, shape.half_extents, shape.offset); break;
            case detail::shape_kind_e::SPHERE: add_sphere(lines, shape.radius, shape.offset); break;
            case detail::shape_kind_e::CAPSULE:
                add_capsule(lines, shape.radius, shape.half_height, shape.offset);
                break;
            case detail::shape_kind_e::TRIANGLES:
            case detail::shape_kind_e::CONVEX:
                add_mesh(lines, reg.get<collider_t>(entity), shape.scale, shape.offset);
                break;
            case detail::shape_kind_e::EMPTY: break;
            }
        }
    } // namespace

    void draw_colliders(ecs::registry_t& reg, u32 view_hash)
    {
        std::vector<renderer::overlay_line_t> out;
        for (const ecs::entity_t entity : reg.view<collider_t, transform_t>()) { add_collider(reg, entity, out); }
        // a rigidbody without any collider: the unit box; a character: its capsule
        std::vector<detail::part_t> parts;
        for (auto [entity, rb, transform] : reg.view<rigidbody_t, transform_t>(entt::exclude<collider_t>).each())
        {
            detail::parts_of(reg, entity, transform_system::first_child(reg, entity), transform.local_scale, rb.type,
                             parts);
            if (parts.empty()) { add_collider(reg, entity, out); }
        }
        for (auto [entity, character, transform] :
             reg.view<character_t, transform_t>(entt::exclude<collider_t, rigidbody_t>).each())
        {
            detail::parts_of(reg, entity, transform_system::first_child(reg, entity), transform.local_scale,
                             body_type_e::DYNAMIC, parts);
            if (parts.empty()) { add_collider(reg, entity, out); }
        }
        if (!out.empty()) { renderer::submit_overlay_lines(view_hash, out, 1.5f, renderer::overlay_depth_e::ON_TOP); }
    }

    void draw_colliders(ecs::registry_t& reg, u32 view_hash, std::span<const ecs::entity_t> entities)
    {
        std::vector<renderer::overlay_line_t> out;
        std::vector<detail::part_t> parts;
        for (const ecs::entity_t entity : entities)
        {
            if (!reg.valid(entity) || !reg.all_of<transform_t>(entity)) { continue; }

            if (!reg.any_of<rigidbody_t, character_t>(entity))
            {
                if (reg.all_of<collider_t>(entity)) { add_collider(reg, entity, out); }
                continue;
            }

            // a body: its own and the parts below it; none below: its own or its default shape
            const rigidbody_t* rb = reg.try_get<rigidbody_t>(entity);
            detail::parts_of(reg, entity, transform_system::first_child(reg, entity),
                             reg.get<transform_t>(entity).local_scale, rb ? rb->type : body_type_e::DYNAMIC, parts);
            for (const detail::part_t& part : parts) { add_collider(reg, part.entity, out); }
            if (parts.empty()) { add_collider(reg, entity, out); }
        }
        if (!out.empty()) { renderer::submit_overlay_lines(view_hash, out, 1.5f, renderer::overlay_depth_e::ON_TOP); }
    }
} // namespace tau::physics
