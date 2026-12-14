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
#include <vector>

namespace tau::physics
{
    namespace
    {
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
            mat4 rigid;
            vec3 scale;
        };

        frame_t frame_of(const mat4& world)
        {
            frame_t frame;
            frame.rigid = world;
            for (u32 i = 0; i < 3; i++)
            {
                const vec3 column = world[i].xyz();
                const f32 length = tau::length(column);
                const vec3 axis = length > 0.0f ? column * (1.0f / length) : vec3{};
                frame.rigid[i] = {axis.x, axis.y, axis.z, 0.0f};
                (&frame.scale.x)[i] = length;
            }
            return frame;
        }

        // the frame's space: x, y, z columns scaled, at origin
        mat4 place(const frame_t& frame, const vec3& origin, const vec3& x, const vec3& y, const vec3& z)
        {
            mat4 m;
            m[0] = {x.x, x.y, x.z, 0.0f};
            m[1] = {y.x, y.y, y.z, 0.0f};
            m[2] = {z.x, z.y, z.z, 0.0f};
            m[3] = {origin.x, origin.y, origin.z, 1.0f};
            return frame.rigid * m;
        }

        struct edge_t
        {
            vec3 a;
            vec3 b;
        };

        bool before(const vec3& a, const vec3& b) { return std::memcmp(&a, &b, sizeof(vec3)) < 0; }

        // mesh space, each edge once: a hull's faces, else every triangle
        renderer::overlay_shape_h build_edges(const collision_mesh_t& mesh)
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
            std::vector<renderer::overlay_line_t> lines;
            lines.reserve(static_cast<size_t>(last - all.begin()));
            for (auto it = all.begin(); it != last; ++it) { lines.push_back({it->a, it->b}); }
            return renderer::create_overlay_shape(lines, "collision mesh edges");
        }

        void add_capsule(renderer::overlay_batch_t& batch, const frame_t& f, vec4 color, f32 r, f32 half,
                         const vec3& center)
        {
            using renderer::overlay_shape_e;
            const vec3 top = center + vec3{0.0f, half, 0.0f};
            const vec3 bottom = center - vec3{0.0f, half, 0.0f};
            const vec3 x = {r, 0.0f, 0.0f};
            const vec3 y = {0.0f, r, 0.0f};
            const vec3 z = {0.0f, 0.0f, r};

            // the rings in XZ, the caps' arcs in XY and ZY (the bottom ones turned half round)
            batch.add(overlay_shape_e::CIRCLE, place(f, top, x, z, y), color);
            batch.add(overlay_shape_e::CIRCLE, place(f, bottom, x, z, y), color);
            batch.add(overlay_shape_e::HALF_CIRCLE, place(f, top, x, y, z), color);
            batch.add(overlay_shape_e::HALF_CIRCLE, place(f, bottom, -x, -y, z), color);
            batch.add(overlay_shape_e::HALF_CIRCLE, place(f, top, z, y, x), color);
            batch.add(overlay_shape_e::HALF_CIRCLE, place(f, bottom, -z, -y, x), color);
            for (const vec3 side : {x, -x, z, -z})
            {
                batch.line(transform_point(f.rigid, top + side), transform_point(f.rigid, bottom + side), color);
            }
        }

        // the shape physics builds, in the shown pose, coloured by its body; a character without colliders: its
        // capsule
        void add_collider(ecs::registry_t& reg, ecs::entity_t entity, renderer::overlay_batch_t& batch)
        {
            using renderer::overlay_shape_e;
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
            const vec4 color = color_of(rb, character);
            switch (shape.kind)
            {
            case detail::shape_kind_e::BOX:
            {
                const vec3 h = shape.half_extents;
                batch.add(overlay_shape_e::BOX,
                          place(frame, shape.offset, {h.x, 0.0f, 0.0f}, {0.0f, h.y, 0.0f}, {0.0f, 0.0f, h.z}), color);
                break;
            }
            case detail::shape_kind_e::SPHERE:
            {
                const f32 r = shape.radius;
                batch.add(overlay_shape_e::SPHERE,
                          place(frame, shape.offset, {r, 0.0f, 0.0f}, {0.0f, r, 0.0f}, {0.0f, 0.0f, r}), color);
                break;
            }
            case detail::shape_kind_e::CAPSULE:
                add_capsule(batch, frame, color, shape.radius, shape.half_height, shape.offset);
                break;
            case detail::shape_kind_e::TRIANGLES:
            case detail::shape_kind_e::CONVEX:
            {
                collision_mesh_t* mesh = assets::get(reg.get<collider_t>(entity).mesh);
                if (!mesh || !mesh->shape) { break; }
                if (!mesh->edges.valid()) { mesh->edges = build_edges(*mesh); }
                const vec3 k = shape.scale;
                batch.add(mesh->edges,
                          place(frame, shape.offset, {k.x, 0.0f, 0.0f}, {0.0f, k.y, 0.0f}, {0.0f, 0.0f, k.z}), color);
                break;
            }
            case detail::shape_kind_e::EMPTY: break;
            }
        }

        // one batch for every call: its runs and capacity kept
        renderer::overlay_batch_t g_batch;
    } // namespace

    void draw_colliders(ecs::registry_t& reg, u32 view_hash)
    {
        renderer::overlay_batch_t& out = g_batch;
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
        out.submit(view_hash);
    }

    void draw_colliders(ecs::registry_t& reg, u32 view_hash, std::span<const ecs::entity_t> entities)
    {
        renderer::overlay_batch_t& out = g_batch;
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
        out.submit(view_hash);
    }
} // namespace tau::physics
