#include "tau/physics/shape.h"

#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/physics/collision_mesh.h"
#include "tau/systems/enabled.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace tau::physics::detail
{
    namespace
    {
        f32 max_abs(f32 a, f32 b) { return std::max(std::abs(a), std::abs(b)); }

        // Jolt refuses a zero scale; the sign mirrors
        f32 nonzero(f32 s) { return std::copysign(std::max(std::abs(s), MIN_DIMENSION), s); }

        bool same(f32 a, f32 b) { return std::bit_cast<u32>(a) == std::bit_cast<u32>(b); }
        bool same(const vec3& a, const vec3& b) { return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z); }
        bool same(const quat& a, const quat& b)
        { return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z) && same(a.w, b.w); }

        part_t part(ecs::entity_t entity, const collider_t& collider, const mat4& in_body, body_type_e type)
        {
            vec3 position;
            quat rotation;
            vec3 scale;
            decompose(in_body, position, rotation, scale);

            part_t out{entity, shape_of(&collider, false, scale, type), {}, collider.layer};
            out.pose = {position + rotate(rotation, out.shape.offset), rotation};
            out.shape.offset = {};
            return out;
        }

        // depth first below parent, not into another body
        void add_below(const ecs::registry_t& reg, ecs::entity_t parent, const mat4& parent_in_body, body_type_e type,
                       std::vector<part_t>& out)
        {
            for (ecs::entity_t child = transform_system::first_child(reg, parent); child != ecs::NULL_ENTITY;
                 child = transform_system::next_sibling(reg, child))
            {
                if (reg.any_of<rigidbody_t, character_t>(child)) { continue; }
                const transform_t* t = reg.try_get<transform_t>(child);
                if (!t) { continue; }

                const mat4 in_body = parent_in_body * trs(t->local_position, t->local_rotation, t->local_scale);
                if (const collider_t* collider = reg.try_get<collider_t>(child))
                {
                    out.push_back(part(child, *collider, in_body, type));
                }
                add_below(reg, child, in_body, type, out);
            }
        }
    } // namespace

    shape_t shape_of(const collider_t* collider, bool off, const vec3& scale, body_type_e type)
    {
        shape_t shape;
        if (off) { return shape; }

        static const collider_t UNIT_BOX;
        const collider_t& c = collider ? *collider : UNIT_BOX;
        shape.offset = c.offset * scale;

        switch (c.shape)
        {
        case collider_shape_e::SPHERE:
            shape.kind = shape_kind_e::SPHERE;
            shape.radius = std::max(c.radius * std::max(max_abs(scale.x, scale.y), std::abs(scale.z)), MIN_DIMENSION);
            return shape;
        case collider_shape_e::CAPSULE:
            shape.radius = std::max(c.radius * max_abs(scale.x, scale.z), MIN_DIMENSION);
            shape.half_height = std::max(c.height * std::abs(scale.y) * 0.5f - shape.radius, 0.0f);
            shape.kind = shape.half_height > 0.0f ? shape_kind_e::CAPSULE : shape_kind_e::SPHERE;
            return shape;
        case collider_shape_e::MESH:
        {
            const collision_mesh_t* mesh = assets::get(c.mesh);
            if (!mesh || !mesh->shape) { return shape; }
            const bool triangles = mesh->kind == collision_kind_e::TRIANGLES;
            if (triangles && type == body_type_e::DYNAMIC)
            {
                shape.refused = true;
                return shape;
            }
            shape.kind = triangles ? shape_kind_e::TRIANGLES : shape_kind_e::CONVEX;
            shape.mesh = mesh->shape;
            shape.scale = {nonzero(scale.x), nonzero(scale.y), nonzero(scale.z)};
            return shape;
        }
        case collider_shape_e::BOX: break;
        }

        // half of the size: exact, the same bits as the half scaled
        shape.kind = shape_kind_e::BOX;
        shape.half_extents = {std::max(std::abs(c.size.x * 0.5f * scale.x), MIN_DIMENSION),
                              std::max(std::abs(c.size.y * 0.5f * scale.y), MIN_DIMENSION),
                              std::max(std::abs(c.size.z * 0.5f * scale.z), MIN_DIMENSION)};
        return shape;
    }

    const collider_t& character_capsule()
    {
        static const collider_t capsule = []
        {
            collider_t c;
            c.shape = collider_shape_e::CAPSULE;
            c.radius = 0.3f;
            c.height = 1.8f;
            c.offset = {0.0f, 0.9f, 0.0f};
            return c;
        }();
        return capsule;
    }

    bool collider_off(const ecs::registry_t& reg, ecs::entity_t entity)
    { return enabled_system::state_of<collider_t>(reg, entity) == enabled_system::state_e::OFF; }

    shape_t shape_of(const ecs::registry_t& reg, ecs::entity_t entity, const vec3& scale, body_type_e type)
    {
        const collider_t* collider = reg.try_get<collider_t>(entity);
        return shape_of(collider, !collider && collider_off(reg, entity), scale, type);
    }

    bool same_shape(const shape_t& a, const shape_t& b)
    {
        return a.kind == b.kind && same(a.half_extents, b.half_extents) && same(a.radius, b.radius) &&
               same(a.half_height, b.half_height) && a.mesh == b.mesh && same(a.scale, b.scale) &&
               same(a.offset, b.offset) && a.refused == b.refused;
    }

    ecs::entity_t owner_of(const ecs::registry_t& reg, const transform_system::links_view_t& hierarchy,
                           ecs::entity_t entity)
    {
        for (ecs::entity_t e = entity; e != ecs::NULL_ENTITY; e = transform_system::links(hierarchy, e).parent)
        {
            if (reg.any_of<rigidbody_t, character_t>(e)) { return e; }
        }
        return ecs::NULL_ENTITY;
    }

    void parts_of(const ecs::registry_t& reg, ecs::entity_t owner, ecs::entity_t first_child, const vec3& scale,
                  body_type_e type, std::vector<part_t>& out)
    {
        out.clear();
        if (first_child == ecs::NULL_ENTITY) { return; }

        const mat4 owner_in_body = trs({}, {}, scale);
        if (const collider_t* own = reg.try_get<collider_t>(owner))
        {
            out.push_back(part(owner, *own, owner_in_body, type));
        }
        const size_t own_parts = out.size();
        add_below(reg, owner, owner_in_body, type, out);
        if (out.size() == own_parts) { out.clear(); }
    }

    bool same_parts(std::span<const part_t> a, std::span<const part_t> b)
    {
        if (a.size() != b.size()) { return false; }
        for (size_t i = 0; i < a.size(); i++)
        {
            if (a[i].entity != b[i].entity || a[i].layer != b[i].layer || !same_shape(a[i].shape, b[i].shape) ||
                !same(a[i].pose.position, b[i].pose.position) || !same(a[i].pose.rotation, b[i].pose.rotation))
            {
                return false;
            }
        }
        return true;
    }
} // namespace tau::physics::detail
