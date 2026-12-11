#include "tau/physics/shape.h"

#include "tau/physics/collision_mesh.h"
#include "tau/systems/enabled.h"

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

    shape_t shape_of(const ecs::registry_t& reg, ecs::entity_t entity, const vec3& scale, body_type_e type)
    {
        const collider_t* collider = reg.try_get<collider_t>(entity);
        const bool off = !collider && enabled_system::state_of<collider_t>(reg, entity) == enabled_system::state_e::OFF;
        return shape_of(collider, off, scale, type);
    }

    bool same_shape(const shape_t& a, const shape_t& b)
    {
        return a.kind == b.kind && same(a.half_extents, b.half_extents) && same(a.radius, b.radius) &&
               same(a.half_height, b.half_height) && a.mesh == b.mesh && same(a.scale, b.scale) &&
               same(a.offset, b.offset) && a.refused == b.refused;
    }
} // namespace tau::physics::detail
