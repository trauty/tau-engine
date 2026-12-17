#include "tau/components/physics.h"

#include "tau/components/reflect.h"
#include "tau/physics/collision_mesh.h"
#include "tau/physics/physics.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool is_box(const collider_t& c) { return c.shape == collider_shape_e::BOX; }
        bool is_round(const collider_t& c)
        { return c.shape == collider_shape_e::SPHERE || c.shape == collider_shape_e::CAPSULE; }
        bool is_capsule(const collider_t& c) { return c.shape == collider_shape_e::CAPSULE; }
        bool is_mesh(const collider_t& c) { return c.shape == collider_shape_e::MESH; }

        const char* axis_name(u32 bit)
        {
            constexpr const char* NAMES[] = {"X", "Y", "Z"};
            return bit < 3 ? NAMES[bit] : "";
        }
    } // namespace

    void reflect_physics(types_t& types)
    {
        enumeration<body_type_e>(types);

        component<rigidbody_t>(types, icon("rigidbody"),
                               tooltip("A transform move teleports it, a kinematic body moves over the step"))
            .field<&rigidbody_t::type>(label("Body Type"))
            .field<&rigidbody_t::sensor>()
            .field<&rigidbody_t::continuous>()
            .field<&rigidbody_t::mass>(min(0.001), logarithmic, units::KILOGRAMS)
            .field<&rigidbody_t::friction>(min(0.0))
            .field<&rigidbody_t::restitution>(range(0.0, 1.0))
            .field<&rigidbody_t::linear_damping>(min(0.0))
            .field<&rigidbody_t::angular_damping>(min(0.0))
            .field<&rigidbody_t::gravity_scale>()
            .field<&rigidbody_t::lock_position>(flags(&axis_name, 3),
                                                tooltip("Dynamic: world axes it can't move along"))
            .field<&rigidbody_t::lock_rotation>(flags(&axis_name, 3),
                                                tooltip("Dynamic: world axes it can't turn around"))
            .field<&rigidbody_t::interpolate>();

        component<character_t>(types, icon("character"),
                               tooltip("Moved by the game in the fixed stage (physics::move_character); its "
                                       "colliders as a rigidbody's, none: a capsule standing on its origin"))
            .field<&character_t::max_slope>(range(0.0, 90.0), units::DEGREES, tooltip("Walkable up to this slope"))
            .field<&character_t::step_height>(min(0.0), units::METRES, tooltip("Climbs steps up to this high"))
            .field<&character_t::floor_snap>(min(0.0), units::METRES,
                                             tooltip("While it stands, follows the floor down this far"))
            .field<&character_t::mass>(min(0.0), units::KILOGRAMS, tooltip("Pushing bodies, pressing on its ground"))
            .field<&character_t::strength>(min(0.0), tooltip("The most force it pushes with, in newtons"))
            .field<&character_t::interpolate>();

        enumeration<collider_shape_e>(types);

        component<collider_t>(types, icon("collider"),
                              tooltip("A rigidbody's or character's own collider and those below it down to the "
                                      "next one make its shape; a collider with neither at or above it is a "
                                      "static body; a rigidbody without any gets a unit box"))
            .field<&collider_t::shape>()
            .field<&collider_t::size>(min(0.0), units::METRES, visible_if<&is_box>)
            .field<&collider_t::radius>(min(0.0), units::METRES, visible_if<&is_round>)
            .field<&collider_t::height>(min(0.0), units::METRES, tooltip("Along the local Y axis, the caps included"),
                                        visible_if<&is_capsule>)
            .field<&collider_t::mesh>(tooltip("A model's .collision, cooked with its Collision import setting: "
                                              "triangles for static and kinematic bodies, convex for any"),
                                      visible_if<&is_mesh>)
            .field<&collider_t::offset>(units::METRES, point(point_space_e::LOCAL),
                                        tooltip("In the entity's space, scaled with it"))
            .field<&collider_t::layer>(range(0, physics::MAX_LAYERS - 1),
                                       choices(&physics::layer_name, physics::MAX_LAYERS),
                                       tooltip("A project layer (Project Settings); a body has one, its own "
                                               "collider's, else its first part's"));
    }
} // namespace tau::reflection
