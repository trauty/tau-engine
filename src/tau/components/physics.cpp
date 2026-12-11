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
    } // namespace

    void reflect_physics(types_t& types)
    {
        enumeration<body_type_e>(types);

        component<rigidbody_t>(types, tooltip("A transform move teleports it, a kinematic body moves over the step"))
            .field<&rigidbody_t::type>(label("Body Type"))
            .field<&rigidbody_t::is_sensor>()
            .field<&rigidbody_t::continuous>()
            .field<&rigidbody_t::layer>(range(0, physics::MAX_LAYERS - 1))
            .field<&rigidbody_t::mass>(min(0.001), logarithmic, units::KILOGRAMS)
            .field<&rigidbody_t::friction>(min(0.0))
            .field<&rigidbody_t::restitution>(range(0.0, 1.0))
            .field<&rigidbody_t::linear_damping>(min(0.0))
            .field<&rigidbody_t::angular_damping>(min(0.0))
            .field<&rigidbody_t::gravity_scale>()
            .field<&rigidbody_t::interpolate>();

        enumeration<collider_shape_e>(types);

        component<collider_t>(types, tooltip("One per body, a rigidbody without one gets a unit box"))
            .field<&collider_t::shape>()
            .field<&collider_t::size>(min(0.0), units::METRES, visible_if<&is_box>)
            .field<&collider_t::radius>(min(0.0), units::METRES, visible_if<&is_round>)
            .field<&collider_t::height>(min(0.0), units::METRES, tooltip("Along the local Y axis, the caps included"),
                                        visible_if<&is_capsule>)
            .field<&collider_t::mesh>(tooltip("A model's .collision, cooked with its Collision import setting: "
                                              "triangles for static and kinematic bodies, convex for any"),
                                      visible_if<&is_mesh>)
            .field<&collider_t::offset>(units::METRES);
    }
} // namespace tau::reflection
