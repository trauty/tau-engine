#include "tau/components/physics.h"

#include "tau/components/reflect.h"
#include "tau/physics/physics.h"
#include "tau/reflection.h"

namespace tau::reflection
{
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

        component<box_collider_t>(types, tooltip("One collider per body, a rigidbody without one gets a unit box"))
            .field<&box_collider_t::extents>(min(0.0), units::METRES, tooltip("Half the box's size along each axis"))
            .field<&box_collider_t::offset>(units::METRES);

        component<sphere_collider_t>(types)
            .field<&sphere_collider_t::radius>(min(0.0), units::METRES)
            .field<&sphere_collider_t::offset>(units::METRES);

        component<capsule_collider_t>(types)
            .field<&capsule_collider_t::radius>(min(0.0), units::METRES)
            .field<&capsule_collider_t::height>(min(0.0), units::METRES)
            .field<&capsule_collider_t::offset>(units::METRES);
    }
} // namespace tau::reflection
