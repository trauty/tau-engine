#include "tau/components/transform.h"

#include "tau/components/enabled.h"
#include "tau/components/reflect.h"
#include "tau/components/tag.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        vec3 get_transform_rot_euler(const tau::transform_t& transform) { return euler_xyz(transform.local_rotation); }

        void set_transform_rot_euler(tau::transform_t& transform, const vec3& euler)
        { transform.local_rotation = quat_from_euler_xyz(euler); }
    } // namespace

    void reflect_transform(types_t& types)
    {
        component<tag_t>(types, icon("tag")).field<&tag_t::name>(label("Entity Name"));
        // the inspector's checkbox, not a component of its own there
        component<disabled_t>(types, hidden);

        component<transform_t>(types, icon("transform"))
            .field<&transform_t::local_position>(label("Position"), step(0.1), units::METRES)
            .field<&transform_t::local_rotation>(label("Rotation"), hidden)
            .accessor<&set_transform_rot_euler, &get_transform_rot_euler>(id("local_euler"), label("Rotation"),
                                                                          not_saved, step(0.5), units::RADIANS)
            .field<&transform_t::local_scale>(label("Scale"));
    }
} // namespace tau::reflection
