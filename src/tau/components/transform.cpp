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

    void reflect_transform(ctx_t& ctx)
    {
        component<tag_t>(ctx).field<&tag_t::name>("Entity Name");
        // the inspector's checkbox, not a component of its own there
        component<disabled_t>(ctx).hidden();

        component<transform_t>(ctx)
            .field<&transform_t::local_position>("Position")
            .step(0.1)
            .unit(units::METRES)
            .field<&transform_t::local_rotation>("Rotation")
            .hidden()
            .accessor<&set_transform_rot_euler, &get_transform_rot_euler>("Rotation", stable_id{"local_euler"})
            .not_saved()
            .step(0.5)
            .unit(units::RADIANS)
            .field<&transform_t::local_scale>("Scale");
    }
} // namespace tau::reflection
