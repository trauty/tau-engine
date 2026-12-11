#include "tau/components/profile_volume.h"

#include "tau/assets/material.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool is_local(const profile_volume_t& v) { return !v.is_global; }
    } // namespace

    void reflect_profile_volume(ctx_t& ctx)
    {
        component<profile_volume_t>(ctx)
            .tooltip("Blends a profile asset (only the fields it sets) and effect overrides into the views inside it")
            .field<&profile_volume_t::profile>()
            .field<&profile_volume_t::effect_overrides>()
            .tooltip("Matched to the camera's effects by shader")
            .field<&profile_volume_t::is_global>("Global")
            .field<&profile_volume_t::extents>()
            .min(0.0)
            .unit(units::METRES)
            .visible_if<&is_local>()
            .field<&profile_volume_t::blend_distance>()
            .min(0.0)
            .unit(units::METRES)
            .visible_if<&is_local>()
            .field<&profile_volume_t::weight>()
            .range(0.0, 1.0)
            .field<&profile_volume_t::priority>();
    }
} // namespace tau::reflection
