#include "tau/components/decal.h"

#include "tau/assets/material.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool emits_light(const decal_t& d) { return d.emits_light; }
    } // namespace

    void reflect_decal(ctx_t& ctx)
    {
        enumeration<decal_receive_e>(ctx, "Decal Receive");

        component<decal_t>(ctx, "Decal")
            .field<&decal_t::material>("Material")
            .field<&decal_t::opacity>("Opacity")
            .field<&decal_t::angle_fade>("Angle Fade")
            .field<&decal_t::end_fade>("End Fade")
            .field<&decal_t::receive>("Receive")
            .field<&decal_t::layer>("Layer")
            .field<&decal_t::emits_light>("Emits Light")
            .field<&decal_t::light_range>("Light Range (0 auto)")
            .visible_if<&emits_light>();
    }
} // namespace tau::reflection
