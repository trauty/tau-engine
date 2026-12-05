#include "tau/components/fog_volume.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool dense(const fog_volume_t& v) { return v.mode == fog_mode_e::DENSE; }
    } // namespace

    void reflect_fog_volume(ctx_t& ctx)
    {
        enumeration<fog_shape_e>(ctx, "Fog Shape");
        enumeration<fog_mode_e>(ctx, "Fog Mode");
        component<fog_volume_t>(ctx, "Fog Volume")
            .field<&fog_volume_t::shape>("Shape")
            .field<&fog_volume_t::mode>("Mode")
            .field<&fog_volume_t::density>("Density (1/m)")
            .field<&fog_volume_t::albedo>("Albedo")
            .field<&fog_volume_t::emission>("Emission (nits/m)")
            .field<&fog_volume_t::emission_color>("Emission Color")
            .field<&fog_volume_t::anisotropy>("Anisotropy")
            .field<&fog_volume_t::edge>("Edge Fade")
            .field<&fog_volume_t::noise_frequency>("Noise Frequency (1/m)")
            .field<&fog_volume_t::noise_amount>("Noise Amount")
            .field<&fog_volume_t::voxel_size>("Voxel Size (m)")
            .visible_if<&dense>()
            .field<&fog_volume_t::octaves>("Octaves")
            .visible_if<&dense>()
            .field<&fog_volume_t::coverage>("Coverage")
            .visible_if<&dense>()
            .field<&fog_volume_t::detail>("Detail")
            .visible_if<&dense>()
            .field<&fog_volume_t::height_gradient>("Height Gradient")
            .visible_if<&dense>()
            .field<&fog_volume_t::wind>("Wind (m/s)")
            .visible_if<&dense>()
            .field<&fog_volume_t::evolution>("Evolution (m/s)")
            .visible_if<&dense>();
    }
} // namespace tau::reflection
