// the ambient's light at a screen pixel, raw radiance: the screen GI (its diffuse under the directional occlusion, its
// specular x the spec ratio, under the specular occlusion), the raw gather under its view (its light for both), else
// the probes, else the sky x ambient_scale; the specular's replaced by the reflection probes where they cover. The
// lighting's ambient and SSR's fallback where the screen doesn't know
module tau_screen_ambient;

import tau_brdf;
import tau_gi_screen;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_refl_probes;
import tau_regions;
import tau_sky;

#include "tau/rhi/shader_shared.h"

// the raw gather's nearest texel towards dir as the ambient's light (raw radiance)
public float3 gather_ambient(ScreenAmbientRefs a, uint2 px, float3 dir)
{
    return gather_irradiance(a.gather, gather_texel(px, a.gather_scale), dir) /
           max(globals.exposure, 1e-30f);
}

// the screen GI at the pixel: E / pi at the G-buffer's shading normal (raw radiance) and its side word
public float3 screen_gi(ScreenAmbientRefs a, uint2 px, out GiSide side)
{
    side = gi_side_unpack(getStorageImageUint(a.gi_side)[px]);
    return getStorageImage(a.gi)[px].rgb / max(globals.exposure, 1e-30f);
}

// the visibility the screen GI's occlusion takes at the pixel: the directional occlusion's, without it the side
// word's near-field obscurance (has_diffuse false: the GI's own rays saw it, only the reflection probes take it);
// REGIONS: the view has regions (occlusion_at)
public float screen_visibility<let REGIONS : bool>(ScreenAmbientRefs a, uint depth_id, uint2 px, float3 ng, GiSide side,
                                                  out bool has_diffuse)
{
    has_diffuse = a.occlusion != TAU_BINDLESS_NONE;
    if (!has_diffuse) { return side.ao; }
    const float depth = getTexture(depth_id).Load(int3(px, 0)).r;
    return occlusion_at<REGIONS>(a.occlusion, a.occlusion_guide, a.occlusion_scale, px, depth, ng);
}

// the ambient's diffuse light (E / pi) and the specular's prefiltered light (under its specular occlusion) at the
// pixel; 0 without an ambient. ng: the geometric normal as the screen holds it (a region pixel's in the view's frame,
// regions.h; the directional occlusion's guide), pos, n and v the world's; REGIONS: the view has regions; region: the
// pixel's (its reflection probes, region_refl_probes; 0 the view's own)
public void ambient_light<let REGIONS : bool>(ScreenAmbientRefs a, uint depth_id, uint2 px, float3 pos, float3 ng,
                                              float3 n, float3 v, float roughness, uint region, out float3 diffuse,
                                              out float3 env)
{
    diffuse = 0.0f;
    env = 0.0f;
    if ((globals.flags & TAU_GLOBAL_NO_SURFACE_GI) != 0u) { return; }
    const float3 spec_dir = specular_dominant_dir(n, v, roughness);
    // the specular's occlusion
    float so = 1.0f;
    // the diffuse's, taken last: the reflection probes are refit to the light around (so has their occlusion)
    float factor = 1.0f;
    if (a.gather != TAU_BINDLESS_NONE)
    {
        diffuse = gather_ambient(a, px, n);
        env = diffuse;
    }
    else if (a.gi != TAU_BINDLESS_NONE)
    {
        GiSide side;
        const float3 e = screen_gi(a, px, side);
        bool has_diffuse;
        const float vis = screen_visibility<REGIONS>(a, depth_id, px, ng, side, has_diffuse);
        diffuse = e;
        if (has_diffuse) { factor = occlusion_factor(vis); }
        so = specular_occlusion(saturate(dot(n, v)), vis, roughness);
        env = e * side.spec_ratio * (has_diffuse ? so : 1.0f);
    }
    else if (globals.gi != 0u)
    {
        // the specular's light: the probes read towards its dominant direction with the diffuse read's weights
        GiData* gi = (GiData*)globals.gi;
        const float inv = 1.0f / gi_world_exposure(gi);
        diffuse = sample_irradiance_pair(gi, pos, n, spec_dir, v, env) * inv;
        env *= inv;
    }
    else if (globals.ambient_scale > 0.0f)
    {
        diffuse = sky_irradiance_over_pi(n) * globals.ambient_scale;
        env = sky_specular(spec_dir, roughness) * globals.ambient_scale;
    }
    // refit by the GI only: without it the capture saw the same sky ambient
    env = refl_probe_environment(region_refl_probes(region), env, so, pos, n, spec_dir, roughness, diffuse,
                                 globals.gi != 0);
    diffuse *= factor;
}
