// screen-space noise for the per-pixel stochastic passes, one stream per pass so no two share a pattern: a blue-noise
// tile (GlobalData.blue_noise) with an R2 offset per frame (Cranley-Patterson rotation, GlobalData.noise_frame), each
// stream on its own tile offset; frame-to-frame it is a low-discrepancy sequence, so short histories converge
module tau_noise;

import tau_globals;

#include "tau/rhi/shader_shared.h"

public static const uint NOISE_GATHER = 0;         // the GI gather's ray (at the gather texel)
public static const uint NOISE_SHADOW = 1;         // the directional light's PCSS rotation
public static const uint NOISE_SHADOW_SPATIAL = 4; // the shadow filter's rotation (x only)
public static const uint NOISE_REFLECT = 5;        // the traced reflections' GGX sample (at the ray texel)
public static const uint NOISE_DO = 7;             // directional occlusion: slice turn and step jitter (at its texel)

// two values in [0, 1) for this pixel, frame and stream
public float2 screen_noise(uint2 pixel, uint stream)
{
    const float t = float((globals.noise_frame + globals.noise_offset + stream * 1013u) % 65536u);
    const uint2 q = (pixel + stream * uint2(47u, 79u)) % TAU_BLUE_NOISE_SIZE;
    const float2 bn = (getTexture(globals.blue_noise).Load(int3(q, 0)).rg * 255.0f + 0.5f) / 256.0f;
    // R2 (Roberts 2018)
    return frac(bn + t * float2(0.7548776662f, 0.5698402910f));
}
