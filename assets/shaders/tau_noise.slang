// screen-space noise for the per-pixel stochastic passes, one stream per pass so no two share a pattern: a blue-noise
// tile (GlobalData.blue_noise) with an R2 offset per frame (Cranley-Patterson rotation, GlobalData.noise_frame), each
// stream on its own tile offset; frame-to-frame it is a low-discrepancy sequence, so short histories converge. The
// sequences run in 0.32 fixed point: exact at any frame count
module tau_noise;

import tau_globals;

#include "tau/rhi/shader_shared.h"

// every stream id
public static const uint NOISE_GATHER = 0;         // the GI gather's ray (at the gather texel)
public static const uint NOISE_SHADOW = 1;         // the directional light's PCSS rotation
public static const uint NOISE_SHADOW_SPATIAL = 4; // the shadow filter's rotation (x only)
public static const uint NOISE_REFLECT = 5;        // the traced reflections' GGX sample (at the ray texel)
public static const uint NOISE_DO = 7;             // directional occlusion: slice turn and step jitter (at its texel)
public static const uint NOISE_FOG_LIGHTS = 9;     // the per-pixel fog lights' march offset (x only)
public static const uint NOISE_FOG_DENSE = 10;     // the dense march's offset (x only)
public static const uint NOISE_TAA = 11;           // TAA: the output's dither to half precision
public static const uint NOISE_FROXELS = 12;       // the froxels' position in their cell (R3 over the frame)
public static const uint NOISE_GRAIN = 13;         // the output's film grain (white, per pixel)

// R2 / R3 (Roberts 2018) point i in 0.32 fixed point
public uint2 r2(uint i) { return i * uint2(3242174889u, 2447445414u); }
public uint3 r3(uint i) { return i * uint3(3518319154u, 2882110345u, 2360945576u); }

// 0.32 fixed point into [0, 1): its top 24 bits, exact in a float
public float unorm32(uint x) { return float(x >> 8u) * (1.0f / 16777216.0f); }

// a stream's sequence index this frame (the measure seed's offset added)
public uint noise_index(uint stream) { return globals.noise_frame + globals.noise_offset + stream * 1013u; }

// the stream's R3 point this frame, rotated by offset (0.32 fixed point): three values in [0, 1)
public float3 frame_r3(uint3 offset, uint stream)
{
    const uint3 q = offset + r3(noise_index(stream));
    return float3(unorm32(q.x), unorm32(q.y), unorm32(q.z));
}

// two values in [0, 1) for this pixel, frame and stream
public float2 screen_noise(uint2 pixel, uint stream)
{
    const uint2 q = (pixel + stream * uint2(47u, 79u)) % TAU_BLUE_NOISE_SIZE;
    // the 8-bit texel's centre in 0.32
    const uint2 bn = (uint2(getTexture(globals.blue_noise).Load(int3(q, 0)).rg * 255.0f + 0.5f) << 24u) | 0x800000u;
    const uint2 s = bn + r2(noise_index(stream));
    return float2(unorm32(s.x), unorm32(s.y));
}
