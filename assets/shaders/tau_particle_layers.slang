// the half-resolution layers of the large particles (render/particles.h): which sprites are in one, where it is on screen,
// the distances from the camera its density is kept at: the sprites' centres', as they are sorted
module tau_particle_layers;

import tau_globals;

#include "tau/rhi/shader_shared.h"

// TAU_PARTICLE_RANGES: 2 x its piece, + 1 in no layer
public uint particle_range(uint key, uint piece_bits, uint layered)
{
    if (layered == 0u) { return 2u * (key >> (TAU_PARTICLE_KEY_BITS - piece_bits)) + 1u; }
    return key >> (TAU_PARTICLE_KEY_BITS - 1u - piece_bits);
}

public bool has_layer(uint layered, uint piece) { return ((layered >> piece) & 1u) != 0u; }
public uint layer_of(uint layered, uint piece) { return countbits(layered & ((1u << piece) - 1u)); }

public struct ParticleLayer
{
    // pixels, hi exclusive; empty: hi <= lo
    public float2 lo;
    public float2 hi;
    // the square roots of its nearest and farthest distance
    public float near;
    public float far;

    // 0 at its nearest, TAU_PARTICLE_FRONT_SLICES at its farthest: slice k holds what is in front of k + 1. Even steps of
    // the square root: finer near the camera, not lost right at it
    public float slice(float dist)
    { return saturate((sqrt(dist) - near) / max(far - near, 1e-4f)) * float(TAU_PARTICLE_FRONT_SLICES); }

    public float slice_distance(float slice)
    {
        const float d = lerp(near, far, slice / float(TAU_PARTICLE_FRONT_SLICES));
        return d * d;
    }
};

public ParticleLayer particle_layer(uint64_t counters, uint layer)
{
    const uint at = layer * TAU_PARTICLE_LAYER_WORDS;
    ParticleCounters* c = (ParticleCounters*)counters;
    ParticleLayer l;
    l.lo = float2(~c.layers[at], ~c.layers[at + 1u]);
    l.hi = float2(c.layers[at + 2u], c.layers[at + 3u]) + 1.0f;
    l.near = sqrt(asfloat(~c.layers[at + 4u]));
    l.far = sqrt(asfloat(c.layers[at + 5u]));
    return l;
}
