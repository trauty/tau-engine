// random numbers and direction sampling for traced estimators (the path tracer, the GI's rays): PCG white noise, one
// stream per pixel and sample
module tau_sampling;

import tau_math;

public uint rng_seed(uint2 pixel, uint frame) { return pcg_hash(pixel.x + pcg_hash(pixel.y + pcg_hash(frame))); }

// uniform in [0, 1)
public float rng_next(inout uint state)
{
    state = pcg_hash(state);
    return float(state >> 8) * (1.0f / 16777216.0f);
}

// cosine-weighted hemisphere around n; pdf = cos / pi
public float3 sample_cosine(float3 n, float2 u)
{
    const float r = sqrt(u.x);
    const float phi = 2.0f * PI * u.y;
    float3 t, b;
    make_basis(n, t, b);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0f, 1.0f - u.x)));
}

// uniform inside the cone around dir with cos(half-angle) = cos_max
public float3 sample_cone(float3 dir, float cos_max, float2 u)
{
    const float c = lerp(1.0f, cos_max, u.x);
    const float s = sqrt(max(0.0f, 1.0f - c * c));
    const float phi = 2.0f * PI * u.y;
    float3 t, b;
    make_basis(dir, t, b);
    return normalize(t * (s * cos(phi)) + b * (s * sin(phi)) + dir * c);
}

// a sphere light (radius r at c) seen from o: a direction uniform in the cone it subtends and the distance to its
// surface along it. The light's energy taken as a point at c, the share of such rays reaching it is its visibility.
// Inside the sphere (or r = 0): the ray to the centre
public void sample_sphere_light(float3 o, float3 c, float r, float2 u, out float3 dir, out float dist)
{
    const float3 to = c - o;
    const float d = length(to);
    dir = to / max(d, 1e-6f);
    dist = d;
    if (r <= 0.0f || d <= r * 1.0001f) { return; }
    const float sin_max = r / d;
    const float cos_max = sqrt(max(1.0f - sin_max * sin_max, 0.0f));
    dir = sample_cone(dir, cos_max, u);
    // o + t dir meets the sphere at t = b - sqrt(b^2 - (d^2 - r^2))
    const float b = dot(dir, to);
    dist = b - sqrt(max(b * b - (d * d - r * r), 0.0f));
}
