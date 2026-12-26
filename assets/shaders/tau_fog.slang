// volumetric fog (volumetrics.h): the medium (the environment's height fog and the fog volumes; coefficients per metre,
// emission as radiance per metre, raw) and the froxel grid's lookups. froxels.slang lights and integrates the grid,
// fog_apply.slang puts it over the lit image; the light reaching a surface dims through the medium
// (fog_dir_light_transmittance, light_medium_transmittance) and the GI's rays through it are attenuated and take its
// light (gi_gather.slang's gather_fog); the path tracer tracks it unbiased (fog_majorant, fog_scatterer, sample_hg,
// fog_transmittance).
// Dense volumes (fog_dense.slang) read their density from a texture and their lights' transmittance from grids of
// their own (one fetch where a segment enters the box); the march's result (fog_dense_at, fog_dense_front)
module tau_fog;

import tau_globals;
import tau_regions;
import tau_sampling;
import tau_sh;
import tau_sky;
import tau_view;

#include "tau/rhi/shader_shared.h"

// null: no fog this frame
public FogData* fog_data() { return (FogData*)globals.fog; }

public FogVolume fog_volume(FogData* f, uint i) { return ((FogVolume*)f.volumes)[i]; }

// a pointer: each lookup loads only the fields it reads
public FogDenseVolume* fog_dense(FogData* f, uint i) { return ((FogDenseVolume*)f.dense) + i; }

public struct FogMedium
{
    public float sigma_t;    // extinction
    public float3 sigma_s;   // scattering (extinction x albedo, summed over the media)
    public float3 emission;  // radiance per metre
    public float g;          // extinction-weighted Henyey-Greenstein anisotropy
};

public float3 fog_local(FogVolume v, float3 p)
{
    return float3(dot(v.world_to_local[0].xyz, p) + v.world_to_local[0].w,
                  dot(v.world_to_local[1].xyz, p) + v.world_to_local[1].w,
                  dot(v.world_to_local[2].xyz, p) + v.world_to_local[2].w);
}

public float3 fog_dense_local(FogDenseVolume* v, float3 p)
{
    return float3(dot(v.world_to_local[0].xyz, p) + v.world_to_local[0].w,
                  dot(v.world_to_local[1].xyz, p) + v.world_to_local[1].w,
                  dot(v.world_to_local[2].xyz, p) + v.world_to_local[2].w);
}

public float3 dense_local_dir(FogDenseVolume* v, float3 d)
{ return float3(dot(v.world_to_local[0].xyz, d), dot(v.world_to_local[1].xyz, d), dot(v.world_to_local[2].xyz, d)); }

// o + t d, t in [t0, t1], through a box it reaches the planes of at ta (the low corner's) and tb (the high corner's):
// (entry, exit), crossing where entry <= exit
float2 box_span(float3 ta, float3 tb, float t0, float t1)
{
    const float3 mn = min(ta, tb);
    const float3 mx = max(ta, tb);
    return float2(max(max(mn.x, mn.y), max(mn.z, t0)), min(min(mx.x, mx.y), min(mx.z, t1)));
}

// through the box [lo, hi] (inv = 1 / d)
public float2 ray_box(float3 lo, float3 hi, float3 o, float3 inv, float t0, float t1)
{ return box_span((lo - o) * inv, (hi - o) * inv, t0, t1); }

// through a dense volume's box, its corners loaded in turn (the lighting kernels' code shape)
public float2 ray_box(FogDenseVolume* v, float3 o, float3 inv, float t0, float t1)
{
    const float3 ta = (v.aabb_lo - o) * inv;
    const float3 tb = (v.aabb_hi - o) * inv;
    return box_span(ta, tb, t0, t1);
}

// a dense volume's texture (density, a transmittance grid) at local q in [-1, 1]^3
public float fog_dense_tex(uint tex, float3 q)
{ return getTexture3D(tex).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), q * 0.5f + 0.5f, 0.0f).r; }

// a dense volume's extinction at p (0 outside)
public float fog_dense_density(FogDenseVolume* v, float3 p)
{
    if (any(p < v.aabb_lo) || any(p > v.aabb_hi)) { return 0.0f; }
    const float3 q = fog_dense_local(v, p);
    if (any(abs(q) >= 1.0f)) { return 0.0f; }
    return v.density * fog_dense_tex(v.density_tex, q);
}

// o + t d, t in [t0, t1], through a dense volume's box: [en, ex], the ray in its local frame (ol + dl t); false where
// it misses
public bool fog_dense_chord(FogDenseVolume* v, float3 o, float3 d, float t0, float t1, out float3 ol, out float3 dl,
                            out float en, out float ex)
{
    ol = 0.0f;
    dl = 0.0f;
    en = 0.0f;
    ex = 0.0f;
    const float3 inv = 1.0f / select(abs(d) < 1e-8f, float3(1e-8f), d);
    const float2 box = ray_box(v, o, inv, t0, t1);
    if (box.x > box.y) { return false; }
    ol = fog_dense_local(v, o);
    dl = dense_local_dir(v, d);
    const float3 il = 1.0f / select(abs(dl) < 1e-12f, float3(1e-12f), dl);
    const float3 la = (-1.0f - ol) * il;
    const float3 lb = (1.0f - ol) * il;
    const float3 l0 = min(la, lb);
    const float3 l1 = max(la, lb);
    en = max(max(l0.x, max(l0.y, l0.z)), t0);
    ex = min(min(l1.x, min(l1.y, l1.z)), t1);
    return ex > en;
}

// a dense volume's optical depth along o + t d, t in [t0, t1]: its density at n midpoints of the chord
float fog_dense_optical_depth(FogDenseVolume* v, float3 o, float3 d, float t0, float t1, uint n)
{
    float3 ol, dl;
    float en, ex;
    if (!fog_dense_chord(v, o, d, t0, t1, ol, dl, en, ex)) { return 0.0f; }
    const float dt = (ex - en) / float(n);
    float share = 0.0f;
    for (uint k = 0; k < n; ++k)
    {
        share += fog_dense_tex(v.density_tex, clamp(ol + dl * (en + (float(k) + 0.5f) * dt), -1.0f, 1.0f));
    }
    return v.density * share * dt;
}

// the dense volumes' extinction at p
public float fog_dense_extinction(FogData* f, float3 p)
{
    float s = 0.0f;
    for (uint i = 0; i < f.dense_count; ++i) { s += fog_dense_density(fog_dense(f, i), p); }
    return s;
}

// the dense volumes' optical depth along o + s d, s in [0, t]: each by its density at n midpoints of its chord
public float fog_dense_depth(FogData* f, float3 o, float3 d, float t, uint n)
{
    float tau = 0.0f;
    for (uint i = 0; i < f.dense_count; ++i) { tau += fog_dense_optical_depth(fog_dense(f, i), o, d, 0.0f, t, n); }
    return tau;
}

// a light's grid's texels per axis: the voxels / div, at least 8 (the voxels where fewer), at most most
// (volumetrics.cpp's alike)
public uint3 fog_dense_grid_dims(FogDenseVolume* v, uint div, uint most)
{ return clamp((v.dims + div - 1u) / div, min(v.dims, 8u), most); }

// a transmittance grid at local q: its texels lie on a lattice from face to face (texel i at i / (n - 1)), so a point
// on the box's surface reads its own value
public float fog_dense_grid_at(uint tex, uint3 n, float3 q)
{
    const float3 f = float3(n - 1u) / float3(n);
    return getTexture3D(tex).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), (q * 0.5f + 0.5f) * f + 0.5f / float3(n),
                                         0.0f).r;
}

// a local light's grid (mean extinction towards the light) at local q over a chord of length len: the 8 texels around q
// each give exp(-mean x len), blended trilinearly (blending the means first darkens where the billows vary between
// texels: the exponential of a mean lies below the mean of the exponentials)
float fog_dense_grid_light(uint tex, uint3 n, float3 q, float len)
{
    Texture3D t = getTexture3D(tex);
    const float3 c = (q * 0.5f + 0.5f) * float3(n - 1u);
    const int3 i0 = clamp(int3(floor(c)), int3(0), int3(n) - 2);
    const float3 f = saturate(c - float3(i0));
    float T = 0.0f;
    for (uint k = 0; k < 8u; ++k)
    {
        const int3 o = int3(int(k & 1u), int((k >> 1u) & 1u), int(k >> 2u));
        const float3 w3 = select(o != 0, f, 1.0f - f);
        T += w3.x * w3.y * w3.z * exp(-t.Load(int4(i0 + o, 0)).r * len);
    }
    return T;
}

// a transmittance grid of a dense volume (each texel's towards its light through the volume) where o + t d, t in
// [0, t1], enters its box (o itself inside it); 1 where the segment misses it
float fog_dense_grid(FogDenseVolume* v, uint tex, uint3 n, float3 o, float3 d, float t1)
{
    float3 ol, dl;
    float en, ex;
    if (!fog_dense_chord(v, o, d, 0.0f, t1, ol, dl, en, ex)) { return 1.0f; }
    return fog_dense_grid_at(tex, n, clamp(ol + dl * en, -1.0f, 1.0f));
}

// value noise in [0, 1]: trilinear over a hashed lattice, smoothstep weights
float lattice(int3 c)
{ return float(pcg_hash(uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u) & 0xFFFFu) / 65535.0f; }

public float fog_noise(float3 p)
{
    const int3 c = int3(floor(p));
    float3 t = p - float3(c);
    t = t * t * (3.0f - 2.0f * t);
    const float x00 = lerp(lattice(c), lattice(c + int3(1, 0, 0)), t.x);
    const float x10 = lerp(lattice(c + int3(0, 1, 0)), lattice(c + int3(1, 1, 0)), t.x);
    const float x01 = lerp(lattice(c + int3(0, 0, 1)), lattice(c + int3(1, 0, 1)), t.x);
    const float x11 = lerp(lattice(c + int3(0, 1, 1)), lattice(c + int3(1, 1, 1)), t.x);
    return lerp(lerp(x00, x10, t.y), lerp(x01, x11, t.y), t.z);
}

// a volume's extinction at p (0 outside)
public float fog_volume_density(FogVolume v, float3 p)
{
    const float3 q = fog_local(v, p);
    const float d = v.shape == TAU_FOG_SHAPE_ELLIPSOID ? length(q) : max(abs(q.x), max(abs(q.y), abs(q.z)));
    if (d >= 1.0f) { return 0.0f; }
    float s = v.density * (v.edge > 0.0f ? saturate((1.0f - d) / v.edge) : 1.0f);
    if (v.noise_freq > 0.0f) { s *= 1.0f - v.noise_amount + v.noise_amount * fog_noise(p * v.noise_freq); }
    return s;
}

// constant below the base
public float fog_height_density(FogData* f, float h)
{ return f.density * exp(-f.falloff * max(h - f.base_height, 0.0f)); }

// the dense volumes' media at p added to m (gs: the extinction-weighted g's sum)
void add_dense(FogData* f, float3 p, inout FogMedium m, inout float gs)
{
    for (uint i = 0; i < f.dense_count; ++i)
    {
        FogDenseVolume* v = fog_dense(f, i);
        const float s = fog_dense_density(v, p);
        if (s <= 0.0f) { continue; }
        m.sigma_t += s;
        m.sigma_s += s * v.albedo;
        m.emission += v.emission * (s / v.density);
        gs += s * v.anisotropy;
    }
}

// the medium at p, the dense volumes too (the froxels' light pass: fog_medium_grid)
public FogMedium fog_medium(FogData* f, float3 p) { return medium_at(f, p, true); }

// the medium at p without the dense volumes (the kernels for scenes without them)
public FogMedium fog_medium_analytic(FogData* f, float3 p) { return medium_at(f, p, false); }

// the medium the froxels light for the camera: the dense volumes only while no march takes them
public FogMedium fog_medium_grid(FogData* f, float3 p) { return medium_at(f, p, (f.flags & TAU_FOG_DENSE_GRID) != 0u); }

FogMedium medium_at(FogData* f, float3 p, bool dense)
{
    FogMedium m;
    const float sg = fog_height_density(f, p.y);
    m.sigma_t = sg;
    m.sigma_s = sg * f.albedo;
    m.emission = sg > 0.0f && f.density > 0.0f ? f.emission * (sg / f.density) : 0.0f;
    float gs = sg * f.anisotropy;
    for (uint i = 0; i < f.volume_count; ++i)
    {
        const FogVolume v = fog_volume(f, i);
        if (any(p < v.aabb_lo) || any(p > v.aabb_hi)) { continue; }
        const float s = fog_volume_density(v, p);
        if (s <= 0.0f) { continue; }
        m.sigma_t += s;
        m.sigma_s += s * v.albedo;
        m.emission += v.emission * (v.density > 0.0f ? s / v.density : 0.0f);
        gs += s * v.anisotropy;
    }
    if (dense) { add_dense(f, p, m, gs); }
    m.g = m.sigma_t > 0.0f ? gs / m.sigma_t : 0.0f;
    return m;
}

// the volumes' extinction at p (fog_medium's without the height fog)
float fog_volumes_extinction(FogData* f, float3 p)
{
    float s = 0.0f;
    for (uint i = 0; i < f.volume_count; ++i)
    {
        const FogVolume v = fog_volume(f, i);
        if (any(p < v.aabb_lo) || any(p > v.aabb_hi)) { continue; }
        s += fog_volume_density(v, p);
    }
    for (uint i = 0; i < f.dense_count; ++i) { s += fog_dense_density(fog_dense(f, i), p); }
    return s;
}

// the medium scattering at p in a collision whose draw x the majorant is u (< sigma_t at p): each medium by its share
// of the extinction, its albedo and anisotropy (a mixture's phase is its media's lobes, not one lobe of their mean g)
public void fog_scatterer(FogData* f, float3 p, float u, out float3 albedo, out float g)
{
    float acc = fog_height_density(f, p.y);
    albedo = f.albedo;
    g = f.anisotropy;
    if (u < acc) { return; }
    for (uint i = 0; i < f.volume_count; ++i)
    {
        const FogVolume v = fog_volume(f, i);
        if (any(p < v.aabb_lo) || any(p > v.aabb_hi)) { continue; }
        const float s = fog_volume_density(v, p);
        if (s <= 0.0f) { continue; }
        // the last one where rounding leaves u past the sum
        albedo = v.albedo;
        g = v.anisotropy;
        acc += s;
        if (u < acc) { return; }
    }
    for (uint i = 0; i < f.dense_count; ++i)
    {
        FogDenseVolume* v = fog_dense(f, i);
        const float s = fog_dense_density(v, p);
        if (s <= 0.0f) { continue; }
        albedo = v.albedo;
        g = v.anisotropy;
        acc += s;
        if (u < acc) { return; }
    }
}

// an upper bound of the volumes' extinction along o + t d, t in [t0, t1]: each crossed volume's full density (the edge
// fade and the noise only lower it)
float fog_volumes_majorant(FogData* f, float3 o, float3 d, float t0, float t1)
{
    const float3 inv = 1.0f / select(abs(d) < 1e-8f, float3(1e-8f), d);
    float mu = 0.0f;
    for (uint i = 0; i < f.volume_count; ++i)
    {
        const FogVolume v = fog_volume(f, i);
        const float2 box = ray_box(v.aabb_lo, v.aabb_hi, o, inv, t0, t1);
        if (box.x <= box.y) { mu += v.density; }
    }
    for (uint i = 0; i < f.dense_count; ++i)
    {
        FogDenseVolume* v = fog_dense(f, i);
        const float2 box = ray_box(v, o, inv, t0, t1);
        if (box.x <= box.y) { mu += v.density; }
    }
    return mu;
}

// an upper bound of the extinction along o + t d, t in [t0, t1] (delta tracking's majorant): the height fog at the
// segment's lowest point and the crossed volumes; taken again at every tentative collision, it shrinks as a ray climbs
public float fog_majorant(FogData* f, float3 o, float3 d, float t0, float t1)
{ return fog_height_density(f, min(o.y + d.y * t0, o.y + d.y * t1)) + fog_volumes_majorant(f, o, d, t0, t1); }

// Henyey-Greenstein: scattering from propagation direction wi into wo, cos_t = dot(wi, wo)
public float hg_phase(float cos_t, float g)
{
    const float d = 1.0f + g * g - 2.0f * g * cos_t;
    return (1.0f - g * g) / (4.0f * PI * d * sqrt(max(d, 1e-8f)));
}

// a propagation direction after scattering from wi, distributed by hg_phase (its pdf)
public float3 sample_hg(float3 wi, float g, float2 u)
{
    float c;
    if (abs(g) < 1e-3f) { c = 1.0f - 2.0f * u.x; }
    else
    {
        const float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * u.x);
        c = (1.0f + g * g - s * s) / (2.0f * g);
    }
    const float sn = sqrt(max(1.0f - c * c, 0.0f));
    const float ph = 2.0f * PI * u.y;
    float3 t, b;
    make_basis(wi, t, b);
    return normalize(t * (sn * cos(ph)) + b * (sn * sin(ph)) + wi * c);
}

// the height fog's optical depth from p towards the sky along d, analytic; infinite for rays that do not climb
public float fog_height_optical_depth(FogData* f, float3 p, float3 d)
{
    if (f.density <= 0.0f) { return 0.0f; }
    if (d.y <= 1e-4f || f.falloff <= 1e-6f) { return 1e30f; }
    // the constant layer under the base
    const float below = max(f.base_height - p.y, 0.0f) * f.density;
    const float h = max(p.y, f.base_height);
    return (below + f.density * exp(-f.falloff * (h - f.base_height)) / f.falloff) / d.y;
}

// the chord of o + t d, t in [t0, t1], through a volume's shape: [en, ex], the ray in its local frame (ol + dl t);
// false where it misses
bool fog_volume_chord(FogVolume v, float3 o, float3 d, float t0, float t1, out float3 ol, out float3 dl, out float en,
                      out float ex)
{
    ol = 0.0f;
    dl = 0.0f;
    en = 0.0f;
    ex = 0.0f;
    // world bounds first: most volumes miss
    const float3 inv = 1.0f / select(abs(d) < 1e-8f, float3(1e-8f), d);
    const float2 box = ray_box(v.aabb_lo, v.aabb_hi, o, inv, t0, t1);
    if (box.x > box.y) { return false; }
    ol = fog_local(v, o);
    dl = float3(dot(v.world_to_local[0].xyz, d), dot(v.world_to_local[1].xyz, d), dot(v.world_to_local[2].xyz, d));
    if (v.shape == TAU_FOG_SHAPE_ELLIPSOID)
    {
        const float a = dot(dl, dl);
        const float b = dot(ol, dl);
        const float c = dot(ol, ol) - 1.0f;
        const float disc = b * b - a * c;
        if (a < 1e-12f || disc <= 0.0f) { return false; }
        en = (-b - sqrt(disc)) / a;
        ex = (-b + sqrt(disc)) / a;
    }
    else
    {
        const float3 il = 1.0f / select(abs(dl) < 1e-12f, float3(1e-12f), dl);
        const float3 la = (-1.0f - ol) * il;
        const float3 lb = (1.0f - ol) * il;
        const float3 l0 = min(la, lb);
        const float3 l1 = max(la, lb);
        en = max(l0.x, max(l0.y, l0.z));
        ex = min(l1.x, min(l1.y, l1.z));
    }
    en = max(en, t0);
    ex = min(ex, t1);
    return ex > en;
}

// one volume's optical depth along o + t d, t in [t0, t1]: the chord through its shape in its local frame, the density
// at TAU_FOG_CHORD_STEPS midpoints (edge fade and noise count); deterministic
public float fog_volume_optical_depth(FogVolume v, float3 o, float3 d, float t0, float t1)
{
    float3 ol, dl;
    float en, ex;
    if (!fog_volume_chord(v, o, d, t0, t1, ol, dl, en, ex)) { return 0.0f; }
    const float dt = (ex - en) / float(TAU_FOG_CHORD_STEPS);
    float tau = 0.0f;
    for (uint k = 0; k < TAU_FOG_CHORD_STEPS; ++k)
    {
        tau += fog_volume_density(v, o + d * (en + (float(k) + 0.5f) * dt));
    }
    return tau * dt;
}

// a local light's segment o + t d, t in [0, t1], through one volume: its chord at TAU_FOG_LIGHT_CHORD_STEPS midpoints
// in the volume's frame, the edge fade counted, the noise at its mean (a few points along metres of segment would only
// add noise)
float fog_volume_light_depth(FogVolume v, float3 o, float3 d, float t1)
{
    float3 ol, dl;
    float en, ex;
    if (!fog_volume_chord(v, o, d, 0.0f, t1, ol, dl, en, ex)) { return 0.0f; }
    const float dt = (ex - en) / float(TAU_FOG_LIGHT_CHORD_STEPS);
    float fade = 0.0f;
    for (uint k = 0; k < TAU_FOG_LIGHT_CHORD_STEPS; ++k)
    {
        const float3 q = ol + dl * (en + (float(k) + 0.5f) * dt);
        const float r = v.shape == TAU_FOG_SHAPE_ELLIPSOID ? length(q) : max(abs(q.x), max(abs(q.y), abs(q.z)));
        fade += v.edge > 0.0f ? saturate((1.0f - r) / v.edge) : 1.0f;
    }
    // value noise averages 0.5
    const float noise = v.noise_freq > 0.0f ? 1.0f - 0.5f * v.noise_amount : 1.0f;
    return v.density * noise * fade * dt;
}

// the directional light reaching p through the medium (surfaces, the GI's hits, the froxels): the height fog
// analytically, the volumes by their chords towards the directional light; geometry is the shadow's job. 1 without fog
public float fog_dir_light_transmittance(float3 p)
{
    FogData* f = fog_data();
    if (f == nullptr) { return 1.0f; }
    const float3 l = globals.dir_light_direction.xyz;
    float tau = f.density > 0.0f ? fog_height_optical_depth(f, p, l) : 0.0f;
    for (uint i = 0; i < f.volume_count; ++i)
    {
        tau += fog_volume_optical_depth(fog_volume(f, i), p, l, 0.0f, TAU_FOG_FAR);
    }
    return tau > 0.0f ? exp(-tau) : 1.0f;
}

// fog_dir_light_transmittance and the dense volumes by their grids (a chord until one is built): everything the
// directional light reaches in a scene holding dense volumes (DirectLight's DENSE kernels, the hits, transparent
// surfaces, the froxels, the march)
public float fog_dir_light_transmittance_dense(float3 p)
{
    const float T = fog_dir_light_transmittance(p);
    FogData* f = fog_data();
    if (f == nullptr) { return T; }
    if (f.dense_count == 0u) { return T; }
    const float3 l = globals.dir_light_direction.xyz;
    float Td = 1.0f;
    for (uint i = 0; i < f.dense_count; ++i)
    {
        FogDenseVolume* v = fog_dense(f, i);
        if (v.dir_light_t != TAU_BINDLESS_NONE)
        {
            const uint3 n = fog_dense_grid_dims(v, TAU_FOG_DENSE_DIR_DIV, TAU_FOG_DENSE_DIR_TEXELS);
            Td *= fog_dense_grid(v, v.dir_light_t, n, p, l, TAU_FOG_FAR);
        }
        else { Td *= exp(-fog_dense_optical_depth(v, p, l, 0.0f, TAU_FOG_FAR, TAU_FOG_CHORD_STEPS)); }
    }
    return T * Td;
}

// the segment lies at or above the base throughout
float height_segment(FogData* f, float y0, float dy, float t)
{
    // from its lower end up: from an upper one far above the base it is 0 x infinity
    const float k = f.falloff * abs(dy);
    const float r0 = fog_height_density(f, dy < 0.0f ? y0 + dy * t : y0);
    return k * t < 1e-4f ? r0 * t : r0 * (1.0f - exp(-k * t)) / k;
}

// the height fog's optical depth along o + s d, s in [0, t], analytic
public float fog_height_segment_depth(FogData* f, float3 o, float3 d, float t)
{
    if (f.density <= 0.0f) { return 0.0f; }
    const float b = f.base_height;
    const float y0 = o.y;
    const float y1 = o.y + d.y * t;
    if (y0 >= b && y1 >= b) { return height_segment(f, y0, d.y, t); }
    if (y0 <= b && y1 <= b) { return f.density * t; }
    // where it crosses the base
    const float sc = (b - y0) / d.y;
    return y0 < b ? f.density * sc + height_segment(f, b, d.y, t - sc)
                  : height_segment(f, y0, d.y, sc) + f.density * (t - sc);
}

// the share of light an optical depth takes, 1 - exp(-tau)
float fog_absorbed(float tau) { return tau < 1e-3f ? tau * (1.0f - 0.5f * tau) : 1.0f - exp(-tau); }

// the first collision's place in a uniform stretch of optical depth tau that holds one, as a share of it; u in [0, 1)
float fog_collision(float tau, float u)
{ return tau < 1e-3f ? u : min(-log(1.0f - u * fog_absorbed(tau)) / tau, 1.0f); }

// how far from the height y0 (at or above the base) along dy the height fog's optical depth reaches tau
float height_distance(FogData* f, float y0, float dy, float tau)
{
    // e: the density at y0 over the base's, 0 in floats far above it
    const float a = f.falloff * max(y0 - f.base_height, 0.0f);
    const float e = exp(-a);
    const float kd = f.falloff * dy;
    const float z = tau * kd / f.density;
    if (abs(z) < 1e-3f * e) { return tau / (f.density * e) * (1.0f + 0.5f * z / e); }
    return -(log(max(e - z, 1e-12f * e + 1e-37f)) + a) / kd;
}

// fog_height_segment_depth inverted: how far along o + s d its optical depth reaches tau
float fog_height_distance(FogData* f, float3 o, float3 d, float tau)
{
    const float b = f.base_height;
    if (o.y >= b && d.y >= 0.0f) { return height_distance(f, o.y, d.y, tau); }
    if (o.y <= b && d.y <= 0.0f) { return tau / f.density; }
    // it crosses the base at sc, c the depth up to there
    const float sc = (b - o.y) / d.y;
    const float c = o.y < b ? f.density * sc : height_segment(f, o.y, d.y, sc);
    if (o.y < b) { return tau < c ? tau / f.density : sc + height_distance(f, b, d.y, tau - c); }
    return tau < c ? height_distance(f, o.y, d.y, tau) : sc + (tau - c) / f.density;
}

// a volume's steps gone through from its near end: the depth so far and the step of the first collision, drawn as if
// there is one. u is rescaled by each choice, so what is left of it places the collision inside the step
struct FogSteps
{
    float tau;
    float hit;      // the share of light the steps so far took
    float at;       // the collision's step (from the chord's near end)
    float step_tau; // its depth
    float u;

    [mutating]
    void add(float k, float t)
    {
        const float w = (1.0f - hit) * fog_absorbed(t);
        if (w <= 0.0f) { return; }
        const float x = u * (hit + w);
        if (x >= hit)
        {
            u = (x - hit) / w;
            at = k;
            step_tau = t;
        }
        else { u = x / hit; }
        u = clamp(u, 0.0f, 0.99999994f);
        hit += w;
        tau += t;
    }

    float place() { return at + fog_collision(step_tau, u); }
};

// where light scattered into a ray comes from (fog_ray)
public struct FogPoint
{
    public float s;         // how far along the ray
    public float3 albedo;   // the medium scattering there: its albedo, its emission as a source function (raw), its
    public float3 emission; // Henyey-Greenstein anisotropy
    public float g;
    public float u;         // a random number to draw one of its local lights by
    public float kept;      // thin fog's lights are looked up for some rays only: this share, theirs brighter by it
};

// the media along a ray gone through one by one: the depth so far, the first collision among them (how far, whose),
// drawn as if there is one, and the random state
struct FogRay
{
    float tau;
    float s;
    uint medium; // 0: the height fog, 1 + i: volume i, then the dense ones
    uint rng;

    [mutating]
    float next()
    {
        rng = pcg_hash(rng);
        return float(rng >> 8u) * (1.0f / 16777216.0f);
    }

    // medium m of depth t with its own first collision at q: the nearer one where both collide
    [mutating]
    void add(float t, float q, uint m)
    {
        if (t <= 0.0f) { return; }
        const float pa = fog_absorbed(tau);
        const float pb = fog_absorbed(t);
        const float only_a = pa * (1.0f - pb);
        const float only_b = pb * (1.0f - pa);
        const float x = tau > 0.0f ? next() * (only_a + only_b + pa * pb) : 0.0f;
        if (tau <= 0.0f || (x >= only_a && (x < only_a + only_b || q < s)))
        {
            s = q;
            medium = m;
        }
        tau += t;
    }
};

// the medium's optical depth along o + s d, s in [0, t] (the height fog analytically, each volume by a few jittered
// points of its chord), and p: where light scattered into the ray comes from, a point drawn by u in [0, 1) as the first
// collision of a ray that has one. The source function there x (1 - T) is then the ray's in-scatter on average,
// whatever part of the ray the medium fills
public float fog_ray(FogData* f, float3 o, float3 d, float t, float u, out FogPoint p)
{
    FogRay r = { 0.0f, 0.0f, 0u, asuint(u) };
    const float th = fog_height_segment_depth(f, o, d, t);
    if (th > 0.0f) { r.add(th, fog_height_distance(f, o, d, th * fog_collision(th, u)), 0u); }
    for (uint i = 0; i < f.volume_count; ++i)
    {
        const FogVolume v = fog_volume(f, i);
        float3 ol, dl;
        float en, ex;
        if (!fog_volume_chord(v, o, d, 0.0f, t, ol, dl, en, ex)) { continue; }
        const float dt = (ex - en) / float(TAU_FOG_RAY_STEPS);
        const float jitter = r.next();
        FogSteps st = { 0.0f, 0.0f, 0.0f, 0.0f, r.next() };
        for (uint k = 0; k < TAU_FOG_RAY_STEPS; ++k)
        {
            st.add(float(k), dt * fog_volume_density(v, o + d * (en + (float(k) + jitter) * dt)));
        }
        r.add(st.tau, en + dt * st.place(), 1u + i);
    }
    for (uint i = 0; i < f.dense_count; ++i)
    {
        FogDenseVolume* v = fog_dense(f, i);
        float3 ol, dl;
        float en, ex;
        if (!fog_dense_chord(v, o, d, 0.0f, t, ol, dl, en, ex)) { continue; }
        const float dt = (ex - en) / float(TAU_FOG_RAY_STEPS);
        const float jitter = r.next();
        FogSteps st = { 0.0f, 0.0f, 0.0f, 0.0f, r.next() };
        for (uint k = 0; k < TAU_FOG_RAY_STEPS; ++k)
        {
            const float3 q = clamp(ol + dl * (en + (float(k) + jitter) * dt), -1.0f, 1.0f);
            st.add(float(k), dt * v.density * fog_dense_tex(v.density_tex, q));
        }
        r.add(st.tau, en + dt * st.place(), 1u + f.volume_count + i);
    }
    float density;
    if (r.medium == 0u)
    {
        p.albedo = f.albedo;
        p.emission = f.emission;
        p.g = f.anisotropy;
        density = f.density;
    }
    else if (r.medium <= f.volume_count)
    {
        const FogVolume v = fog_volume(f, r.medium - 1u);
        p.albedo = v.albedo;
        p.emission = v.emission;
        p.g = v.anisotropy;
        density = v.density;
    }
    else
    {
        FogDenseVolume* v = fog_dense(f, r.medium - 1u - f.volume_count);
        p.albedo = v.albedo;
        p.emission = v.emission;
        p.g = v.anisotropy;
        density = v.density;
    }
    p.emission /= max(density, 1e-30f);
    p.s = clamp(r.s, 0.0f, t);
    p.u = r.next();
    p.kept = min(8.0f * fog_absorbed(r.tau), 1.0f);
    return r.tau;
}

// the medium as the local lights' loops read it, taken once per point (light_medium_transmittance per light)
public struct LightMedium
{
    public uint64_t masks; // FogData.light_media, 0: no volumes
    public uint64_t dense; // FogData.light_dense, 0: no dense volume reaches a light
    public float height;   // the height fog's density
    public bool on;        // some light may reach into the medium
};

// none: the lights reach everything undimmed
public LightMedium no_light_medium()
{
    LightMedium m;
    m.masks = 0u;
    m.dense = 0u;
    m.height = 0.0f;
    m.on = false;
    return m;
}

public LightMedium light_medium()
{
    LightMedium m = no_light_medium();
    FogData* f = fog_data();
    if (f == nullptr) { return m; }
    if ((f.flags & TAU_FOG_LIGHT_T) == 0u) { return m; }
    m.masks = f.light_media;
    m.dense = f.light_dense;
    m.height = f.density;
    m.on = m.masks != 0u || m.height > 0.0f;
    return m;
}

// the local light in slot reaching p from its centre light_pos through the medium (surfaces, transparent ones, the
// GI's and reflections' hits, the froxels): the height fog analytically, the volumes its range reaches by their chords
// (fog_volume_light_depth); geometry is the shadow's job. 1 without fog
public float light_medium_transmittance(LightMedium m, float3 p, float3 light_pos, uint slot)
{
    if (!m.on) { return 1.0f; }
    uint mask = m.masks != 0u ? ((uint*)m.masks)[slot] : 0u;
    if (mask == 0u && m.height <= 0.0f) { return 1.0f; }
    FogData* f = fog_data();
    const float3 to = light_pos - p;
    const float dist = length(to);
    if (dist <= 1e-4f) { return 1.0f; }
    const float3 d = to / dist;
    float tau = m.height > 0.0f ? fog_height_segment_depth(f, p, d, dist) : 0.0f;
    while (mask != 0u)
    {
        const uint i = firstbitlow(mask);
        mask &= mask - 1u;
        // bit 31: every volume from 31 on
        for (uint k = i; k < (i < 31u ? i + 1u : f.volume_count); ++k)
        {
            tau += fog_volume_light_depth(fog_volume(f, k), p, d, dist);
        }
    }
    return tau > 0.0f ? exp(-tau) : 1.0f;
}

// a local light's segment p -> light (unit d, length dist: up to its emitting sphere) through the dense volumes in
// mask: each by the light's grid where the volume has one (the mean extinction where the segment enters the box over
// its chord: fog_dense_grid_light), else its density at TAU_FOG_LIGHT_CHORD_STEPS midpoints. Returns the transmittance
float dense_light_transmittance(FogData* f, uint mask, float3 p, float3 d, float dist, uint slot)
{
    float T = 1.0f;
    while (mask != 0u)
    {
        const uint i = firstbitlow(mask);
        mask &= mask - 1u;
        FogDenseVolume* v = fog_dense(f, i);
        uint grid = TAU_BINDLESS_NONE;
        for (uint k = 0; k < TAU_FOG_DENSE_LIGHT_GRIDS; ++k)
        {
            if (v.light_slots[k] == slot) { grid = v.light_t[k]; }
        }
        if (grid != TAU_BINDLESS_NONE)
        {
            float3 ol, dl;
            float en, ex;
            if (fog_dense_chord(v, p, d, 0.0f, dist, ol, dl, en, ex))
            {
                const uint3 n = fog_dense_grid_dims(v, TAU_FOG_DENSE_LIGHT_DIV, TAU_FOG_DENSE_LIGHT_TEXELS);
                T *= fog_dense_grid_light(grid, n, clamp(ol + dl * en, -1.0f, 1.0f), ex - en);
            }
        }
        else { T *= exp(-fog_dense_optical_depth(v, p, d, 0.0f, dist, TAU_FOG_LIGHT_CHORD_STEPS)); }
    }
    return T;
}

// light_medium_transmittance and the dense volumes the light's range reaches (by their grids) up to its emitting
// sphere's visible cap, on average 2/3 of the radius in front of its centre (the medium inside the emitter does not dim
// it; dense media make the radius count): the medium kernels with dense volumes (MEDIUM 2), the hits, transparent
// surfaces, the per-pixel lights and the march; 1 without fog
public float light_medium_transmittance_dense(LightMedium m, float3 p, Light light, uint slot)
{
    const float3 light_pos = light.position;
    const float T = light_medium_transmittance(m, p, light_pos, slot);
    if (m.dense == 0u) { return T; }
    const uint dense = ((uint*)m.dense)[slot];
    if (dense == 0u) { return T; }
    const float3 to = light_pos - p;
    const float dist = length(to);
    const float reach = dist - TAU_FOG_LIGHT_CAP * light.radius;
    if (reach <= 1e-4f) { return T; }
    return T * dense_light_transmittance(fog_data(), dense, p, to / dist, reach, slot);
}

// the transmittance along o + s d, s in [0, t], unbiased: the height fog analytically, the volumes by ratio tracking
// (Russian roulette on the estimate below 0.05)
public float fog_transmittance(FogData* f, float3 o, float3 d, float t, inout uint rng)
{
    float T = exp(-fog_height_segment_depth(f, o, d, t));
    float s = 0.0f;
    for (uint i = 0; i < 256u && T > 0.0f; ++i)
    {
        const float mu = fog_volumes_majorant(f, o, d, s, t);
        if (mu <= 1e-7f) { break; }
        s -= log(1.0f - rng_next(rng)) / mu;
        if (s >= t) { break; }
        T *= 1.0f - fog_volumes_extinction(f, o + d * s) / mu;
        if (T < 0.05f)
        {
            if (rng_next(rng) > T / 0.05f) { return 0.0f; }
            T = 0.05f;
        }
    }
    return T;
}

// the grid: view depth of slice boundary s (0 .. dims.z), exponential from near to far
public float froxel_depth(FogData* f, float s) { return f.near * pow(f.far / f.near, s / float(f.dims.z)); }

// the continuous slice boundary at view depth d (0 at and before near, dims.z at and beyond far)
public float froxel_slice(FogData* f, float d)
{
    if (d <= f.near) { return 0.0f; }
    return min(log(d / f.near) / log(f.far / f.near), 1.0f) * float(f.dims.z);
}

// a point on the view's near plane through screen uv, relative to the camera, and its view depth
float3 near_point(float2 uv, out float w)
{
    // reverse Z: 1 = the near plane
    const float4 p = unproject_rel(uv, 1.0f);
    w = view_depth(1.0f);
    return p.xyz / p.w;
}

// the world point at screen uv and view depth d
public float3 froxel_world(float2 uv, float d)
{
    float w;
    const float3 rel = near_point(uv, w);
    return globals.camera_pos.xyz + rel * (d / w);
}

// ray length per metre of view depth at uv
public float froxel_ray_scale(float2 uv)
{
    float w;
    const float3 rel = near_point(uv, w);
    return length(rel) / w;
}

// the grid's texel coordinate of a world point (FROXEL_GI_DIV coarser grids clamp alike) through the view_proj it
// was built with, false outside the grid
bool froxel_coord(FogData* f, float4x4 view_proj, float3 q, out float3 c)
{
    c = 0.0f;
    const float4 clip = mul(view_proj, float4(q, 1.0f));
    if (clip.w <= 1e-4f) { return false; }
    c = float3(clip.xy / clip.w * 0.5f + 0.5f, froxel_slice(f, clip.w) / float(f.dims.z));
    return all(c >= 0.0f) && all(c <= 1.0f);
}

public uint3 froxel_gi_dims(FogData* f) { return (f.dims + TAU_FROXEL_GI_DIV - 1u) / TAU_FROXEL_GI_DIV; }

// cubic B-spline across the screen (the cells' edges hidden), 4 linear taps; linear in depth
float4 froxel_smooth(Texture3D tex, SamplerState smp, float3 dim, float2 uv, float z)
{
    const float2 t = uv * dim.xy - 0.5f;
    const float2 i = floor(t);
    const float2 a = t - i;
    const float2 b = 1.0f - a;
    const float2 w0 = b * b * b / 6.0f;
    const float2 w1 = (4.0f - 6.0f * a * a + 3.0f * a * a * a) / 6.0f;
    const float2 w3 = a * a * a / 6.0f;
    const float2 g0 = w0 + w1;
    const float2 g1 = 1.0f - g0;
    const float2 p0 = (i - 0.5f + w1 / g0) / dim.xy;
    const float2 p1 = (i + 1.5f + w3 / g1) / dim.xy;
    return g0.y * (g0.x * tex.SampleLevel(smp, float3(p0.x, p0.y, z), 0.0f) +
                   g1.x * tex.SampleLevel(smp, float3(p1.x, p0.y, z), 0.0f)) +
           g1.y * (g0.x * tex.SampleLevel(smp, float3(p0.x, p1.y, z), 0.0f) +
                   g1.x * tex.SampleLevel(smp, float3(p1.x, p1.y, z), 0.0f));
}

// (in-scattered radiance x exposure, transmittance) between the camera and view depth d at screen uv, d <= 0: the sky
// (the grid's far end); apply as colour x a + rgb. (0, 0, 0, 1) without the grid
public float4 froxel_fog(FogData* f, float2 uv, float d)
{
    if (f == nullptr) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    if (f.integrated == TAU_BINDLESS_NONE) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    const float s = d <= 0.0f ? float(f.dims.z) : froxel_slice(f, d);
    const float3 dim = float3(f.dims);
    // texel k holds the integral up to boundary k + 1; clamped half a texel in
    Texture3D tex = getTexture3D(f.integrated);
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    float4 v;
    if ((f.flags & TAU_FOG_SMOOTH) == 0u)
    {
        const float3 c = clamp(float3(uv, (s - 0.5f) / dim.z), 0.5f / dim, 1.0f - 0.5f / dim);
        v = tex.SampleLevel(smp, c, 0.0f);
    }
    else
    {
        v = froxel_smooth(tex, smp, dim, uv, clamp((s - 0.5f) / dim.z, 0.5f / dim.z, 1.0f - 0.5f / dim.z));
    }
    // before boundary 1: towards nothing at the camera
    return s < 1.0f ? lerp(float4(0.0f, 0.0f, 0.0f, 1.0f), v, s) : v;
}

// the grid's transmittance from the camera to view depth d at screen uv, one linear tap (the height fog beyond the
// grid's far end left out); 1 without the grid
public float froxel_transmittance(FogData* f, float2 uv, float d)
{
    if (f.integrated == TAU_BINDLESS_NONE) { return 1.0f; }
    const float s = froxel_slice(f, d);
    const float3 dim = float3(f.dims);
    const float3 c = clamp(float3(uv, (s - 0.5f) / dim.z), 0.5f / dim, 1.0f - 0.5f / dim);
    const float a = getTexture3D(f.integrated).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), c, 0.0f).a;
    return s < 1.0f ? lerp(1.0f, a, s) : a;
}

// (in-scatter x exposure, transmittance) from the camera to view depth d at screen uv, one linear tap of the grid
// (froxel_fog without the smooth lookup: the march's many reads); (0, 0, 0, 1) without the grid
public float4 froxel_fog_tap(FogData* f, float2 uv, float d)
{
    if (f.integrated == TAU_BINDLESS_NONE) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    const float s = froxel_slice(f, d);
    const float3 dim = float3(f.dims);
    const float3 c = clamp(float3(uv, (s - 0.5f) / dim.z), 0.5f / dim, 1.0f - 0.5f / dim);
    const float4 v = getTexture3D(f.integrated).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), c, 0.0f);
    return s < 1.0f ? lerp(float4(0.0f, 0.0f, 0.0f, 1.0f), v, s) : v;
}

// the half-res passes (fog_dense.slang, fog_lights.slang): texel q covers the full-res pixels q x scale ..
// (q + 1) x scale - 1, its block, and keeps the view depth of their nearest surface (the guide) beside its value
public struct FogBlock
{
    public float guide;     // the block's nearest surface (reverse depth: the largest) as a view depth, 0: the sky
    public float2 uv;       // the block's centre
    public float ray_scale; // ray length per metre of view depth at uv
    public float3 d;        // the ray through the centre from the camera, unit: t = view depth x ray_scale
    public float t_end;     // the surface along it (TAU_FOG_FAR: the sky)
};

// the block from full-res pixel base on
public FogBlock fog_block(uint depth, uint2 base, uint scale)
{
    FogBlock b;
    const uint2 last = globals.render_size - 1u;
    float dev = 0.0f;
    for (uint y = 0u; y < scale; ++y)
    {
        for (uint x = 0u; x < scale; ++x)
        {
            const float v = getTexture(depth).Load(int3(min(base + uint2(x, y), last), 0)).r;
            if (v > dev) { dev = v; }
        }
    }
    b.guide = dev > 0.0f ? view_depth(dev) : 0.0f;
    b.uv = min(float2(base) + 0.5f * float(scale), float2(globals.render_size) - 0.5f) * globals.inv_render_size;
    b.ray_scale = froxel_ray_scale(b.uv);
    b.d = normalize(froxel_world(b.uv, 1.0f) - globals.camera_pos.xyz);
    b.t_end = b.guide > 0.0f ? b.guide * b.ray_scale : TAU_FOG_FAR;
    return b;
}

// guide g lies on another surface than guide ref (0: the sky)
public bool fog_block_other(float ref, float g)
{ return ref > 0.0f ? abs(g - ref) > TAU_FOG_BLOCK_DEPTH_REL * ref : g > 0.0f; }

// last frame's texel of block b in a size-texel history, at the view depth mean (what the texel holds lies there, not
// on the surface behind; 0: none) as uv; prev_guide: the block's surface where last frame saw it (0: the sky). False:
// off last frame's screen
public bool fog_block_history(FogBlock b, float mean, uint scale, uint2 size, out float2 huv, out float prev_guide)
{
    huv = 0.0f;
    const float3 cam = globals.camera_pos.xyz;
    const float t_rep = mean > 0.0f ? mean * b.ray_scale : (b.guide > 0.0f ? b.t_end : 100.0f);
    const float4 pc_rep = mul(globals.prev_view_proj, float4(cam + b.d * t_rep, 1.0f));
    prev_guide = b.guide > 0.0f ? mul(globals.prev_view_proj, float4(cam + b.d * b.t_end, 1.0f)).w : 0.0f;
    bool on = false;
    if (pc_rep.w > 1e-4f)
    {
        const float2 puv = pc_rep.xy / pc_rep.w * 0.5f + 0.5f;
        if (all(puv >= 0.0f) && all(puv <= 1.0f))
        {
            huv = puv * float2(globals.render_size) / (float(scale) * float2(size));
            on = true;
        }
    }
    return on;
}

// the 3x3 neighbourhood's bounds around texel px of a half-res pass's raw image (storage id), size texels: what its
// history is clamped to
public void fog_block_bounds(uint raw, uint2 px, uint2 size, out float4 mn, out float4 mx)
{
    RWTexture2D<float4> tex = getStorageImage(raw);
    mn = tex[px];
    mx = mn;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            const int2 q = int2(px) + int2(x, y);
            if (any(q < 0) || any(q >= int2(size))) { continue; }
            const float4 v = tex[q];
            mn = min(mn, v);
            mx = max(mx, v);
        }
    }
}

// the dense march takes one texel of every 2x2 (a quad) each frame, all four in turn: quad q's this frame
public uint2 fog_quad_texel(uint2 q, uint2 size)
{
    static const uint2 TURN[4] = { uint2(0, 0), uint2(1, 1), uint2(1, 0), uint2(0, 1) };
    return min(q * 2u + TURN[globals.noise_frame % 4u], size - 1u);
}

// what this frame's marched texels tell about one texel (fog_quad)
public struct FogQuad
{
    public float4 value;
    public float2 depth;  // the mean view depth and its spread, 0, 0: none
    public float4 mn, mx; // the 3x3 marched texels' bounds: what its history is clamped to
    public float weight;  // 1: marched itself, less between marched texels, 0: none of them on its surface
};

// texel px of the march (size texels, its block's surface at view depth guide, of region) from the marched texels
// around it (storage ids: raw the value, raw_depth its depth moments, the block's guide and region): a tent over those
// on its surface; without one the texel nearest to it in depth
public FogQuad fog_quad<let REGIONS : bool>(uint raw, uint raw_depth, uint2 px, uint2 size, float guide, uint region)
{
    RWTexture2D<float4> values = getStorageImage(raw);
    RWTexture2D<float4> depths = getStorageImage(raw_depth);
    const int2 last = int2((size + 1u) / 2u) - 1;
    const int2 q0 = int2(px / 2u);
    float4 sum = 0.0f;
    float2 dsum = 0.0f;
    float dw = 0.0f;
    float near = 1e30f;
    float4 near_value = 0.0f;
    float2 near_depth = 0.0f;
    FogQuad r;
    r.weight = 0.0f;
    r.mn = 1e30f;
    r.mx = -1e30f;
    float top = 0.0f;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            const int2 q = q0 + int2(x, y);
            if (any(q < 0) || any(q > last)) { continue; }
            const float4 v = values[q];
            const float4 d = depths[q];
            r.mn = min(r.mn, v);
            r.mx = max(r.mx, v);
            const bool other = (REGIONS && uint(d.a) != region) || fog_block_other(guide, d.b);
            const float2 off = abs(float2(int2(fog_quad_texel(uint2(q), size)) - int2(px)));
            const float w = max(1.0f - 0.5f * off.x, 0.0f) * max(1.0f - 0.5f * off.y, 0.0f);
            if (!other && w > 0.0f)
            {
                sum += v * w;
                r.weight += w;
                top = max(top, w);
                // the depth moments by the extinction each brings
                const float m = w * (1.0f - v.a) * float(d.x > 0.0f);
                dsum += d.xy * m;
                dw += m;
            }
            // another region's only where nothing else is
            const float far = REGIONS && uint(d.a) != region ? 1e20f : 0.0f;
            const float gap = abs(d.b - guide) + dot(off, off) * 1e-4f + far;
            if (gap < near)
            {
                near = gap;
                near_value = v;
                near_depth = d.xy;
            }
        }
    }
    r.value = r.weight > 0.0f ? sum / r.weight : near_value;
    r.depth = dw > 0.0f ? dsum / dw : (r.weight > 0.0f ? float2(0.0f) : near_depth);
    r.weight = top;
    return r;
}

// a texel's step towards this frame's by how it is known (weight): a texel of the four moves blend a frame on average
public float fog_quad_blend(float blend, float weight) { return min(blend * weight / 0.5625f, 1.0f); }

// the region of the block from full-res pixel base on: its nearest pixel's (the guide's; the first pixel's where all
// show the sky)
public uint fog_block_region(uint depth, uint2 base, uint scale)
{
    const uint2 last = globals.render_size - 1u;
    uint2 at = min(base, last);
    float dev = 0.0f;
    for (uint y = 0u; y < scale; ++y)
    {
        for (uint x = 0u; x < scale; ++x)
        {
            const uint2 q = min(base + uint2(x, y), last);
            const float v = getTexture(depth).Load(int3(q, 0)).r;
            if (v > dev)
            {
                dev = v;
                at = q;
            }
        }
    }
    return pixel_region(at);
}

// fog_block_history for a block of region's: its points carried into the worlds of its chain they lie in, through
// those worlds' cameras last frame
public bool fog_block_history_region(FogBlock b, uint region, float mean, uint scale, uint2 size, out float2 huv,
                                     out float prev_guide)
{
    huv = 0.0f;
    const float3 cam = globals.camera_pos.xyz;
    const float t_rep = mean > 0.0f ? mean * b.ray_scale : (b.guide > 0.0f ? b.t_end : 100.0f);
    const float4 pc_rep = region_prev_clip(region, cam + b.d * t_rep);
    prev_guide = b.guide > 0.0f ? region_prev_clip(region, cam + b.d * b.t_end).w : 0.0f;
    if (pc_rep.w <= 1e-4f) { return false; }
    const float2 puv = pc_rep.xy / pc_rep.w * 0.5f + 0.5f;
    if (any(puv < 0.0f) || any(puv > 1.0f)) { return false; }
    huv = puv * float2(globals.render_size) / (float(scale) * float2(size));
    return true;
}

// last frame's region at a half-res history's uv (prev_pixel_region)
public uint fog_block_prev_region(float2 huv, uint scale, uint2 size)
{ return prev_pixel_region(min(uint2(huv * float2(size * scale)), globals.render_size - 1u)); }

// a half-res pass at full-res pixel px, view depth d (0: the sky): its 4 nearest texels bilinearly, those whose
// block's surface lies at d only (none: the texel of its block). The guide in the value's alpha (GUIDE_A) or in
// guide's red channel. REGIONS: only the texels of region, theirs in an image of their own (GUIDE_A; regions, a
// storage id) or in guide's alpha
float4 fog_block_upsample<let GUIDE_A : bool, let REGIONS : bool>(uint value, uint guide, uint regions, uint scale,
                                                                   uint2 px, float d, uint region)
{
    Texture2D tex = getTexture(value);
    Texture2D gt = getTexture(guide);
    const int2 last = int2((globals.render_size + scale - 1u) / scale) - 1;
    const float2 q = (float2(px) + 0.5f) / float(scale) - 0.5f;
    const int2 q0 = int2(floor(q));
    const float2 fr = q - float2(q0);
    float4 sum = 0.0f;
    float wsum = 0.0f;
    for (uint i = 0; i < 4u; ++i)
    {
        const float w = ((i & 1u) != 0u ? fr.x : 1.0f - fr.x) * ((i >> 1u) != 0u ? fr.y : 1.0f - fr.y);
        if (w <= 0.0f) { continue; }
        const int3 c = int3(clamp(q0 + int2(int(i & 1u), int(i >> 1u)), 0, last), 0);
        if (REGIONS && (GUIDE_A ? getStorageImageUint(regions)[uint2(c.xy)] : uint(gt.Load(c).a)) != region) { continue; }
        if (fog_block_other(d, GUIDE_A ? tex.Load(c).a : gt.Load(c).r)) { continue; }
        sum += tex.Load(c) * w;
        wsum += w;
    }
    return wsum > 1e-3f ? sum / wsum : tex.Load(int3(clamp(int2(px / scale), 0, last), 0));
}

// the share of a half-res pass's in-scatter in front of view depth d: linear over its mean view depth m.x +- sqrt(3) x
// its spread m.y (exact for an even chord; several sources weighted by theirs)
float fog_front_share(float2 m, float d)
{ return m.y > 0.0f ? saturate(0.5f + (d - m.x) / (3.4641016f * m.y)) : (d >= m.x ? 1.0f : 0.0f); }

// the march's (in-scatter x exposure less the grid's in-scatter it hides, the dense volumes' transmittance) from the
// camera to the surface at full-res pixel px, view depth d (0: the sky); (0, 0, 0, 1) without it
public float4 fog_dense_at(FogData* f, uint2 px, float d)
{
    if (f == nullptr) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    if ((f.flags & TAU_FOG_DENSE_MARCH) == 0u) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    return fog_block_upsample<false, false>(f.dense_scatter, f.dense_depth, 0u, f.dense_scale, px, d, 0u);
}

// fog_dense_at at a pixel of region (0: the view's own), from the march's texels of that region only
public float4 fog_dense_at_region(FogData* f, uint2 px, float d, uint region)
{
    if (f == nullptr) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    if ((f.flags & TAU_FOG_DENSE_MARCH) == 0u) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    return fog_block_upsample<false, true>(f.dense_scatter, f.dense_depth, 0u, f.dense_scale, px, d, region);
}

// the march's share in front of view depth d at screen uv (a transparent surface, a per-pixel light's sample):
// (in-scatter x exposure less what it hides x the share, the transmittance ^ the share), (0, 0, 0, 1) without it
public float4 fog_dense_front(FogData* f, float2 uv, float d)
{
    if (f == nullptr) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    if ((f.flags & TAU_FOG_DENSE_MARCH) == 0u) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    const uint s = f.dense_scale;
    const uint2 size = (globals.render_size + s - 1u) / s;
    const float2 px = uv * float2(globals.render_size);
    const float2 m = getTexture(f.dense_depth).Load(int3(min(uint2(px) / s, size - 1u), 0)).gb;
    if (m.x <= 0.0f) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    const float share = fog_front_share(m, d);
    if (share <= 0.0f) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    const float4 v = getTexture(f.dense_scatter)
                         .SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), px / (float(s) * float2(size)), 0.0f);
    return float4(v.rgb * share, pow(max(v.a, 0.0f), share));
}

// the per-pixel lights' in-scatter x exposure in front of the surface at full-res pixel px, view depth d (0: the sky);
// 0 without them
public float3 fog_pixel_lights(FogData* f, uint2 px, float d)
{
    if (f == nullptr) { return 0.0f; }
    if ((f.flags & TAU_FOG_PIXEL_LIGHTS) == 0u) { return 0.0f; }
    return fog_block_upsample<true, false>(f.lights_inscatter, f.lights_inscatter, 0u, f.lights_scale, px, d, 0u).rgb;
}

// fog_pixel_lights at a pixel of region (0: the view's own), from the texels of that region only
public float3 fog_pixel_lights_region(FogData* f, uint2 px, float d, uint region)
{
    if (f == nullptr) { return 0.0f; }
    if ((f.flags & TAU_FOG_PIXEL_LIGHTS) == 0u) { return 0.0f; }
    if (f.lights_region == TAU_BINDLESS_NONE) { return fog_pixel_lights(f, px, d); }
    return fog_block_upsample<true, true>(f.lights_inscatter, f.lights_inscatter, f.lights_region, f.lights_scale, px,
                                          d, region)
        .rgb;
}

// the per-pixel lights' in-scatter in front of a transparent surface at screen uv, view depth d (the image behind it
// holds all of it, which the surface's blend dims): the texel's x its share in front of d, its block's
public float3 fog_pixel_lights_front(FogData* f, float2 uv, float d)
{
    if (f == nullptr) { return 0.0f; }
    if ((f.flags & TAU_FOG_PIXEL_LIGHTS) == 0u) { return 0.0f; }
    const uint s = f.lights_scale;
    const uint2 size = (globals.render_size + s - 1u) / s;
    const float2 px = uv * float2(globals.render_size);
    const float2 m = getTexture(f.lights_depth).Load(int3(min(uint2(px) / s, size - 1u), 0)).rg;
    if (m.x <= 0.0f) { return 0.0f; }
    const float share = fog_front_share(m, d);
    if (share <= 0.0f) { return 0.0f; }
    return getTexture(f.lights_inscatter)
               .SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), px / (float(s) * float2(size)), 0.0f)
               .rgb *
           share;
}

// the sky's mean radiance over the up and down hemispheres: the medium's light beyond the grid
float3 fog_sky_mean()
{ return 0.5f * (sky_irradiance_over_pi(float3(0.0f, 1.0f, 0.0f)) + sky_irradiance_over_pi(float3(0.0f, -1.0f, 0.0f))); }

// the medium behind the grid's far end along the pixel's ray, to view depth d (d <= 0: the sky): (in-scattered
// radiance x exposure, transmittance) from the far end on, lit by the unshadowed directional light through the medium
// and the sky's mean radiance; the height fog analytically, with VOLUMES each volume too (flags &
// TAU_FOG_BEYOND_VOLUMES) by its chord, dimmed by the height fog in front of it, lit through the height fog and its own
// chord towards the light (not the other volumes'); (0, 0, 0, 1) where nothing lies beyond
public float4 fog_beyond<let VOLUMES : bool>(FogData* f, float2 uv, float d)
{
    if (f == nullptr) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    const bool volumes = VOLUMES && (f.flags & TAU_FOG_BEYOND_VOLUMES) != 0u;
    if ((f.flags & TAU_FOG_BEYOND) == 0u || (f.density <= 0.0f && !volumes)) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    if (d > 0.0f && d <= f.far) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
    const float3 o = froxel_world(uv, f.far);
    const float3 dir = normalize(o - globals.camera_pos.xyz);
    const float t = d > 0.0f ? (d - f.far) * froxel_ray_scale(uv) : TAU_FOG_FAR;
    return fog_beyond_ray<VOLUMES>(f, o, dir, t, volumes);
}

// fog_beyond's medium along a world ray from o (unit dir) over t (TAU_FOG_FAR: to the sky), the volumes' chords too
// (VOLUMES and volumes); the caller checks that some medium lies beyond
public float4 fog_beyond_ray<let VOLUMES : bool>(FogData* f, float3 o, float3 dir, float t, bool volumes)
{
    const bool dir_light = (globals.dir_light_flags & TAU_DIR_LIGHT_VALID) != 0u;
    const float3 l = globals.dir_light_direction.xyz;
    float4 r = float4(0.0f, 0.0f, 0.0f, 1.0f);
    const float T = exp(-fog_height_segment_depth(f, o, dir, t));
    if (T < 1.0f)
    {
        // the medium's light where the fog along the segment is (weighted to its start: the density falls with height)
        const float3 p = o + dir * min(0.5f * t, 2.0f / max(f.falloff, 1e-3f));
        float3 L = 0.0f;
        if (dir_light)
        {
            const float ts = exp(-fog_height_optical_depth(f, p, l));
            L += globals.dir_light_illuminance.xyz * hg_phase(dot(l, dir), f.anisotropy) * ts * f.dir_light_volumetric;
        }
        L += fog_sky_mean();
        const float3 J = f.albedo * L + f.emission / f.density;
        r = float4(J * globals.exposure * (1.0f - T), T);
    }
    if (VOLUMES && volumes)
    {
        for (uint i = 0; i < f.volume_count; ++i)
        {
            const FogVolume v = fog_volume(f, i);
            float3 ol, dl;
            float en, ex;
            if (!fog_volume_chord(v, o, dir, 0.0f, t, ol, dl, en, ex)) { continue; }
            const float dt = (ex - en) / float(TAU_FOG_CHORD_STEPS);
            float tau = 0.0f;
            for (uint k = 0; k < TAU_FOG_CHORD_STEPS; ++k)
            {
                tau += fog_volume_density(v, o + dir * (en + (float(k) + 0.5f) * dt));
            }
            tau *= dt;
            if (tau <= 0.0f) { continue; }
            // its light a mean free path into the chord, at most at its middle
            const float3 p = o + dir * (en + min(0.5f, 1.0f / tau) * (ex - en));
            float3 L = 0.0f;
            if (dir_light)
            {
                const float ts = (f.density > 0.0f ? fog_height_optical_depth(f, p, l) : 0.0f) +
                                 fog_volume_light_depth(v, p, l, TAU_FOG_FAR);
                L += globals.dir_light_illuminance.xyz * hg_phase(dot(l, dir), v.anisotropy) * exp(-ts) *
                     f.dir_light_volumetric;
            }
            L += fog_sky_mean();
            const float3 J = v.albedo * L + v.emission / v.density;
            const float Tv = exp(-tau);
            r.rgb += J * globals.exposure * (1.0f - Tv) * exp(-fog_height_segment_depth(f, o, dir, en));
            r.a *= Tv;
        }
    }
    return r;
}

// the whole fog between the camera and view depth d at screen uv (d <= 0: the sky): the grid, the medium beyond it
// behind (VOLUMES: fog_beyond's); (in-scattered radiance x exposure, transmittance), apply as colour x a + rgb
public float4 fog_at<let VOLUMES : bool>(FogData* f, float2 uv, float d)
{
    const float4 near = froxel_fog(f, uv, d);
    const float4 beyond = fog_beyond<VOLUMES>(f, uv, d);
    return float4(near.rgb + near.a * beyond.rgb, near.a * beyond.a);
}

// the GI as radiance SH x exposure at a world point inside the grid, per channel (L0, L1 xyz)
public bool froxel_gi_sh(FogData* f, float3 pos, out float4 r, out float4 g, out float4 b)
{
    r = g = b = 0.0f;
    if (f == nullptr) { return false; }
    if ((f.flags & TAU_FOG_GRID) == 0u) { return false; }
    float3 c;
    if (!froxel_coord(f, globals.view_proj, pos, c)) { return false; }
    const float3 dim = float3(froxel_gi_dims(f));
    c = clamp(c, 0.5f / dim, 1.0f - 0.5f / dim);
    const SamplerState s = getSampler(SAMPLER_LINEAR_CLAMP);
    r = getTexture3D(f.gi_sh[0]).SampleLevel(s, c, 0.0f);
    g = getTexture3D(f.gi_sh[1]).SampleLevel(s, c, 0.0f);
    b = getTexture3D(f.gi_sh[2]).SampleLevel(s, c, 0.0f);
    return true;
}

// the GI as radiance SH x exposure per channel (L0, L1 xyz) at grid coordinate c (froxel_coord's) of the images ids
// (FogData.gi_sh's)
public void froxel_gi_tap(uint ids[3], float3 c, out float4 sh[3])
{
    [ForceUnroll]
    for (uint k = 0; k < 3; ++k)
    {
        sh[k] = getTexture3D(ids[k]).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), c, 0.0f);
    }
}

// froxel_gi_tap at a surface's world point, false outside the grid. A cubic B-spline over four layers: a line between
// two is sharp on a layer and blurred between them, a pulse of light over a pane the camera goes to or from
public bool froxel_gi_sh(FogData* f, float3 pos, out float4 sh[3])
{
    [ForceUnroll]
    for (uint k = 0; k < 3; ++k) { sh[k] = 0.0f; }
    if (f == nullptr) { return false; }
    float3 c;
    if ((f.flags & TAU_FOG_GRID) == 0u || !froxel_coord(f, globals.view_proj, pos, c)) { return false; }
    // two linear taps, each of two layers at their share
    const float layers = float(froxel_gi_dims(f).z);
    const float z = c.z * layers - 0.5f;
    const float t = frac(z);
    const float s = 1.0f - t;
    const float w0 = s * s * s / 6.0f;
    const float w3 = t * t * t / 6.0f;
    const float w1 = 2.0f / 3.0f - 0.5f * t * t * (2.0f - t);
    const float before = w0 + w1;
    const float after = 1.0f - before;
    float4 far[3];
    froxel_gi_tap(f.gi_sh, float3(c.xy, (floor(z) - 0.5f + w1 / before) / layers), sh);
    froxel_gi_tap(f.gi_sh, float3(c.xy, (floor(z) + 1.5f + w3 / after) / layers), far);
    [ForceUnroll]
    for (uint k = 0; k < 3; ++k) { sh[k] = sh[k] * before + far[k] * after; }
    return true;
}

// the GI in-scattered towards wo (unit, the direction the light leaves in) by a Henyey-Greenstein medium from radiance
// SH: the phase's zonal bands are 1 and g, its mean incoming direction -g wo
public float3 sh_phase_inscatter(float4 sh[3], float3 wo, float g)
{
    const float3 l0 = float3(sh[0].x, sh[1].x, sh[2].x);
    const float3 l1 = float3(dot(sh[0].yzw, wo), dot(sh[1].yzw, wo), dot(sh[2].yzw, wo));
    return max(SH_Y0 * l0 - g * SH_Y1 * l1, 0.0f);
}

// the source grid at grid coordinate c (froxel_coord's), from the cells holding medium (alpha 1, the others 0) alone;
// false: none
bool froxel_source_tap(FogData* f, float3 c, out float3 J)
{
    const float4 v = getTexture3D(f.source).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), c, 0.0f);
    J = v.rgb / max(v.a, 1e-2f);
    return v.a >= 1e-2f;
}

// the medium's isotropic source function (the local lights, the GI, emission; the directional light: tau_lighting's
// fog_dir_source) at a world point x the exposure it was written at, false outside the grid or its medium: the GI's
// world passes (before this frame's froxels) read last frame's, at globals.prev_exposure in last frame's grid
// (TAU_FOG_SOURCE_PREV)
public bool froxel_source(FogData* f, float3 q, out float3 J)
{
    J = 0.0f;
    if ((f.flags & TAU_FOG_GRID) == 0u || f.source == TAU_BINDLESS_NONE) { return false; }
    const bool prev = (f.flags & TAU_FOG_SOURCE_PREV) != 0u;
    float3 c;
    if (!froxel_coord(f, prev ? globals.prev_view_proj : globals.view_proj, q, c)) { return false; }
    return froxel_source_tap(f, c, J);
}

// froxel_source after this frame's froxels (the screen GI): this frame's, x this frame's exposure
public bool froxel_source_current(FogData* f, float3 q, out float3 J)
{
    J = 0.0f;
    if ((f.flags & TAU_FOG_GRID) == 0u || f.source == TAU_BINDLESS_NONE) { return false; }
    float3 c;
    if (!froxel_coord(f, globals.view_proj, q, c)) { return false; }
    return froxel_source_tap(f, c, J);
}

// the virtual grid's source at q, the view's camera space (the region pixels' G-buffer frame), from the cells lit in
// world `world` (a region id, 0 the view's own): trilinear over those taps alone (a tap of another world weighs nothing),
// false where none is. This frame's after its froxels (f: volumetrics' region_fog), or last frame's (prev: the view's
// FogData.region_source, through last frame's projection, world last frame's id)
bool virtual_source_in(FogData* f, float3 q, uint world, bool prev, out float3 J)
{
    J = 0.0f;
    if (f == nullptr || (prev ? f.region_source : f.source) == TAU_BINDLESS_NONE) { return false; }
    float3 c;
    if (!froxel_coord(f, prev ? globals.prev_view_proj : globals.view_proj, q, c)) { return false; }
    const int3 dim = int3(froxel_gi_dims(f));
    const float3 t = c * float3(dim) - 0.5f;
    const int3 i = int3(floor(t));
    const float3 a = t - float3(i);
    Texture3D tex = getTexture3D(prev ? f.region_source : f.source);
    float4 sum = 0.0f;
    for (uint k = 0u; k < 8u; ++k)
    {
        const int3 o = int3(int(k & 1u), int((k >> 1u) & 1u), int(k >> 2u));
        const float4 s = tex.Load(int4(clamp(i + o, int3(0), dim - 1), 0));
        const float3 w3 = float3(o) * a + float3(1 - o) * (1.0f - a);
        const float w = uint(s.a + 0.5f) == world ? w3.x * w3.y * w3.z : 0.0f;
        sum += float4(s.rgb * w, w);
    }
    if (sum.a <= 1e-4f) { return false; }
    J = sum.rgb / sum.a;
    return true;
}

// virtual_source_in this frame (f: volumetrics' region_fog)
public bool virtual_source(FogData* f, float3 q, uint world, out float3 J)
{ return virtual_source_in(f, q, world, false, J); }

// the medium's source function x the exposure it was written at for the GI's world passes (before this frame's
// froxels: last frame's, at globals.prev_exposure) at a world point p their rays serve region's pixels from
// (anchor_region): a far side's (region != 0) from last frame's virtual grid (f.region_source), the cells lit in its
// world then, through its link then; the view's own from the grid (TAU_FOG_SOURCE_PREV); false where none holds p (a
// region new this frame, p outside its cells)
public bool world_source_prev(FogData* f, float3 p, uint region, out float3 J)
{
    J = 0.0f;
    if (region == 0u) { return (f.flags & TAU_FOG_SOURCE_PREV) != 0u && froxel_source(f, p, J); }
    if (globals.regions == 0u) { return false; }
    const ViewRegion v = view_region(region);
    return v.prev_id != TAU_REGION_NEW &&
           virtual_source_in(f, mul(v.prev_to_view, float4(p, 1.0f)), v.prev_id, true, J);
}
