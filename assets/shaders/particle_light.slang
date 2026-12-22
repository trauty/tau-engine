// the light a view's particles scatter and the fog in front of them, once a particle (render/particles.h), in place in
// their sprites. A particle is a ball in the medium: the directional light through its cascades, the light grid's lights
// through their faces and the GI from the froxels' SH (the probes outside their grid) as two-band SH, kept as a mean and
// a main direction. FULL as in transparent.slang: the lights through the medium, the dense volumes, the per-pixel lights.
// One drawn over its piece's half-resolution layer is dimmed by what of the layer is in front of it
import tau_fog;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_lights;
import tau_math;
import tau_particle_layers;
import tau_probes;
import tau_rgb9e5;
import tau_sh;
import tau_shadow;
import tau_sky;
import tau_view;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

ParticleLightParams* params() { return (ParticleLightParams*)pc.object_buffer; }

// what arrives at a particle: a white one's mean radiance, and per direction how much of it (its luminance x the
// direction). E(n) / pi around a normal is mean + 2 dot(n, dir) for a mean from one side
struct Incoming
{
    float3 mean;
    float3 dir;

    // illuminance e at normal incidence from l
    [mutating]
    void add(float3 e, float3 l)
    {
        const float3 m = e / (4.0f * PI);
        mean += m;
        dir += luminance(m) * l;
    }
}

void add_dir_light<let FULL : bool>(inout Incoming o, float3 pos)
{
    if ((globals.dir_light_flags & TAU_DIR_LIGHT_VALID) == 0u || globals.dir_light_direction.y <= -0.1f) { return; }
    const float vis = dir_light_visibility_volume(dir_light_maps(), pos);
    if (vis <= 0.0f) { return; }
    const float t = FULL ? fog_dir_light_transmittance_dense(pos) : fog_dir_light_transmittance(pos);
    o.add(globals.dir_light_illuminance.xyz * (vis * t), globals.dir_light_direction.xyz);
}

void add_local_lights<let FULL : bool>(inout Incoming o, LightRefs r, float3 pos)
{
    if (r.count == 0u) { return; }
    Light* lights = (Light*)r.lights;
    const LightCell lc = light_cell_all_kinds(r, pos);
    LightMedium lm = no_light_medium();
    if (FULL) { lm = light_medium(); }
    for (uint k = 0; k < lc.listed; ++k)
    {
        const uint id = lc.id(k);
        const Light light = lights[id];
        float3 l;
        float dist;
        const float3 e = local_light_incident_medium(light, pos, l, dist);
        if (all(e <= 0.0f)) { continue; }
        const float vis = local_light_visibility_volume(light, pos);
        if (vis <= 0.0f) { continue; }
        o.add(e * (vis * (FULL ? medium_t<2>(lm, pos, light, id) : 1.0f)), l);
    }
}

void add_gi(inout Incoming o, float3 pos, float3 v)
{
    if ((globals.flags & TAU_GLOBAL_NO_SURFACE_GI) != 0u) { return; }
    const float raw = 1.0f / max(globals.exposure, 1e-30f);
    float4 r, g, b;
    if (froxel_gi_sh(fog_data(), pos, r, g, b))
    {
        o.mean += max(float3(r.x, g.x, b.x) * SH_Y0, 0.0f) * raw;
        o.dir += float3(luminance(float3(r.y, g.y, b.y)), luminance(float3(r.z, g.z, b.z)),
                        luminance(float3(r.w, g.w, b.w))) * (SH_Y1 / 3.0f * raw);
        return;
    }
    if (globals.gi != 0u)
    {
        GiData* gi = (GiData*)globals.gi;
        const float to_raw = 1.0f / gi_world_exposure(gi);
        float3 e_pos[3], e_neg[3];
        sample_irradiance_axes(gi, pos, v, e_pos, e_neg);
        for (uint a = 0; a < 3; ++a)
        {
            o.mean += (e_pos[a] + e_neg[a]) * (to_raw / 6.0f);
            o.dir[a] += 0.25f * luminance(e_pos[a] - e_neg[a]) * to_raw;
        }
        return;
    }
    const float3 up = sky_irradiance_over_pi(float3(0.0f, 1.0f, 0.0f)) * globals.ambient_scale;
    const float3 down = sky_irradiance_over_pi(float3(0.0f, -1.0f, 0.0f)) * globals.ambient_scale;
    o.mean += 0.5f * (up + down);
    o.dir.y += 0.25f * luminance(up - down);
}

// how much of a sprite of the piece at screen uv, dist away, its layer lets through
float layer_transmittance(ParticleLightParams* p, uint piece, float2 uv, float dist)
{
    const uint index = layer_of(p.layered, piece);
    const ParticleLayer l = particle_layer(p.counters, index);
    if (any(l.hi <= l.lo)) { return 1.0f; }
    const float x = l.slice(dist);
    if (x <= 0.0f) { return 1.0f; }
    const float2 tile = float2(p.front_size);
    const float2 texel = clamp(uv * float2(globals.render_size) / float(TAU_PARTICLE_FRONT_SCALE), 0.5f, tile - 0.5f);
    const float2 at = (texel + float2(float(index) * tile.x, 0.0f)) /
                      float2(tile.x * float(countbits(p.layered)), tile.y);
    const float4 a = getTexture(p.front[0]).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), at, 0.0f);
    const float4 b = getTexture(p.front[1]).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), at, 0.0f);
    const float slices[TAU_PARTICLE_FRONT_SLICES + 1u] = { 0.0f, a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    const uint k = min(uint(x), TAU_PARTICLE_FRONT_SLICES - 1u);
    return exp(-lerp(slices[k], slices[k + 1u], x - float(k)));
}

uint snorm10(float x) { return uint(int(round(clamp(x, -1.0f, 1.0f) * 511.0f))) & 0x3FFu; }

[shader("compute")]
[numthreads(TAU_PARTICLE_BLOCK, 1, 1)]
void cs_particle_light<let FULL : bool>(uint3 tid: SV_DispatchThreadID)
{
    ParticleLightParams* p = params();
    if (tid.x >= ((ParticleCounters*)p.counters).visible) { return; }
    const uint2 entry = ((uint2*)p.order)[tid.x];
    ParticleSprite* s = (ParticleSprite*)p.sprites + entry.y;
    const float3 pos = s.center;
    const float4 clip = mul(globals.view_proj, float4(pos, 1.0f));
    const float d = max(clip.w, 1e-3f);
    const float2 uv = saturate(clip.xy / d * 0.5f + 0.5f);

    float4 fog = float4(0.0f, 0.0f, 0.0f, 1.0f);
    if (p.fog != 0u)
    {
        fog = fog_at<false>(fog_data(), uv, d);
        if (FULL)
        {
            if ((fog_data().flags & TAU_FOG_DENSE_MARCH) != 0u)
            {
                const float4 dense = fog_dense_front(fog_data(), uv, d);
                fog = float4(fog.rgb + dense.rgb, fog.a * dense.a);
            }
            fog.rgb += fog_pixel_lights_front(fog_data(), uv, d);
        }
        if (!all(isfinite(fog))) { fog = float4(0.0f, 0.0f, 0.0f, 1.0f); }
    }
    s.fog = pack_rgb9e5(max(fog.rgb, 0.0f));
    uint cover = s.cover & 0xFFFFu;
    const uint range = particle_range(entry.x, p.piece_bits, p.layered);
    if ((range & 1u) != 0u && has_layer(p.layered, range >> 1u))
    {
        const float seen = layer_transmittance(p, range >> 1u, uv, distance(pos, globals.camera_pos.xyz));
        cover = half_bits(half_value(cover) * seen);
        s.emission = pack_rgb9e5(unpack_rgb9e5(s.emission) * seen);
    }
    s.cover = cover | (half_bits(fog.a) << 16);

    const uint flags = ((ParticleEmitterData*)p.emitters)[s.emitter & 0xFFFFu].flags;
    if ((flags & TAU_PARTICLE_LIT) == 0u) { return; }
    Incoming o = { float3(0.0f), float3(0.0f) };
    add_dir_light<FULL>(o, pos);
    add_local_lights<FULL>(o, p.lights, pos);
    add_gi(o, pos, normalize(globals.camera_pos.xyz - pos));
    if (!all(isfinite(o.mean)) || !all(isfinite(o.dir))) { return; }
    s.light = pack_rgb9e5(o.mean * globals.exposure);
    if ((flags & TAU_PARTICLE_ROUND) != 0u)
    {
        const float3 dir = o.dir / max(luminance(o.mean), 1e-30f);
        s.light_dir = (s.light_dir & 0xC0000000u) | snorm10(dir.x) | (snorm10(dir.y) << 10) | (snorm10(dir.z) << 20);
    }
}
