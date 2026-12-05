// the froxels (volumetrics.h; Wronski 2014, Hillaire 2015): a view-aligned grid around the main view, exponential in
// depth. The medium and the lookups are tau_fog.slang. The _dense kernels: the scene holds dense volumes (the light
// pass takes them only without the march, the lights reach through their grids)
// 1. cs_froxel_gi: the GI as 2-band radiance SH on a FROXEL_GI_DIV coarser grid from the irradiance towards the six
//    axes per cell, one walk over the probes (E(+a) + E(-a) gives L0, E(+a) - E(-a) the L1 component), and the
//    medium's isotropic source function there (what the GI's rays through the fog read)
// 2. cs_froxel_light: each froxel at a jittered point (a new offset every frame): the medium and the light it scatters
//    towards the camera (the directional light through its cascades and the medium, the grid's lights through their
//    faces, the GI), each with the Henyey-Greenstein phase, plus emission; blended into last frame's value at the same
//    world point, so the jitter converges without TAA. cs_froxel_light_near: a light beside the cell taken at taps
//    along its depth; the _medium kernels: the local lights through the medium (some light reaches into it)
// 3. cs_froxel_integrate: front to back per column, energy-conserving (Hillaire 2015): texel k = (in-scattered
//    radiance, transmittance) from the camera to slice boundary k + 1
// radiances x the view's exposure
import tau_fog;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_probes;
import tau_sampling;
import tau_sh;
import tau_sky;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

static const float PI = 3.14159265358979f;

// the directional light's illuminance scattered in the medium at pos (raw), 0 off; DENSE: through the dense volumes too
float3 dir_light_in_medium<let DENSE : bool>(FogData* f, FroxelParams p, float3 pos)
{
    if ((p.flags & TAU_FROXEL_DIR_LIGHT) == 0u || (globals.dir_light_flags & TAU_DIR_LIGHT_VALID) == 0u ||
        globals.dir_light_direction.y <= -0.1f)
    {
        return 0.0f;
    }
    const float vis = dir_light_visibility_volume(pos);
    if (vis <= 0.0f) { return 0.0f; }
    const float t = DENSE ? fog_dir_light_transmittance_dense(pos) : fog_dir_light_transmittance(pos);
    return globals.dir_light_illuminance.xyz * (vis * t * f.dir_light_volumetric);
}

// the local lights' illuminance scattered in the medium at pos (raw) x the phase towards wo (wo 0: isotropic, 1 /
// 4 pi left to the caller), each through its atlas face and the medium, x its volumetric multiplier; a light beside
// the cell's depth seg_a -> seg_b (pos on it) taken over it at taps points (1: at pos alone); skip_pixel: without the
// lights scattering per pixel (fog_lights.slang). MEDIUM = 0: no light reaches into the medium, its transmittance
// compiled out, 2: the dense volumes too
float3 local_in_medium<let NEAR : bool, let MEDIUM : int>(LightRefs r, float3 pos, float3 seg_a, float3 seg_b,
                                                          uint taps, float3 wo, float g, bool skip_pixel)
{
    if (r.count == 0u) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    uint* grid = (uint*)r.grid;
    const bool brute = (r.flags & TAU_LIGHT_REFS_BRUTE_FORCE) != 0u;
    const uint cell = brute ? ~0u : light_grid_cell(r, pos);
    const uint count = brute ? r.count : world_grid_count(grid, cell);
    const bool phase = any(wo != 0.0f);
    LightMedium lm = no_light_medium();
    if (MEDIUM != 0) { lm = light_medium(); }
    // a light beside the cell's depth: its cone and falloff taken at taps along it from pos (one jittered point misses
    // the peak by the light: its tip flickered and averaged ~30 % dark); the shadow at pos
    const float len = length(seg_b - seg_a);
    const float3 mid = 0.5f * (seg_a + seg_b);
    const float t0 = len > 0.0f ? dot(pos - seg_a, seg_b - seg_a) / (len * len) : 0.0f;
    float3 sum = 0.0f;
    for (uint k = 0; k < count; ++k)
    {
        const uint id = brute ? k : world_grid_id(grid, cell, k);
        const Light light = lights[id];
        if (skip_pixel && (light.flags & TAU_LIGHT_VOLUMETRIC_PIXEL) != 0u) { continue; }
        float3 l;
        float dist;
        float3 li;
        if (NEAR && taps > 1u && len > 0.0f && distance(light.position, mid) < 2.0f * len)
        {
            li = 0.0f;
            for (uint t = 0; t < taps; ++t)
            {
                float3 lt;
                float dt;
                li += local_light_incident_medium(light, lerp(seg_a, seg_b, frac(t0 + float(t) / float(taps))), lt, dt);
            }
            li /= float(taps);
            l = normalize(light.position - pos);
        }
        else
        {
            li = local_light_incident_medium(light, pos, l, dist);
        }
        if (all(li <= 0.0f)) { continue; }
        const float w = (phase ? hg_phase(dot(-l, wo), g) : 1.0f) * shapes[id].volumetric;
        if (w <= 0.0f) { continue; }
        const float vis = local_light_visibility_volume(light, pos);
        if (vis <= 0.0f) { continue; }
        // the medium between the light and pos dims it too
        sum += li * (w * vis * (MEDIUM != 0 ? medium_t<MEDIUM>(lm, pos, light, id) : 1.0f));
    }
    return sum;
}

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_gi(uint3 tid: SV_DispatchThreadID) { froxel_gi<0, false>(tid); }

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_gi_medium(uint3 tid: SV_DispatchThreadID) { froxel_gi<1, false>(tid); }

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_gi_dense(uint3 tid: SV_DispatchThreadID) { froxel_gi<0, true>(tid); }

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_gi_medium_dense(uint3 tid: SV_DispatchThreadID) { froxel_gi<2, true>(tid); }

void froxel_gi<let MEDIUM : int, let DENSE : bool>(uint3 tid)
{
    const FroxelParams p = getBufferAs<FroxelParams>(pc.object_buffer)[0];
    FogData* f = fog_data();
    const uint3 dim = (f.dims + TAU_FROXEL_GI_DIV - 1u) / TAU_FROXEL_GI_DIV;
    if (any(tid >= dim)) { return; }
    const float3 c = (float3(tid) + 0.5f) / float3(dim);
    const float3 pos = froxel_world(c.xy, froxel_depth(f, c.z * float(f.dims.z)));
    float4 sh[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
    if (globals.gi != 0u)
    {
        GiData* gi = gi_data();
        const float to_view = globals.exposure / gi_world_exposure(gi);
        const float3 vc = normalize(globals.camera_pos.xyz - pos);
        // E / pi
        float3 e_pos[3], e_neg[3];
        sample_irradiance_axes(gi, pos, vc, e_pos, e_neg);
        for (uint a = 0; a < 3; ++a)
        {
            const float3 ep = e_pos[a] * to_view;
            const float3 en = e_neg[a] * to_view;
            for (uint ch = 0; ch < 3; ++ch)
            {
                sh[ch].x += (ep[ch] + en[ch]) / (2.0f * SH_Y0) / 3.0f;
                sh[ch][1 + a] = 0.75f * (ep[ch] - en[ch]) / SH_Y1;
            }
        }
    }
    else
    {
        // the GI-off ambient: the sky's mean radiance x ambient_scale
        const float3 sky = 0.5f * (sky_irradiance_over_pi(float3(0.0f, 1.0f, 0.0f)) +
                                   sky_irradiance_over_pi(float3(0.0f, -1.0f, 0.0f)));
        for (uint ch = 0; ch < 3; ++ch) { sh[ch].x = sky[ch] * globals.ambient_scale * globals.exposure / SH_Y0; }
    }
    for (uint ch = 0; ch < 3; ++ch) { getStorageImage3D(p.sh_out[ch])[tid] = sh[ch]; }

    // the source function here: albedo x ((directional light + local lights) / 4 pi + the GI's mean radiance) +
    // emission / sigma_t
    const FogMedium m = DENSE ? fog_medium(f, pos) : fog_medium_analytic(f, pos);
    float3 J = 0.0f;
    if (m.sigma_t > 1e-6f)
    {
        float3 E = dir_light_in_medium<DENSE>(f, p, pos);
        if ((p.flags & TAU_FROXEL_LOCAL) != 0u)
        {
            E += local_in_medium<false, MEDIUM>(p.lights, pos, pos, pos, 1u, float3(0.0f), 0.0f, false);
        }
        const float3 mean = max(float3(sh[0].x, sh[1].x, sh[2].x) * SH_Y0, 0.0f);
        J = (m.sigma_s * (E * globals.exposure / (4.0f * PI) + mean) + m.emission * globals.exposure) / m.sigma_t;
    }
    getStorageImage3D(p.source_out) [tid] = float4(J, 1.0f);
}

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_light(uint3 tid: SV_DispatchThreadID) { froxel_light<false, 0, false>(tid); }

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_light_near(uint3 tid: SV_DispatchThreadID) { froxel_light<true, 0, false>(tid); }

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_light_medium(uint3 tid: SV_DispatchThreadID) { froxel_light<false, 1, false>(tid); }

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_light_near_medium(uint3 tid: SV_DispatchThreadID) { froxel_light<true, 1, false>(tid); }

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_light_dense(uint3 tid: SV_DispatchThreadID) { froxel_light<false, 0, true>(tid); }

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_light_near_dense(uint3 tid: SV_DispatchThreadID) { froxel_light<true, 0, true>(tid); }

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_light_medium_dense(uint3 tid: SV_DispatchThreadID) { froxel_light<false, 2, true>(tid); }

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_light_near_medium_dense(uint3 tid: SV_DispatchThreadID) { froxel_light<true, 2, true>(tid); }

void froxel_light<let NEAR : bool, let MEDIUM : int, let DENSE : bool>(uint3 tid)
{
    const FroxelParams p = getBufferAs<FroxelParams>(pc.object_buffer)[0];
    FogData* f = fog_data();
    if (any(tid >= f.dims)) { return; }
    const float3 dim = float3(f.dims);
    // a fresh jitter every frame (R2 over the frame, offset per froxel), resolved by the history below
    const float frame = float(globals.noise_frame + globals.noise_offset);
    const float3 j = frac(float3(pcg_hash(tid.x + pcg_hash(tid.y + pcg_hash(tid.z))) & 0xFFFFu,
                                 pcg_hash(tid.y * 7u + tid.z) & 0xFFFFu, pcg_hash(tid.z * 13u + tid.x) & 0xFFFFu) /
                              65536.0f +
                          float3(0.7548777f, 0.5698403f, 0.6180340f) * frame);
    const float2 uv = (float2(tid.xy) + j.xy) / dim.xy;
    const float3 pos = froxel_world(uv, froxel_depth(f, float(tid.z) + j.z));
    const float3 seg_a = froxel_world(uv, froxel_depth(f, float(tid.z)));
    const float3 seg_b = froxel_world(uv, froxel_depth(f, float(tid.z) + 1.0f));
    // the dense volumes only without the march
    const FogMedium m = DENSE ? fog_medium_grid(f, pos) : fog_medium_analytic(f, pos);
    float3 L = 0.0f;
    if (m.sigma_t > 0.0f)
    {
        // the light leaves towards the camera
        const float3 wo = normalize(globals.camera_pos.xyz - pos);
        // in-scattered radiance per unit sigma_s: raw from the lights, x exposure from the GI
        float3 Ls = dir_light_in_medium<DENSE>(f, p, pos) * hg_phase(dot(-globals.dir_light_direction.xyz, wo), m.g);
        if ((p.flags & (TAU_FROXEL_LOCAL | TAU_FROXEL_SKIP_LOCAL)) == TAU_FROXEL_LOCAL)
        {
            Ls += local_in_medium<NEAR, MEDIUM>(p.lights, pos, seg_a, seg_b, p.near_taps, wo, m.g,
                                                (p.flags & TAU_FROXEL_SKIP_OPTED) != 0u);
        }
        Ls *= globals.exposure;
        if ((p.flags & TAU_FROXEL_GI) != 0u)
        {
            float4 r, g, b;
            if (froxel_gi_sh(f, pos, r, g, b))
            {
                Ls += float3(sh_phase_inscatter(r, wo, m.g), sh_phase_inscatter(g, wo, m.g),
                             sh_phase_inscatter(b, wo, m.g));
            }
        }
        L = m.sigma_s * Ls + m.emission * globals.exposure;
    }
    const float4 cur = float4(L, m.sigma_t);
    // last frame's value at the same world point (the unjittered froxel centre)
    float4 o = cur;
    if (p.hist_in != 0u && p.blend < 1.0f)
    {
        const float3 cpos = froxel_world((float2(tid.xy) + 0.5f) / dim.xy, froxel_depth(f, float(tid.z) + 0.5f));
        const float4 pclip = mul(globals.prev_view_proj, float4(cpos, 1.0f));
        if (pclip.w > 1e-4f)
        {
            const float3 pc3 = float3(pclip.xy / pclip.w * 0.5f + 0.5f, froxel_slice(f, pclip.w) / dim.z);
            if (all(pc3 >= 0.0f) && all(pc3 <= 1.0f))
            {
                float4 h = getTexture3D(p.hist_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP),
                                                               clamp(pc3, 0.5f / dim, 1.0f - 0.5f / dim), 0.0f);
                h.rgb *= globals.exposure / max(globals.prev_exposure, 1e-30f);
                if (all(isfinite(h))) { o = lerp(h, cur, p.blend); }
            }
        }
    }
    getStorageImage3D(p.hist_out) [tid] = all(isfinite(o)) ? o : 0.0f;
}

[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_integrate(uint3 tid: SV_DispatchThreadID)
{
    const FroxelParams p = getBufferAs<FroxelParams>(pc.object_buffer)[0];
    FogData* f = fog_data();
    if (any(tid.xy >= f.dims.xy)) { return; }
    const float2 uv = (float2(tid.xy) + 0.5f) / float2(f.dims.xy);
    const float scale = froxel_ray_scale(uv);
    RWTexture3D<float4> lit = getStorageImage3D(p.hist_out);
    RWTexture3D<float4> out = getStorageImage3D(p.integrated);
    float3 S = 0.0f;
    float T = 1.0f;
    float d0 = 0.0f;
    for (uint k = 0; k < f.dims.z; ++k)
    {
        const float d1 = froxel_depth(f, float(k + 1));
        const float4 v = lit[uint3(tid.xy, k)];
        const float ds = (d1 - d0) * scale;
        const float ts = exp(-v.a * ds);
        // the slice's in-scatter integrated against its own extinction
        const float3 si = v.a > 1e-7f ? v.rgb * (1.0f - ts) / v.a : v.rgb * ds;
        S += T * si;
        T *= ts;
        out[uint3(tid.xy, k)] = float4(S, T);
        d0 = d1;
    }
}
