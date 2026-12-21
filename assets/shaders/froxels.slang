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
// The virtual grid (switch REGIONS, volumetrics.h): the fog as the main camera sees it through the view's regions, in
// the columns whose tile shows one. cs_froxel_columns gives each column a region (of those among its pixels the
// deepest, then the most frequent), cs_froxel_dilate the columns within 2 of one (the smooth lookup's reach); a cell
// wholly before its chain's first surface copies the main grid's, the others light their point in the world past the
// surfaces in front of it (the directional light through that world's cascades), their history through last frame's
// links, kept while the column follows the same chain.
// Its source (the GI's rays from region pixels) carries the world each cell was lit in
import tau_fog;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_lights;
import tau_noise;
import tau_probes;
import tau_regions;
import tau_sampling;
import tau_shadow;
import tau_sh;
import tau_sky;
import tau_view;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

// the directional light's illuminance scattered in the medium at pos (raw) through m's cascades, 0 off; DENSE: through
// the dense volumes too
float3 dir_light_in_medium<let DENSE : bool>(FogData* f, FroxelParams p, DirLightMaps m, float3 pos)
{
    if ((p.flags & TAU_FROXEL_DIR_LIGHT) == 0u || (globals.dir_light_flags & TAU_DIR_LIGHT_VALID) == 0u ||
        globals.dir_light_direction.y <= -0.1f)
    {
        return 0.0f;
    }
    const float vis = dir_light_visibility_volume(m, pos);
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
    const LightCell lc = light_cell_all_kinds(r, pos);
    const bool phase = any(wo != 0.0f);
    LightMedium lm = no_light_medium();
    if (MEDIUM != 0) { lm = light_medium(); }
    // a light beside the cell's depth: its cone and falloff taken at taps along it from pos (one jittered point misses
    // the peak by the light: its tip flickered and averaged ~30 % dark); the shadow at pos
    const float len = length(seg_b - seg_a);
    const float3 mid = 0.5f * (seg_a + seg_b);
    const float t0 = len > 0.0f ? dot(pos - seg_a, seg_b - seg_a) / (len * len) : 0.0f;
    float3 sum = 0.0f;
    for (uint k = 0; k < lc.listed; ++k)
    {
        const uint id = lc.id(k);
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

// the virtual grid's passes' (pc.material_buffer)
FroxelRegionParams* region_params() { return (FroxelRegionParams*)pc.material_buffer; }

// a coarse (FROXEL_GI_DIV) column's region: of its columns' the deepest, then the most frequent, then the lowest id
uint coarse_region(uint columns, uint2 c, uint2 dims)
{
    RWTexture2D<uint> map = getStorageImageUint(columns);
    uint ids[TAU_FROXEL_GI_DIV * TAU_FROXEL_GI_DIV];
    for (uint i = 0u; i < TAU_FROXEL_GI_DIV * TAU_FROXEL_GI_DIV; ++i)
    {
        ids[i] = map[min(c * TAU_FROXEL_GI_DIV + uint2(i % TAU_FROXEL_GI_DIV, i / TAU_FROXEL_GI_DIV), dims - 1u)];
    }
    uint best = 0u;
    uint best_level = 0u;
    uint best_count = 0u;
    for (uint i = 0u; i < TAU_FROXEL_GI_DIV * TAU_FROXEL_GI_DIV; ++i)
    {
        const uint r = ids[i];
        if (r == 0u) { continue; }
        uint count = 0u;
        for (uint k = 0u; k < TAU_FROXEL_GI_DIV * TAU_FROXEL_GI_DIV; ++k) { count += ids[k] == r ? 1u : 0u; }
        const uint level = view_region(r).level;
        if (level > best_level || (level == best_level && (count > best_count || (count == best_count && r < best))))
        {
            best = r;
            best_level = level;
            best_count = count;
        }
    }
    return best;
}

// the cell over screen uv0 .. uv1 up to view depth d lies wholly on the camera's side of the chain's first surface
bool before_chain(RegionChain c, float2 uv0, float2 uv1, float d)
{
    if (c.count == 0u) { return true; }
    for (uint i = 0u; i < 4u; ++i)
    {
        const float3 q = froxel_world(float2((i & 1u) != 0u ? uv1.x : uv0.x, (i >> 1u) != 0u ? uv1.y : uv0.y), d);
        if (dot(c.planes[0].xyz, q) + c.planes[0].w < 0.0f) { return false; }
    }
    return true;
}

// switches: MEDIUM some light reaches into the medium, DENSE the scene holds dense volumes, REGIONS the virtual grid
// (the source's alpha: the region whose world the cell was lit in, 0 the view's own)
[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_gi<let MEDIUM : bool, let DENSE : bool, let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{ froxel_gi<MEDIUM ? (DENSE ? 2 : 1) : 0, DENSE, REGIONS>(tid); }

void froxel_gi<let MEDIUM : int, let DENSE : bool, let REGIONS : bool>(uint3 tid)
{
    const FroxelParams p = getBufferAs<FroxelParams>(pc.object_buffer)[0];
    FogData* f = fog_data();
    const uint3 dim = (f.dims + TAU_FROXEL_GI_DIV - 1u) / TAU_FROXEL_GI_DIV;
    if (any(tid >= dim)) { return; }
    const float3 c = (float3(tid) + 0.5f) / float3(dim);
    float3 pos = froxel_world(c.xy, froxel_depth(f, c.z * float(f.dims.z)));
    // the camera in pos's world, that world's region
    float3 cam = 0.0f;
    uint world = 0u;
    if (REGIONS)
    {
        const uint region = coarse_region(region_params().columns, tid.xy, f.dims.xy);
        if (region == 0u)
        {
            for (uint ch = 0; ch < 3; ++ch) { getStorageImage3D(p.sh_out[ch])[tid] = 0.0f; }
            getStorageImage3D(p.source_out)[tid] = 0.0f;
            return;
        }
        const RegionChain chain = region_chain(region);
        if (before_chain(chain, float2(tid.xy) / float3(dim).xy, float2(tid.xy + 1u) / float3(dim).xy,
                         froxel_depth(f, (float(tid.z) + 1.0f) * float(TAU_FROXEL_GI_DIV))))
        {
            for (uint ch = 0; ch < 3; ++ch)
            {
                getStorageImage3D(p.sh_out[ch])[tid] = getStorageImage3D(region_params().main_sh[ch])[tid];
            }
            getStorageImage3D(p.source_out)[tid] = 0.0f;
            return;
        }
        const RegionFrame w = chain_frame(chain, chain.level_at(pos));
        pos = w.point(pos);
        cam = w.point(globals.camera_pos.xyz);
        world = w.region;
    }
    float4 sh[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
    if (globals.gi != 0u)
    {
        GiData* gi = gi_data();
        const float to_view = globals.exposure / gi_world_exposure(gi);
        const float3 vc = normalize((REGIONS ? cam : globals.camera_pos.xyz) - pos);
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
        float3 E = dir_light_in_medium<DENSE>(f, p, REGIONS ? region_dir_light_maps(world) : dir_light_maps(), pos);
        if ((p.flags & TAU_FROXEL_LOCAL) != 0u)
        {
            E += local_in_medium<false, MEDIUM>(REGIONS ? region_lights(p.lights, world) : p.lights, pos, pos, pos, 1u,
                                                float3(0.0f), 0.0f, false);
        }
        const float3 mean = max(float3(sh[0].x, sh[1].x, sh[2].x) * SH_Y0, 0.0f);
        J = (m.sigma_s * (E * globals.exposure / (4.0f * PI) + mean) + m.emission * globals.exposure) / m.sigma_t;
    }
    getStorageImage3D(p.source_out) [tid] = float4(J, REGIONS ? float(world) : 1.0f);
}

// the virtual grid's GI SH at grid coordinate c (the light pass's own cell, not a world point's projection)
void virtual_gi_sh(FroxelRegionParams* rp, FogData* f, float3 c, out float4 r, out float4 g, out float4 b)
{
    const float3 dim = float3((f.dims + TAU_FROXEL_GI_DIV - 1u) / TAU_FROXEL_GI_DIV);
    c = clamp(c, 0.5f / dim, 1.0f - 0.5f / dim);
    const SamplerState s = getSampler(SAMPLER_LINEAR_CLAMP);
    r = getTexture3D(rp.sh[0]).SampleLevel(s, c, 0.0f);
    g = getTexture3D(rp.sh[1]).SampleLevel(s, c, 0.0f);
    b = getTexture3D(rp.sh[2]).SampleLevel(s, c, 0.0f);
}

// switches: NEAR the near taps, MEDIUM and DENSE cs_froxel_gi's, REGIONS the virtual grid
[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_light<let NEAR : bool, let MEDIUM : bool, let DENSE : bool, let REGIONS : bool>(
    uint3 tid: SV_DispatchThreadID)
{ froxel_light<NEAR, MEDIUM ? (DENSE ? 2 : 1) : 0, DENSE, REGIONS>(tid); }

void froxel_light<let NEAR : bool, let MEDIUM : int, let DENSE : bool, let REGIONS : bool>(uint3 tid)
{
    const FroxelParams p = getBufferAs<FroxelParams>(pc.object_buffer)[0];
    FogData* f = fog_data();
    if (any(tid >= f.dims)) { return; }
    const float3 dim = float3(f.dims);
    uint region = 0u;
    RegionChain chain;
    if (REGIONS)
    {
        region = getStorageImageUint(region_params().columns)[tid.xy];
        if (region == 0u)
        {
            getStorageImage3D(p.hist_out)[tid] = 0.0f;
            return;
        }
        chain = region_chain(region);
        if (before_chain(chain, float2(tid.xy) / dim.xy, float2(tid.xy + 1u) / dim.xy,
                         froxel_depth(f, float(tid.z) + 1.0f)))
        {
            getStorageImage3D(p.hist_out)[tid] = getStorageImage3D(region_params().main_lit)[tid];
            return;
        }
    }
    // a fresh jitter every frame (R3 over the frame, offset per froxel), resolved by the history below
    const float3 j = frame_r3(uint3(pcg_hash(tid.x + pcg_hash(tid.y + pcg_hash(tid.z))), pcg_hash(tid.y * 7u + tid.z),
                                    pcg_hash(tid.z * 13u + tid.x)),
                              NOISE_FROXELS);
    const float2 uv = (float2(tid.xy) + j.xy) / dim.xy;
    float3 pos = froxel_world(uv, froxel_depth(f, float(tid.z) + j.z));
    float3 seg_a = froxel_world(uv, froxel_depth(f, float(tid.z)));
    float3 seg_b = froxel_world(uv, froxel_depth(f, float(tid.z) + 1.0f));
    // the camera in pos's world; the froxel centre in last frame's grid (through last frame's links) and the region
    // its column had then (the chain is done with before the lighting: registers)
    float3 cam = 0.0f;
    uint world = 0u;
    float4 region_pclip = 0.0f;
    uint prev_region = 0u;
    if (REGIONS)
    {
        const RegionFrame w = chain_frame(chain, chain.level_at(pos));
        pos = w.point(pos);
        seg_a = w.point(seg_a);
        seg_b = w.point(seg_b);
        cam = w.point(globals.camera_pos.xyz);
        world = w.region;
        const float3 cpos = froxel_world((float2(tid.xy) + 0.5f) / dim.xy, froxel_depth(f, float(tid.z) + 0.5f));
        region_pclip = chain_prev_clip(chain, cpos);
        prev_region = region_prev_id(region);
    }
    // the dense volumes only without the march
    const FogMedium m = DENSE ? fog_medium_grid(f, pos) : fog_medium_analytic(f, pos);
    float3 L = 0.0f;
    if (m.sigma_t > 0.0f)
    {
        // the light leaves towards the camera
        const float3 wo = normalize((REGIONS ? cam : globals.camera_pos.xyz) - pos);
        // in-scattered radiance per unit sigma_s: raw from the lights, x exposure from the GI
        float3 Ls = dir_light_in_medium<DENSE>(f, p, REGIONS ? region_dir_light_maps(world) : dir_light_maps(), pos) *
                    hg_phase(dot(-globals.dir_light_direction.xyz, wo), m.g);
        if ((p.flags & (TAU_FROXEL_LOCAL | TAU_FROXEL_SKIP_LOCAL)) == TAU_FROXEL_LOCAL)
        {
            Ls += local_in_medium<NEAR, MEDIUM>(REGIONS ? region_lights(p.lights, world) : p.lights, pos, seg_a, seg_b,
                                                p.near_taps, wo, m.g, (p.flags & TAU_FROXEL_SKIP_OPTED) != 0u);
        }
        Ls *= globals.exposure;
        if ((p.flags & TAU_FROXEL_GI) != 0u)
        {
            float4 r, g, b;
            if (REGIONS)
            {
                virtual_gi_sh(region_params(), f, float3(uv, (float(tid.z) + j.z) / dim.z), r, g, b);
                Ls += float3(sh_phase_inscatter(r, wo, m.g), sh_phase_inscatter(g, wo, m.g),
                             sh_phase_inscatter(b, wo, m.g));
            }
            else if (froxel_gi_sh(f, pos, r, g, b))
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
    if (p.hist_in != TAU_BINDLESS_NONE && p.blend < 1.0f)
    {
        float4 pclip;
        if (REGIONS) { pclip = region_pclip; }
        else
        {
            const float3 cpos = froxel_world((float2(tid.xy) + 0.5f) / dim.xy, froxel_depth(f, float(tid.z) + 0.5f));
            pclip = mul(globals.prev_view_proj, float4(cpos, 1.0f));
        }
        if (pclip.w > 1e-4f)
        {
            const float3 pc3 = float3(pclip.xy / pclip.w * 0.5f + 0.5f, froxel_slice(f, pclip.w) / dim.z);
            // the virtual grid's: last frame's column followed the same chain
            if (all(pc3 >= 0.0f) && all(pc3 <= 1.0f) &&
                (!REGIONS || (region_params().prev_columns != 0u &&
                              getStorageImageUint(region_params().prev_columns)[min(uint2(pc3.xy * dim.xy),
                                                                                    f.dims.xy - 1u)] == prev_region)))
            {
                float4 h = getTexture3D(p.hist_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP),
                                                               clamp(pc3, 0.5f / dim, 1.0f - 0.5f / dim), 0.0f);
                h.rgb *= history_scale();
                if (all(isfinite(h))) { o = lerp(h, cur, p.blend); }
            }
        }
    }
    // rounded stochastically: the history's small blends survive the half floats
    const float4 u = noise_bytes(store_noise(tid, NOISE_ROUND_FROXELS).x);
    getStorageImage3D(p.hist_out) [tid] = all(isfinite(o)) ? round_half_stochastic(o, u) : 0.0f;
}

// switch REGIONS: the virtual grid's columns
[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_integrate<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const FroxelParams p = getBufferAs<FroxelParams>(pc.object_buffer)[0];
    FogData* f = fog_data();
    if (any(tid.xy >= f.dims.xy)) { return; }
    if (REGIONS && getStorageImageUint(region_params().columns)[tid.xy] == 0u) { return; }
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

groupshared uint gs_column_count[TAU_REGIONS_MAX];

// the virtual grid's columns (object_buffer: FroxelRegionParams): a group per column over its tile's pixels (those
// whose centre's uv falls in it), raw = of their regions the deepest, then the most frequent, then the lowest id
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_froxel_columns(uint3 gid: SV_GroupID, uint3 gtid: SV_GroupThreadID, uint gi: SV_GroupIndex)
{
    const FroxelRegionParams p = getBufferAs<FroxelRegionParams>(pc.object_buffer)[0];
    FogData* f = fog_data();
    if (gi < TAU_REGIONS_MAX) { gs_column_count[gi] = 0u; }
    GroupMemoryBarrierWithGroupSync();
    const float2 cell = float2(globals.render_size) / float2(f.dims.xy);
    const uint2 lo = uint2(max(ceil(float2(gid.xy) * cell - 0.5f), 0.0f));
    const uint2 hi = min(uint2(max(ceil(float2(gid.xy + 1u) * cell - 0.5f), 0.0f)), globals.render_size);
    for (uint y = lo.y + gtid.y; y < hi.y; y += 8u)
    {
        for (uint x = lo.x + gtid.x; x < hi.x; x += 8u)
        {
            const uint r = pixel_region(uint2(x, y));
            if (r != 0u) { InterlockedAdd(gs_column_count[r - 1u], 1u); }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0u) { return; }
    uint best = 0u;
    uint best_level = 0u;
    uint best_count = 0u;
    for (uint i = 0u; i < TAU_REGIONS_MAX; ++i)
    {
        const uint count = gs_column_count[i];
        if (count == 0u) { continue; }
        const uint level = view_region(i + 1u).level;
        if (level > best_level || (level == best_level && count > best_count))
        {
            best = i + 1u;
            best_level = level;
            best_count = count;
        }
    }
    getStorageImageUint(p.raw)[gid.xy] = best;
}

// a column without a region takes the deepest within 2 columns, then the nearest, then the lowest id
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_froxel_dilate(uint3 tid: SV_DispatchThreadID)
{
    const FroxelRegionParams p = getBufferAs<FroxelRegionParams>(pc.object_buffer)[0];
    FogData* f = fog_data();
    if (any(tid.xy >= f.dims.xy)) { return; }
    RWTexture2D<uint> raw = getStorageImageUint(p.raw);
    uint best = raw[tid.xy];
    if (best == 0u)
    {
        uint best_level = 0u;
        uint best_d = 0xFFFFFFFFu;
        for (int y = -2; y <= 2; ++y)
        {
            for (int x = -2; x <= 2; ++x)
            {
                const int2 c = int2(tid.xy) + int2(x, y);
                if (any(c < 0) || any(c >= int2(f.dims.xy))) { continue; }
                const uint r = raw[uint2(c)];
                if (r == 0u) { continue; }
                const uint level = view_region(r).level;
                const uint d = uint(x * x + y * y);
                if (level > best_level || (level == best_level && (d < best_d || (d == best_d && r < best))))
                {
                    best = r;
                    best_level = level;
                    best_d = d;
                }
            }
        }
    }
    getStorageImageUint(p.columns)[tid.xy] = best;
}
