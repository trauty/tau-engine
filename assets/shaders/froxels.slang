// the froxels (volumetrics.h; Wronski 2014, Hillaire 2015): a view-aligned grid around the main view, exponential in
// depth. The medium and the lookups are tau_fog.slang. The _dense kernels: the scene holds dense volumes (the light
// pass takes them only without the march, the lights reach through their grids)
// 1. cs_froxel_gi: the GI as 2-band radiance SH on a FROXEL_GI_DIV coarser grid from the irradiance towards the six
//    axes per cell, one walk over the probes, and the medium's isotropic source function there (what the GI's rays
//    through the fog read)
// 2. cs_froxel_light: each froxel at a jittered point (a new offset every frame): the medium and the light it scatters
//    towards the camera (the directional light through its cascades and the medium, the grid's lights through their
//    faces, the GI), each with the Henyey-Greenstein phase, plus emission; blended into last frame's value at the same
//    world point, so the jitter converges without TAA (a light beside the cell: at a point of its own
//    along its depth); the _medium kernels: the local lights through the medium (some light reaches into it)
// 3. cs_froxel_integrate: front to back per column, energy-conserving (Hillaire 2015): texel k = (in-scattered
//    radiance, transmittance) from the camera to slice boundary k + 1
// 4. cs_froxel_dense: what the dense march (fog_dense.slang) reads at its steps in place of a loop over the lights: the
//    local lights and the GI scattered towards the camera per unit sigma_s, in cells twice as wide (alpha: how much of
//    the cell is seen and holds fog; the others count for nothing) up to the farthest dense volume, jittered and blended
//    alike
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
import tau_shadow;
import tau_sh;
import tau_sky;
import tau_view;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(FroxelParams, params);

// the points of the first slice the directional light is taken at
static const uint FIRST_TAPS = 8u;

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
    const float t = dir_light_medium_t<DENSE>(pos);
    return globals.dir_light_illuminance.xyz * (vis * t * f.dir_light_volumetric);
}

// a light's illuminance at the point at of the medium (raw) x the phase towards wo, its shadow, the medium between and
// scale
float3 light_in_medium<let MEDIUM : int>(LightMedium lm, Light light, uint id, float3 at, float3 wo, float g,
                                         float scale)
{
    float3 l;
    float dist;
    const float3 li = local_light_incident_medium(light, at, l, dist);
    const float w = (any(wo != 0.0f) ? hg_phase(dot(-l, wo), g) : 1.0f) * scale;
    if (all(li <= 0.0f) || w <= 0.0f) { return 0.0f; }
    const float vis = local_light_visibility_volume(light, at);
    if (vis <= 0.0f) { return 0.0f; }
    return li * (w * vis * (MEDIUM != 0 ? medium_t<MEDIUM>(lm, at, light, id) : 1.0f));
}

// the point of the segment a + dir s, s in [0, len], a light beside it is taken at: drawn by u where the segment passes
// it (equiangular, Kulla & Fajardo 2012); a point drawn evenly misses the peak by the light, its tip flickers. weight:
// 1 over its density
float3 point_beside(float3 light, float3 a, float3 dir, float len, float u, out float weight)
{
    const float tc = dot(light - a, dir);
    const float h = max(length(light - (a + dir * tc)), 0.02f);
    const float th = atan2(-tc, h);
    const float span = atan2(len - tc, h) - th;
    const float x = h * tan(th + span * u);
    weight = span * (h * h + x * x) / (h * len);
    return a + dir * clamp(tc + x, 0.0f, len);
}

// the local lights' illuminance scattered in the medium at pos (raw) x the phase towards wo (wo 0: isotropic, 1 /
// 4 pi left to the caller), each through its atlas face and the medium, x its volumetric multiplier; TAPS: at so many
// points of the cell's depth seg_a -> seg_b (pos on it, 1: there), a light beside it at points of its own (0: all at
// pos); skip_pixel: without the lights scattering per pixel (fog_lights.slang). MEDIUM = 0: no light reaches into the
// medium, its transmittance compiled out, 2: the dense volumes too
float3 local_in_medium<let TAPS : int, let MEDIUM : int>(LightRefs r, float3 pos, float3 seg_a, float3 seg_b,
                                                         float3 wo, float g, bool skip_pixel)
{
    if (r.count == 0u) { return 0.0f; }
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    const LightCell lc = light_cell_all_kinds(r, pos);
    LightMedium lm = no_light_medium();
    if (MEDIUM != 0) { lm = light_medium(); }
    const float len = max(length(seg_b - seg_a), 1e-6f);
    const float3 dir = (seg_b - seg_a) / len;
    const float3 mid = 0.5f * (seg_a + seg_b);
    const float t0 = dot(pos - seg_a, dir) / len;
    float3 sum = 0.0f;
    for (uint k = 0; k < lc.listed; ++k)
    {
        const uint id = lc.id(k);
        const Light light = lights[id];
        if (skip_pixel && (light.flags & TAU_LIGHT_VOLUMETRIC_PIXEL) != 0u) { continue; }
        const float volumetric = shapes[id].volumetric;
        const bool beside = distance(light.position, mid) < 2.0f * len;
        if (TAPS > 1)
        {
            for (uint i = 0u; i < uint(TAPS); ++i)
            {
                const float u = frac(t0 + float(i) / float(TAPS));
                float weight = 1.0f;
                float3 at = seg_a + dir * (len * u);
                if (beside) { at = point_beside(light.position, seg_a, dir, len, u, weight); }
                sum += light_in_medium<MEDIUM>(lm, light, id, at, wo, g, volumetric * weight / float(TAPS));
            }
            continue;
        }
        float weight = 1.0f;
        float3 at = pos;
        if (TAPS == 1 && beside) { at = point_beside(light.position, seg_a, dir, len, t0, weight); }
        sum += light_in_medium<MEDIUM>(lm, light, id, at, wo, g, volumetric * weight);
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

// how far the pixels see (view depth, the sky: far) at every half of the group's columns and half a column around them
static const uint SHOWN_SIDE = 2u * TAU_FROXEL_GROUP + 2u;
groupshared float gs_reach[SHOWN_SIDE * SHOWN_SIDE];

// a group's thread's share of gs_reach
void load_reach(uint depth, uint2 group, uint thread, float2 columns)
{
    Texture2D tex = getTexture(depth);
    const float2 size = float2(globals.render_size);
    for (uint i = thread; i < SHOWN_SIDE * SHOWN_SIDE; i += TAU_FROXEL_GROUP * TAU_FROXEL_GROUP)
    {
        const float2 k = float2(i % SHOWN_SIDE, i / SHOWN_SIDE);
        const float2 at = saturate((float2(group * TAU_FROXEL_GROUP) + 0.5f * k - 0.25f) / columns);
        const float d = tex.Load(int3(int2(min(at * size, size - 1.0f)), 0)).r;
        gs_reach[i] = d > 0.0f ? view_depth(d) : 1e9f;
    }
}

// where a cell at screen uv, view depth z takes its light (cell: a column's size in uv): behind a floor or a wall the
// light is another room's, and the cells there are read only by the blend of what is in front. The mean point the
// pixels around see at z, or their last before a surface where that is nearer; the farthest of them in far
float3 shown_point(uint2 column, float2 uv, float2 cell, float z, out float far)
{
    const uint2 k0 = column % TAU_FROXEL_GROUP * 2u;
    float4 sum = 0.0f;
    far = 0.0f;
    [ForceUnroll]
    for (uint i = 0u; i < 16u; ++i)
    {
        const uint2 k = uint2(i & 3u, i >> 2u);
        const float2 at = saturate(uv + (float2(k) - 1.5f) * 0.5f * cell);
        const float reach = gs_reach[(k0.y + k.y) * SHOWN_SIDE + k0.x + k.x];
        far = max(far, reach);
        const float seen = min(0.98f * reach, z);
        // those that end before z hardly count, but where all do
        float w = seen / z;
        w *= w;
        w *= w;
        w *= w;
        w *= w;
        sum += float4(at, seen, 1.0f) * (w + 1e-20f);
    }
    return froxel_world(sum.xy / sum.w, sum.z / sum.w);
}

// the GI at pos as radiance SH x exposure
void probes_sh(float3 pos, out float4 sh[3])
{
    GiData* gi = gi_data();
    float3 e_pos[3], e_neg[3];
    sample_irradiance_point(gi, pos, e_pos, e_neg);
    sh_from_axes(e_pos, e_neg, globals.exposure / gi_world_exposure(gi), sh);
}

// switches: MEDIUM some light reaches into the medium, DENSE the scene holds dense volumes, REGIONS the virtual grid
// (the source's alpha: the region whose world the cell was lit in, 0 the view's own)
[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_gi<let MEDIUM : bool, let DENSE : bool, let REGIONS : bool>(
    uint3 tid: SV_DispatchThreadID, uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    if (params.depth != TAU_BINDLESS_NONE)
    {
        load_reach(params.depth, group.xy, thread, float2(froxel_gi_dims(fog_data()).xy));
        GroupMemoryBarrierWithGroupSync();
    }
    froxel_gi<MEDIUM ? (DENSE ? 2 : 1) : 0, DENSE, REGIONS>(tid);
}

void froxel_gi<let MEDIUM : int, let DENSE : bool, let REGIONS : bool>(uint3 tid)
{
    const FroxelParams p = params;
    FogData* f = fog_data();
    const uint3 dim = froxel_gi_dims(f);
    if (any(tid >= dim)) { return; }
    const float3 c = (float3(tid) + 0.5f) / float3(dim);
    const float slice = c.z * float(f.dims.z);
    const float cell_depth = froxel_depth(f, slice);
    float3 pos = froxel_world(c.xy, cell_depth);
    RegionChain chain;
    if (REGIONS)
    {
        const uint region = coarse_region(region_params().columns, tid.xy, f.dims.xy);
        if (region == 0u)
        {
            for (uint ch = 0; ch < 3; ++ch) { getStorageImage3D(p.sh_out[ch])[tid] = 0.0f; }
            getStorageImage3D(p.source_out)[tid] = 0.0f;
            return;
        }
        chain = region_chain(region);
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
    }
    float3 at = pos;
    if (globals.gi != 0u && p.depth != TAU_BINDLESS_NONE)
    {
        float far;
        at = shown_point(tid.xy, c.xy, 1.0f / float2(dim.xy), cell_depth, far);
        // nothing in view reads it: all ends before the next cell towards the camera
        if (far < froxel_depth(f, max(slice - float(TAU_FROXEL_GI_DIV), 0.0f))) { at = pos; }
    }
    // the region whose world pos lies in
    uint world = 0u;
    if (REGIONS)
    {
        const RegionFrame w = chain_frame(chain, chain.level_at(pos));
        at = chain_frame(chain, chain.level_at(at)).point(at);
        pos = w.point(pos);
        world = w.region;
    }
    float4 sh[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
    const FogMedium m = DENSE ? fog_medium(f, pos) : fog_medium_analytic(f, pos);
    if (globals.gi != 0u) { probes_sh(at, sh); }
    else
    {
        // the GI-off ambient: the sky's mean radiance x ambient_scale
        const float3 sky = 0.5f * (sky_irradiance_over_pi(float3(0.0f, 1.0f, 0.0f)) +
                                   sky_irradiance_over_pi(float3(0.0f, -1.0f, 0.0f)));
        for (uint ch = 0; ch < 3; ++ch) { sh[ch].x = sky[ch] * globals.ambient_scale * globals.exposure / SH_Y0; }
    }
    // the light in the cell itself, for the source: the GI's rays read it where the camera does not see too
    float4 own[3] = sh;
    if (globals.gi != 0u && m.sigma_t > 1e-6f && length(at - pos) > 0.03f * cell_depth) { probes_sh(pos, own); }
    for (uint ch = 0; ch < 3; ++ch) { getStorageImage3D(p.sh_out[ch])[tid] = sh[ch]; }

    // the source function here: albedo x (the local lights / 4 pi + the GI's mean radiance) + emission / sigma_t; the
    // directional light is each ray's own (tau_lighting's fog_dir_source)
    float3 J = 0.0f;
    if (m.sigma_t > 1e-6f)
    {
        float3 E = 0.0f;
        if ((p.flags & TAU_FROXEL_LOCAL) != 0u)
        {
            E = local_in_medium<0, MEDIUM>(REGIONS ? region_lights(p.lights, world) : p.lights, pos, pos, pos,
                                               float3(0.0f), 0.0f, false);
        }
        const float3 mean = max(float3(own[0].x, own[1].x, own[2].x) * SH_Y0, 0.0f);
        J = (m.sigma_s * (E * globals.exposure / (4.0f * PI) + mean) + m.emission * globals.exposure) / m.sigma_t;
    }
    // without medium here: no source a tap may count (REGIONS: no region's id)
    const float holds = REGIONS ? float(world) : 1.0f;
    getStorageImage3D(p.source_out) [tid] = float4(J, m.sigma_t > 1e-6f ? holds : (REGIONS ? 255.0f : 0.0f));
}

// switches: MEDIUM and DENSE cs_froxel_gi's, REGIONS the virtual grid, FIRST the first slice alone, back to the camera:
// a light right there fills the whole view with its glow, a shadow's edge along the view lights the slice wholly or not
// at all, so both are taken at more points (a kernel of its own: the loop over them costs the others a third). Without
// it the slices after
[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_light<let MEDIUM : bool, let DENSE : bool, let REGIONS : bool, let FIRST : bool>(
    uint3 tid: SV_DispatchThreadID)
{ froxel_light<MEDIUM ? (DENSE ? 2 : 1) : 0, DENSE, REGIONS, FIRST>(tid); }

void froxel_light<let MEDIUM : int, let DENSE : bool, let REGIONS : bool, let FIRST : bool>(uint3 tid)
{
    if (FIRST != (tid.z == 0u)) { return; }
    const FroxelParams p = params;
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
    const float3 j = frame_r3(pcg3d(tid), NOISE_FROXELS);
    const float2 uv = (float2(tid.xy) + j.xy) / dim.xy;
    const float d1 = froxel_depth(f, float(tid.z) + 1.0f);
    float3 pos = froxel_world(uv, FIRST ? max(j.z, 0.01f) * d1 : froxel_depth(f, float(tid.z) + j.z));
    float3 seg_a = froxel_world(uv, FIRST ? 0.0f : froxel_depth(f, float(tid.z)));
    float3 seg_b = froxel_world(uv, d1);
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
        const DirLightMaps maps = REGIONS ? region_dir_light_maps(world) : dir_light_maps();
        float3 Ls = 0.0f;
        for (uint i = 0u; i < (FIRST ? FIRST_TAPS : 1u); ++i)
        {
            const float3 at = FIRST ? lerp(seg_a, seg_b, (float(i) + j.z) / float(FIRST_TAPS)) : pos;
            Ls += dir_light_in_medium<DENSE>(f, p, maps, at);
        }
        Ls *= hg_phase(dot(-globals.dir_light_direction.xyz, wo), m.g) / float(FIRST ? FIRST_TAPS : 1u);
        if ((p.flags & (TAU_FROXEL_LOCAL | TAU_FROXEL_SKIP_LOCAL)) == TAU_FROXEL_LOCAL)
        {
            const LightRefs lights = REGIONS ? region_lights(p.lights, world) : p.lights;
            Ls += local_in_medium<FIRST ? 4 : 1, MEDIUM>(lights, pos, seg_a, seg_b, wo, m.g,
                                                         (p.flags & TAU_FROXEL_SKIP_OPTED) != 0u);
        }
        Ls *= globals.exposure;
        if ((p.flags & TAU_FROXEL_GI) != 0u)
        {
            uint ids[3] = f.gi_sh;
            if (REGIONS) { ids = region_params().sh; }
            float4 sh[3];
            froxel_gi_tap(ids, float3(uv, (float(tid.z) + (FIRST ? 0.0f : j.z)) / dim.z), sh);
            Ls += sh_phase_inscatter(sh, wo, m.g);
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
    const FroxelParams p = params;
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

// how far (view depth, the sky: far) the pixel at screen uv sees in the view's own world
float own_reach<let REGIONS : bool>(uint depth, float2 uv)
{
    const uint2 px = min(uint2(uv * float2(globals.render_size)), globals.render_size - 1u);
    const float v = getTexture(depth).Load(int3(px, 0)).r;
    float reach = v > 0.0f ? view_depth(v) : 1e9f;
    if (REGIONS)
    {
        // up to its chain's first surface
        const uint region = pixel_region(px);
        if (region != 0u)
        {
            const float3 cam = globals.camera_pos.xyz;
            const float3 d = normalize(froxel_world(uv, 1.0f) - cam);
            reach = min(reach, plane_crossing(view_region(chain_region(region, 1u)).plane, cam, d, 0.0f) /
                                   froxel_ray_scale(uv));
        }
    }
    return reach;
}

// some dense volume holds fog around pos; g: their anisotropy there
bool dense_near(FogData* f, float3 pos, float reach, out float g)
{
    float sum = 0.0f;
    float weight = 0.0f;
    for (uint i = 0u; i < f.dense_count; ++i)
    {
        FogDenseVolume* v = fog_dense(f, i);
        if (any(pos < v.aabb_lo - reach) || any(pos > v.aabb_hi + reach)) { continue; }
        // the bricks blended: more than 0 beside one that holds some too (the last ones reach past the box)
        const float3 at = saturate(fog_dense_local(v, pos) * 0.5f + 0.5f) * float3(v.dims) /
                          float3((v.dims + TAU_FOG_DENSE_BRICK - 1u) / TAU_FOG_DENSE_BRICK * TAU_FOG_DENSE_BRICK);
        const float w =
            v.density * getTexture3D(v.bricks).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), at, 0.0f).r;
        sum += w * v.anisotropy;
        weight += w;
    }
    g = weight > 0.0f ? sum / weight : 0.0f;
    return weight > 0.0f;
}

// switches: REGIONS the view has regions (cells end at the links' surfaces: the march lights what lies past them
// itself), FIRST cs_froxel_light's
[shader("compute")]
[numthreads(TAU_FROXEL_GROUP, TAU_FROXEL_GROUP, 1)]
void cs_froxel_dense<let REGIONS : bool, let FIRST : bool>(uint3 tid: SV_DispatchThreadID)
{
    if (FIRST != (tid.z == 0u)) { return; }
    const FroxelParams p = params;
    FogData* f = fog_data();
    const uint3 dims = froxel_dense_dims(f);
    if (any(tid >= dims)) { return; }
    const float3 dim = float3(dims);
    const float3 j = frame_r3(pcg3d(tid), NOISE_FROXELS);
    // of a point in each quarter of the cell the one that sees farthest: fog behind an edge is seen beside it alone
    float2 uv = 0.0f;
    float reach = 0.0f;
    [ForceUnroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const float2 at = (float2(tid.xy) + 0.5f * (float2(i & 1u, i >> 1u) + frac(j.xy + 0.25f * float(i)))) / dim.xy;
        const float r = 0.98f * own_reach<REGIONS>(p.depth, at);
        if (r > reach)
        {
            reach = r;
            uv = at;
        }
    }
    const float d0 = FIRST ? 0.0f : slice_depth(f, float(tid.z), p.dense_far);
    const float d1 = slice_depth(f, float(tid.z) + 1.0f, p.dense_far);
    // seen as far as reach; the cell after that is blended into what is seen before it: the light there, hardly counted
    float weight = saturate((reach - d0) / (d1 - d0));
    const float z0 = min(d0, reach);
    const float z1 = min(d1, reach);
    if (weight < 1e-3f) { weight = tid.z > 0u && slice_depth(f, float(tid.z) - 1.0f, p.dense_far) < reach ? 1e-3f : 0.0f; }
    float4 cur = 0.0f;
    const float z = max(lerp(z0, z1, j.z), 0.01f * d1);
    const float3 pos = froxel_world(uv, z);
    float g;
    if (weight > 0.0f && dense_near(f, pos, d1 - d0, g))
    {
        const float3 wo = normalize(globals.camera_pos.xyz - pos);
        float3 Ls = 0.0f;
        if ((p.flags & TAU_FROXEL_LOCAL) != 0u)
        {
            Ls = local_in_medium<FIRST ? 4 : 1, 2>(p.lights, pos, froxel_world(uv, z0), froxel_world(uv, z1), wo, g,
                                                   false) *
                 globals.exposure;
        }
        if ((p.flags & TAU_FROXEL_GI) != 0u)
        {
            float4 sh[3];
            froxel_gi_tap(f.gi_sh, float3(uv, froxel_slice(f, z) / dim.z), sh);
            Ls += sh_phase_inscatter(sh, wo, g);
        }
        if (all(isfinite(Ls))) { cur = float4(Ls, 1.0f) * weight; }
    }
    float4 o = cur;
    if (p.hist_in != TAU_BINDLESS_NONE && p.blend < 1.0f)
    {
        // last frame's around the cell's middle, as far as its cells went; none of them counted: this frame's alone
        const float3 cpos = froxel_world((float2(tid.xy) + 0.5f) / dim.xy, slice_depth(f, float(tid.z) + 0.5f, p.dense_far));
        const float4 pclip = mul(globals.prev_view_proj, float4(cpos, 1.0f));
        if (pclip.w > 1e-4f)
        {
            const float3 c = float3(pclip.xy / pclip.w * 0.5f + 0.5f, slice_to(f, pclip.w, p.dense_far_prev) / dim.z);
            if (pclip.w <= p.dense_far_prev && all(c >= 0.0f) && all(c <= 1.0f))
            {
                float4 h = getTexture3D(p.hist_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP),
                                                               clamp(c, 0.5f / dim, 1.0f - 0.5f / dim), 0.0f);
                h.rgb *= history_scale();
                if (all(isfinite(h))) { o = lerp(h, cur, p.blend); }
            }
        }
    }
    const float4 u = noise_bytes(store_noise(tid, NOISE_ROUND_FROXELS).x);
    getStorageImage3D(p.hist_out)[tid] = round_half_stochastic(o, u);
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
