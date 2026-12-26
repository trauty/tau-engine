// reflection probes (reflection_probes.h): capture and filtering; the lookup is tau_refl_probes.slang
// 1. cs_probe_capture: a ray per texel of a cube face from the capture point into the staging cube's level 0 (x the
//    capture's exposure): the radiance cache where the texel's footprint is wider than a cache cell, else the hit
//    shaded with rays for its shadows and the light / decal grids around the capture point (tau_reflection_hit.slang:
//    the capture doesn't follow the view); the sky for a miss, black inside geometry (a back face, not double-sided)
// 2. cs_probe_downsample: the staging cube's chain (2x2 box), the prefilter's source; cs_probe_sh: its level
//    TAU_REFL_PROBE_SH_MIP as L1 SH of the radiance (raw), blended into the probe's: the refit's irradiance
// 3. cs_probe_prefilter: the staging cube GGX-prefiltered (tau_cube.slang) into the probe's cube (RGB9E5), level m at
//    roughness m / (mips - 1), level 0 the capture itself; a refresh blends into the last capture (rescaled to this
//    one's exposure), so GI drift between captures doesn't pop
// cs_probe_grid bins the ready probes on the light grid's cells; cs_refl_probe_view: the probe term (debug view)
import tau_cube;
import tau_gbuffer;
import tau_globals;
import tau_irradiance;
import tau_lighting;
import tau_probes;
import tau_radiance_cache;
import tau_hit_light;
import tau_reflection_hit;
import tau_refl_probes;
import tau_rgb9e5;
import tau_sampling;
import tau_screen_ambient;
import tau_sh;
import tau_sky;
import tau_trace;
import tau_view;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

[shader("compute")]
[numthreads(TAU_REFL_PROBE_GROUP, TAU_REFL_PROBE_GROUP, 1)]
void cs_probe_capture(uint3 tid: SV_DispatchThreadID)
{
    const ReflProbeParams p = getBufferAs<ReflProbeParams>(pc.object_buffer)[0];
    if (any(tid.xy >= TAU_REFL_PROBE_SIZE)) { return; }
    const uint face = p.face + tid.z;
    const float3 dir = normalize(face_dir(face, texel_uv(tid.xy, TAU_REFL_PROBE_SIZE)));
    // raw
    float3 radiance = 0.0f;
    TraceHit hit;
    if (!trace_closest(p.capture_pos, dir, TAU_REFL_PROBE_RAY_MAX, TAU_RAY_MASK_OPAQUE, hit))
    {
        // over the texel's angle at a face centre
        radiance = sky_radiance(dir, 2.0f / float(TAU_REFL_PROBE_SIZE));
    }
    else if (hit_from_outside(hit))
    {
        const float3 hit_pos = p.capture_pos + dir * hit.t;
        const float3 hit_ng = hit_facing_normal(hit, dir);
        // the texel's angle (2 / size at a face centre) x distance
        const float footprint = hit.t * 2.0f / float(TAU_REFL_PROBE_SIZE);
        bool cached = false;
        if (globals.gi != 0)
        {
            GiData* gi = gi_data();
            float3 c;
            if (footprint > cache_key(gi, hit_pos, hit_ng).cell_size && cache_lookup(gi, hit_pos, hit_ng, c))
            {
                radiance = c / gi_world_exposure(gi);
                cached = true;
            }
        }
        if (!cached)
        {
            const float3 free = hit_free(hit_pos, hit_ng, dir, hit.t, 0.0f);
            const HitShade h = shade_reflection_hit<VIS_RAYS>(hit, dir, free, footprint, p.lights, p.shadowed_lights,
                                                              p.decals, p.exposure);
            // no ray for what it mirrors: the irradiance stands in
            radiance = h.radiance + (h.albedo + h.mirror.weight) * hit_ambient(hit_pos, h.n, free);
        }
    }
    if (any(isnan(radiance)) || any(isinf(radiance))) { radiance = 0.0f; }
    getStorageImageArray(p.dst) [uint3(tid.xy, face)] = float4(radiance * p.exposure, 1.0f);
}

[shader("compute")]
[numthreads(TAU_REFL_PROBE_GROUP, TAU_REFL_PROBE_GROUP, 1)]
void cs_probe_downsample(uint3 tid: SV_DispatchThreadID)
{
    const ReflProbeParams p = getBufferAs<ReflProbeParams>(pc.object_buffer)[0];
    const uint size = TAU_REFL_PROBE_SIZE >> p.mip;
    if (any(tid.xy >= size)) { return; }
    RWTexture2DArray<float4> src = getStorageImageArray(p.src);
    const uint2 s = tid.xy * 2u;
    const float4 c = src[uint3(s, tid.z)] + src[uint3(s + uint2(1u, 0u), tid.z)] +
                     src[uint3(s + uint2(0u, 1u), tid.z)] + src[uint3(s + uint2(1u, 1u), tid.z)];
    getStorageImageArray(p.dst) [uint3(tid.xy, tid.z)] = c * 0.25f;
}

static const uint SH_THREADS = 64;
groupshared float4 gs_sh[3][SH_THREADS];

// (L0, L1 x, y, z) of radiance l from dir, Monte-Carlo weight w
float4 sh_project(float3 dir, float l, float w) { return float4(SH_Y0, SH_Y1 * dir) * (l * w); }

[shader("compute")]
[numthreads(SH_THREADS, 1, 1)]
void cs_probe_sh(uint3 ltid: SV_GroupThreadID)
{
    const ReflProbeParams p = getBufferAs<ReflProbeParams>(pc.object_buffer)[0];
    const uint size = TAU_REFL_PROBE_SIZE >> TAU_REFL_PROBE_SH_MIP;
    RWTexture2DArray<float4> src = getStorageImageArray(p.src);
    const float inv_exposure = 1.0f / p.exposure;
    float4 acc[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
    for (uint i = ltid.x; i < size * size * 6u; i += SH_THREADS)
    {
        const uint face = i / (size * size);
        const uint2 t = uint2(i % size, (i / size) % size);
        const float2 uv = texel_uv(t, size);
        const float3 dir = normalize(face_dir(face, uv));
        const float d2 = 1.0f + dot(uv, uv);
        // the texel's solid angle
        const float w = 4.0f / float(size * size) / (d2 * sqrt(d2));
        const float3 l = src[uint3(t, face)].rgb * inv_exposure;
        acc[0] += sh_project(dir, l.r, w);
        acc[1] += sh_project(dir, l.g, w);
        acc[2] += sh_project(dir, l.b, w);
    }
    for (uint c = 0; c < 3; c++) { gs_sh[c][ltid.x] = acc[c]; }
    GroupMemoryBarrierWithGroupSync();
    for (uint s = SH_THREADS / 2u; s > 0u; s >>= 1u)
    {
        if (ltid.x < s)
        {
            for (uint c = 0; c < 3; c++) { gs_sh[c][ltid.x] += gs_sh[c][ltid.x + s]; }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (ltid.x == 0u)
    {
        float4* sh = (float4*)p.sh;
        // a first capture's buffer holds nothing yet
        for (uint c = 0; c < 3; c++) { sh[c] = p.blend < 1.0f ? lerp(sh[c], gs_sh[c][0], p.blend) : gs_sh[c][0]; }
    }
}

[shader("compute")]
[numthreads(TAU_REFL_PROBE_GROUP, TAU_REFL_PROBE_GROUP, 1)]
void cs_probe_prefilter(uint3 tid: SV_DispatchThreadID)
{
    const ReflProbeParams p = getBufferAs<ReflProbeParams>(pc.object_buffer)[0];
    const uint size = TAU_REFL_PROBE_SIZE >> p.mip;
    if (any(tid.xy >= size)) { return; }
    const uint face = tid.z;
    const float3 n = normalize(face_dir(face, texel_uv(tid.xy, size)));
    TextureCube src = getTextureCube(p.src);
    float3 c;
    // the capture itself: its texel
    if (p.mip == 0u) { c = src.SampleLevel(getSampler(SAMPLER_NEAREST_CLAMP), n, 0.0f).rgb; }
    else
    {
        // a staging level-0 texel's solid angle (at a face centre), for the sample's level
        const float omega_p = 4.0f * PI / (6.0f * float(TAU_REFL_PROBE_SIZE * TAU_REFL_PROBE_SIZE));
        c = ggx_prefilter(src, n, float(p.mip) / float(TAU_REFL_PROBE_MIPS - 1u), p.samples, omega_p, 1.0f,
                          float(TAU_REFL_PROBE_STAGE_MIPS - 1u));
    }
    RWTexture2DArray<uint> dst = getStorageImageArrayUint(p.dst);
    const uint3 at = uint3(tid.xy, face);
    // a refresh blends into the last capture: rounded stochastically (a new capture replaces: to nearest)
    if (p.blend < 1.0f)
    {
        c = lerp(unpack_rgb9e5(dst[at]) * p.rescale, c, p.blend);
        const uint seed = pcg_hash(p.dst + pcg_hash(face + 6u * p.mip));
        dst[at] = pack_rgb9e5_stochastic(c, rng_seed(tid.xy, seed + globals.noise_frame + globals.noise_offset));
    }
    else { dst[at] = pack_rgb9e5(c); }
}

// a thread per cell, a group per TAU_WORLD_GRID_GROUP^3 block: the probes whose box and fade band touch the cell, in
// blend order (the smallest box first), the first TAU_REFL_PROBE_GRID_MAX_PER_CELL; the rest counted
[shader("compute")]
[numthreads(TAU_WORLD_GRID_GROUP, TAU_WORLD_GRID_GROUP, TAU_WORLD_GRID_GROUP)]
void cs_probe_grid(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID)
{
    const ReflProbeGridParams p = getBufferAs<ReflProbeGridParams>(pc.object_buffer)[0];
    const ReflProbeData d = *(ReflProbeData*)globals.refl_probes;
    const WorldGridCell cell =
        world_grid_build_cell(gid, ltid, d.center, TAU_REFL_PROBE_GRID_BASE_CELL, TAU_REFL_PROBE_GRID_CELL_WORDS);
    uint* grid = (uint*)d.grid;
    ReflProbe* probes = (ReflProbe*)d.probes;
    WorldGridList list = WorldGridList(TAU_REFL_PROBE_GRID_MAX_PER_CELL);
    for (uint i = 0u; i < d.count; i++)
    {
        const float3 lo = probes[i].aabb_lo;
        const float3 hi = probes[i].aabb_hi;
        if (any(lo > cell.hi) || any(hi < cell.lo)) { continue; }
        list.push(grid, cell.base, i);
    }
    list.finish(grid, cell.base, 0u, list.n > TAU_REFL_PROBE_GRID_MAX_PER_CELL);
    world_grid_stat((uint*)p.counters, list.n, TAU_REFL_PROBE_GRID_MAX_PER_CELL);
}

// the probe term at the pixel's roughness along its mirror direction (refit, before the env BRDF), pre-exposed; a
// magenta checker where no probe covers, red hatching where a cell lists fewer probes than touch it
[shader("compute")]
[numthreads(TAU_REFL_PROBE_GROUP, TAU_REFL_PROBE_GROUP, 1)]
void cs_refl_probe_view(uint3 tid: SV_DispatchThreadID)
{
    const ReflProbeParams p = getBufferAs<ReflProbeParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    const uint2 px = tid.xy;
    float3 c = 0.0f;
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    if (depth > 0.0f)
    {
        const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
        const float3 rel = world_rel(uv, depth);
        const float3 pos = globals.camera_pos.xyz + rel;
        const float3 v = normalize(-rel);
        const float4 nrm = getStorageImage(p.normal)[px];
        const float3 n = oct_decode(nrm.xy);
        const float3 ng = oct_decode(nrm.zw);
        const float rough = getStorageImage(p.material)[px].r;
        float3 diffuse, env;
        ambient_light<false>(p.ambient, p.depth, px, pos, ng, n, v, rough, 0u, diffuse, env);
        float cover;
        const float3 l = sample_reflection_probes(globals.refl_probes, pos, n, reflect(-v, n), rough, diffuse,
                                                  globals.gi != 0, cover);
        c = cover > 0.0f ? l * globals.exposure : (((px.x >> 3u) ^ (px.y >> 3u)) & 1u) != 0u ? float3(0.5f, 0.0f, 0.5f)
                                                                                          : float3(0.0f);
        // a cell touched by more probes than it lists: hatched red
        if (refl_probes_overflow(globals.refl_probes, pos) && ((px.x + px.y) & 8u) != 0u)
        {
            c = lerp(c, float3(1.0f, 0.05f, 0.05f), 0.6f);
        }
    }
    getStorageImage(p.out) [px] = float4(c, 1.0f);
}
