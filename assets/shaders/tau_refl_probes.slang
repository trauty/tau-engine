// the reflection probes' lookup (reflection_probes.h; refl_probe.slang captures them). A pixel blends the probes its
// grid cell lists, smallest box first: each takes its weight of what the smaller ones left, so a room's probe wins
// over a courtyard's around it. Each sample is box-projected (Lagarde & Zanuttini 2012 after Czuba 2010) and refit by
// the pixel's diffuse ambient over the probe's own captured irradiance (Lazarov 2013, Hobson 2019): the capture's
// lighting is the one at its capture point, the ambient says how bright it is here
module tau_refl_probes;

import tau_globals;
import tau_sh;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

float3 probe_box_local(ReflProbe p, float3 pos)
{
    return float3(dot(p.world_to_box[0].xyz, pos) + p.world_to_box[0].w,
                  dot(p.world_to_box[1].xyz, pos) + p.world_to_box[1].w,
                  dot(p.world_to_box[2].xyz, pos) + p.world_to_box[2].w);
}

// 1 inside the box, falling to 0 over `fade` metres outside it: the box owns its faces (a room's probe covers its
// walls, floor and ceiling, which lie on them)
float refl_probe_weight(ReflProbe p, float3 pos)
{
    // metres outside each pair of faces
    const float3 d = max(abs(probe_box_local(p, pos)) - 1.0f, 0.0f) * p.half_size;
    return 1.0f - saturate(length(d) / max(p.fade, 1e-3f));
}

// box projection: where pos + t dir leaves the box, seen from the capture point (the ray parameter is the same in box
// and world space); a point in the fade band outside takes the exit distance of the nearest point on the box
float3 refl_probe_dir(ReflProbe p, float3 pos, float3 dir)
{
    const float3 lo = clamp(probe_box_local(p, pos), -1.0f, 1.0f);
    const float3 ld = float3(dot(p.world_to_box[0].xyz, dir), dot(p.world_to_box[1].xyz, dir),
                             dot(p.world_to_box[2].xyz, dir));
    // per axis, the face it leaves through; the box is convex and the point inside: the nearest exit
    const float3 t3 = select(abs(ld) < 1e-7f, float3(1e30f), (sign(ld) - lo) / ld);
    const float t = max(min(t3.x, min(t3.y, t3.z)), 0.0f);
    return pos + dir * t - p.capture_pos;
}

// E / pi of the capture towards n (raw)
float3 refl_probe_irradiance(ReflProbe p, float3 n)
{
    float4* sh = (float4*)p.sh;
    return float3(sh_irradiance_over_pi(sh[0], n), sh_irradiance_over_pi(sh[1], n), sh_irradiance_over_pi(sh[2], n));
}

// more probes touch pos's cell than it lists (debug view); data: the ReflProbeData read (the view's
// globals.refl_probes, a view region's own: tau_regions.slang), 0 none
public bool refl_probes_overflow(uint64_t data, float3 pos)
{
    if (data == 0) { return false; }
    const ReflProbeData d = *(ReflProbeData*)data;
    if (d.count == 0u) { return false; }
    const uint cell = world_grid_cell(pos, d.center, TAU_REFL_PROBE_GRID_BASE_CELL, TAU_REFL_PROBE_GRID_CELL_WORDS);
    return world_grid_overflow((uint*)d.grid, cell);
}

// the blended probe radiance (raw) for a surface at pos (shading normal n) along dir at this roughness, and the share
// the probes cover (0: none, the caller keeps its own; faded out over the top TAU_REFL_PROBE_ROUGH_FADE of the
// roughness range). diffuse: the pixel's diffuse ambient (E / pi, raw), the refit's target; refit false: none. data:
// refl_probes_overflow's
public float3 sample_reflection_probes(uint64_t data, float3 pos, float3 n, float3 dir, float rough, float3 diffuse,
                                       bool refit, out float coverage)
{
    coverage = 0.0f;
    if (data == 0) { return 0.0f; }
    const ReflProbeData d = *(ReflProbeData*)data;
    if (d.count == 0u || (d.flags & TAU_REFL_PROBE_ON) == 0u || rough >= d.rough_max) { return 0.0f; }
    uint* grid = (uint*)d.grid;
    const uint cell = world_grid_cell(pos, d.center, TAU_REFL_PROBE_GRID_BASE_CELL, TAU_REFL_PROBE_GRID_CELL_WORDS);
    const uint listed = world_grid_count(grid, cell);
    ReflProbe* probes = (ReflProbe*)d.probes;
    const float lod = saturate(rough) * float(TAU_REFL_PROBE_MIPS - 1u);
    // the refit's ratio over pre-exposed values: its floor is the GI's magnitude, not the scene's units
    const float e = globals.exposure;
    float3 sum = 0.0f;
    float left = 1.0f;
    for (uint k = 0u; k < listed && left > 1e-3f; k++)
    {
        const ReflProbe p = probes[world_grid_id(grid, cell, k)];
        const float w = refl_probe_weight(p, pos);
        if (w <= 0.0f) { continue; }
        const float3 l = (d.flags & TAU_REFL_PROBE_BOX) != 0u ? refl_probe_dir(p, pos, dir) : dir;
        float3 c = getTextureCube(p.cube).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), l, lod).rgb * p.inv_exposure;
        if (refit && (d.flags & TAU_REFL_PROBE_REFIT) != 0u)
        {
            c *= clamp(diffuse * e / max(refl_probe_irradiance(p, n) * e, 1e-4f), 0.0f, d.refit_max);
        }
        sum += c * (w * left);
        left *= 1.0f - w;
    }
    coverage = 1.0f - left;
    const float3 result = coverage > 0.0f ? sum / coverage : 0.0f;
    coverage *= saturate((d.rough_max - rough) / TAU_REFL_PROBE_ROUGH_FADE);
    return result;
}

// env: the specular ambient (raw) under its specular occlusion so; the probes in its place where they cover (under the
// same occlusion: their refit only scales them by the pixel's ambient, they don't see its crevice either). dir: the
// lobe's dominant direction; data, diffuse, refit: sample_reflection_probes's
public float3 refl_probe_environment(uint64_t data, float3 env, float so, float3 pos, float3 n, float3 dir, float rough,
                                     float3 diffuse, bool refit)
{
    if (data == 0) { return env; }
    float cover;
    const float3 probe = sample_reflection_probes(data, pos, n, dir, rough, diffuse, refit, cover);
    if (!(cover > 0.0f)) { return env; }
    const uint flags = ((ReflProbeData*)data).flags;
    return lerp(env, probe * ((flags & TAU_REFL_PROBE_NO_SO) != 0u ? 1.0f : so), cover);
}
