import tau_brdf;
import tau_fog;
import tau_globals;
import tau_glow;
import tau_lights;
import tau_view;
import tau_trace;
import tau_hit_material;
import tau_decals;
import tau_lighting;
import tau_ltc;
import tau_sampling;
import tau_sky;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

// the ground-truth path tracer for the raster passes: primary rays traced too, every class through its
// surface() (decals applied, mip 0, normal maps), physical lights (each traced, every opaque surface blocks; one
// without shadows passes), the sky on a miss and nowhere else, no clamp. Full mode: one sample of a mixture of GGX
// visible normals and the cosine lobe; direct: full's first event only; the others Lambert only. The fog by delta
// tracking (a real collision scatters by the phase and counts as a bounce), every shadow ray through it by ratio
// tracking. Thin glass stochastically: uncovered or transmitted the ray goes straight on (free of the bounce limit),
// else the opaque response; shadow rays through it by its transmittance (TAU_PT_GLASS_SHADOWS). One sample per pixel
// and dispatch, summed until the cap.
//   cs_path_trace: scenes without fog or glass, cs_path_trace_media: with them, cs_path_trace_glass_shadows: shadow
//   rays through the glass too (a kernel of its own: a glass layer's material in the light loop costs registers
//   everywhere)
// MEDIA: TAU_PT_KERNEL_* bits

// a direction a normal map bent below the surface goes up again at its mirror image, as the GI's bounce rays do:
// weighted before, so a white wall sends on all it gets whatever its normal map
float3 above_surface(float3 dir, float3 ng) { return dot(dir, ng) < 0.0f ? reflect(dir, ng) : dir; }

// straight-on events (glass passed) per path
static const uint STRAIGHT_MAX = 32u;
// the kernels' MEDIA bits
static const int KERNEL_MEDIA = 1;
static const int KERNEL_GLASS_SHADOWS = 2;

// Russian roulette from the second bounce; false: the path ends
bool roulette(uint bounce, inout float3 throughput, inout uint rng)
{
    if (bounce < 2u) { return true; }
    const float q = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05f, 0.95f);
    if (rng_next(rng) > q) { return false; }
    throughput /= q;
    return true;
}

bool is_transparent(Instance inst)
{
    return (getBufferAs<MaterialRow>(globals.material_rows)[inst.material].flags & TAU_MATERIAL_DOMAIN_MASK) ==
           TAU_MATERIAL_DOMAIN_TRANSPARENT;
}

// the luminance of a transparent surface's reflectance towards d (Schlick), what its transmission loses; 0 in the
// diffuse modes
float transparent_fresnel(MaterialSample m, float3 d, bool diffuse_only)
{
    if (diffuse_only) { return 0.0f; }
    const float nv = saturate(abs(dot(m.normal, d)));
    return luminance(fresnel_schlick(specular_f0(m.albedo, m.metallic), nv));
}

// the shadow-casting transparent layers between o and o + d tmax, each one's (1 - alpha) + alpha t (1 - F) albedo
// (at most STRAIGHT_MAX layers), one ray continued past each hit
float3 transparent_shadow_transmittance(float3 o, float3 d, float tmax, bool diffuse_only)
{
    float3 T = 1.0f;
    float tmin = 0.0f;
    for (uint i = 0u; i < STRAIGHT_MAX && tmin < tmax; ++i)
    {
        TraceHit hit;
        if (!trace_closest(o, d, tmax, TAU_RAY_MASK_TRANSPARENT, hit, tmin)) { break; }
        if ((getBufferAs<Instance>(globals.instances)[hit.instance].flags & TAU_INSTANCE_NO_SHADOW) == 0u)
        {
            const SurfaceInput s = hit_surface(hit, d, true);
            const MaterialSample m = hit_material(hit.instance, s, FixedLod(0.0f));
            const float alpha = saturate(m.alpha);
            const float3 through =
                saturate(m.transmission) * (1.0f - transparent_fresnel(m, d, diffuse_only)) * m.albedo;
            T *= (1.0f - alpha) + alpha * through;
            if (all(T <= 0.0f)) { break; }
        }
        tmin = past_hit(hit.t);
    }
    return T;
}

// what arrives at o from along d within tmax: 0 behind an opaque surface, else through the glass in between
// (KERNEL_GLASS_SHADOWS) and the fog; blocked false (a light without shadows): the fog alone
float3 pt_shadow<let MEDIA : int>(PathTraceParams p, FogData* fog, float3 o, float3 d, float tmax, bool blocked,
                                  bool diffuse_only, inout uint rng)
{
    if (blocked && !trace_visible(o, d, tmax, TAU_RAY_MASK_OPAQUE)) { return 0.0f; }
    float3 T = 1.0f;
    if ((MEDIA & KERNEL_GLASS_SHADOWS) != 0 && blocked)
    {
        T = transparent_shadow_transmittance(o, d, tmax, diffuse_only);
    }
    if (MEDIA != 0 && fog != nullptr && any(T > 0.0f)) { T *= fog_transmittance(fog, o, d, tmax, rng); }
    return T;
}

// where a path scatters: a surface by its BRDF (roughness < 0: Lambert) or a medium point by the Henyey-Greenstein
// phase g around the propagation direction -v
struct Vertex
{
    float3 pos;
    // a surface's: the geometric normal and the shading normal, facing the viewer
    float3 ng;
    float3 n;
    float3 v;
    SurfaceBrdf brdf;
    float g;
    bool medium;
};

// the vertex's scattering of light arriving along l (x cos at a surface)
float3 scatter(Vertex x, float3 l)
{
    if (x.medium) { return hg_phase(dot(-x.v, l), x.g); }
    return eval_any_brdf_cos(x.n, x.v, l, x.brdf);
}

// the light the vertex scatters towards v, each light traced once through the glass and the fog (one shadow call for
// all): the directional light along sl (in its disc), every grid light (a point / spot light shaded towards its centre
// and traced into the cone its sphere covers, an area light at a uniform point on its shape; one pair of draws for
// all, decorrelated per light); a medium point's x the lights' volumetric multipliers
float3 vertex_light<let MEDIA : int>(PathTraceParams p, FogData* fog, Vertex x, float3 sl, bool diffuse_only,
                                     inout uint rng)
{
    const float2 xi = float2(rng_next(rng), rng_next(rng));
    const bool medium = MEDIA != 0 && x.medium;
    const LightRefs r = p.lights;
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    const LightCell lc = light_cell_walk(r, x.pos, r.count != 0u && (!medium || (p.flags & TAU_PT_FOG_LOCAL) != 0u));
    const bool dir_light = (globals.dir_light_flags & TAU_DIR_LIGHT_VALID) != 0u &&
                           (medium ? (p.flags & TAU_PT_FOG_DIR_LIGHT) != 0u : dot(x.ng, sl) > 0.0f);
    const float3 origin = medium ? x.pos : offset_ray_origin(x.pos, x.ng);

    float3 sum = 0.0f;
    // 0: the directional light, then light j = k - 1 of the cell
    for (uint k = 0u; k <= lc.listed; ++k)
    {
        float3 l;
        float dist;
        float3 c;
        bool blocked = true;
        if (k == 0u)
        {
            if (!dir_light) { continue; }
            l = sl;
            dist = 1e5f;
            c = globals.dir_light_illuminance.rgb * scatter(x, l);
            if (medium) { c *= fog.dir_light_volumetric; }
        }
        else
        {
            const uint j = k - 1u;
            const uint id = lc.id(j);
            Light light = lights[id];
            const float2 u = frac(xi + float2(float(j) * 0.618034f, float(j) * 0.754878f));
            if (!lc.is_area(j, light))
            {
                light.radius = capped_light_radius(r, id, light.radius);
                const float3 li = local_light_incident(light, x.pos, l, dist);
                if (all(li <= 0.0f) || (!medium && dot(x.ng, l) <= 0.0f)) { continue; }
                c = li * scatter(x, l);
                if (all(c <= 0.0f)) { continue; }
                if (light.radius > 0.0f) { sample_sphere_light(origin, light.position, light.radius, u, l, dist); }
            }
            else
            {
                if ((r.flags & TAU_LIGHT_REFS_AREA) == 0u) { continue; }
                const float3 w = area_light_sample(light, shapes[id], x.pos, u, l, dist);
                if (all(w <= 0.0f) || (!medium && dot(x.ng, l) <= 0.0f)) { continue; }
                c = w * scatter(x, l);
            }
            dist = max(dist - 0.01f, 0.0f);
            blocked = (light.flags & TAU_LIGHT_NO_SHADOW) == 0u;
            if (medium) { c *= shapes[id].volumetric; }
        }
        if (all(c <= 0.0f)) { continue; }
        sum += c * pt_shadow<MEDIA>(p, fog, origin, l, dist, blocked, diffuse_only, rng);
    }
    return sum;
}

// sample: the pixel's own count, so a pixel's sequence does not depend on which frames trace it
float3 trace_path<let MEDIA : int>(PathTraceParams p, uint2 pixel, uint2 size, uint sample)
{
    uint rng = rng_seed(pixel, sample + p.seed * 0x9E3779B9u);
    const float2 jitter = float2(rng_next(rng), rng_next(rng));
    // reverse z: any depth in (0, 1] lies on the ray
    const float2 uv = (float2(pixel) + jitter) / float2(size);
    const float4 w = unproject_rel(uv, 0.5f);
    float3 origin = globals.camera_pos.xyz;
    float3 dir = normalize(w.xyz / w.w);

    const bool direct_only = p.mode == TAU_PT_MODE_DIRECT;
    const bool diffuse_only = p.mode != TAU_PT_MODE_FULL && !direct_only;
    const uint indirect = p.mode == TAU_PT_MODE_INDIRECT ? 1u : p.mode == TAU_PT_MODE_IRRADIANCE ? 2u : 0u;
    // null: no medium
    FogData* fog = nullptr;
    if (MEDIA != 0) { fog = fog_data(); }
    const uint mask = MEDIA != 0 ? TAU_RAY_MASK_OPAQUE | TAU_RAY_MASK_TRANSPARENT : TAU_RAY_MASK_OPAQUE;
    float3 radiance = 0.0f;
    float3 throughput = 1.0f;
    uint bounce = 0u;
    uint straight = 0u;
    // the segment's start on the ray: past the thin surfaces it went straight through
    float seg_min = 0.0f;
    while (bounce <= p.max_bounces)
    {
        TraceHit hit;
        const bool found = trace_closest(origin, dir, 1e5f, mask, hit, seg_min);
        // indirect: no emission or light at the first event
        const bool primary_direct = bounce == 0u && indirect != 0u;
        // the indirect modes: Lambert at the first event only, the light on its way there by the full BRDF
        const bool lambert = diffuse_only && (indirect == 0u || bounce == 0u);
        Vertex x = { float3(0.0f), float3(0.0f), float3(0.0f), float3(0.0f), lambert_brdf(0.0f), 0.0f, false };

        if (MEDIA != 0 && fog != nullptr)
        {
            // delta tracking up to the surface (or the far end towards the sky): a real collision scatters
            const float t_end = found ? hit.t : TAU_FOG_FAR;
            float t = seg_min;
            bool ended = false;
            for (uint i = 0u; i < 512u; ++i)
            {
                const float mu = fog_majorant(fog, origin, dir, t, t_end);
                if (mu <= 1e-7f) { break; }
                t -= log(1.0f - rng_next(rng)) / mu;
                if (t >= t_end) { break; }
                const float3 at = origin + dir * t;
                const FogMedium m = fog_medium(fog, at);
                const float u = rng_next(rng) * mu;
                // a null collision
                if (u >= m.sigma_t) { continue; }
                if (!primary_direct) { radiance += throughput * m.emission / m.sigma_t; }
                if (bounce == p.max_bounces)
                {
                    ended = true;
                    break;
                }
                float3 albedo;
                fog_scatterer(fog, at, u, albedo, x.g);
                throughput *= albedo;
                x.pos = at;
                x.v = -dir;
                x.medium = true;
                break;
            }
            if (ended) { break; }
        }

        if (!x.medium)
        {
            if (!found)
            {
                // irradiance: sky pixels have none
                if (bounce > 0u || indirect != 2u) { radiance += throughput * sky_radiance(dir, 0.0f); }
                break;
            }
            const SurfaceInput s = hit_surface(hit, dir, true);
            MaterialSample m = hit_material(hit.instance, s, FixedLod(0.0f));
            const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
            m.emission *= instance_glow(inst.flags);
            if (MEDIA != 0 && is_transparent(inst))
            {
                // thin: uncovered, or transmitted x (1 - F) tinted by the albedo, the ray goes straight on; else the
                // opaque response with the albedo x (1 - transmission), over its probability. No decals (as the raster)
                bool through = rng_next(rng) >= m.alpha;
                if (!through)
                {
                    const float tr = saturate(m.transmission);
                    const float p_t = tr * (1.0f - transparent_fresnel(m, dir, lambert));
                    if (rng_next(rng) < p_t)
                    {
                        throughput *= m.albedo;
                        through = true;
                    }
                    else
                    {
                        throughput /= 1.0f - p_t;
                        m.albedo *= 1.0f - tr;
                    }
                }
                if (through)
                {
                    if (++straight > STRAIGHT_MAX) { break; }
                    seg_min = past_hit(hit.t);
                    continue;
                }
            }
            else if (p.decals.count != 0u)
            {
                // light-backed decal emission: seen directly, lit into the scene by its area light
                const uint gi = bounce > 0u && p.decal_gi != 0u ? TAU_DECAL_CONTEXT_GI : 0u;
                apply_decals(p.decals, globals.camera_pos.xyz, s, float3(0.0f), float3(0.0f),
                             decal_receive(inst) | gi, FixedLod(0.0f), m);
            }
            if (!primary_direct) { radiance += throughput * m.emission; }
            if (bounce == p.max_bounces) { break; }

            x.pos = s.position;
            x.ng = s.geo_normal;
            x.v = -dir;
            // the shading normal bent towards the viewer where it faces away
            x.n = m.normal;
            if (dot(x.n, x.v) < 1e-3f) { x.n = normalize(x.n + x.ng * (1e-3f - dot(x.n, x.v))); }
            if (lambert)
            {
                // irradiance: a white first surface gives E / pi
                x.brdf = lambert_brdf(bounce == 0u && indirect == 2u ? float3(1.0f)
                                                                     : m.albedo * (1.0f - m.metallic));
            }
            else
            {
                x.brdf = surface_brdf(x.n, x.v, m.albedo, max(m.roughness, 0.03f), m.metallic);
            }
        }

        const float3 sl =
            sample_cone(globals.dir_light_direction.xyz, globals.dir_light_cos, float2(rng_next(rng), rng_next(rng)));
        if (!primary_direct) { radiance += throughput * vertex_light<MEDIA>(p, fog, x, sl, lambert, rng); }
        if (direct_only) { break; }

        if (MEDIA != 0 && x.medium)
        {
            origin = x.pos;
            seg_min = 0.0f;
            dir = sample_hg(dir, x.g, float2(rng_next(rng), rng_next(rng)));
        }
        else if (!lambert)
        {
            // the lobe by the expected weights: Fresnel at F0 against the diffuse albedo
            const float a = x.brdf.roughness * x.brdf.roughness;
            const float3 f0 = specular_f0(x.brdf.albedo, x.brdf.metallic);
            const float ws = luminance(f0) + 0.1f * (1.0f - x.brdf.roughness);
            const float wd = luminance(x.brdf.albedo * (1.0f - x.brdf.metallic));
            const float p_s = clamp(ws / max(ws + wd, 1e-4f), 0.1f, 0.9f);
            float3 tb, bb;
            make_basis(x.n, tb, bb);
            float3 next;
            if (rng_next(rng) < p_s)
            {
                const float3 v_l = float3(dot(x.v, tb), dot(x.v, bb), dot(x.v, x.n));
                const float3 h_l = sample_ggx_vndf(v_l, a, float2(rng_next(rng), rng_next(rng)));
                next = reflect(-x.v, tb * h_l.x + bb * h_l.y + x.n * h_l.z);
            }
            else
            {
                next = sample_cosine(x.n, float2(rng_next(rng), rng_next(rng)));
            }
            const float pdf = p_s * pdf_ggx_vndf(x.n, x.v, next, a) + (1.0f - p_s) * max(dot(x.n, next), 0.0f) / PI;
            if (dot(next, x.n) <= 0.0f || pdf <= 1e-6f) { break; }
            throughput *= eval_brdf_cos(x.n, x.v, next, x.brdf) / pdf;
            origin = offset_ray_origin(x.pos, x.ng);
            seg_min = 0.0f;
            dir = above_surface(next, x.ng);
        }
        else
        {
            // cos / pdf cancels Lambert's 1 / pi
            throughput *= x.brdf.albedo;
            origin = offset_ray_origin(x.pos, x.ng);
            seg_min = 0.0f;
            dir = above_surface(sample_cosine(x.n, float2(rng_next(rng), rng_next(rng))), x.ng);
        }
        if (!roulette(bounce, throughput, rng)) { break; }
        ++bounce;
    }
    if (any(isnan(radiance)) || any(isinf(radiance))) { radiance = 0.0f; }
    return radiance;
}

void path_trace_main<let MEDIA : int>(uint3 tid)
{
    const PathTraceParams p = getBufferAs<PathTraceParams>(pc.object_buffer)[0];
    RWTexture2D<float4> accum = getStorageImage(p.accum);
    uint2 size;
    accum.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    float4 acc = p.reset != 0u ? float4(0.0f) : accum[tid.xy];
    const uint count = uint(acc.a);
    // this frame's share of the pixels: a window over the hashes of their 8x8 tiles (a group traces whole, its rays
    // coherent, or leaves at once)
    const uint2 tile = tid.xy / 8u;
    const bool chosen =
        p.window_width == 0u || hash_lowbias(tile.y * ((size.x + 7u) / 8u) + tile.x) - p.window_start < p.window_width;
    if (p.trace != 0u && chosen && count < p.max_samples)
    {
        acc += float4(trace_path<MEDIA>(p, tid.xy, size, count), 1.0f);
        accum[tid.xy] = acc;
    }
    else if (p.reset != 0u) { accum[tid.xy] = acc; }
    getStorageImage(p.out)[tid.xy] = float4(acc.a > 0.0f ? acc.rgb / acc.a * globals.exposure : 0.0f, 1.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_path_trace(uint3 tid: SV_DispatchThreadID)
{ path_trace_main<0>(tid); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_path_trace_media(uint3 tid: SV_DispatchThreadID)
{ path_trace_main<KERNEL_MEDIA>(tid); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_path_trace_glass_shadows(uint3 tid: SV_DispatchThreadID)
{ path_trace_main<KERNEL_MEDIA | KERNEL_GLASS_SHADOWS>(tid); }
