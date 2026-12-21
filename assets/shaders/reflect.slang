// reflections (reflections.h) below the roughness threshold; rougher surfaces keep the specular ambient.
// 1. cs_reflect_trace, 1 / scale res: one GGX visible-normal ray per block, from a pixel that cycles through the block.
//    Its radiance: last frame's lit image where the hit is the visible surface there; else the radiance cache where
//    the ray's footprint is wider than a cache cell anyway; else the hit shaded (tau_reflection_hit.slang); the sky
//    for a miss, black inside geometry. The SSR variants march the ray through the closest-depth pyramid first and
//    take last frame's lit image at a hit; where the march finds nothing the SSR variant takes the specular ambient,
//    the hybrid one traces the ray (each under a hit fading out towards the screen's edges).
// 2. cs_reflect_resolve, full res: the rays around the pixel, each hit seen from it and weighted by how well it fits
//    the pixel's lobe (widened on curved mirrors): a flat mirror averages its neighbours, a sphere interpolates
// 3. cs_reflect_temporal: reprojects the reflected point (the surface pushed back along the view ray by the hit
//    distance), clipped to this frame's 5x5 range, over a short history.
// The result is the BRDF-weighted mean reflected radiance, pre-exposed: the lighting takes it x the env BRDF
import tau_brdf;
import tau_classes;
import tau_color;
import tau_gbuffer;
import tau_gi_screen;
import tau_globals;
import tau_history;
import tau_irradiance;
import tau_lighting;
import tau_noise;
import tau_probes;
import tau_radiance_cache;
import tau_reflection_hit;
import tau_sampling;
import tau_screen_ambient;
import tau_sky;
import tau_trace;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

// the pixel of block q tracing this frame: it cycles through the block in an ordered-dither order (consecutive frames
// far apart), shifted per block, so every pixel gets its own ray once per scale^2 frames (a curved mirror changes
// faster than one fixed ray per block can follow)
int2 ray_pixel(ReflectParams p, uint2 q)
{
    const uint frame = globals.noise_frame + globals.noise_offset;
    const uint i = (frame + pcg_hash(q.x + pcg_hash(q.y))) % (p.scale * p.scale);
    uint x = 0u, y = 0u;
    for (uint b = 0u; (1u << (2u * b)) < p.scale * p.scale; ++b)
    {
        const uint d = (i >> (2u * b)) & 3u;
        x = (x << 1u) | ((d ^ (d >> 1u)) & 1u);
        y = (y << 1u) | (d & 1u);
    }
    return int2(min(q * p.scale + uint2(x, y), globals.render_size - 1u));
}

float lobe_alpha(float roughness)
{
    const float r = max(roughness, TAU_REFL_ALPHA_MIN);
    return r * r;
}

// the shading normal turned towards the viewer where it faces away
float3 facing_normal(float3 n, float3 ng, float3 v)
{
    const float nv = dot(n, v);
    return nv < 1e-3f ? normalize(n + ng * (1e-3f - nv)) : n;
}

// the closest-depth pyramid's level: 0 the depth itself, level >= 1 the pyramid's mip level - 1 (sizes rounding up)
float ssr_depth(ReflectParams p, int2 cell, int level)
{
    if (level == 0) { return getTexture(p.depth).Load(int3(cell, 0)).r; }
    const int2 size = max((int2(globals.render_size) + (1 << level) - 1) >> level, 1);
    return getTexture(p.hiz).Load(int3(min(cell, size - 1), level - 1)).r;
}

// the march of pos + s l through the screen (Uludag 2014, reverse z): in pixel space with NDC depth and 1 / w, both
// linear along the screen's segment. A cell whose closest surface (the pyramid) lies behind the whole segment through
// it is skipped and the march goes up a level, else down; at full res the ray hits the pixel's surface if it passes
// behind it by less than the thickness. Behind a thicker object the screen doesn't know what the ray hits: a miss.
// The confidence (0: nothing found, fading out towards the screen's edges), the hit pixel and its position
float ssr_march(ReflectParams p, float3 pos, float3 l, out int2 hit_px, out float3 hit_pos)
{
    hit_px = 0;
    hit_pos = 0.0f;
    const float4 c0 = mul(globals.view_proj, float4(pos, 1.0f));
    const float4 cd = mul(globals.view_proj, float4(l, 0.0f));
    float len = TAU_REFL_RAY_MAX;
    // towards the camera: short of the near plane
    if (cd.w < 0.0f) { len = min(len, 0.99f * (c0.w - 1e-3f) / -cd.w); }
    const float4 c1 = c0 + cd * len;
    const float2 size = float2(globals.render_size);
    const float3 p0 = float3((c0.xy / c0.w * 0.5f + 0.5f) * size, c0.z / c0.w);
    const float3 p1 = float3((c1.xy / c1.w * 0.5f + 0.5f) * size, c1.z / c1.w);
    const float iw0 = 1.0f / c0.w, iw1 = 1.0f / c1.w;
    const float3 d = p1 - p0;
    if (dot(d.xy, d.xy) < 1e-6f) { return 0.0f; }
    // the segment clipped to the screen
    float t_end = 1.0f;
    if (d.x > 0.0f) { t_end = min(t_end, (size.x - 0.5f - p0.x) / d.x); }
    if (d.x < 0.0f) { t_end = min(t_end, (0.5f - p0.x) / d.x); }
    if (d.y > 0.0f) { t_end = min(t_end, (size.y - 0.5f - p0.y) / d.y); }
    if (d.y < 0.0f) { t_end = min(t_end, (0.5f - p0.y) / d.y); }
    // t per pixel; the march leaves the origin's pixel
    const float t_px = 1.0f / max(abs(d.x), abs(d.y));
    float t = 1.5f * t_px;
    int level = 0;
    const int top = int(p.hiz_mips);
    for (uint i = 0u; i < TAU_REFL_SSR_STEPS && t < t_end; ++i)
    {
        const float3 at = p0 + d * t;
        const int2 cell = int2(at.xy) >> level;
        const float cs = float(1 << level);
        const float2 lo = float2(cell) * cs, hi = lo + cs;
        const float tx = d.x > 0.0f ? (hi.x - at.x) / d.x : (d.x < 0.0f ? (lo.x - at.x) / d.x : 1e30f);
        const float ty = d.y > 0.0f ? (hi.y - at.y) / d.y : (d.y < 0.0f ? (lo.y - at.y) / d.y : 1e30f);
        const float t_out = min(t + min(tx, ty) + 1e-3f * t_px, t_end);
        const float z_in = at.z, z_out = p0.z + d.z * t_out;
        const float tile = ssr_depth(p, cell, level);
        // in front of everything in the cell (reverse z: larger is closer)
        if (min(z_in, z_out) > tile)
        {
            t = t_out;
            level = min(level + 1, top);
            continue;
        }
        // the segment reaches the cell's closest depth: on to where it does, then a level down
        const float t_cross = d.z < 0.0f && z_in > tile ? t + (z_in - tile) / -d.z : t;
        if (level > 0)
        {
            t = t_cross;
            --level;
            continue;
        }
        const float zh = p0.z + d.z * t_cross;
        const float wr = 1.0f / lerp(iw0, iw1, t_cross);
        // metres the ray is behind the pixel's surface
        const float behind = wr * (1.0f - zh / max(tile, 1e-7f));
        // the sky can't be in front of the ray (kept for safety)
        if (tile <= 0.0f) { return 0.0f; }
        // behind a surface thicker than the tolerance: unknown
        if (behind >= p.ssr_thickness * wr + 0.05f) { return 0.0f; }
        // a surface facing the ray, not the ray's own plane further along
        const float3 sn = oct_decode(getStorageImage(p.normal)[cell].zw);
        if (dot(sn, l) < 0.0f)
        {
            const float2 uv = (float2(cell) + 0.5f) * globals.inv_render_size;
            hit_px = cell;
            hit_pos = world_pos(uv, tile);
            const float2 e = min(uv, 1.0f - uv);
            return saturate(min(e.x, e.y) / 0.05f);
        }
        t = t_out;
    }
    return 0.0f;
}

// last frame's lit image at an SSR hit, in this frame's exposure, and whether the hit moved (its motion vector
// disagrees with the camera's reprojection); false: off last frame's screen
bool ssr_radiance(ReflectParams p, int2 px, float3 hit_pos, out float3 radiance, out bool moving)
{
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float2 prev_uv = uv + getStorageImage(p.motion)[px].xy;
    const float4 pclip = mul(globals.prev_view_proj, float4(hit_pos, 1.0f));
    const float2 cam_uv = history_uv(pclip);
    moving = pclip.w <= 1e-4f || any(abs(cam_uv - prev_uv) * float2(globals.render_size) > 0.5f);
    return prev_color_at(p.prev_color, prev_uv, radiance);
}

struct RayResult
{
    float3 radiance; // pre-exposed
    uint src;        // TAU_REFL_SRC_*
    bool moving;
    float t; // TAU_REFL_MISS_T: the sky
};

// the ray traced: last frame's lit image, the radiance cache or the hit shaded; the sky for a miss, black inside.
// REGIONS: origin and l the world's (f), the hit back in the view's frame for the screen
RayResult trace_reflection<let REGIONS : bool>(ReflectParams p, float3 pos, float3 origin, float3 l, float a,
                                               float spread, RegionFrame f)
{
    RayResult r;
    r.radiance = 0.0f;
    r.src = TAU_REFL_SRC_SKY;
    r.moving = false;
    r.t = TAU_REFL_MISS_T;
    TraceHit hit;
    if (!trace_closest(origin, l, TAU_REFL_RAY_MAX, TAU_RAY_MASK_OPAQUE, hit))
    {
        r.radiance = sky_radiance(l, spread + 2.0f * a) * globals.exposure;
        return r;
    }
    r.t = hit.t;
    // inside geometry
    if (!hit_from_outside(hit))
    {
        r.src = TAU_REFL_SRC_BACK;
        return r;
    }
    const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
    r.moving = (inst.flags & TAU_INSTANCE_MOVING) != 0u;
    const float3 hit_pos = origin + l * hit.t;
    float3 hit_ng = hit_geo_normal(hit);
    if (dot(hit_ng, l) > 0.0f) { hit_ng = -hit_ng; }

    r.src = TAU_REFL_SRC_SCREEN;
    if ((p.flags & TAU_REFL_NO_SCREEN) != 0u || p.prev_color == TAU_BINDLESS_NONE ||
        !screen_reuse<REGIONS>(p.depth, p.normal, p.motion, p.prev_color, 0u, false,
                               REGIONS ? f.view_point(hit_pos) : hit_pos, REGIONS ? f.view_dir(hit_ng) : hit_ng,
                               REGIONS ? f.region : 0u, r.radiance))
    {
        const float footprint = length(pos - globals.camera_pos.xyz) * spread + hit.t * (spread + 2.0f * a);
        if ((p.flags & TAU_REFL_NO_CACHE) == 0u && globals.gi != 0)
        {
            GiData* gi = gi_data();
            float3 c;
            uint slot;
            if (footprint > cache_key(gi, hit_pos, hit_ng).cell_size && cache_lookup(gi, hit_pos, hit_ng, c, slot))
            {
                r.radiance = c * (globals.exposure / gi_world_exposure(gi));
                r.src = TAU_REFL_SRC_CACHE;
                return r;
            }
        }
        // a region's hit through its own grids
        const LightRefs lights = REGIONS ? region_lights(p.lights, f.region) : p.lights;
        const DecalRefs decals = REGIONS ? region_decals(p.decals, f.region) : p.decals;
        r.radiance =
            shade_reflection_hit<VIS_FILTER>(hit, l, footprint, lights, p.shadowed_lights, decals, globals.exposure) *
            globals.exposure;
        r.src = TAU_REFL_SRC_SHADED;
    }
    return r;
}

void write_ray(ReflectParams p, uint2 q, float3 radiance, uint src, bool moving, float3 dir, float t)
{
    getStorageImage(p.ray_a)[q] = float4(radiance, float(src * 2u + (moving ? 1u : 0u)));
    getStorageImage(p.ray_b)[q] = float4(dir, t);
}

void reflect_trace<let MODE : int, let REGIONS : bool>(uint3 tid)
{
    const ReflectParams p = getBufferAs<ReflectParams>(pc.object_buffer)[0];
    const uint2 rsize = (globals.render_size + p.scale - 1u) / p.scale;
    if (any(tid.xy >= rsize)) { return; }
    const int2 px = ray_pixel(p, tid.xy);
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    const float roughness = getStorageImage(p.material)[px].r;
    if (depth <= 0.0f || roughness >= p.rough_max)
    {
        // no ray (the temporal still reads the moving bit)
        write_ray(p, tid.xy, 0.0f, TAU_REFL_SRC_SKY, false, 0.0f, -1.0f);
        return;
    }
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = world_pos(uv, depth);
    const float3 v = normalize(globals.camera_pos.xyz - pos);
    const float4 nrm = getStorageImage(p.normal)[px];
    const float3 ng = oct_decode(nrm.zw);
    const float3 n = facing_normal(oct_decode(nrm.xy), ng, v);

    const float a = lobe_alpha(roughness);
    const float2 u = screen_noise(tid.xy, NOISE_REFLECT);
    float3 tb, bb;
    make_basis(n, tb, bb);
    const float3 h = sample_ggx_vndf(float3(dot(v, tb), dot(v, bb), dot(v, n)), a, u);
    float3 l = reflect(-v, tb * h.x + bb * h.y + n * h.z);
    // above the geometric surface
    if (dot(l, ng) <= 0.0f) { l = reflect(l, ng); }

    const float3 origin = offset_ray_origin(pos, ng, drawn_lod(p.clusters, getStorageImageUint(p.vis)[px]));
    // the pixel's cone (at ray resolution) plus the lobe's spread: radians, and metres at the hit
    const float spread = globals.pixel_spread * float(p.scale);

    // the march first: a hit away from the screen's edges needs no ray
    float conf = 0.0f;
    RayResult ssr;
    ssr.radiance = 0.0f;
    ssr.src = TAU_REFL_SRC_SSR;
    ssr.moving = false;
    ssr.t = TAU_REFL_MISS_T;
    if (MODE != TAU_REFL_MODE_RAYS && p.prev_color != TAU_BINDLESS_NONE)
    {
        int2 hit_px;
        float3 hit_pos;
        conf = ssr_march(p, origin, l, hit_px, hit_pos);
        // another region's pixel shows another world
        if (REGIONS && conf > 0.0f && pixel_region(uint2(hit_px)) != pixel_region(uint2(px))) { conf = 0.0f; }
        if (conf > 0.0f)
        {
            if (ssr_radiance(p, hit_px, hit_pos, ssr.radiance, ssr.moving)) { ssr.t = length(hit_pos - pos); }
            else { conf = 0.0f; }
        }
    }
    RayResult r;
    if (MODE != TAU_REFL_MODE_RAYS && conf >= 1.0f) { r = ssr; }
    else if (MODE == TAU_REFL_MODE_SSR)
    {
        // the specular ambient the lighting shows without reflections, under the fading hit
        float3 diffuse, env;
        if (REGIONS)
        {
            const RegionFrame f = region_frame(uint2(px));
            ambient_light<true>(p.ambient, p.depth, px, f.point(pos), ng, f.dir(n), f.dir(v), roughness, f.region,
                                diffuse, env);
        }
        else { ambient_light<false>(p.ambient, p.depth, px, pos, ng, n, v, roughness, 0u, diffuse, env); }
        r.radiance = lerp(env * globals.exposure, ssr.radiance, conf);
        // mostly the hit: its distance and motion
        const bool found = conf > 0.5f;
        r.src = found ? TAU_REFL_SRC_SSR : TAU_REFL_SRC_ENV;
        r.moving = found && ssr.moving;
        r.t = found ? ssr.t : TAU_REFL_MISS_T;
    }
    else
    {
        RegionFrame f;
        if (REGIONS) { f = region_frame(uint2(px)); }
        r = trace_reflection<REGIONS>(p, pos, REGIONS ? f.point(origin) : origin, REGIONS ? f.dir(l) : l, a, spread, f);
        // hybrid: the ray under the fading hit
        if (MODE == TAU_REFL_MODE_HYBRID && conf > 0.0f)
        {
            r.radiance = lerp(r.radiance, ssr.radiance, conf);
            if (conf > 0.5f)
            {
                r.src = TAU_REFL_SRC_SSR;
                r.moving = ssr.moving;
                r.t = ssr.t;
            }
        }
    }
    if (!all(isfinite(r.radiance))) { r.radiance = 0.0f; }
    write_ray(p, tid.xy, r.radiance, r.src, r.moving, l, r.t);
}

[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_trace<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{ reflect_trace<TAU_REFL_MODE_RAYS, REGIONS>(tid); }

[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_trace_ssr<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{ reflect_trace<TAU_REFL_MODE_SSR, REGIONS>(tid); }

[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_trace_hybrid<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{ reflect_trace<TAU_REFL_MODE_HYBRID, REGIONS>(tid); }

// switch: REGIONS the view has regions (regions.h): rays of the pixel's region only
[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_resolve<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const ReflectParams p = getBufferAs<ReflectParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    const int2 px = int2(tid.xy);
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    const float roughness = getStorageImage(p.material)[px].r;
    if (depth <= 0.0f || roughness >= p.rough_max)
    {
        getStorageImage(p.resolved)[px] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        return;
    }
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = world_pos(uv, depth);
    const float3 v = normalize(globals.camera_pos.xyz - pos);
    const float4 nrm = getStorageImage(p.normal)[px];
    const float3 n = facing_normal(oct_decode(nrm.xy), oct_decode(nrm.zw), v);
    const float dist = length(pos - globals.camera_pos.xyz);
    const uint2 rsize = (globals.render_size + p.scale - 1u) / p.scale;
    // on a curved mirror the neighbouring rays leave from normals about one ray spacing's turn apart: a lobe narrower
    // than that picks whichever ray matches best, another each frame (flicker on spheres); widened to it, the resolve
    // interpolates between them
    const int2 last = int2(globals.render_size) - 1;
    const float3 nx = oct_decode(getStorageImage(p.normal)[min(px + int2(p.scale, 0), last)].xy);
    const float3 ny = oct_decode(getStorageImage(p.normal)[min(px + int2(0, p.scale), last)].xy);
    const float turn = max(length(nx - n), length(ny - n));
    const float a = max(2.0f * lobe_alpha(roughness), min(turn, 0.3f));
    const int2 c = int2(tid.xy / p.scale);
    // 3x3 rays around the pixel's block, 5x5 above half the threshold (a wider lobe reuses more)
    const int r = (p.flags & TAU_REFL_RESOLVE) == 0u ? 0 : (roughness > 0.5f * p.rough_max ? 2 : 1);
    const uint region = REGIONS ? pixel_region(tid.xy) : 0u;

    float3 sum = 0.0f;
    float sum_t = 0.0f, wsum = 0.0f;
    for (int y = -r; y <= r; ++y)
    {
        for (int x = -r; x <= r; ++x)
        {
            const int2 q = c + int2(x, y);
            if (any(q < 0) || any(q >= int2(rsize))) { continue; }
            const float4 rb = getStorageImage(p.ray_b)[q];
            if (rb.w < 0.0f) { continue; }
            const int2 qp = ray_pixel(p, uint2(q));
            if (REGIONS && pixel_region(uint2(qp)) != region) { continue; }
            const float qd = getTexture(p.depth).Load(int3(qp, 0)).r;
            const float3 qn = oct_decode(getStorageImage(p.normal)[qp].xy);
            const float3 qpos = world_pos((float2(qp) + 0.5f) * globals.inv_render_size, qd);
            // the same surface: on the pixel's tangent plane (within ~2 pixels of depth), facing the same way
            const float plane =
                abs(dot(qpos - pos, n)) / max(dist * globals.pixel_spread * float(p.scale) * 2.0f, 1e-4f);
            const float we = saturate(1.0f - plane) * pow(saturate(dot(n, qn)), 32.0f);
            if (we <= 0.0f) { continue; }
            // that ray's hit seen from here (a miss: its direction), weighted by its fit to this pixel's lobe. Not
            // lobe / pdf: with a lobe this narrow the pdfs span orders of magnitude and one ray of a few takes all
            // the weight, another each frame; the doubled lobe only tests the fit, the rays already follow it
            const float3 l = rb.w >= TAU_REFL_MISS_T ? rb.xyz : normalize(qpos + rb.xyz * rb.w - pos);
            // the specular lobe without Fresnel (the env BRDF applies it)
            const float w = we * (specular_lobe(n, v, l, a) + 1e-12f);
            sum += getStorageImage(p.ray_a)[q].rgb * w;
            sum_t += min(rb.w, TAU_REFL_MISS_T) * w;
            wsum += w;
        }
    }
    getStorageImage(p.resolved)[px] = wsum > 0.0f ? float4(sum / wsum, sum_t / wsum) : float4(0.0f, 0.0f, 0.0f, -1.0f);
}

// last frame's reflections; a texel without one (rough there, nothing drawn) is not read
struct ReflectionHistory : IHistoryRead
{
    RWTexture2D<float4> hist;
    float4 hs;
    float hw;

    [mutating]
    void add(int2 q, float w)
    {
        const float4 hq = hist[q];
        if (hq.a <= 0.0f) { return; }
        hs += hq * w;
        hw += w;
    }
}

// last frame's reflections at pixel px (surface pos, towards the viewer v) whose reflection lies t behind it. A still
// surface: the reflected point V (the surface pushed back along the view ray by t) where last frame's camera C saw it,
// expecting the mirror plane's depth there: depth(V) / s, the plane at s = dot(pos - C, ng) / dot(V - C, ng) of the way
// from C to V; C behind the plane (s outside (0, 1]) or V behind C: none. A moving surface (its motion disagrees with
// the camera's reprojection: moving) follows its motion at its own depth, at the GI's mover tolerance (none where it
// was behind C). A still camera reads its own pixel (history_pixel: resampling at the jitter offset blurred a chrome
// sphere rough). Texels on this surface only: depth, the shading normal within ~25 deg; REGIONS: the pixel's region
ReflectionHistory reflect_history<let REGIONS : bool>(ReflectParams p, int2 px, float2 uv, float3 pos, float3 v,
                                                      float t, out bool moving)
{
    ReflectionHistory r = { getStorageImage(p.hist_in), 0.0f, 0.0f };
    const float4 nrm = getStorageImage(p.normal)[px];
    const float2 motion = getStorageImage(p.motion)[px].xy;
    // where the surface was had only the camera moved, and where it was
    const float4 sclip = mul(globals.prev_view_proj, float4(pos, 1.0f));
    moving = sclip.w <= 1e-4f || any(abs(history_uv(sclip) - (uv + motion)) * float2(globals.render_size) > 0.5f);
    float2 pp = history_pixel(uv, motion);
    float expect = sclip.z / sclip.w;
    float tol = 0.1f;
    if (moving)
    {
        if (sclip.w <= 1e-4f) { return r; }
    }
    else
    {
        const float4 vclip = mul(globals.prev_view_proj, float4(pos - v * t, 1.0f));
        // camera-relative
        const float3 rel = pos - globals.camera_pos.xyz;
        const float3 c = globals.prev_camera_rel;
        const float3 ng = oct_decode(nrm.zw);
        const float s = dot(rel - c, ng) / dot(rel - v * t - c, ng);
        if (vclip.w <= 1e-4f || !(s > 0.0f && s <= 1.0f)) { return r; }
        pp = history_uv(vclip) * float2(globals.render_size) - 0.5f;
        expect = vclip.z / vclip.w / s;
        tol = 0.03f;
    }
    const GBufferGuide<true> guide = { getTexture(p.prev_depth), getStorageImage(p.prev_normal), expect, tol,
                                       oct_decode(nrm.xy), 0.9f };
    if (REGIONS)
    {
        history_fetch(region_guide(guide, pixel_region(uint2(px)), 1u, uint2(0u)), r, pp, int2(globals.render_size));
    }
    else { history_fetch(guide, r, pp, int2(globals.render_size)); }
    return r;
}

// switch: REGIONS the view has regions: the history of the pixel's region only
[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_temporal<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const ReflectParams p = getBufferAs<ReflectParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    const int2 px = int2(tid.xy);
    RWTexture2D<float4> resolved = getStorageImage(p.resolved);
    RWTexture2D<float4> out = getStorageImage(p.hist_out);
    const float4 cur = resolved[px];
    if (cur.a < 0.0f)
    {
        out[px] = 0.0f;
        return;
    }
    if ((p.flags & TAU_REFL_TEMPORAL) == 0u || p.hist_in == TAU_BINDLESS_NONE)
    {
        out[px] = float4(cur.rgb, 1.0f);
        return;
    }
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = world_pos(uv, depth);
    const float3 v = normalize(globals.camera_pos.xyz - pos);
    bool surf_mv;
    const ReflectionHistory r = reflect_history<REGIONS>(p, px, uv, pos, v, cur.a, surf_mv);
    // it or a moving object in the reflection keeps a few frames
    const bool hit_mv = (uint(getStorageImage(p.ray_a)[int2(tid.xy / p.scale)].a + 0.5f) & 1u) != 0u;
    const float n_cap = surf_mv || hit_mv ? min(p.n_max, TAU_REFL_DYN_FRAMES) : p.n_max;
    float4 o = float4(cur.rgb, 1.0f);
    if (r.hw > 1e-3f)
    {
        // this frame's 5x5 (valid texels): mean +- 3 sigma (variance clipping)
        const int2 last = int2(globals.render_size) - 1;
        float3 m1 = 0.0f, m2 = 0.0f;
        float cnt = 0.0f;
        for (int y = -2; y <= 2; ++y)
        {
            for (int x = -2; x <= 2; ++x)
            {
                const float4 q = resolved[clamp(px + int2(x, y), int2(0), last)];
                if (q.a < 0.0f) { continue; }
                m1 += q.rgb;
                m2 += q.rgb * q.rgb;
                cnt += 1.0f;
            }
        }
        m1 /= cnt;
        const float3 sigma = sqrt(max(m2 / cnt - m1 * m1, 0.0f));
        const float3 lo = m1 - 3.0f * sigma, hi = m1 + 3.0f * sigma;
        const float4 hs = r.hs / r.hw;
        // last frame's exposure into this one's
        const float3 prev = hs.rgb * history_scale();
        const float cnt_n = min(hs.a + 1.0f, n_cap);
        const float4 blended = float4(lerp(clamp(prev, lo, hi), cur.rgb, 1.0f / cnt_n), cnt_n);
        // one bad texel never spreads through the history
        if (all(isfinite(blended))) { o = blended; }
    }
    // rounded stochastically: the history's small blends survive the half floats
    o.rgb = round_half_stochastic(o.rgb, noise_bytes(store_noise(uint3(uint2(px), 0u), NOISE_ROUND_REFLECT).x).xyz);
    out[px] = o;
}

// Reflections: the reflected radiance (pre-exposed), black without it; Reflection source: the ray of the pixel's
// block as display colours (sky blue, screen green, cache yellow, shaded white, SSR cyan, SSR's fallback magenta, back
// face red, no ray black); Reflection history check: the temporal's history by its own test (history_check_color),
// black without a reflection
[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_view(uint3 tid: SV_DispatchThreadID)
{
    const ReflectParams p = getBufferAs<ReflectParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    const int2 px = int2(tid.xy);
    float3 c = 0.0f;
    if (p.view == TAU_DEBUG_VIEW_REFLECTIONS)
    {
        const float4 h = getStorageImage(p.hist_out)[px];
        if (h.a > 0.0f) { c = h.rgb; }
    }
    else if (p.view == TAU_DEBUG_VIEW_REFLECTION_HISTORY)
    {
        const float t = getStorageImage(p.resolved)[px].a;
        const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
        if (t >= 0.0f && depth > 0.0f)
        {
            const bool has_history = (p.flags & TAU_REFL_TEMPORAL) != 0u && p.hist_in != TAU_BINDLESS_NONE;
            float hw = 0.0f;
            if (has_history)
            {
                const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
                const float3 pos = world_pos(uv, depth);
                bool moving;
                hw = reflect_history<false>(p, px, uv, pos, normalize(globals.camera_pos.xyz - pos), t, moving).hw;
            }
            c = srgb_to_linear(history_check_color(has_history, hw));
        }
    }
    else
    {
        const uint2 q = min(tid.xy / p.scale, (globals.render_size + p.scale - 1u) / p.scale - 1u);
        if (getStorageImage(p.ray_b)[q].w >= 0.0f)
        {
            const uint src = uint(getStorageImage(p.ray_a)[q].a + 0.5f) >> 1u;
            c = src == TAU_REFL_SRC_SKY      ? float3(0.2f, 0.4f, 1.0f)
                : src == TAU_REFL_SRC_SCREEN ? float3(0.1f, 0.9f, 0.1f)
                : src == TAU_REFL_SRC_CACHE  ? float3(1.0f, 0.9f, 0.1f)
                : src == TAU_REFL_SRC_SHADED ? float3(0.9f, 0.9f, 0.9f)
                : src == TAU_REFL_SRC_SSR    ? float3(0.1f, 0.9f, 0.9f)
                : src == TAU_REFL_SRC_ENV    ? float3(0.9f, 0.2f, 0.9f)
                                             : float3(1.0f, 0.1f, 0.1f);
        }
    }
    getStorageImage(p.out)[px] = float4(c, 1.0f);
}
