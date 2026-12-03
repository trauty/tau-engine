// reflections (reflections.h) below the roughness threshold; rougher surfaces keep the specular ambient.
// 1. cs_reflect_trace, 1 / scale res: one GGX visible-normal ray per block, from a pixel that cycles through the block.
//    Its radiance: last frame's lit image where the hit is the visible surface there; else the radiance cache where
//    the ray's footprint is wider than a cache cell anyway; else the hit shaded (tau_reflection_hit.slang); the sky
//    for a miss, black for a back face. The SSR variants march the ray through the closest-depth pyramid first and
//    take last frame's lit image at a hit; where the march finds nothing the SSR variant takes the specular ambient,
//    the hybrid one traces the ray (each under a hit fading out towards the screen's edges).
// 2. cs_reflect_resolve, full res: the rays around the pixel, each hit seen from it and weighted by how well it fits
//    the pixel's lobe (widened on curved mirrors): a flat mirror averages its neighbours, a sphere interpolates
// 3. cs_reflect_temporal: reprojects the reflected point (the surface pushed back along the view ray by the hit
//    distance), clipped to this frame's 5x5 range, over a short history.
// The result is the BRDF-weighted mean reflected radiance, pre-exposed: the lighting takes it x the env BRDF
import tau_classes;
import tau_gbuffer;
import tau_gi_screen;
import tau_globals;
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

#include "tau/rhi/shader_shared.h"

static const float PI = 3.14159265358979f;

// the specular lobe D x Vis x cos, no Fresnel (the env BRDF applies it): the resolve's weight
float spec_lobe(float3 n, float3 v, float3 l, float a)
{
    const float nl = dot(n, l);
    if (nl <= 0.0f) { return 0.0f; }
    const float nv = max(dot(n, v), 1e-4f);
    const float nh = saturate(dot(n, normalize(v + l)));
    const float a2 = a * a;
    const float dd = nh * nh * (a2 - 1.0f) + 1.0f;
    const float d = a2 / (PI * dd * dd);
    const float gv = nl * sqrt(nv * nv * (1.0f - a2) + a2);
    const float gl = nv * sqrt(nl * nl * (1.0f - a2) + a2);
    return d * 0.5f / max(gv + gl, 1e-5f) * nl;
}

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

float3 world_pos(float2 uv, float depth)
{
    const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, depth, 1.0f));
    return globals.camera_pos.xyz + w.xyz / w.w;
}

// the shading normal turned towards the viewer where it faces away
float3 facing_normal(float3 n, float3 ng, float3 v)
{
    const float nv = dot(n, v);
    return nv < 1e-3f ? normalize(n + ng * (1e-3f - nv)) : n;
}

// the hit is the visible surface at its pixel (depth within 2 %, within ~3 pixels of it, the geometric normals
// agree): last frame's lit image there, through the motion vectors, in this frame's exposure. A mirror shows it
// directly: not the floor just in front of a hidden contact
bool screen_lookup(ReflectParams p, float3 hit_pos, float3 hit_ng, out float3 radiance)
{
    radiance = 0.0f;
    const float4 clip = mul(globals.view_proj, float4(hit_pos, 1.0f));
    if (clip.w <= 1e-4f) { return false; }
    const float3 ndc = clip.xyz / clip.w;
    const float2 uv = ndc.xy * 0.5f + 0.5f;
    if (any(uv <= 0.0f) || any(uv >= 1.0f)) { return false; }
    const int2 px = int2(uv * float2(globals.render_size));
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    if (depth <= 0.0f || abs(depth - ndc.z) > 0.02f * ndc.z) { return false; }
    const float3 vis_pos = world_pos((float2(px) + 0.5f) * globals.inv_render_size, depth);
    if (length(vis_pos - hit_pos) > 3.0f * p.pixel_spread * clip.w + 0.01f) { return false; }
    if (dot(oct_decode(getStorageImage(p.normal)[px].zw), hit_ng) < 0.9f) { return false; }
    const float2 prev_uv = uv + getStorageImage(p.motion)[px].xy;
    if (any(prev_uv <= 0.0f) || any(prev_uv >= 1.0f)) { return false; }
    const float4 c = getTexture(p.prev_color).Load(int3(int2(prev_uv * float2(globals.render_size)), 0));
    radiance = c.rgb * (globals.exposure / max(globals.prev_exposure, 1e-30f));
    return all(c == c);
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
    radiance = 0.0f;
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float2 prev_uv = uv + getStorageImage(p.motion)[px].xy;
    const float4 pclip = mul(globals.prev_view_proj, float4(hit_pos, 1.0f));
    const float2 cam_uv =
        pclip.xy / pclip.w * 0.5f + 0.5f - (globals.prev_jitter - globals.jitter) * globals.inv_render_size;
    moving = pclip.w <= 1e-4f || any(abs(cam_uv - prev_uv) * float2(globals.render_size) > 0.5f);
    if (any(prev_uv <= 0.0f) || any(prev_uv >= 1.0f)) { return false; }
    const float4 c = getTexture(p.prev_color).Load(int3(int2(prev_uv * float2(globals.render_size)), 0));
    radiance = c.rgb * (globals.exposure / max(globals.prev_exposure, 1e-30f));
    return all(c == c);
}

struct RayResult
{
    float3 radiance; // pre-exposed
    uint src;        // TAU_REFL_SRC_*
    bool moving;
    float t; // TAU_REFL_MISS_T: the sky
};

// the ray traced: last frame's lit image, the radiance cache or the hit shaded; the sky for a miss, black inside
RayResult trace_reflection(ReflectParams p, float3 pos, float3 origin, float3 l, float a, float spread)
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
    if (!hit.front_face)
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
    if ((p.flags & TAU_REFL_NO_SCREEN) != 0u || p.prev_color == 0u || !screen_lookup(p, hit_pos, hit_ng, r.radiance))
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
        r.radiance = shade_reflection_hit(hit, l, footprint, p.lights, p.shadowed_lights, p.decals, globals.exposure) *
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

void reflect_trace<let MODE : int>(uint3 tid)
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
    const float spread = p.pixel_spread * float(p.scale);

    // the march first: a hit away from the screen's edges needs no ray
    float conf = 0.0f;
    RayResult ssr;
    ssr.radiance = 0.0f;
    ssr.src = TAU_REFL_SRC_SSR;
    ssr.moving = false;
    ssr.t = TAU_REFL_MISS_T;
    if (MODE != TAU_REFL_MODE_RAYS && p.prev_color != 0u)
    {
        int2 hit_px;
        float3 hit_pos;
        conf = ssr_march(p, origin, l, hit_px, hit_pos);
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
        ambient_light(p.ambient, p.depth, px, pos, ng, n, v, roughness, diffuse, env);
        r.radiance = lerp(env * globals.exposure, ssr.radiance, conf);
        // mostly the hit: its distance and motion
        const bool found = conf > 0.5f;
        r.src = found ? TAU_REFL_SRC_SSR : TAU_REFL_SRC_ENV;
        r.moving = found && ssr.moving;
        r.t = found ? ssr.t : TAU_REFL_MISS_T;
    }
    else
    {
        r = trace_reflection(p, pos, origin, l, a, spread);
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
void cs_reflect_trace(uint3 tid: SV_DispatchThreadID) { reflect_trace<TAU_REFL_MODE_RAYS>(tid); }

[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_trace_ssr(uint3 tid: SV_DispatchThreadID) { reflect_trace<TAU_REFL_MODE_SSR>(tid); }

[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_trace_hybrid(uint3 tid: SV_DispatchThreadID) { reflect_trace<TAU_REFL_MODE_HYBRID>(tid); }

[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_resolve(uint3 tid: SV_DispatchThreadID)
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
            const float qd = getTexture(p.depth).Load(int3(qp, 0)).r;
            const float3 qn = oct_decode(getStorageImage(p.normal)[qp].xy);
            const float3 qpos = world_pos((float2(qp) + 0.5f) * globals.inv_render_size, qd);
            // the same surface: on the pixel's tangent plane (within ~2 pixels of depth), facing the same way
            const float plane = abs(dot(qpos - pos, n)) / max(dist * p.pixel_spread * float(p.scale) * 2.0f, 1e-4f);
            const float we = saturate(1.0f - plane) * pow(saturate(dot(n, qn)), 32.0f);
            if (we <= 0.0f) { continue; }
            // that ray's hit seen from here (a miss: its direction), weighted by its fit to this pixel's lobe. Not
            // lobe / pdf: with a lobe this narrow the pdfs span orders of magnitude and one ray of a few takes all
            // the weight, another each frame; the doubled lobe only tests the fit, the rays already follow it
            const float3 l = rb.w >= TAU_REFL_MISS_T ? rb.xyz : normalize(qpos + rb.xyz * rb.w - pos);
            const float w = we * (spec_lobe(n, v, l, a) + 1e-12f);
            sum += getStorageImage(p.ray_a)[q].rgb * w;
            sum_t += min(rb.w, TAU_REFL_MISS_T) * w;
            wsum += w;
        }
    }
    getStorageImage(p.resolved)[px] = wsum > 0.0f ? float4(sum / wsum, sum_t / wsum) : float4(0.0f, 0.0f, 0.0f, -1.0f);
}

[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_temporal(uint3 tid: SV_DispatchThreadID)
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
    if ((p.flags & TAU_REFL_TEMPORAL) == 0u || p.hist_in == 0u)
    {
        out[px] = float4(cur.rgb, 1.0f);
        return;
    }
    // this frame's 5x5 (valid texels): mean +- 3 sigma (variance clipping)
    const int2 last = int2(globals.render_size) - 1;
    float3 m1 = 0.0f, m2 = 0.0f;
    float cnt = 0.0f;
    for (int y = -2; y <= 2; ++y)
    {
        for (int x = -2; x <= 2; ++x)
        {
            const float4 r = resolved[clamp(px + int2(x, y), int2(0), last)];
            if (r.a < 0.0f) { continue; }
            m1 += r.rgb;
            m2 += r.rgb * r.rgb;
            cnt += 1.0f;
        }
    }
    m1 /= cnt;
    const float3 sigma = sqrt(max(m2 / cnt - m1 * m1, 0.0f));
    const float3 lo = m1 - 3.0f * sigma, hi = m1 + 3.0f * sigma;

    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = world_pos(uv, depth);
    const float3 v = normalize(globals.camera_pos.xyz - pos);
    const float3 n = oct_decode(getStorageImage(p.normal)[px].xy);
    // the reflected point as the mirror shows it: behind the surface along the view ray. A moving surface follows its
    // motion instead, and it or a moving object in the reflection keeps a few frames. Jitter-free: last frame's
    // jittered texels at the same pixel supersample it, as TAA does (resampling at the jitter offset blurs a little
    // each frame, a few pixels over the history: a chrome sphere looked rough)
    const float2 jd = (globals.prev_jitter - globals.jitter) * globals.inv_render_size;
    const float4 sclip = mul(globals.prev_view_proj, float4(pos, 1.0f));
    // where the surface was had only the camera moved, and where it was
    const float2 s_uv = sclip.xy / sclip.w * 0.5f + 0.5f - jd;
    const float2 m_uv = uv + getStorageImage(p.motion)[px].xy;
    const bool surf_mv = sclip.w <= 1e-4f || any(abs(s_uv - m_uv) * float2(globals.render_size) > 0.5f);
    const bool hit_mv = (uint(getStorageImage(p.ray_a)[int2(tid.xy / p.scale)].a + 0.5f) & 1u) != 0u;
    const float n_cap = surf_mv || hit_mv ? min(p.n_max, TAU_REFL_DYN_FRAMES) : p.n_max;
    const float3 virt = pos - v * cur.a;
    const float4 pclip = mul(globals.prev_view_proj, float4(virt, 1.0f));
    float4 o = float4(cur.rgb, 1.0f);
    if (surf_mv || pclip.w > 1e-4f)
    {
        const float2 pp = (surf_mv ? m_uv : pclip.xy / pclip.w * 0.5f + 0.5f - jd) * float2(globals.render_size) - 0.5f;
        const int2 p0 = int2(floor(pp));
        const float2 fr = pp - float2(p0);
        float4 hs = 0.0f;
        float hw = 0.0f;
        for (uint i = 0; i < 4; ++i)
        {
            const int2 q = p0 + int2(i & 1u, i >> 1u);
            if (any(q < 0) || any(q > last)) { continue; }
            const float pd = getTexture(p.prev_depth).Load(int3(q, 0)).r;
            const float3 pn = oct_decode(getStorageImage(p.prev_normal)[q].xy);
            const float4 hq = getStorageImage(p.hist_in)[q];
            if (pd <= 0.0f || dot(pn, n) < 0.9f || hq.a <= 0.0f) { continue; }
            const float w = bilinear_weight(i, fr);
            hs += hq * w;
            hw += w;
        }
        if (hw > 1e-3f)
        {
            hs /= hw;
            // last frame's exposure into this one's
            const float3 prev = hs.rgb * (globals.exposure / max(globals.prev_exposure, 1e-30f));
            const float cnt_n = min(hs.a + 1.0f, n_cap);
            const float4 blended = float4(lerp(clamp(prev, lo, hi), cur.rgb, 1.0f / cnt_n), cnt_n);
            // one bad texel never spreads through the history
            if (all(isfinite(blended))) { o = blended; }
        }
    }
    out[px] = o;
}

// Reflections: the reflected radiance (pre-exposed), black without it; Reflection source: the ray of the pixel's
// block as display colours (sky blue, screen green, cache yellow, shaded white, SSR cyan, SSR's fallback magenta, back
// face red, no ray black)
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
