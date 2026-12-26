// the reflections' rays (reflect_trace.slang) into an image: cs_reflect_spread, a wide lobe's rays mixed over what it
// covers, then cs_reflect_resolve, full res: the rays around the pixel as far as its lobe blurs, then a short history
// at the reflected point (the surface pushed back along the view ray by the hit distance), clipped to the rays around
// where it moved. The rays follow the lobe: weighing them by it again would narrow it. A sharp mirror's pixel counts
// its own ray, every scale^2 frames, and its neighbours' little.
// The result is the BRDF-weighted mean reflected radiance, pre-exposed: the lighting takes it x the env BRDF
import tau_color;
import tau_gbuffer;
import tau_globals;
import tau_history;
import tau_lists;
import tau_noise;
import tau_probes;
import tau_reflect_rays;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(ReflectParams, params);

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

// from a point (its last frame's clip position) to the surface last frame's texel at uv shows, device depth d
float3 prev_offset(float4 clip, float2 uv, float d)
{
    const float4x4 m = globals.prev_view_proj;
    const float w = globals.projection[2][3] / d;
    const float2 ndc = (uv + (globals.prev_jitter - globals.jitter) * globals.inv_render_size) * 2.0f - 1.0f;
    const float3 b = float3(ndc * w, w) - clip.xyw;
    const float3 x = m[0].xyz, y = m[1].xyz, z = m[3].xyz;
    const float3 yz = cross(y, z);
    return (yz * b.x + cross(z, x) * b.y + cross(x, y) * b.z) / dot(x, yz);
}

// the pixel's object moved: its motion alone does not tell (towards the camera, turning), its reflection moves more
bool surface_moves(ReflectParams p, int2 px)
{
    const uint id = p.clusters != 0 ? getStorageImageUint(p.vis)[px] : TAU_VIS_NONE;
    if (id == TAU_VIS_NONE) { return false; }
    const uint instance = getBufferAs<uint2>(p.clusters)[id >> TAU_MESHLET_TRIANGLE_BITS].x;
    return (getBufferAs<Instance>(globals.instances)[instance].flags & TAU_INSTANCE_MOVING) != 0u;
}

// last frame's reflections at pixel px (surface pos, towards the viewer v) whose reflection lies t behind it: the
// reflected point V (the surface pushed back along the view ray by t) where last frame's camera C saw it, expecting the
// mirror plane's depth there: depth(V) / s, the plane at s = dot(pos - C, ng) / dot(V - C, ng) of the way from C to V;
// C behind the plane (s outside (0, 1]) or V behind C: none. moved: how far the reflected point came since then.
// moving: the mirror did, V is mirrored in the plane its pixel showed last frame. on_surface: what the surface itself
// showed, by its motion at its own depth, at the GI's mover tolerance. nrm, motion: the pixel's. A still camera reads
// its own pixel (history_pixel: resampling at the jitter offset blurred a chrome sphere rough). Texels on this surface
// only: depth, the shading normal within ~25 deg; REGIONS: the pixel's region. shift: pixels from px to where it read
ReflectionHistory reflect_history<let REGIONS : bool>(ReflectParams p, int2 px, float2 uv, float3 pos, float3 v,
                                                      float4 nrm, float2 motion, float t, float3 moved,
                                                      bool on_surface, bool moving, out float2 shift)
{
    ReflectionHistory r = { getStorageImage(p.hist_in), 0.0f, 0.0f };
    const float4 sclip = mul(globals.prev_view_proj, float4(pos, 1.0f));
    float2 pp = history_pixel(uv, motion);
    shift = 0.0f;
    float expect = sclip.z / sclip.w;
    float tol = 0.1f;
    if (moving && sclip.w <= 1e-4f) { return r; }
    if (!on_surface)
    {
        // camera-relative: the mirror's point, its normal and the image's
        float3 rel = pos - globals.camera_pos.xyz;
        float3 ng = oct_decode(nrm.zw);
        float3 image = rel - v * t - moved;
        if (moving)
        {
            const int2 q = int2(clamp(floor(pp + 0.5f), 0.0f, float2(globals.render_size - 1u)));
            const float d = getTexture(p.prev_depth).Load(int3(q, 0)).r;
            if (d <= 0.0f) { return r; }
            const float3 ng0 = oct_decode(getStorageImage(p.prev_normal)[q].zw);
            if (dot(ng0, ng) < 0.8f) { return r; }
            // the reflected point, then its image in the mirror where that was
            const float3 at = image - ng * (2.0f * dot(image - rel, ng));
            rel += prev_offset(sclip, (float2(q) + 0.5f) * globals.inv_render_size, d);
            image = at - ng0 * (2.0f * dot(at - rel, ng0));
            ng = ng0;
        }
        const float4 vclip = mul(globals.prev_view_proj, float4(globals.camera_pos.xyz + image, 1.0f));
        const float3 c = globals.prev_camera_rel;
        const float s = dot(rel - c, ng) / dot(image - c, ng);
        if (vclip.w <= 1e-4f || !(s > 0.0f && s <= 1.0f)) { return r; }
        pp = history_uv(vclip) * float2(globals.render_size) - 0.5f;
        expect = vclip.z / vclip.w / s;
        tol = 0.03f;
    }
    shift = pp - float2(px);
    const GBufferGuide<true> guide = { getTexture(p.prev_depth), getStorageImage(p.prev_normal), expect, tol,
                                       oct_decode(nrm.xy), 0.9f };
    if (REGIONS)
    {
        history_fetch(region_guide(guide, pixel_region(uint2(px)), 1u, uint2(0u)), r, pp, int2(globals.render_size));
    }
    else { history_fetch(guide, r, pp, int2(globals.render_size)); }
    return r;
}

// the rays a resolve group reads: its blocks (8 / scale a side) and the reuse's border, 2 blocks (1 at full res).
// Small: shared memory limits how many groups run at once
static const uint RAYS_MAX = 100u;
// its pixel's view depth (0: no ray)
groupshared float gs_depth[RAYS_MAX];
// its pixel, x | y << 14 | a moving hit << 28
groupshared uint gs_pixel[RAYS_MAX];
// its shading normal, as the G-buffer's
groupshared uint gs_normal[RAYS_MAX];
// FP16: its radiance | the hit distance
groupshared uint2 gs_radiance[RAYS_MAX];
// some pixel of the group reflects
groupshared uint gs_any;

// how the surface at px (pos, shading normal n as stored) bends over a ray's spacing: turn, the most its normal turns,
// and its curvature (1 / m, convex > 0), from the neighbours on it
void surface_bend(ReflectParams p, int2 px, float3 pos, float3 n, float spacing, out float turn, out float curvature)
{
    turn = 0.0f;
    curvature = 0.0f;
    float count = 0.0f;
    const int step = int(p.scale);
    for (int i = 0; i < 2; ++i)
    {
        // towards the screen's middle
        const int2 dir = i == 0 ? int2(px.x * 2 < int(globals.render_size.x) ? step : -step, 0)
                                : int2(0, px.y * 2 < int(globals.render_size.y) ? step : -step);
        const int2 q = px + dir;
        const float qd = getTexture(p.depth).Load(int3(q, 0)).r;
        if (qd <= 0.0f) { continue; }
        const float3 d = world_pos((float2(q) + 0.5f) * globals.inv_render_size, qd) - pos;
        const float d2 = dot(d, d);
        // another surface behind an edge
        if (d2 > 64.0f * spacing * spacing) { continue; }
        const float3 dn = oct_decode(getStorageImage(p.normal)[q].xy) - n;
        turn = max(turn, length(dn));
        curvature += dot(dn, d) / max(d2, 1e-10f);
        count += 1.0f;
    }
    if (count > 0.0f) { curvature /= count; }
}

// how many pixels far (sigma) a lobe blurs what lies t behind a surface dist away: it is 2 alpha wide to each side, and
// from a pixel to the next the reflected direction turns by pixel_spread (dist + t) / t towards it and by twice the
// normal (bend)
float lobe_pixels(float alpha, float dist, float t, float bend)
{ return alpha * t / (globals.pixel_spread * (dist + t) + bend * t); }

// the plane through a pixel (uv, depth, geometric normal ng): heights over it x the view depth are linear across the
// screen
struct TangentPlane
{
    float at;     // the pixel's own
    float2 slope; // more of it a pixel further
    float height;
    float inv_tolerance;

    // how well what lies dp pixels away at view depth z fits on it
    float fit(float z, float2 dp) { return saturate(1.0f - abs(z * (at + dot(dp, slope)) - height) * inv_tolerance); }
};

// within ~2 rays' spacing; pixel_m: the pixel's size there (m)
TangentPlane tangent_plane(ReflectParams p, float2 uv, float depth, float3 ng, float pixel_m)
{
    const float inv_near = 1.0f / globals.projection[2][3];
    TangentPlane r;
    r.at = dot(world_rel(uv, 1.0f), ng) * inv_near;
    r.slope = float2(dot(world_rel(uv + float2(globals.inv_render_size.x, 0.0f), 1.0f), ng),
                     dot(world_rel(uv + float2(0.0f, globals.inv_render_size.y), 1.0f), ng)) *
                  inv_near - r.at;
    r.height = view_depth(depth) * r.at;
    r.inv_tolerance = 1.0f / (2.0f * pixel_m * float(p.scale));
    return r;
}

// from how many pixels of blur on (its sigma) the resolve's blocks are too few, and the most the taps go out to
static const float SPREAD_MIN = 4.0f;
static const float SPREAD_MAX = 48.0f;
static const uint SPREAD_TAPS = 12u;
// what a frame leaves of a still image's long history where the rays disagree with it
static const float STILL_DROP = 0.95f;
// limit_lone_ray's: at rest, and while turning or where nothing is known yet
static const float RAY_LIMIT = 32.0f;
static const float NEW_RAY_LIMIT = 4.0f;

// cur, a pixel's mean of its rays (sum / wsum), without most of the one that brings the most (top) where that is a lone
// one far brighter (x limit) than the others and what was here (known, a luminance): it would show as the square of
// pixels it reaches
float3 limit_lone_ray(float3 cur, float3 sum, float wsum, float3 top, float top_w, float top_lum, float known,
                      float limit)
{
    if (wsum <= top_w) { return cur; }
    const float around = luminance(sum - top) / (wsum - top_w) + known;
    return cur - top / wsum * (1.0f - min(1.0f, limit * around * top_w / max(top_lum, 1e-6f)));
}

// whether the lobe of a ray (a: ray_a's) may be wide enough, were its hit far away: those go through cs_reflect_spread
bool maybe_wide(float a) { return ray_alpha(a) > SPREAD_MIN * globals.pixel_spread; }

// a thread per ray, before the resolve: a wide lobe covers far more rays than the resolve's blocks around a pixel,
// which all its neighbours would share: a few taps spread over it, others for each texel and frame, so that what is
// left of the noise is fine enough for the resolve. The rest is not written: the resolve reads ray_a there
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_reflect_spread<let REGIONS : bool>(uint3 gid: SV_GroupID, uint gi: SV_GroupIndex)
{
    const ReflectParams p = params;
    uint2 block;
    if (!ray_entry(p, gid.xy, gi, block)) { return; }
    const float t = getStorageImage(p.ray_b)[block].w;
    if (t < 0.0f) { return; }
    const float4 own = getStorageImage(p.ray_a)[block];
    if (!maybe_wide(own.a)) { return; }
    const float alpha = ray_alpha(own.a);
    RWTexture2D<float4> out = getStorageImage(p.out);
    out[block] = own;
    const int2 px = ray_pixel(p, block);
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = world_pos(uv, depth);
    const float dist = length(pos - globals.camera_pos.xyz);
    // flat, it would be this wide at most
    if (lobe_pixels(alpha, dist, t, 0.0f) < SPREAD_MIN) { return; }
    const float4 nrm = getStorageImage(p.normal)[px];
    const float3 n = oct_decode(nrm.xy);
    const float3 ng = oct_decode(nrm.zw);
    const float3 v = (globals.camera_pos.xyz - pos) / dist;
    const float pixel_m = max(dist * globals.pixel_spread, 1e-5f);
    float turn, curvature;
    surface_bend(p, px, pos, n, pixel_m * float(p.scale) / max(dot(ng, v), 0.1f), turn, curvature);
    const float bend = 2.0f * turn / float(p.scale);
    const float sigma = min(lobe_pixels(alpha, dist, t, bend), SPREAD_MAX);
    if (sigma < SPREAD_MIN) { return; }

    const TangentPlane surface = tangent_plane(p, uv, depth, ng, pixel_m);
    const uint region = REGIONS ? pixel_region(uint2(px)) : 0u;

    const float2 turned = screen_noise_strided(block, NOISE_REFLECT_SPREAD);
    float3 sum = own.rgb;
    float wsum = 1.0f;
    for (uint i = 0u; i < SPREAD_TAPS; ++i)
    {
        // a gaussian half as wide as the lobe, out to twice its sigma: wider, a small light's glow would lose its shape
        const float far =
            0.5f * sigma * sqrt(-2.0f * log(1.0f - 0.8647f * (float(i) + turned.x) / float(SPREAD_TAPS)));
        const float angle = 2.3999632f * float(i) + 2.0f * PI * turned.y;
        const float2 to = float2(px) + 0.5f + far * float2(cos(angle), sin(angle));
        if (any(to < 0.0f) || any(to >= float2(globals.render_size))) { continue; }
        const uint2 q = uint2(to) / p.scale;
        const float qt = getStorageImage(p.ray_b)[q].w;
        if (qt < 0.0f) { continue; }
        const int2 qp = ray_pixel(p, q);
        if (REGIONS && pixel_region(uint2(qp)) != region) { continue; }
        const float2 dp = float2(qp - px);
        const float z = view_depth(getTexture(p.depth).Load(int3(qp, 0)).r);
        const float plane = surface.fit(z, dp);
        if (plane <= 0.0f) { continue; }
        // another roughness: another lobe's ray
        const float4 ray = getStorageImage(p.ray_a)[q];
        const float other = ray_alpha(ray.a) / alpha - 1.0f;
        // its hit nearer than this one's: a narrower blur there
        const float qs = max(lobe_pixels(alpha, dist, qt, bend), 0.6f);
        const float nearer = 0.5f * dot(dp, dp) * max(1.0f / (qs * qs) - 1.0f / (sigma * sigma), 0.0f);
        const float w = plane * exp(-nearer - 16.0f * other * other);
        sum += ray.rgb * w;
        wsum += w;
    }
    out[block] = float4(sum / wsum, own.a);
}

// switch: REGIONS the view has regions (regions.h): rays and history of the pixel's region only
[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_resolve<let REGIONS : bool>(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID,
                                            uint gi: SV_GroupIndex)
{
    const ReflectParams p = params;
    uint2 gid;
    if (!list_entry(p, LIST_TILES, list_group(group.xy), gid)) { return; }
    const uint2 tid = gid * TAU_REFL_GROUP + local.xy;
    if (gi == 0u) { gs_any = 0u; }
    GroupMemoryBarrierWithGroupSync();
    const int2 px = int2(tid.xy);
    float depth = 0.0f;
    float2 mat = float2(1.0f, 0.0f);
    if (all(tid.xy < globals.render_size))
    {
        depth = getTexture(p.depth).Load(int3(px, 0)).r;
        mat = getStorageImage(p.material)[px].rg;
    }
    const bool traced = depth > 0.0f && traced_weight(mat.x, mat.y) > 0.0f;
    if (traced) { InterlockedOr(gs_any, 1u); }
    GroupMemoryBarrierWithGroupSync();

    const uint2 rsize = ray_grid(p);
    const int border = p.scale > 1u ? 2 : 1;
    const int2 q0 = int2(gid.xy * TAU_REFL_GROUP / p.scale) - border;
    const uint side = TAU_REFL_GROUP / p.scale + 2u * uint(border);
    const uint region = REGIONS ? pixel_region(min(tid.xy, globals.render_size - 1u)) : 0u;
    if (gs_any != 0u)
    {
        for (uint i = gi; i < side * side; i += TAU_REFL_GROUP * TAU_REFL_GROUP)
        {
            const int2 q = q0 + int2(i % side, i / side);
            gs_depth[i] = 0.0f;
            if (any(q < 0) || any(q >= int2(rsize))) { continue; }
            const float t = getStorageImage(p.ray_b)[q].w;
            if (t < 0.0f) { continue; }
            const int2 qp = ray_pixel(p, uint2(q));
            float4 ra = getStorageImage(p.ray_a)[q];
            if (p.out != TAU_BINDLESS_NONE && maybe_wide(ra.a)) { ra = getStorageImage(p.out)[q]; }
            gs_depth[i] = view_depth(getTexture(p.depth).Load(int3(qp, 0)).r);
            gs_pixel[i] = uint(qp.x) | (uint(qp.y) << 14u) | ((uint(ra.a + 0.5f) & 1u) << 28u);
            gs_normal[i] = packSnorm2x16(getStorageImage(p.normal)[qp].xy);
            gs_radiance[i] = uint2(packHalf2x16(ra.rg), packHalf2x16(float2(ra.b, t)));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (any(tid.xy >= globals.render_size)) { return; }
    RWTexture2D<float4> out = getStorageImage(p.hist_out);
    if (!traced)
    {
        out[px] = 0.0f;
        return;
    }
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = world_pos(uv, depth);
    const float dist = length(pos - globals.camera_pos.xyz);
    const float3 v = (globals.camera_pos.xyz - pos) / dist;
    const float4 nrm = getStorageImage(p.normal)[px];
    const float3 n = oct_decode(nrm.xy);
    const float3 ng = oct_decode(nrm.zw);
    const float pixel_m = max(dist * globals.pixel_spread, 1e-5f);
    float turn, curvature;
    surface_bend(p, px, pos, n, pixel_m * float(p.scale) / max(dot(ng, v), 0.1f), turn, curvature);

    // rays as far away as half the lobe (lobe_pixels; reach: of the sky) are as good as this pixel's own, further ones
    // would blur a sharp mirror
    const float alpha = lobe_alpha(mat.x);
    const float bend = 2.0f * turn / float(p.scale);
    const float reach = alpha / (globals.pixel_spread + bend);
    const float2 motion = getStorageImage(p.motion)[px].xy;
    const float moves = saturate(2.0f * length(motion * float2(globals.render_size)));
    // a moving mirror keeps few frames: more of the rays around instead
    const bool mirror_moved = surface_moves(p, px);
    const float wide = mirror_moved ? 2.5f : 1.0f;
    const float normal_k = 1.0f / (max(max(alpha * alpha, turn * turn), 1e-6f) * wide * wide);
    const TangentPlane surface = tangent_plane(p, uv, depth, ng, pixel_m);
    const int2 c = int2(tid.xy / p.scale) - q0;
    const int r = (p.flags & TAU_REFL_RESOLVE) == 0u ? 0 : (reach * wide > float(p.scale) || mirror_moved ? border : 1);

    // top: the ray that brings the most
    float3 sum = 0.0f, top = 0.0f;
    float top_lum = 0.0f, top_w = 0.0f;
    float sum_inv = 0.0f, sum_mv = 0.0f, wsum = 0.0f, conf = 0.0f;
    float3 m1 = 0.0f, m2 = 0.0f;
    float cnt = 0.0f;
    // as wide as cs_reflect_spread takes on: those rays are smooth already
    const bool spread = p.out != TAU_BINDLESS_NONE && reach > 2.0f * SPREAD_MIN && !mirror_moved;
    const int rr = spread ? min(r, 1) : r;
    for (int y = -rr; y <= rr; ++y)
    {
        for (int x = -rr; x <= rr; ++x)
        {
            const uint i = uint(c.y + y) * side + uint(c.x + x);
            const float z = gs_depth[i];
            if (z <= 0.0f) { continue; }
            const uint word = gs_pixel[i];
            const uint2 qp = uint2(word & 0x3FFFu, (word >> 14u) & 0x3FFFu);
            if (REGIONS && pixel_region(qp) != region) { continue; }
            const float2 dp = float2(int2(qp) - px);
            const float plane = surface.fit(z, dp);
            if (plane <= 0.0f) { continue; }
            const uint2 rt = gs_radiance[i];
            const float2 bt = unpackHalf2x16ToFloat(rt.y);
            const float3 radiance = float3(unpackHalf2x16ToFloat(rt.x), bt.x);
            const float t = bt.y;
            const float sigma = max(0.6f, lobe_pixels(alpha, dist, t, bend)) * wide;
            const float3 dn = oct_decode(unpackSnorm2x16ToFloat(gs_normal[i])) - n;
            const float fit = plane * exp(-dot(dn, dn) * normal_k - dot(dp, dp) / (2.0f * sigma * sigma));
            // the floor: some ray where none fits, no more than that
            const float w = fit + 1e-4f * plane;
            sum += radiance * w;
            const float lum = luminance(radiance) * w;
            if (lum > top_lum)
            {
                top = radiance * w;
                top_lum = lum;
                top_w = w;
            }
            // parallax goes with 1 / distance: a mean distance would take half a sky for a sky
            sum_inv += w / (dist + t);
            sum_mv += float(word >> 28u) * w;
            wsum += w;
            conf += fit;
            const float near = max(abs(x), abs(y)) <= 1 ? plane : 0.0f;
            m1 += radiance * near;
            m2 += radiance * radiance * near;
            cnt += near;
        }
    }
    float3 cur = wsum > 0.0f ? sum / wsum : 0.0f;
    // how much of a ray this frame holds for this pixel
    conf = min(conf, 1.0f);
    float4 o = wsum > 0.0f ? float4(cur, max(conf, 0.05f)) : float4(0.0f);
    if ((p.flags & TAU_REFL_TEMPORAL) == 0u || p.hist_in == TAU_BINDLESS_NONE || wsum <= 0.0f)
    {
        // no ray around: what the surface showed
        if (wsum <= 0.0f && (p.flags & TAU_REFL_TEMPORAL) != 0u && p.hist_in != TAU_BINDLESS_NONE)
        {
            float2 shift;
            const ReflectionHistory s = reflect_history<REGIONS>(p, px, uv, pos, v, nrm, motion, 0.0f, 0.0f, true,
                                                                        mirror_moved, shift);
            if (s.hw > 1e-3f) { o = s.hs / s.hw * float4(float3(history_scale()), 0.9f); }
        }
        out[px] = o;
        return;
    }
    const float t0 = max(wsum / sum_inv - dist, 0.0f);
    const float blur = lobe_pixels(alpha, dist, t0, bend);
    float t = t0;
    // a bent mirror's image lies nearer (convex) or further (concave)
    const float shrink = 1.0f / max(1.0f + 2.0f * curvature * t, 0.25f);
    t *= shrink;
    // the image of a hit that moved moved with it, mirrored
    const float3 moved = reflect(getStorageImage(p.ray_b)[tid.xy / p.scale].xyz, ng) * shrink;
    float2 shift;
    const ReflectionHistory h =
        reflect_history<REGIONS>(p, px, uv, pos, v, nrm, motion, t, moved, false, mirror_moved, shift);
    float4 hs = h.hs;
    float hw = h.hw;
    const float2 image = shift;
    const bool mirrored = hw > 1e-3f;
    // no such point last frame: what the surface itself showed
    if (hw <= 1e-3f)
    {
        const ReflectionHistory s =
            reflect_history<REGIONS>(p, px, uv, pos, v, nrm, motion, t, 0.0f, true, mirror_moved, shift);
        hs = s.hs;
        hw = s.hw;
    }
    if (hw > 1e-3f)
    {
        // the rays around: mean +- the deviation (variance clipping), only where the image moved and might be
        // another's: a few rays miss a small light, a still image would lose it every time
        m1 /= max(cnt, 1e-4f);
        const float3 dev = sqrt(max(m2 / max(cnt, 1e-4f) - m1 * m1, 0.0f)) * 2.0f;
        hs /= hw;
        // a moving surface or moving objects in the reflection keep a few frames
        const float mv = mirror_moved ? 1.0f : saturate(2.0f * sum_mv / wsum);
        // last frame's exposure into this one's
        const float3 last = hs.rgb * history_scale();
        const float3 clipped = clamp(last, min(m1 - dev, cur), max(m1 + dev, cur));
        // the frames as rays: a sharp mirror's pixel gets its own every scale^2 frames
        const float s = max(0.6f, blur) * wide;
        const float rate = min(2.0f * PI * s * s / float(p.scale * p.scale), 1.0f);
        // a short history: maybe of what moved away
        const float young = saturate(3.0f - 2.0f * hs.a / max(TAU_REFL_DYN_FRAMES * rate, 1.0f));
        // the sun, a lamp, a door, a glow that changed lately: the light still settles
        float settle = p.changing;
        if (globals.gi != 0)
        {
            GiData* gi = gi_data();
            if (gi.region_count > 0u)
            {
                settle = max(settle, region != 0u ? 1.0f
                                                  : region_weight(gi, pos + reflect(-v, n) * t0, 0.0f));
            }
        }
        // a share of the clip under a turning camera and while the light settles: whole, the few rays' own noise would
        // come through
        const float some = 0.25f * saturate(max(2.0f * length(shift), settle));
        const float3 prev = lerp(last, clipped, max(some, max(mv, young)));
        // still (or a lobe that blurs more than the reprojection can miss), and what was here is among what the rays
        // around bring, well past what chance does with so few: nothing changed, the history may grow
        const float3 off = abs(last - m1) / max(3.0f * dev + 0.02f * last, 1e-6f);
        const float changed = saturate(4.0f * (max(off.x, max(off.y, off.z)) - 1.0f));
        const bool may_grow =
            mv <= 0.0f && settle <= 0.0f && (dot(shift, shift) < 1e-4f || s > 2.0f * SPREAD_MIN);
        // few rays miss a small light now and then as if it had gone: only a lasting difference empties the history
        float frames = p.n_max;
        if (may_grow)
        {
            frames = changed > 0.0f ? max(hs.a / rate * lerp(1.0f, STILL_DROP, changed), p.n_max) : p.n_still;
        }
        const float cap = max(lerp(frames, min(p.n_max, TAU_REFL_DYN_FRAMES), mv) * rate, 1.0f);
        const float count = max(min(hs.a + conf, cap), max(conf, 0.05f));
        // a lamp smaller than a pixel may stand out further, at rest and once the history is long
        const float rest = saturate(hs.a / (8.0f * rate)) * (1.0f - moves);
        const float limit = lerp(NEW_RAY_LIMIT, RAY_LIMIT, rest);
        cur = limit_lone_ray(cur, sum, wsum, top, top_w, top_lum, luminance(prev), limit);
        const float4 blended = float4(lerp(prev, cur, conf / count), count);
        // one bad texel never spreads through the history
        if (all(isfinite(blended))) { o = blended; }
    }
    else
    {
        // just come into view: a white dot otherwise, until enough rays have come
        const float3 few = limit_lone_ray(cur, sum, wsum, top, top_w, top_lum, 0.0f, NEW_RAY_LIMIT);
        if (all(isfinite(few))) { o.rgb = few; }
    }
    // for the anti-aliasing: a sharp metal shows little but its image, which moves in its own way
    const float2 apart = image - motion * float2(globals.render_size);
    if (mirrored && dot(apart, apart) > 0.01f && mat.y > 0.5f && blur < 1.5f)
    {
        getStorageImage(p.motion)[px] = float4(image * globals.inv_render_size, 0.0f, 0.0f);
    }
    // rounded stochastically: the history's small blends survive the half floats
    o.rgb = round_half_stochastic(o.rgb, noise_bytes(store_noise(uint3(uint2(px), 0u), NOISE_ROUND_REFLECT).x).xyz);
    out[px] = o;
}

// Reflections: the reflected radiance (pre-exposed), black without it; Reflection source: the ray of the pixel's
// block as display colours (sky blue, screen green, shaded white, SSR cyan, SSR's fallback magenta, back
// face red, no ray black); Reflection history check: the history by its own test (history_check_color), black without
// a reflection
[shader("compute")]
[numthreads(TAU_REFL_GROUP, TAU_REFL_GROUP, 1)]
void cs_reflect_view(uint3 tid: SV_DispatchThreadID)
{
    const ReflectParams p = params;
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
        // its block's ray
        const uint2 q = tid.xy / p.scale;
        const float t = getStorageImage(p.ray_b)[q].w;
        const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
        if (t >= 0.0f && depth > 0.0f)
        {
            const bool has_history = (p.flags & TAU_REFL_TEMPORAL) != 0u && p.hist_in != TAU_BINDLESS_NONE;
            float hw = 0.0f;
            if (has_history)
            {
                const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
                const float3 pos = world_pos(uv, depth);
                float2 shift;
                hw = reflect_history<false>(p, px, uv, pos, normalize(globals.camera_pos.xyz - pos),
                                            getStorageImage(p.normal)[px], getStorageImage(p.motion)[px].xy, t, 0.0f,
                                            false, surface_moves(p, px), shift).hw;
            }
            c = srgb_to_linear(history_check_color(has_history, hw));
        }
    }
    else
    {
        const uint2 q = tid.xy / p.scale;
        const uint src = uint(getStorageImage(p.ray_a)[q].a + 0.5f) >> 1u & 7u;
        const float t = getStorageImage(p.ray_b)[q].w;
        if (t >= 0.0f || (t > NO_RAY && src == TAU_REFL_SRC_BACK))
        {
            c = src == TAU_REFL_SRC_SKY      ? float3(0.2f, 0.4f, 1.0f)
                : src == TAU_REFL_SRC_SCREEN ? float3(0.1f, 0.9f, 0.1f)
                : src == TAU_REFL_SRC_SHADED ? float3(0.9f, 0.9f, 0.9f)
                : src == TAU_REFL_SRC_SSR    ? float3(0.1f, 0.9f, 0.9f)
                : src == TAU_REFL_SRC_ENV    ? float3(0.9f, 0.2f, 0.9f)
                                             : float3(1.0f, 0.1f, 0.1f);
        }
    }
    getStorageImage(p.out)[px] = float4(c, 1.0f);
}
