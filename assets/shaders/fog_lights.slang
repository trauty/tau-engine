// the local lights' scattering in fog per pixel (volumetrics.h, volumetrics.per_pixel): each texel's view ray (its
// block's centre) through each listed light's range sphere and a spot's outer cone, up to the block's nearest surface,
// at equiangular samples (Kulla & Fajardo 2012: dense where the ray passes the light; their count by the angle the
// segment spans seen from the light, up to FogLightsParams.samples at a half turn), each with the medium, the
// light's falloff and cone, the phase, its atlas visibility and the medium between it and the light, x the view's
// transmittance from the froxels (and through the dense volumes the march takes, along the ray). The march scatters
// every light in the dense volumes: their scattering here only without it. Jittered every frame and blended into its
// own history at the in-scatter's depth.
// Beside it the in-scatter's mean view depth and its spread along the ray (from the samples, weighted by their
// luminance; blended in a history of their own): the transparent surfaces take the share in front of them
// (tau_fog.slang fog_pixel_lights_front)
import tau_fog;
import tau_globals;
import tau_lighting;
import tau_noise;
import tau_sampling;

#include "tau/rhi/shader_shared.h"

static const uint NOISE_FOG_LIGHTS = 9;

groupshared float3 g_cur[TAU_FOG_LIGHTS_GROUP * TAU_FOG_LIGHTS_GROUP];

FogLightsParams params() { return getBufferAs<FogLightsParams>(pc.object_buffer)[0]; }

bool in_cone(float3 v, float3 axis, float c2)
{
    const float z = dot(v, axis);
    return z >= 0.0f && z * z >= c2 * dot(v, v);
}

// [lo, hi] of a ray narrowed to a cone (co + t d: the ray from the cone's apex; its unit axis; cos^2 of its half
// angle, below 90 degrees): convex, so one interval, its ends among the quadratic's roots and the apex plane. False:
// none
bool clip_cone(float3 co, float3 d, float3 axis, float c2, inout float lo, inout float hi)
{
    const float da = dot(d, axis);
    const float ca = dot(co, axis);
    const float A = da * da - c2;
    const float B = 2.0f * (da * ca - c2 * dot(d, co));
    const float C = ca * ca - c2 * dot(co, co);
    float k[5];
    k[0] = lo;
    uint n = 1u;
    if (abs(A) > 1e-7f)
    {
        const float disc = B * B - 4.0f * A * C;
        if (disc >= 0.0f)
        {
            const float s = sqrt(disc);
            const float r0 = (-B - s) / (2.0f * A);
            const float r1 = (-B + s) / (2.0f * A);
            if (r0 > lo && r0 < hi) { k[n++] = r0; }
            if (r1 > lo && r1 < hi) { k[n++] = r1; }
        }
    }
    else if (abs(B) > 1e-9f)
    {
        const float r = -C / B;
        if (r > lo && r < hi) { k[n++] = r; }
    }
    if (abs(da) > 1e-7f)
    {
        const float r = -ca / da;
        if (r > lo && r < hi) { k[n++] = r; }
    }
    k[n++] = hi;
    for (uint i = 1u; i < n; ++i)
    {
        for (uint j = i; j > 0u && k[j - 1u] > k[j]; --j)
        {
            const float t = k[j];
            k[j] = k[j - 1u];
            k[j - 1u] = t;
        }
    }
    float a = hi;
    float b = lo;
    for (uint i = 0u; i + 1u < n; ++i)
    {
        if (k[i + 1u] > k[i] && in_cone(co + d * (0.5f * (k[i] + k[i + 1u])), axis, c2))
        {
            a = min(a, k[i]);
            b = max(b, k[i + 1u]);
        }
    }
    lo = a;
    hi = b;
    return a < b;
}

// [lo, hi] narrowed to the hull of the volumes in mask and the dense volumes in dense the ray crosses (camera-relative
// ray o = 0); false: none
bool clip_volumes(FogData* f, uint mask, uint dense, float3 d, inout float lo, inout float hi)
{
    float a = hi;
    float b = lo;
    const float3 inv = 1.0f / d;
    while (dense != 0u)
    {
        const uint i = firstbitlow(dense);
        dense &= dense - 1u;
        FogDenseVolume* v = fog_dense(f, i);
        const float3 t0 = (v.aabb_lo - globals.camera_pos.xyz) * inv;
        const float3 t1 = (v.aabb_hi - globals.camera_pos.xyz) * inv;
        const float e = max(max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z)), lo);
        const float x = min(min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z)), hi);
        if (e < x)
        {
            a = min(a, e);
            b = max(b, x);
        }
    }
    while (mask != 0u)
    {
        const uint i = firstbitlow(mask);
        mask &= mask - 1u;
        // bit 31: every volume from 31 on
        for (uint k = i; k < (i < 31u ? i + 1u : f.volume_count); ++k)
        {
            const FogVolume v = fog_volume(f, k);
            const float3 t0 = (v.aabb_lo - globals.camera_pos.xyz) * inv;
            const float3 t1 = (v.aabb_hi - globals.camera_pos.xyz) * inv;
            const float3 mn = min(t0, t1);
            const float3 mx = max(t0, t1);
            const float e = max(max(max(mn.x, mn.y), mn.z), lo);
            const float x = min(min(min(mx.x, mx.y), mx.z), hi);
            if (e < x)
            {
                a = min(a, e);
                b = max(b, x);
            }
        }
    }
    lo = a;
    hi = b;
    return a < b;
}

[shader("compute")]
[numthreads(TAU_FOG_LIGHTS_GROUP, TAU_FOG_LIGHTS_GROUP, 1)]
void cs_fog_lights(uint3 tid: SV_DispatchThreadID, uint3 gtid: SV_GroupThreadID) { fog_lights<false>(tid, gtid); }

// the scene holds dense volumes: the lights through their grids, the samples through them where the march takes them
// (else their medium scatters here)
[shader("compute")]
[numthreads(TAU_FOG_LIGHTS_GROUP, TAU_FOG_LIGHTS_GROUP, 1)]
void cs_fog_lights_dense(uint3 tid: SV_DispatchThreadID, uint3 gtid: SV_GroupThreadID) { fog_lights<true>(tid, gtid); }

void fog_lights<let DENSE : bool>(uint3 tid, uint3 gtid)
{
    const FogLightsParams p = params();
    FogData* f = fog_data();
    const bool valid = all(tid.xy < p.size);
    const uint2 last = globals.render_size - 1u;
    const uint2 base = min(tid.xy, p.size - 1u) * p.scale;

    // the block's nearest surface (reverse depth: the largest), its view depth (0: the sky)
    float dev = 0.0f;
    uint2 dpx = min(base, last);
    for (uint y = 0u; y < p.scale; ++y)
    {
        for (uint x = 0u; x < p.scale; ++x)
        {
            const uint2 q = min(base + uint2(x, y), last);
            const float v = getTexture(p.depth).Load(int3(q, 0)).r;
            if (v > dev)
            {
                dev = v;
                dpx = q;
            }
        }
    }
    float guide = 0.0f;
    if (dev > 0.0f)
    {
        const float2 duv = (float2(dpx) + 0.5f) * globals.inv_render_size;
        const float4 w4 = mul(globals.inv_view_proj_rel, float4(duv * 2.0f - 1.0f, dev, 1.0f));
        guide = mul(globals.view_proj, float4(globals.camera_pos.xyz + w4.xyz / w4.w, 1.0f)).w;
    }

    // the ray through the block's centre, camera relative: t = view depth x scale
    const float2 uv = min(float2(base) + 0.5f * float(p.scale), float2(globals.render_size) - 0.5f) *
                      globals.inv_render_size;
    const float scale = froxel_ray_scale(uv);
    const float3 d = normalize(froxel_world(uv, 1.0f) - globals.camera_pos.xyz);
    const float t_end = guide > 0.0f ? guide * scale : TAU_FOG_FAR;

    Light* lights = (Light*)p.lights;
    LightShape* shapes = (LightShape*)p.shapes;
    uint* list = (uint*)p.list;
    const LightMedium lm = light_medium();
    const float jitter = screen_noise(tid.xy, NOISE_FOG_LIGHTS).x;
    const bool march = DENSE && (f.flags & TAU_FOG_DENSE_MARCH) != 0u;
    float3 S = 0.0f;
    // the samples' luminance and its first two moments in t
    float3 mom = 0.0f;
    for (uint i = 0u; valid && i < p.count; ++i)
    {
        const uint slot = list[i];
        const Light light = lights[slot];
        const float3 lp = light.position - globals.camera_pos.xyz;
        // the range sphere
        const float tc = dot(lp, d);
        const float h2 = dot(lp, lp) - tc * tc;
        const float r2 = light.range * light.range;
        if (h2 >= r2) { continue; }
        const float half_chord = sqrt(r2 - h2);
        float lo = max(tc - half_chord, 0.0f);
        float hi = min(tc + half_chord, t_end);
        if (lo >= hi) { continue; }
        // a spot's outer cone (below 90 degrees)
        if ((light.flags & TAU_LIGHT_SPOT) != 0u)
        {
            const float c = -light.spot_offset / light.spot_scale;
            if (c > 1e-3f && !clip_cone(-lp, d, light.direction, c * c, lo, hi)) { continue; }
        }
        // without height fog, the volumes it reaches
        if (f.density <= 0.0f)
        {
            const uint mask = f.light_media != 0u ? ((uint*)f.light_media)[slot] : 0u;
            const bool grid_dense = f.light_dense != 0u && (f.flags & TAU_FOG_DENSE_GRID) != 0u;
            const uint dense = grid_dense ? ((uint*)f.light_dense)[slot] : 0u;
            if (!clip_volumes(f, mask, dense, d, lo, hi)) { continue; }
        }
        // equiangular over [lo, hi]: t = tc + h tan(theta), theta uniform; 1 / pdf = span h / cos^2(theta)
        const float h = max(sqrt(max(h2, 0.0f)), TAU_FOG_LIGHTS_MIN_DIST);
        const float th_a = atan2(lo - tc, h);
        const float span = atan2(hi - tc, h) - th_a;
        if (span <= 1e-6f) { continue; }
        // the integrand over theta is the falloff flattened: what is left varies with the angle covered
        const uint n = clamp(uint(ceil(float(p.samples) * span * (1.0f / 3.14159265f))), 1u, max(p.samples, 1u));
        const float inv_n = 1.0f / float(n);
        const float vol = shapes[slot].volumetric * inv_n;
        const float u0 = frac(jitter + float(i) * 0.6180340f);
        float3 s = 0.0f;
        // the dense volumes the march takes (the grid's transmittance leaves them out) between the camera and each
        // sample, in order along the ray: a chord to the first, a midpoint per step after
        float tau_d = 0.0f;
        float t_prev = 0.0f;
        for (uint k = 0u; k < n; ++k)
        {
            const float th = th_a + span * (float(k) + u0) * inv_n;
            const float ct = cos(th);
            const float t = tc + h * tan(th);
            const float3 pos = globals.camera_pos.xyz + d * t;
            if (march)
            {
                tau_d = k == 0u ? fog_dense_depth(f, globals.camera_pos.xyz, d, t, TAU_FOG_CHORD_STEPS)
                                : tau_d + fog_dense_extinction(f, globals.camera_pos.xyz + d * (0.5f * (t_prev + t))) *
                                              (t - t_prev);
                t_prev = t;
            }
            // the dense volumes the march takes (every light's scattering in them) left out
            const FogMedium m = DENSE ? fog_medium_grid(f, pos) : fog_medium_analytic(f, pos);
            if (all(m.sigma_s <= 0.0f)) { continue; }
            float3 l;
            float dist;
            const float3 li = local_light_incident_medium(light, pos, l, dist);
            if (all(li <= 0.0f)) { continue; }
            const float vis = local_light_visibility_volume(light, pos);
            if (vis <= 0.0f) { continue; }
            const float lt = DENSE ? light_medium_transmittance_dense(lm, pos, light, slot)
                                   : light_medium_transmittance(lm, pos, light.position, slot);
            float w = hg_phase(dot(l, d), m.g) * vis * lt * froxel_transmittance(f, uv, t / scale) *
                      (span * h / (ct * ct));
            if (march) { w *= exp(-tau_d); }
            const float3 c = m.sigma_s * li * (w * vol);
            S += c;
            const float y = luminance(c);
            mom += y * float3(1.0f, t, t * t);
        }
    }
    S *= globals.exposure;
    if (!all(isfinite(S))) { S = 0.0f; }
    // mean and spread as view depths (0, 0: none)
    float2 dm = 0.0f;
    if (mom.x > 0.0f && all(isfinite(mom)))
    {
        const float mu = mom.y / mom.x;
        dm = float2(mu, sqrt(max(mom.z / mom.x - mu * mu, 0.0f))) / scale;
    }

    // this frame's neighbourhood: the history clamped to it
    g_cur[gtid.y * TAU_FOG_LIGHTS_GROUP + gtid.x] = S;
    GroupMemoryBarrierWithGroupSync();
    if (!valid) { return; }
    float3 o = S;
    float2 od = dm;
    if (p.hist_in != 0u && p.blend < 1.0f)
    {
        // last frame's at the in-scatter's depth (the glow lies in the cone, not on the surface behind)
        const float t_rep = dm.x > 0.0f ? dm.x * scale : (guide > 0.0f ? t_end : 100.0f);
        const float4 pc_rep = mul(globals.prev_view_proj, float4(globals.camera_pos.xyz + d * t_rep, 1.0f));
        // the surface behind the ray, where last frame saw it
        const float prev_guide =
            guide > 0.0f ? mul(globals.prev_view_proj, float4(globals.camera_pos.xyz + d * t_end, 1.0f)).w : 0.0f;
        if (pc_rep.w > 1e-4f)
        {
            const float2 puv = pc_rep.xy / pc_rep.w * 0.5f + 0.5f;
            if (all(puv >= 0.0f) && all(puv <= 1.0f))
            {
                const float2 huv = puv * float2(globals.render_size) / (float(p.scale) * float2(p.size));
                float4 hv = getTexture(p.hist_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), huv, 0.0f);
                const bool same = prev_guide > 0.0f ? abs(hv.a - prev_guide) <= TAU_FOG_LIGHTS_DEPTH_REL * prev_guide
                                                    : hv.a <= 0.0f;
                if (same && all(isfinite(hv)))
                {
                    float3 mn = S;
                    float3 mx = S;
                    for (int y = -1; y <= 1; ++y)
                    {
                        for (int x = -1; x <= 1; ++x)
                        {
                            const int2 q = int2(gtid.xy) + int2(x, y);
                            if (any(q < 0) || any(q >= int(TAU_FOG_LIGHTS_GROUP))) { continue; }
                            if (any(uint2(int2(tid.xy) + int2(x, y)) >= p.size)) { continue; }
                            const float3 v = g_cur[uint(q.y) * TAU_FOG_LIGHTS_GROUP + uint(q.x)];
                            mn = min(mn, v);
                            mx = max(mx, v);
                        }
                    }
                    const float3 hc = clamp(hv.rgb * (globals.exposure / max(globals.prev_exposure, 1e-30f)), mn, mx);
                    o = lerp(hc, S, p.blend);
                    // the depth moments blended by the luminance each side brings
                    const float2 hd =
                        getTexture(p.hist_depth_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), huv, 0.0f).rg;
                    const float wh = (1.0f - p.blend) * luminance(hc) * float(hd.x > 0.0f);
                    const float wc = p.blend * luminance(S) * float(dm.x > 0.0f);
                    if (wh + wc > 0.0f && all(isfinite(hd))) { od = (hd * wh + dm * wc) / (wh + wc); }
                }
            }
        }
    }
    getStorageImage(p.out)[tid.xy] = float4(all(isfinite(o)) ? o : 0.0f, guide);
    getStorageImage(p.depth_out)[tid.xy] = float4(all(isfinite(od)) ? od : 0.0f, 0.0f, 0.0f);
}
