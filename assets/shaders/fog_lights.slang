// the local lights' scattering in fog per pixel (volumetrics.h, volumetrics.per_pixel): each texel's view ray (its
// block's centre) through each listed light's range sphere and a spot's outer cone, up to the block's nearest surface,
// at equiangular samples (Kulla & Fajardo 2012: dense where the ray passes the light; their count by the angle the
// segment spans seen from the light, up to FogLightsParams.samples at a half turn), each with the medium, the
// light's falloff and cone, the phase, its atlas visibility and the medium between it and the light, x the view's
// transmittance from the froxels (and through the dense volumes the march takes, along the ray). The march scatters
// every light in the dense volumes: their scattering here only without it. Jittered every frame and blended into its
// own history at the in-scatter's depth by a pass of its own (cs_fog_lights_history: the neighbourhood the history is
// clamped to crosses this one's groups).
// Beside it the in-scatter's mean view depth and its spread along the ray (from the samples, weighted by their
// luminance; blended in a history of their own): the transparent surfaces take the share in front of them
// (tau_fog.slang fog_pixel_lights_front).
// With view regions (switch REGIONS) a texel takes its block's nearest pixel's region (written beside it): its ray is
// cut where it crosses the region's surfaces, each piece lit in its world, dimmed by the virtual grid
import tau_fog;
import tau_globals;
import tau_lighting;
import tau_lights;
import tau_noise;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

TAU_PARAMS(FogLightsParams, params);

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

// [lo, hi] narrowed to the hull of the volumes in mask and the dense volumes in dense the ray o + t d crosses; false:
// none
bool clip_volumes(FogData* f, uint mask, uint dense, float3 o, float3 d, inout float lo, inout float hi)
{
    float a = hi;
    float b = lo;
    const float3 inv = 1.0f / d;
    while (dense != 0u)
    {
        const uint i = firstbitlow(dense);
        dense &= dense - 1u;
        FogDenseVolume* v = fog_dense(f, i);
        const float2 box = ray_box(v, o, inv, lo, hi);
        if (box.x < box.y)
        {
            a = min(a, box.x);
            b = max(b, box.y);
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
            const float2 box = ray_box(v.aabb_lo, v.aabb_hi, o, inv, lo, hi);
            if (box.x < box.y)
            {
                a = min(a, box.x);
                b = max(b, box.y);
            }
        }
    }
    lo = a;
    hi = b;
    return a < b;
}

// listed light i's in-scatter along the texel's ray over [t0, t1] (t: the view's ray's length) in one world: cam and
// the unit ray d are the camera and the ray there (REGIONS: a piece of a region's ray), fv the grid the transmittance
// is read from, tau0 the march's dense depth before t0, seed the jitter's index. Adds to S and to the luminance's
// moments in t (mom)
void light_scatter<let DENSE : bool, let REGIONS : bool>(FogLightsParams p, FogData* f, FogData* fv, LightMedium lm,
                                                          FogBlock b, uint i, uint seed, float3 cam, float3 d, float t0,
                                                          float t1, float tau0, float jitter, bool march,
                                                          inout float3 S, inout float3 mom)
{
    Light* lights = (Light*)p.lights;
    LightShape* shapes = (LightShape*)p.shapes;
    uint* list = (uint*)p.list;
    const uint slot = list[i];
    const Light light = lights[slot];
    const float3 lp = light.position - cam;
    // the range sphere
    const float tc = dot(lp, d);
    const float h2 = dot(lp, lp) - tc * tc;
    const float r2 = light.range * light.range;
    if (h2 >= r2) { return; }
    const float half_chord = sqrt(r2 - h2);
    float lo = max(tc - half_chord, t0);
    float hi = min(tc + half_chord, t1);
    if (lo >= hi) { return; }
    // a spot's outer cone (below 90 degrees)
    if ((light.flags & TAU_LIGHT_SPOT) != 0u)
    {
        const float c = -light.spot_offset / light.spot_scale;
        if (c > 1e-3f && !clip_cone(-lp, d, light.direction, c * c, lo, hi)) { return; }
    }
    // without height fog, the volumes it reaches
    if (f.density <= 0.0f)
    {
        const uint mask = f.light_media != 0u ? ((uint*)f.light_media)[slot] : 0u;
        const bool grid_dense = f.light_dense != 0u && (f.flags & TAU_FOG_DENSE_GRID) != 0u;
        const uint dense = grid_dense ? ((uint*)f.light_dense)[slot] : 0u;
        if (!clip_volumes(f, mask, dense, cam, d, lo, hi)) { return; }
    }
    // equiangular over [lo, hi]: t = tc + h tan(theta), theta uniform; 1 / pdf = span h / cos^2(theta)
    const float h = max(sqrt(max(h2, 0.0f)), TAU_FOG_LIGHTS_MIN_DIST);
    const float th_a = atan2(lo - tc, h);
    const float span = atan2(hi - tc, h) - th_a;
    if (span <= 1e-6f) { return; }
    // the integrand over theta is the falloff flattened: what is left varies with the angle covered
    const uint n = clamp(uint(ceil(float(p.samples) * span * (1.0f / PI))), 1u, max(p.samples, 1u));
    const float inv_n = 1.0f / float(n);
    const float vol = shapes[slot].volumetric * inv_n;
    const float u0 = frac(jitter + float(seed) * 0.6180340f);
    // the dense volumes the march takes (the grid's transmittance leaves them out) between the camera and each
    // sample, in order along the ray: a chord to the first, a midpoint per step after
    float tau_d = 0.0f;
    float t_prev = 0.0f;
    for (uint k = 0u; k < n; ++k)
    {
        const float th = th_a + span * (float(k) + u0) * inv_n;
        const float ct = cos(th);
        const float t = tc + h * tan(th);
        const float3 pos = cam + d * t;
        if (march)
        {
            if (k == 0u)
            {
                tau_d = REGIONS ? tau0 + fog_dense_depth(f, cam + d * t0, d, t - t0, TAU_FOG_CHORD_STEPS)
                                : fog_dense_depth(f, cam, d, t, TAU_FOG_CHORD_STEPS);
            }
            else { tau_d += fog_dense_extinction(f, cam + d * (0.5f * (t_prev + t))) * (t - t_prev); }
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
        float w = hg_phase(dot(l, d), m.g) * vis * lt * froxel_transmittance(fv, b.uv, t / b.ray_scale) *
                  (span * h / (ct * ct));
        if (march) { w *= exp(-tau_d); }
        const float3 c = m.sigma_s * li * (w * vol);
        S += c;
        const float y = luminance(c);
        mom += y * float3(1.0f, t, t * t);
    }
}

// the listed lights that can reach one of the group's rays, a bit each (the first MASKED: the rest always count)
static const uint MASKED = 256u;
groupshared uint gs_mask[MASKED / 32u];
groupshared uint gs_far;

// a sphere around what the light reaches (a spot's cone's): xyz, radius
float4 light_bounds(Light light)
{
    if ((light.flags & TAU_LIGHT_SPOT) == 0u) { return float4(light.position, light.range); }
    const float c = clamp(-light.spot_offset / light.spot_scale, 0.0f, 1.0f);
    // through the apex and the base's rim where that is the smaller one, else around the base
    if (c > 0.70710678f)
    {
        const float r = light.range / (2.0f * c);
        return float4(light.position + light.direction * r, r);
    }
    return float4(light.position + light.direction * (light.range * c), light.range * sqrt(1.0f - c * c));
}

// gs_mask for a group: the sphere against the cone around the group's rays (from the camera, axis, its half
// angle's cosine and sine), up to the farthest surface
void mask_lights(FogLightsParams p, uint gi, float3 axis, float c, float s, float far)
{
    Light* lights = (Light*)p.lights;
    uint* list = (uint*)p.list;
    for (uint i = gi; i < min(p.count, MASKED); i += TAU_FOG_LIGHTS_GROUP * TAU_FOG_LIGHTS_GROUP)
    {
        const float4 b = light_bounds(lights[list[i]]);
        const float3 v = b.xyz - globals.camera_pos.xyz;
        const float along = dot(v, axis);
        // the distance to the cone's side (negative inside)
        const float side = c * sqrt(max(dot(v, v) - along * along, 0.0f)) - s * along;
        const bool reached = side <= b.w && along >= -b.w && length(v) - b.w <= far;
        if (reached) { InterlockedOr(gs_mask[i / 32u], 1u << (i % 32u)); }
    }
}

// switches: DENSE the scene holds dense volumes: the lights through their grids, the samples through them where the
// march takes them (else their medium scatters here); REGIONS the view has regions (this frame or last): a texel's
// ray through its block's region's surfaces, each piece in its world, the transmittance from the virtual grid
[shader("compute")]
[numthreads(TAU_FOG_LIGHTS_GROUP, TAU_FOG_LIGHTS_GROUP, 1)]
void cs_fog_lights<let DENSE : bool, let REGIONS : bool>(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID,
                                                         uint gi: SV_GroupIndex)
{
    const FogLightsParams p = params;
    const uint2 base = tid.xy * p.scale;
    const FogBlock b = fog_block(p.depth, base, p.scale);
    if (!REGIONS)
    {
        if (gi < MASKED / 32u) { gs_mask[gi] = 0u; }
        if (gi == 0u) { gs_far = 0u; }
        GroupMemoryBarrierWithGroupSync();
        InterlockedMax(gs_far, asuint(b.t_end));
        GroupMemoryBarrierWithGroupSync();
        // the group's rays: around the middle one, out to the corners'
        const float2 cell = float(TAU_FOG_LIGHTS_GROUP * p.scale) * globals.inv_render_size;
        const float3 axis = normalize(froxel_world((float2(gid.xy) + 0.5f) * cell, 1.0f) - globals.camera_pos.xyz);
        float c = 1.0f;
        for (uint k = 0u; k < 4u; ++k)
        {
            const float2 corner = float2(gid.xy + uint2(k & 1u, k >> 1u)) * cell;
            c = min(c, dot(axis, normalize(froxel_world(corner, 1.0f) - globals.camera_pos.xyz)));
        }
        mask_lights(p, gi, axis, c, sqrt(max(1.0f - c * c, 0.0f)), asfloat(gs_far));
        GroupMemoryBarrierWithGroupSync();
    }
    if (any(tid.xy >= p.size)) { return; }
    FogData* f = fog_data();
    const LightMedium lm = light_medium();
    const float jitter = screen_noise(tid.xy, NOISE_FOG_LIGHTS).x;
    const bool march = DENSE && (f.flags & TAU_FOG_DENSE_MARCH) != 0u;
    float3 S = 0.0f;
    // the samples' luminance and its first two moments in t
    float3 mom = 0.0f;
    if (REGIONS)
    {
        // the ray between the surfaces it crosses, each piece in its world (the march's depth carried across)
        const uint region = fog_block_region(p.depth, base, p.scale);
        const uint count = region != 0u ? min(view_region(region).level, TAU_REGION_DEPTH_MAX) : 0u;
        FogData* fv = region != 0u ? (FogData*)pc.material_buffer : f;
        const float3 cam = globals.camera_pos.xyz;
        float t0 = 0.0f;
        float tau = 0.0f;
        for (uint k = 0u; k <= count; ++k)
        {
            const float t1 = k < count
                                 ? min(plane_crossing(view_region(chain_region(region, k + 1u)).plane, cam, b.d, t0), b.t_end)
                                 : b.t_end;
            if (t1 > t0)
            {
                const RegionFrame w = region_world(chain_region(region, k));
                const float3 wc = w.point(cam);
                const float3 wd = w.dir(b.d);
                for (uint i = 0u; i < p.count; ++i)
                {
                    light_scatter<DENSE, true>(p, f, fv, lm, b, i, i + k * p.count, wc, wd, t0, t1, tau, jitter, march,
                                               S, mom);
                }
                if (march && k < count) { tau += fog_dense_depth(f, wc + wd * t0, wd, t1 - t0, TAU_FOG_CHORD_STEPS); }
            }
            t0 = t1;
        }
    }
    else
    {
        for (uint word = 0u; 32u * word < p.count; ++word)
        {
            // past the mask every light
            uint bits = word < MASKED / 32u ? gs_mask[word] : ~0u;
            while (bits != 0u)
            {
                const uint i = 32u * word + firstbitlow(bits);
                bits &= bits - 1u;
                if (i >= p.count) { break; }
                light_scatter<DENSE, false>(p, f, f, lm, b, i, i, globals.camera_pos.xyz, b.d, 0.0f, b.t_end, 0.0f,
                                            jitter, march, S, mom);
            }
        }
    }
    S *= globals.exposure;
    if (!all(isfinite(S))) { S = 0.0f; }
    // mean and spread as view depths (0, 0: none)
    float2 dm = 0.0f;
    if (mom.x > 0.0f && all(isfinite(mom)))
    {
        const float mu = mom.y / mom.x;
        dm = float2(mu, sqrt(max(mom.z / mom.x - mu * mu, 0.0f))) / b.ray_scale;
    }

    // rounded stochastically, as the history: the half floats truncate
    const uint3 nz = store_noise(uint3(tid.xy, 1u), NOISE_ROUND_FOG_LIGHTS);
    const float4 u = noise_bytes(nz.x);
    getStorageImage(p.raw)[tid.xy] = float4(round_half_stochastic(S, u.xyz), 0.0f);
    getStorageImage(p.raw_depth)[tid.xy] =
        float4(round_half_stochastic(dm, float2(u.w, noise_bytes(nz.y).x)), 0.0f, 0.0f);
}

// switch REGIONS: a texel's history and its upsample kept to its block's region
[shader("compute")]
[numthreads(TAU_FOG_LIGHTS_GROUP, TAU_FOG_LIGHTS_GROUP, 1)]
void cs_fog_lights_history<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const FogLightsParams p = params;
    if (any(tid.xy >= p.size)) { return; }
    const uint2 base = tid.xy * p.scale;
    const FogBlock b = fog_block(p.depth, base, p.scale);
    const uint region = REGIONS ? fog_block_region(p.depth, base, p.scale) : 0u;
    const float3 S = getStorageImage(p.raw)[tid.xy].rgb;
    const float2 dm = getStorageImage(p.raw_depth)[tid.xy].xy;
    float3 o = S;
    float2 od = dm;
    // last frame's at the in-scatter's depth (the glow lies in the cone, not on the surface behind)
    if (p.hist_in != TAU_BINDLESS_NONE && p.blend < 1.0f)
    {
        float2 huv;
        float prev_guide;
        bool on;
        if (REGIONS)
        {
            // through last frame's links; a tap on another region's texel last frame is a miss
            on = fog_block_history_region(b, region, dm.x, p.scale, p.size, huv, prev_guide) &&
                 fog_block_prev_region(huv, p.scale, p.size) == region_prev_id(region);
        }
        else { on = fog_block_history(b, dm.x, p.scale, p.size, huv, prev_guide); }
        if (on)
        {
            const float4 hv = getTexture(p.hist_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), huv, 0.0f);
            if (!fog_block_other(prev_guide, hv.a) && all(isfinite(hv)))
            {
                float4 mn;
                float4 mx;
                fog_block_bounds(p.raw, tid.xy, p.size, mn, mx);
                const float3 hc = clamp(hv.rgb * history_scale(), mn.rgb, mx.rgb);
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
    // rounded stochastically: the history's small blends survive the half floats
    const uint3 nz = store_noise(uint3(tid.xy, 0u), NOISE_ROUND_FOG_LIGHTS);
    const float4 u = noise_bytes(nz.x);
    getStorageImage(p.out)[tid.xy] = float4(all(isfinite(o)) ? round_half_stochastic(o, u.xyz) : 0.0f, b.guide);
    getStorageImage(p.depth_out)[tid.xy] =
        float4(all(isfinite(od)) ? round_half_stochastic(od, float2(u.w, noise_bytes(nz.y).x)) : 0.0f, 0.0f, 0.0f);
    if (REGIONS) { getStorageImageUint(p.region_out)[tid.xy] = region; }
}
