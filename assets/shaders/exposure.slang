// auto exposure: a histogram of the lit HDR in absolute EV100 (the HDR divided by the exposure it holds), one group
// that meters a band of it and adapts the view's EV, a restart's rescale after the anti-aliasing, the luminance debug
// view
import tau_globals;

#include "tau/rhi/shader_shared.h"

groupshared uint gs_bins[TAU_EXPOSURE_BINS];

// log2(nits x 100 / 12.5): the reflected-light meter at ISO 100
float ev100_of(float nits) { return log2(nits) + 3.0f; }

uint bin_of(float nits)
{
    if (nits <= 0.0f) { return 0u; }
    const float t = (ev100_of(nits) - TAU_EXPOSURE_MIN_EV100) / TAU_EXPOSURE_EV_RANGE;
    return uint(clamp(t * float(TAU_EXPOSURE_BINS), 0.0f, float(TAU_EXPOSURE_BINS - 1u)));
}

float bin_ev100(uint i)
{ return TAU_EXPOSURE_MIN_EV100 + (float(i) + 0.5f) * (TAU_EXPOSURE_EV_RANGE / float(TAU_EXPOSURE_BINS)); }

// a 2x2 block of every 4x4, a scattered one (no pattern of the picture lines up with it): its mean colour by one
// bilinear fetch at its centre (luminance is linear, so its luminance is the block's mean); the group's bins in shared
// memory
[shader("compute")]
[numthreads(16, 16, 1)]
void cs_exposure_histogram(uint3 tid: SV_DispatchThreadID, uint lane: SV_GroupIndex)
{
    const ExposureParams p = getBufferAs<ExposureParams>(pc.object_buffer)[0];
    gs_bins[lane] = 0u;
    GroupMemoryBarrierWithGroupSync();

    Texture2D hdr = getTexture(p.hdr);
    uint2 size;
    hdr.GetDimensions(size.x, size.y);
    const uint pick = hash_lowbias(tid.x + tid.y * 65536u);
    const uint2 base = tid.xy * 4u + 2u * uint2(pick >> 31u, (pick >> 30u) & 1u);
    if (all(base < size))
    {
        const float2 uv = float2(base + 1u) / float2(size);
        const float3 c = hdr.SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), uv, 0.0f).rgb;
        const float nits = luminance(c) / globals.exposure;
        if (!isnan(nits) && !isinf(nits)) { InterlockedAdd(gs_bins[bin_of(nits)], 1u); }
    }
    GroupMemoryBarrierWithGroupSync();

    uint* bins = (uint*)(p.state + TAU_EXPOSURE_BINS_OFFSET);
    if (gs_bins[lane] != 0u) { InterlockedAdd(bins[lane], gs_bins[lane]); }
}

// the mean EV100 of the band [meter_low, meter_high] of the samples, clamped into the auto range; the EV moves
// towards it exponentially (a restart snaps); the next frame's exposure; the samples' mean light
[shader("compute")]
[numthreads(TAU_EXPOSURE_BINS, 1, 1)]
void cs_exposure_adapt(uint lane: SV_GroupIndex)
{
    const ExposureParams p = getBufferAs<ExposureParams>(pc.object_buffer)[0];
    ExposureState* s = (ExposureState*)p.state;
    const bool measured = (p.flags & TAU_EXPOSURE_MEASURED) != 0u;
    gs_bins[lane] = measured ? s.bins[lane] : 0u;
    GroupMemoryBarrierWithGroupSync();
    if (lane != 0u) { return; }

    const bool restart = (p.flags & TAU_EXPOSURE_RESTART) != 0u;
    uint total = 0u;
    for (uint i = 0u; i < TAU_EXPOSURE_BINS; i++) { total += gs_bins[i]; }

    float ev = restart || isnan(s.ev100) ? p.start_ev100 : s.ev100;
    float target = clamp(ev, p.min_ev100, p.max_ev100);
    float light = s.light;
    if (total > 0u)
    {
        const float lo = float(total) * p.meter_low;
        const float hi = float(total) * p.meter_high;
        float below = 0.0f, weight = 0.0f, sum = 0.0f;
        float nits = 0.0f, nits_sum = 0.0f;
        for (uint i = 0u; i < TAU_EXPOSURE_BINS; i++)
        {
            const float c = float(gs_bins[i]);
            const float w = max(min(below + c, hi) - max(below, lo), 0.0f);
            sum += w * bin_ev100(i);
            weight += w;
            // the brightest 1 % (the sun, sparkle) counts like the rest's brightest
            if (below < 0.99f * float(total)) { nits = exp2(bin_ev100(i) - 3.0f); }
            nits_sum += c * nits;
            below += c;
        }
        if (weight > 0.0f) { target = clamp(sum / weight, p.min_ev100, p.max_ev100); }
        light = nits_sum / float(total);
    }

    float next = p.fixed;
    if ((p.flags & TAU_EXPOSURE_AUTO) != 0u)
    {
        if (restart) { ev = target; }
        else
        {
            const float speed = target > ev ? p.speed_bright : p.speed_dark;
            ev += (target - ev) * (1.0f - exp(-p.dt * speed));
        }
        // a restart's snap: cs_exposure_rescale shows this frame at it, after the anti-aliasing
        next = exp2(p.compensation) / (1.2f * exp2(ev));
    }
    else
    {
        ev = p.start_ev100;
        target = ev;
    }

    s.next = next;
    // what every lit target and history of this frame holds: the next frame's prev_exposure
    s.used = globals.exposure;
    s.ev100 = ev;
    s.target = target;
    s.light = light;
    s.samples = total;
}

// a restart: this frame's anti-aliased HDR at the snapped exposure, no frame shown at the start guess
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_exposure_rescale(uint3 tid: SV_DispatchThreadID)
{
    const ExposureParams p = getBufferAs<ExposureParams>(pc.object_buffer)[0];
    RWTexture2D<float4> out = getStorageImage(p.out);
    uint2 size;
    out.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }
    const float ratio = ((ExposureState*)p.state).next / globals.exposure;
    const float4 c = getTexture(p.hdr).Load(int3(tid.xy, 0));
    out[tid.xy] = float4(c.rgb * ratio, c.a);
}

// TAU_DEBUG_VIEW_LUMINANCE: absolute luminance as colour bands of 4 EV from EV100 -8 to 20, a line at every EV
float3 ev_colour(float ev)
{
    const float3 stops[8] = { float3(0.05f, 0.05f, 0.3f), float3(0.1f, 0.3f, 0.9f),   float3(0.1f, 0.8f, 0.8f),
                              float3(0.2f, 0.8f, 0.2f),   float3(0.95f, 0.85f, 0.1f), float3(1.0f, 0.5f, 0.05f),
                              float3(0.95f, 0.1f, 0.05f), float3(1.0f, 0.75f, 1.0f) };
    const float t = clamp((ev + 8.0f) / 4.0f, 0.0f, 7.0f);
    const uint i = min(uint(t), 6u);
    float3 c = lerp(stops[i], stops[i + 1u], t - float(i));
    if (frac(ev) < 0.06f) { c *= 0.75f; }
    // into the raw output's linear space
    return pow(c, 2.2f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_exposure_luminance(uint3 tid: SV_DispatchThreadID)
{
    const ExposureParams p = getBufferAs<ExposureParams>(pc.object_buffer)[0];
    RWTexture2D<float4> out = getStorageImage(p.out);
    uint2 size;
    out.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }
    const float nits = luminance(getTexture(p.hdr).Load(int3(tid.xy, 0)).rgb) / globals.exposure;
    out[tid.xy] = float4(nits > 0.0f ? ev_colour(ev100_of(nits)) : 0.0f, 1.0f);
}
