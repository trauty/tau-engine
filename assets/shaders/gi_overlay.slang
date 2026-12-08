// the probe overlay (gi_settings_t.overlay), screen-space quads on the output after post, depth-tested against the
// scene: a dot per probe of the cascades in use and of the local volumes (dimmed until traced, grey when buried), and
// for every RAY_STRIDE-th probe (hashed: a plain stride picks whole lattice planes) of the cascade traced last its
// rays' hits (green: from outside, red: inside geometry) and misses (a line over 0.75 spacings)
import tau_globals;
import tau_probes;
import tau_sampling;
import tau_trace;

#include "tau/rhi/shader_shared.h"

struct OverlayVertex
{
    float4 position : SV_Position;
    float4 color : COLOR;
    // offset from a dot's centre and its radius, in pixels; radius 0: a line
    float3 local : LOCAL;
};

static const float2 CORNERS[6] = { float2(-1.0f, -1.0f), float2(1.0f, -1.0f), float2(1.0f, 1.0f),
                                   float2(-1.0f, -1.0f), float2(1.0f, 1.0f),  float2(-1.0f, 1.0f) };

// outside the clip volume: the triangle is dropped
static const OverlayVertex NONE = { float4(0.0f, 0.0f, 2.0f, 1.0f), float4(0.0f), float3(0.0f) };

float3 palette(uint i)
{
    static const float3 colors[8] = { float3(1.0f, 0.2f, 0.2f), float3(0.2f, 1.0f, 0.2f), float3(0.25f, 0.4f, 1.0f),
                                      float3(1.0f, 1.0f, 0.2f), float3(1.0f, 0.3f, 1.0f), float3(0.2f, 1.0f, 1.0f),
                                      float3(1.0f, 0.6f, 0.2f), float3(0.7f, 0.7f, 0.7f) };
    return colors[i & 7u];
}

// reverse z: a little towards the camera, dots on their surface pass the depth test
float4 clip_of(float3 p)
{
    float4 clip = mul(globals.view_proj, float4(p, 1.0f));
    clip.z *= 1.002f;
    return clip;
}

OverlayVertex dot_vertex(float3 p, float radius, float3 color, uint corner)
{
    float4 clip = clip_of(p);
    if (clip.w <= 1e-4f) { return NONE; }
    const float2 c = CORNERS[corner] * (radius + 0.5f);
    clip.xy += c * 2.0f / float2(globals.render_size) * clip.w;
    OverlayVertex o;
    o.position = clip;
    o.color = float4(color, 1.0f);
    o.local = float3(c, radius + 0.5f);
    return o;
}

// one pixel wide
OverlayVertex line_vertex(float3 a, float3 b, float3 color, uint corner)
{
    const float4 ca = clip_of(a);
    const float4 cb = clip_of(b);
    if (ca.w <= 1e-4f || cb.w <= 1e-4f) { return NONE; }
    const float2 half_size = float2(globals.render_size) * 0.5f;
    float2 dir = cb.xy / cb.w * half_size - ca.xy / ca.w * half_size;
    const float len = length(dir);
    dir = len > 1e-6f ? dir / len : float2(1.0f, 0.0f);
    const float2 side = float2(-dir.y, dir.x) * 0.5f / half_size;
    float4 clip = CORNERS[corner].x > 0.0f ? cb : ca;
    clip.xy += side * CORNERS[corner].y * clip.w;
    OverlayVertex o;
    o.position = clip;
    o.color = float4(color, 1.0f);
    o.local = 0.0f;
    return o;
}

// 6 vertices per probe of every cascade; pc.custom_data: the cascade shown + 1, 0: all
[shader("vertex")]
OverlayVertex vs_gi_overlay_probes(uint vertex_id: SV_VertexID)
{
    if (globals.gi == 0u) { return NONE; }
    GiData* gi = gi_data();
    const uint g = vertex_id / 6u;
    const uint cascade = g / TAU_GI_PROBES_PER_CASCADE;
    if (cascade >= gi.cascade_count || (pc.custom_data != 0u && cascade + 1u != pc.custom_data)) { return NONE; }
    const uint state = ((uint*)gi.probe_state)[g];
    float3 color = palette(cascade);
    // exposed by scrolling, not traced yet
    if (state == 0u) { color *= 0.3f; }
    if ((state & TAU_GI_PROBE_BURIED) != 0u) { color = 0.15f; }
    const GiCascade c = gi.cascades[cascade];
    return dot_vertex(probe_slot_position(c, g % TAU_GI_PROBES_PER_CASCADE), cascade == 0u ? 3.0f : 4.0f, color,
                      vertex_id % 6u);
}

// 6 vertices per probe of local volume pc.custom_data
[shader("vertex")]
OverlayVertex vs_gi_overlay_volume_probes(uint vertex_id: SV_VertexID)
{
    if (globals.gi == 0u) { return NONE; }
    GiData* gi = gi_data();
    if (pc.custom_data >= gi.volume_count) { return NONE; }
    GiVolume* v = gi_volume(gi, pc.custom_data);
    const uint slot = vertex_id / 6u;
    if (slot >= volume_probe_count(v.dims)) { return NONE; }
    const uint state = ((uint*)v.state)[slot];
    float3 color = float3(0.3f, 0.95f, 0.45f);
    // not traced yet
    if (state == 0u) { color *= 0.3f; }
    if ((state & TAU_GI_PROBE_BURIED) != 0u) { color = 0.15f; }
    return dot_vertex(volume_probe_position(v, slot), 3.0f, color, vertex_id % 6u);
}

// 6 vertices per ray of the set traced last; pc.custom_data: TAU_GI_OVERLAY_HITS / MISSES
[shader("vertex")]
OverlayVertex vs_gi_overlay_rays(uint vertex_id: SV_VertexID)
{
    if (globals.gi == 0u) { return NONE; }
    GiData* gi = gi_data();
    if (gi.trace_count == 0u) { return NONE; }
    const uint rays = gi.rays;
    const uint index = vertex_id / 6u;
    const uint slot = index / rays;
    const uint ray = index % rays;
    if (slot >= TAU_GI_PROBES_PER_CASCADE || pcg_hash(slot) % TAU_GI_OVERLAY_RAY_STRIDE != 0u) { return NONE; }
    const uint k = gi.trace_count - 1u;
    const GiCascade c = gi.cascades[gi.trace_sets[k]];
    const float3 origin = probe_slot_position(c, slot);
    const float3 dir = probe_ray_dir(c, ray);
    const uint4 record = hit_records(gi)[(k * TAU_GI_PROBES_PER_CASCADE + slot) * rays + ray];
    TraceHit h;
    const bool hit = unpack_hit(record, h);
    if (hit && (pc.custom_data & TAU_GI_OVERLAY_HITS) != 0u)
    {
        // inside geometry red
        const float3 color = record_outside(record) ? float3(0.2f, 1.0f, 0.3f) : float3(1.0f, 0.15f, 0.1f);
        return dot_vertex(origin + dir * h.t, 2.0f, color, vertex_id % 6u);
    }
    if (!hit && (pc.custom_data & TAU_GI_OVERLAY_MISSES) != 0u)
    {
        return line_vertex(origin, origin + dir * (c.spacing * 0.75f), float3(0.4f, 0.75f, 1.0f), vertex_id % 6u);
    }
    return NONE;
}

[RenderTargetsConfig]
struct FragmentOut
{
    [RenderTarget("Swapchain")]
    float4 color : SV_Target0;
};

FragmentOut shade(OverlayVertex input)
{
    // a dot's round edge
    if (input.local.z > 0.0f && dot(input.local.xy, input.local.xy) > input.local.z * input.local.z) { discard; }
    FragmentOut out;
    out.color = input.color;
    return out;
}

[shader("fragment")]
[Raster("vs_gi_overlay_probes", "Opaque", 1, 0, "None")]
FragmentOut fs_gi_overlay_probes(OverlayVertex input) { return shade(input); }

[shader("fragment")]
[Raster("vs_gi_overlay_volume_probes", "Opaque", 1, 0, "None")]
FragmentOut fs_gi_overlay_volume_probes(OverlayVertex input) { return shade(input); }

[shader("fragment")]
[Raster("vs_gi_overlay_rays", "Opaque", 1, 0, "None")]
FragmentOut fs_gi_overlay_rays(OverlayVertex input) { return shade(input); }
