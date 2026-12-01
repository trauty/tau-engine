// the GI's probe passes (gi.h): the world exposure, the scrolled-in probes' reset, the probe rays with their cache
// requests
import tau_globals;
import tau_probes;
import tau_radiance_cache;
import tau_trace;

#include "tau/rhi/shader_shared.h"

// a load takes the main view's exposure for the world data (P7.3 follows it)
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_gi_begin(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    GiState* state = (GiState*)gi.state;
    if ((gi.flags & TAU_GI_RESET) != 0u || !(state.world_exposure > 0.0f)) { state.world_exposure = globals.exposure; }
}

// a probe whose slot now maps to a world coordinate outside last frame's window was just exposed: no history
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_gi_probe_reset(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    const uint g = tid.x;
    if (g >= TAU_GI_CASCADES * TAU_GI_PROBES_PER_CASCADE) { return; }
    const uint cascade = g / TAU_GI_PROBES_PER_CASCADE;
    const int3 origin = gi.cascades[cascade].origin;
    const int3 prev = gi.prev_origin[cascade].xyz;
    if (all(origin == prev)) { return; }
    const int3 w = probe_world_from_slot(origin, probe_slot_coords(g % TAU_GI_PROBES_PER_CASCADE));
    if (any(w < prev) || any(w >= prev + TAU_GI_PROBE_DIM)) { ((uint*)gi.probe_state)[g] = 0u; }
}

// a thread per ray of the traced set pc.custom_data: its hit record, and front-face hits into the cache (back faces:
// the probe sits inside geometry)
[shader("compute")]
[numthreads(TAU_GI_TRACE_GROUP, 1, 1)]
void cs_gi_probe_trace(uint3 tid: SV_DispatchThreadID)
{
    GiData* gi = gi_data();
    const uint k = pc.custom_data;
    const uint rays = gi.rays;
    const uint slot = tid.x / rays;
    const uint ray = tid.x % rays;
    if (slot >= TAU_GI_PROBES_PER_CASCADE) { return; }

    const uint cascade = gi.trace_sets[k];
    const uint g = probe_global(cascade, slot);
    uint* state = (uint*)gi.probe_state;
    // inside geometry: no rays until its cascade scrolls
    if ((state[g] & TAU_GI_PROBE_BURIED) != 0u) { return; }
    const GiCascade c = gi.cascades[cascade];
    const float3 origin = probe_slot_position(c, slot);
    const float3 dir = probe_ray_dir(c, ray);

    TraceHit hit;
    const bool any_hit = trace_closest(origin, dir, TAU_GI_PROBE_RAY_DIST, TAU_RAY_MASK_OPAQUE, hit);
    const uint probe = k * TAU_GI_PROBES_PER_CASCADE + slot;
    hit_records(gi)[probe * rays + ray] = pack_hit(hit, any_hit);
    if (any_hit && hit.front_face)
    {
        float3 n = hit_geo_normal(hit);
        if (dot(n, dir) > 0.0f) { n = -n; }
        const uint cls = hit_row(hit.instance).material_class;
        const uint bin = cls < TAU_MATERIAL_CLASS_MAX && (gi.class_bins >> cls & 1u) != 0u ? cls : TAU_GI_PLAIN_BIN;
        cache_insert_and_request(gi, origin + dir * hit.t, n, (probe << 6) | ray, bin);
    }
    // updates since the probe was exposed
    if (ray == 0u) { state[g] = min(state[g] + 1u, 0xFFFFu); }
}
