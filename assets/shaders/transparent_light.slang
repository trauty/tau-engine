// the GI at the vertices of transparent meshes (transparency.cpp): the probes' irradiance as two-band SH at each vertex
// of a meshlet, blended into what it was. The froxels' grid moves with the camera and its layers are metres thick far
// away: light from it swings over a surface the camera goes to or from
import tau_globals;
import tau_irradiance;
import tau_meshlet;
import tau_sh;

#include "tau/rhi/shader_shared.h"

float3 vertex_normal(MeshPart part, uint v)
{
    float* n = (float*)part.normals;
    return float3(n[v * 3], n[v * 3 + 1], n[v * 3 + 2]);
}

[shader("compute")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
void cs_transparent_light(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    TransparentLightParams* p = (TransparentLightParams*)pc.object_buffer;
    const TransparentLightEntry e = ((TransparentLightEntry*)p.entries)[group.x];
    const Instance inst = getBufferAs<Instance>(globals.instances)[e.instance];
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    if (globals.gi == 0u || e.meshlet >= part.lods[0].meshlet_count) { return; }
    const Meshlet m = part_meshlet(part, 0u, e.meshlet);
    if (lane >= meshlet_vertex_count(m)) { return; }
    const uint v = meshlet_vertex(part, m, lane);
    const float3 pos = mul(inst.world, float4(part_position(part, v), 1.0f));
    const float3 nw = mul(inst.normal, float4(vertex_normal(part, v), 0.0f));
    const float3 n = nw / max(length(nw), 1e-8f);

    GiData* gi = (GiData*)globals.gi;
    float3 e_pos[3], e_neg[3];
    // not moved off the surface: a ball on a floor would read the light under it
    sample_irradiance_point(gi, pos, e_pos, e_neg);
    const float to_raw = 1.0f / gi_world_exposure(gi);
    float4 sh[3];
    sh_from_axes(e_pos, e_neg, to_raw, sh);
    // two bands lose a tenth and more of light from one side: scaled to what arrives around the vertex's normal
    float3 arrives = 0.0f;
    [ForceUnroll]
    for (uint a = 0; a < 3; ++a) { arrives += (n[a] >= 0.0f ? e_pos[a] : e_neg[a]) * (n[a] * n[a] * to_raw); }
    [ForceUnroll]
    for (uint ch = 0; ch < 3; ++ch)
    {
        const float shown = sh_irradiance_over_pi(sh[ch], n);
        if (shown > 0.0f) { sh[ch] *= clamp(arrives[ch] / shown, 0.75f, 1.5f); }
    }
    TransparentVertexLight* light =
        (TransparentVertexLight*)p.light + uint64_t(e.light) * TAU_MESHLET_MAX_VERTICES + lane;
    [ForceUnroll]
    for (uint ch = 0; ch < 3; ++ch)
    {
        const float4 last = light.sh[ch];
        const float4 now = e.fresh != 0u || !all(isfinite(last)) ? sh[ch] : lerp(last, sh[ch], p.blend);
        light.sh[ch] = all(isfinite(now)) ? now : 0.0f;
    }
}
