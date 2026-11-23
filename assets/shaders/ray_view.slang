import tau_globals;

#include "tau/rhi/shader_shared.h"

// one primary ray per pixel through the world's TLAS, independent of any raster pass
// hits: t and the hit triangle's geometric normal facing the ray (t = -1 on a miss), what another engine casting
// the same rays has to match; the views draw raw values for the LDR output
struct RayHit
{
    float t;
    float3 normal;
    uint instance;
    bool masked;
};

float3 srgb_to_linear(float3 c)
{
    return select(c <= 0.04045f, c / 12.92f, pow((c + 0.055f) / 1.055f, 2.4f));
}

float3 instance_color(uint id)
{
    uint h = id * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return float3(h & 0xFFu, (h >> 8) & 0xFFu, (h >> 16) & 0xFFu) / 255.0f * 0.8f + 0.2f;
}

// the opaque mask: what the GI and reflections will see
RayHit trace_primary(float3 origin, float3 dir)
{
    RayHit hit = { -1.0f, float3(0.0f), 0xFFFFFFFFu, false };
    if (globals.tlas == 0) { return hit; }

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0f;
    ray.TMax = 1e30f;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(RaytracingAccelerationStructure(globals.tlas), RAY_FLAG_NONE, TAU_RAY_MASK_OPAQUE, ray);
    while (q.Proceed()) {}
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) { return hit; }

    hit.instance = q.CommittedInstanceID();
    const Instance inst = getBufferAs<Instance>(globals.instances)[hit.instance];
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const uint first = part.lods[0].first_index + q.CommittedPrimitiveIndex() * 3;
    const Buffer<uint> indices = getBufferAs<uint>(part.indices);
    const Buffer<float3> positions = getBufferAs<float3>(part.positions);
    const float3 p0 = positions[indices[first]];
    const float3 p1 = positions[indices[first + 1]];
    const float3 p2 = positions[indices[first + 2]];
    float3 n = normalize(mul(inst.normal, float4(cross(p1 - p0, p2 - p0), 0.0f)));
    hit.t = q.CommittedRayT();
    hit.normal = dot(n, dir) > 0.0f ? -n : n;
    const MaterialRow material = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    hit.masked = (material.flags & TAU_MATERIAL_ALPHA_MASK) == TAU_MATERIAL_ALPHA_MASKED;
    return hit;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
    const RayViewParams p = getBufferAs<RayViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    // reverse z: any depth in (0, 1] lies on the ray
    const float2 uv = (float2(tid.xy) + 0.5f) / float2(size);
    const float4 w = mul(globals.inv_view_proj, float4(uv * 2.0f - 1.0f, 0.5f, 1.0f));
    const float3 origin = globals.camera_pos.xyz;
    const float3 dir = normalize(w.xyz / w.w - origin);

    const RayHit hit = trace_primary(origin, dir);
    getStorageImage(p.hits)[tid.xy] = float4(hit.t, hit.normal);
    getStorageImageUint(p.masked)[tid.xy] = hit.masked ? 1u : 0u;
    getStorageImageUint(p.instance)[tid.xy] = hit.instance;

    float3 c = float3(0.0f);
    if (hit.t >= 0.0f)
    {
        switch (p.view)
        {
        // log scale, white at 0.25 m, black past 250 m
        case TAU_DEBUG_VIEW_RAY_DISTANCE: c = 1.0f - saturate(log2(max(hit.t, 0.25f) / 0.25f) / log2(1e3f)); break;
        case TAU_DEBUG_VIEW_RAY_INSTANCE: c = instance_color(hit.instance); break;
        default: c = hit.normal * 0.5f + 0.5f; break;
        }
    }
    // the output encodes sRGB: these values land in it as they are
    color[tid.xy] = float4(srgb_to_linear(c), 1.0f);
}
