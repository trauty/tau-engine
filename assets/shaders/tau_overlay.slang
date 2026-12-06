module tau_overlay;

__exported import tau_meshlet;

public struct OverlayVertexOut
{
    public float4 position : SV_Position;
    public float4 color;
};

static const float NEAR_W = 1e-4;

// lines: 6 vertices per segment, an instance per item (base_instance: its index)
public OverlayVertexOut overlayVertex(uint vertex_id, uint instance_id, uint base_instance)
{
    OverlayItem item = getBufferAs<OverlayItem>(pc.object_buffer)[instance_id + base_instance];
    OverlayVertexOut out;

    // 6 vertices per segment, a quad around it in screen space
    OverlayLine line = getBufferAs<OverlayLine>(item.vertices)[vertex_id / 6];
    uint corner = vertex_id % 6;

    float4 clip_a = unjittered(mul(globals.view_proj, mul(item.model, float4(line.a.xyz, 1.0f))));
    float4 clip_b = unjittered(mul(globals.view_proj, mul(item.model, float4(line.b.xyz, 1.0f))));

    out.color = line.color * item.color;
    if (clip_a.w < NEAR_W && clip_b.w < NEAR_W)
    {
        out.position = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return out;
    }

    // one end behind the camera: slide it along the segment
    if (clip_a.w < NEAR_W) { clip_a = lerp(clip_a, clip_b, (NEAR_W - clip_a.w) / (clip_b.w - clip_a.w)); }
    if (clip_b.w < NEAR_W) { clip_b = lerp(clip_b, clip_a, (NEAR_W - clip_b.w) / (clip_a.w - clip_b.w)); }

    float2 half_size = item.viewport_size * 0.5f;
    float2 dir = clip_b.xy / clip_b.w * half_size - clip_a.xy / clip_a.w * half_size;
    float len = length(dir);
    dir = len > 1e-6f ? dir / len : float2(1.0f, 0.0f);
    float2 offset = float2(-dir.y, dir.x) * (item.line_width * 0.5f) / half_size;

    bool at_b = corner == 2 || corner == 4 || corner == 5;
    // counter-clockwise on screen, the front face
    float side = (corner == 1 || corner == 2 || corner == 4) ? 1.0f : -1.0f;

    float4 clip = at_b ? clip_b : clip_a;
    clip.xy += offset * side * clip.w;
    out.position = clip;
    return out;
}

// meshes: a workgroup per level-0 meshlet of the item's part (pc.custom_data: the item's index)
public struct OverlayMeshlet
{
    public OverlayItem item;
    public MeshPart part;
    public Meshlet meshlet;
};

public OverlayMeshlet overlayMeshlet(uint group)
{
    OverlayMeshlet o;
    o.item = getBufferAs<OverlayItem>(pc.object_buffer)[pc.custom_data];
    o.part = getBufferAs<MeshPart>(globals.mesh_parts)[o.item.part];
    o.meshlet = part_meshlet(o.part, 0, group);
    return o;
}

public OverlayVertexOut overlayMeshletVertex(OverlayMeshlet o, uint local)
{
    const uint v = meshlet_vertex(o.part, o.meshlet, local);
    float* positions = (float*)o.part.positions;
    const float3 position = float3(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    OverlayVertexOut out;
    out.position = unjittered(mul(globals.view_proj, mul(o.item.model, float4(position, 1.0f))));
    out.color = o.item.color;
    return out;
}
