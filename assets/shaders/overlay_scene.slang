module tau_overlay_scene;
import tau_overlay;

[shader("vertex")]
OverlayVertexOut vs_overlay_scene(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID,
                            uint base_instance: SV_StartInstanceLocation)
{ return overlayVertex(vertex_id, instance_id, base_instance); }

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void ms_overlay_scene(uint lane: SV_GroupThreadID, uint group: SV_GroupID, out vertices OverlayVertexOut verts[64],
                     out indices uint3 tris[124])
{
    const OverlayMeshlet o = overlayMeshlet(group);
    const uint vertex_count = meshlet_vertex_count(o.meshlet);
    const uint triangle_count = meshlet_triangle_count(o.meshlet);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count) { verts[lane] = overlayMeshletVertex(o, lane); }
    for (uint t = lane; t < triangle_count; t += 64) { tris[t] = meshlet_local_triangle(o.part, o.meshlet, t); }
}

[RenderTargetsConfig]
struct FragmentOut
{
    [RenderTarget("Swapchain")]
    float4 color : SV_Target0;
};

[shader("fragment")]
[Raster("vs_overlay_scene", "TransparentAlpha", 1, 0, "Back")]
FragmentOut fs_overlay_scene(OverlayVertexOut input)
{
    FragmentOut out;
    out.color = input.color;
    return out;
}

[shader("fragment")]
[Raster("ms_overlay_scene", "TransparentAlpha", 1, 0, "Back")]
FragmentOut fs_overlay_scene_mesh(OverlayVertexOut input)
{
    FragmentOut out;
    out.color = input.color;
    return out;
}
