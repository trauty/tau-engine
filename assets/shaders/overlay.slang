// the overlay's lines and meshes (overlay.h): scene items depth-tested against the view, top items always in front
import tau_overlay;

#include "tau/rhi/shader_shared.h"

[shader("vertex")]
OverlayVertexOut vs_overlay(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID,
                            uint base_instance: SV_StartInstanceLocation)
{ return overlayVertex(vertex_id, instance_id, base_instance); }

[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
void ms_overlay(uint lane: SV_GroupThreadID, uint group: SV_GroupID,
                out vertices OverlayVertexOut verts[TAU_MESHLET_MAX_VERTICES],
                out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES])
{
    const OverlayMeshlet o = overlayMeshlet(group);
    const uint vertex_count = meshlet_vertex_count(o.meshlet);
    const uint triangle_count = meshlet_triangle_count(o.meshlet);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count) { verts[lane] = overlayMeshletVertex(o, lane); }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(o.part, o.meshlet, t);
    }
}

[RenderTargetsConfig]
struct FragmentOut
{
    [RenderTarget("Swapchain")]
    float4 color : SV_Target0;
};

FragmentOut color_out(OverlayVertexOut input)
{
    FragmentOut out;
    out.color = input.color;
    return out;
}

[shader("fragment")]
[Raster("vs_overlay", "TransparentAlpha", 1, 0, "Back")]
FragmentOut fs_overlay_scene(OverlayVertexOut input) { return color_out(input); }

[shader("fragment")]
[Raster("ms_overlay", "TransparentAlpha", 1, 0, "Back")]
FragmentOut fs_overlay_scene_mesh(OverlayVertexOut input) { return color_out(input); }

[shader("fragment")]
[Raster("vs_overlay", "TransparentAlpha", 1, 1, "Back")]
FragmentOut fs_overlay_top(OverlayVertexOut input) { return color_out(input); }

[shader("fragment")]
[Raster("ms_overlay", "TransparentAlpha", 1, 1, "Back")]
FragmentOut fs_overlay_top_mesh(OverlayVertexOut input) { return color_out(input); }
