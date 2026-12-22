// the overlay's lines and meshes (overlay.h): scene items depth-tested against the view, top items always in front
import tau_overlay;

#include "tau/rhi/shader_shared.h"

[shader("vertex")]
OverlayVertexOut vs_overlay(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID)
{ return overlayVertex(vertex_id, instance_id); }

[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_overlay_mesh")]
void ms_overlay(uint lane: SV_GroupThreadID, uint2 group: SV_GroupID,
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

// without mesh shaders: a meshlet's triangle slots (tau_meshlet)
[shader("vertex")]
OverlayVertexOut vs_overlay_mesh(uint vid: SV_VulkanVertexID, uint instance_id: SV_InstanceID)
{
    const SlotCorner s = group_corner(vid);
    const OverlayMeshlet o = overlayMeshlet(uint2(s.group, instance_id));
    if (s.triangle >= meshlet_triangle_count(o.meshlet))
    {
        OverlayVertexOut out;
        out.position = SLOT_CULLED;
        out.color = float4(0.0f);
        out.edge = float2(0.0f);
        return out;
    }
    return overlayMeshletVertex(o, meshlet_local_triangle(o.part, o.meshlet, s.triangle)[s.corner]);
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
    out.color.a *= saturate(input.edge.y + 0.5f - abs(input.edge.x));
    return out;
}

// a ball's surface: this much of its colour where it faces the camera, all of it at the edge
static const float BALL_FILL = 0.1f;

[shader("vertex")]
OverlayBallOut vs_overlay_ball(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID)
{ return overlayBallVertex(vertex_id, instance_id); }

FragmentOut ball_out(OverlayBallOut input)
{
    const float facing = abs(dot(normalize(input.normal), normalize(input.to_camera)));
    const float rim = pow(1.0f - facing, 3.0f);
    FragmentOut out;
    out.color = input.color;
    out.color.a *= lerp(BALL_FILL, 1.0f, rim) * saturate(facing / max(fwidth(facing), 1e-5f));
    return out;
}

[shader("fragment")]
[Raster("vs_overlay_ball", "TransparentAlpha", 1, 0, "None")]
FragmentOut fs_overlay_scene_ball(OverlayBallOut input) { return ball_out(input); }

[shader("fragment")]
[Raster("vs_overlay_ball", "TransparentAlpha", 1, 0, "None")]
FragmentOut fs_overlay_top_ball(OverlayBallOut input) { return ball_out(input); }

[shader("fragment")]
[Raster("vs_overlay", "TransparentAlpha", 1, 0, "Back")]
FragmentOut fs_overlay_scene(OverlayVertexOut input) { return color_out(input); }

[shader("fragment")]
[Raster("ms_overlay", "TransparentAlpha", 1, 0, "Back")]
FragmentOut fs_overlay_scene_mesh(OverlayVertexOut input) { return color_out(input); }

[shader("fragment")]
[Raster("vs_overlay", "TransparentAlpha", 1, 0, "Back")]
FragmentOut fs_overlay_top(OverlayVertexOut input) { return color_out(input); }

[shader("fragment")]
[Raster("ms_overlay", "TransparentAlpha", 1, 1, "Back")]
FragmentOut fs_overlay_top_mesh(OverlayVertexOut input) { return color_out(input); }
