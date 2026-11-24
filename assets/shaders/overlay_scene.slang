module tau_overlay_scene;
import tau_overlay;

[shader("vertex")]
OverlayVertexOut vs_overlay_scene(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID,
                            uint base_instance: SV_StartInstanceLocation)
{ return overlayVertex(vertex_id, instance_id, base_instance); }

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
