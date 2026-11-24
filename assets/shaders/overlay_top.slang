module tau_overlay_top;
import tau_overlay;

[shader("vertex")]
OverlayVertexOut vs_overlay_top(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID,
                            uint base_instance: SV_StartInstanceLocation)
{ return overlayVertex(vertex_id, instance_id, base_instance); }

[RenderTargetsConfig]
struct FragmentOut
{
    [RenderTarget("Swapchain")]
    float4 color : SV_Target0;
};

[shader("fragment")]
[Raster("vs_overlay_top", "TransparentAlpha", 1, 1, "Back")]
FragmentOut fs_overlay_top(OverlayVertexOut input)
{
    FragmentOut out;
    out.color = input.color;
    return out;
}
