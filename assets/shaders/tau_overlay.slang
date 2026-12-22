module tau_overlay;

__exported import tau_meshlet;

#include "tau/rhi/shader_shared.h"

public struct OverlayVertexOut
{
    public float4 position : SV_Position;
    public float4 color;
    // pixels from a line's middle, half its width
    public noperspective float2 edge;
};

static const float NEAR_W = 1e-4;
// lines this share nearer than they are: one on a surface is in front of it
static const float DEPTH_BIAS = 0.01f;

float4 overlayColor(float4 color) { return float4(color.rgb, color.a * asfloat(pc.texture_id)); }

// lines (pc.material_buffer) drawn per instance (pc.object_buffer), pc.custom_data: the width's bits,
// pc.texture_id: the alpha's
public OverlayVertexOut overlayVertex(uint vertex_id, uint instance_id)
{
    OverlayInstance instance = getBufferAs<OverlayInstance>(pc.object_buffer)[instance_id];
    OverlayVertexOut out;

    // 6 vertices per segment, a quad around it in screen space
    OverlayLine line = getBufferAs<OverlayLine>(pc.material_buffer)[vertex_id / 6];
    uint corner = vertex_id % 6;

    float4 clip_a = mul(globals.view_proj, mul(instance.model, float4(line.a.xyz, 1.0f)));
    float4 clip_b = mul(globals.view_proj, mul(instance.model, float4(line.b.xyz, 1.0f)));

    out.color = overlayColor(line.color * instance.color);
    out.edge = float2(0.0f);
    if (clip_a.w < NEAR_W && clip_b.w < NEAR_W)
    {
        out.position = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return out;
    }

    // one end behind the camera: slide it along the segment
    if (clip_a.w < NEAR_W) { clip_a = lerp(clip_a, clip_b, (NEAR_W - clip_a.w) / (clip_b.w - clip_a.w)); }
    if (clip_b.w < NEAR_W) { clip_b = lerp(clip_b, clip_a, (NEAR_W - clip_b.w) / (clip_a.w - clip_b.w)); }

    float2 half_size = float2(globals.render_size) * 0.5f;
    float2 dir = clip_b.xy / clip_b.w * half_size - clip_a.xy / clip_a.w * half_size;
    float len = length(dir);
    dir = len > 1e-6f ? dir / len : float2(1.0f, 0.0f);
    // half a pixel more on both sides for the smooth edge
    float half_width = asfloat(pc.custom_data) * 0.5f;
    float2 offset = float2(-dir.y, dir.x) * (half_width + 0.5f) / half_size;

    bool at_b = corner == 2 || corner == 4 || corner == 5;
    // counter-clockwise on screen, the front face
    float side = (corner == 1 || corner == 2 || corner == 4) ? 1.0f : -1.0f;

    float4 clip = at_b ? clip_b : clip_a;
    clip.xy += offset * side * clip.w;
    clip.z *= 1.0f + DEPTH_BIAS;
    out.position = clip;
    out.edge = float2(side * (half_width + 0.5f), half_width);
    return out;
}

// meshes: a workgroup per level-0 meshlet (x) and instance (y) of the part in pc.custom_data
public struct OverlayMeshlet
{
    public OverlayInstance instance;
    public MeshPart part;
    public Meshlet meshlet;
};

public OverlayMeshlet overlayMeshlet(uint2 group)
{
    OverlayMeshlet o;
    o.instance = getBufferAs<OverlayInstance>(pc.object_buffer)[group.y];
    o.part = getBufferAs<MeshPart>(globals.mesh_parts)[pc.custom_data];
    o.meshlet = part_meshlet(o.part, 0, group.x);
    return o;
}

public OverlayVertexOut overlayMeshletVertex(OverlayMeshlet o, uint local)
{
    const uint v = meshlet_vertex(o.part, o.meshlet, local);
    const float3 position = part_position(o.part, v);
    OverlayVertexOut out;
    out.position = mul(globals.view_proj, mul(o.instance.model, float4(position, 1.0f)));
    out.color = overlayColor(o.instance.color);
    out.edge = float2(0.0f, 1.0f);
    return out;
}

public struct OverlayBallOut
{
    public float4 position : SV_Position;
    public float4 color;
    public float3 normal;
    public float3 to_camera;
};

// a unit sphere's grid without buffers, both sides seen
public OverlayBallOut overlayBallVertex(uint vertex_id, uint instance_id)
{
    const OverlayInstance instance = getBufferAs<OverlayInstance>(pc.object_buffer)[instance_id];
    static const uint2 CORNERS[6] = {uint2(0, 0), uint2(0, 1), uint2(1, 1), uint2(0, 0), uint2(1, 1), uint2(1, 0)};
    const uint cell = vertex_id / 6;
    const uint2 at = uint2(cell % TAU_OVERLAY_BALL_SEGMENTS, cell / TAU_OVERLAY_BALL_SEGMENTS) + CORNERS[vertex_id % 6];
    const float around = float(at.x) / float(TAU_OVERLAY_BALL_SEGMENTS) * 6.28318531f;
    const float down = float(at.y) / float(TAU_OVERLAY_BALL_RINGS) * 3.14159265f;
    const float3 local = float3(sin(down) * cos(around), cos(down), sin(down) * sin(around));

    const float4 world = mul(instance.model, float4(local, 1.0f));
    OverlayBallOut out;
    out.position = mul(globals.view_proj, world);
    out.color = overlayColor(instance.color);
    out.normal = mul(instance.model, float4(local, 0.0f)).xyz;
    out.to_camera = globals.camera_pos.xyz - world.xyz;
    return out;
}
