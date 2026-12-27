// the editor's selection outline, drawn after the anti-aliasing: visible edges at full strength, edges behind geometry
// dimmed, both from a mask the outlined instances are drawn into without depth test and without the jitter
//   ms_outline_mask + fs_outline_mask: a workgroup per outlined level-0 meshlet into an RGBA8 mask (r selected,
//   g highlight; b, a the same where the instance is visible: its own surface in the visibility buffer, or in front of
//   the scene's depth there (a silhouette pixel the jittered raster missed; the transparent domain); a masked
//   material's alpha test from its row's [RayAlpha] values; a TAU_INSTANCE_CLIPPED instance clipped at its plane;
//   vs_outline_mask without mesh shaders: an entry's triangle slots (tau_meshlet)
//   vs_outline + fs_outline: full screen, blended onto the output where a flagged surface ends within 2 px
import tau_meshlet;
import tau_sway;
import tau_view;

#include "tau/rhi/shader_shared.h"

static const int RADIUS = 2;

OutlineParams* params() { return (OutlineParams*)pc.object_buffer; }

struct MaskVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    // bit 0 the highlight, bit 1 the masked domain
    nointerpolation uint flag : FLAG;
    nointerpolation uint slot : SLOT;
    nointerpolation uint material : MATERIAL;
    float clip : SV_ClipDistance0;
};

// a clipped instance's kept side (>= 0)
float clip_distance(OutlineParams* p, Instance* inst, uint slot, float3 w)
{
    if ((inst.flags & TAU_INSTANCE_CLIPPED) == 0u || p.planes == 0) { return 1.0f; }
    const float4 plane = ((float4*)p.planes)[slot];
    return dot(plane.xyz, w) + plane.w;
}

// transparent meshes do not sway
float3 mask_vertex(Instance* inst, uint domain, float3 position)
{
    return domain == TAU_MATERIAL_DOMAIN_TRANSPARENT ? mul(inst.world, float4(position, 1.0f))
                                                     : instance_vertex(inst, position);
}

[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_outline_mask")]
void ms_outline_mask(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                     out vertices MaskVertex verts[TAU_MESHLET_MAX_VERTICES],
                     out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES])
{
    OutlineParams* p = params();
    const uint index = gid.y * p.groups_x + gid.x;
    if (index >= p.entry_count)
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    const uint2 e = ((uint2*)p.entries)[index];
    Instance* inst = (Instance*)globals.instances + e.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = part_meshlet(part, 0, e.y & 0x7FFFFFFFu);
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    const uint domain =
        getBufferAs<MaterialRow>(globals.material_rows)[inst.material].flags & TAU_MATERIAL_DOMAIN_MASK;
    const bool masked = domain == TAU_MATERIAL_DOMAIN_MASKED;
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count)
    {
        const uint v = meshlet_vertex(part, m, lane);
        const float3 w = mask_vertex(inst, domain, part_position(part, v));
        MaskVertex o;
        o.position = mul(globals.view_proj, float4(w, 1.0f));
        o.clip = clip_distance(p, inst, e.x, w);
        o.uv = masked ? getBufferAs<float2>(part.uvs)[v] : float2(0.0f);
        o.flag = e.y >> 31 | (masked ? 2u : 0u);
        o.slot = e.x;
        o.material = inst.material;
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
    }
}

[shader("vertex")]
MaskVertex vs_outline_mask(uint vid: SV_VulkanVertexID, uint instance: SV_InstanceID)
{
    OutlineParams* p = params();
    const SlotCorner s = group_corner(vid);
    const uint index = instance * p.groups_x + s.group;
    MaskVertex o;
    o.position = SLOT_CULLED;
    o.clip = 1.0f;
    o.uv = float2(0.0f);
    o.flag = 0u;
    o.slot = 0u;
    o.material = 0u;
    if (index >= p.entry_count) { return o; }
    const uint2 e = ((uint2*)p.entries)[index];
    Instance* inst = (Instance*)globals.instances + e.x;
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = part_meshlet(part, 0, e.y & 0x7FFFFFFFu);
    uint v;
    if (!slot_vertex(part, m, s, v)) { return o; }
    const uint domain =
        getBufferAs<MaterialRow>(globals.material_rows)[inst.material].flags & TAU_MATERIAL_DOMAIN_MASK;
    const bool masked = domain == TAU_MATERIAL_DOMAIN_MASKED;
    const float3 w = mask_vertex(inst, domain, part_position(part, v));
    o.position = mul(globals.view_proj, float4(w, 1.0f));
    o.clip = clip_distance(p, inst, e.x, w);
    o.uv = masked ? getBufferAs<float2>(part.uvs)[v] : float2(0.0f);
    o.flag = e.y >> 31 | (masked ? 2u : 0u);
    o.slot = e.x;
    o.material = inst.material;
    return o;
}

[RenderTargetsConfig]
struct MaskOut
{
    [RenderTarget("RGBA8_UNORM")]
    float4 mask : SV_Target0;
};

[shader("fragment")]
[Raster("ms_outline_mask", "TransparentAdd", 0, 0, "None")]
MaskOut fs_outline_mask(MaskVertex v)
{
    OutlineParams* p = params();
    if ((v.flag & 2u) != 0u)
    {
        const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[v.material];
        const float a = row.alpha_tex == TAU_BINDLESS_NONE
                            ? 1.0f
                            : getTexture(row.alpha_tex).Sample(getSampler(row.alpha_sampler), v.uv).a;
        if (a * row.alpha_scale < row.alpha_cutoff) { discard; }
    }
    const int2 q = int2(v.position.xy);
    const uint id = getStorageImageUint(p.vis)[q];
    // reverse z: in front of what the scene shows there
    const bool shown = (id != TAU_VIS_NONE && ((uint2*)p.clusters)[id >> TAU_MESHLET_TRIANGLE_BITS].x == v.slot) ||
                       v.position.z >= getTexture(p.depth).Load(int3(q, 0)).r;
    const float2 bit = (v.flag & 1u) == 0u ? float2(1.0f, 0.0f) : float2(0.0f, 1.0f);
    MaskOut o;
    o.mask = float4(bit, shown ? bit : float2(0.0f));
    return o;
}

struct OutlineVertex
{
    float4 position : SV_Position;
};

[shader("vertex")]
OutlineVertex vs_outline(uint vertex_id: SV_VertexID)
{
    OutlineVertex o;
    o.position = fullscreen_position(vertex_id);
    return o;
}

[RenderTargetsConfig]
struct OutlineOut
{
    [RenderTarget("Swapchain")]
    float4 color : SV_Target0;
};

// bits 0, 1 every flagged surface at a pixel (selected, highlight), hidden ones included; bits 2, 3 the visible ones
uint mask_flags(OutlineParams* p, int2 q)
{
    const float4 m = getStorageImage(p.mask)[q];
    return (m.r > 0.0f ? 1u : 0u) | (m.g > 0.0f ? 2u : 0u) | (m.b > 0.0f ? 4u : 0u) | (m.a > 0.0f ? 8u : 0u);
}

[shader("fragment")]
[Raster("vs_outline", "TransparentAlpha", 0, 0, "None")]
OutlineOut fs_outline(OutlineVertex v)
{
    OutlineParams* p = params();
    const int2 size = int2(p.render_size);
    const int2 px = clamp(int2(v.position.xy * p.scale), int2(0), size - 1);

    uint near = 0u;
    for (int dy = -RADIUS; dy <= RADIUS; dy++)
    {
        for (int dx = -RADIUS; dx <= RADIUS; dx++)
        {
            if (dx * dx + dy * dy > RADIUS * RADIUS + 1) { continue; }
            near |= mask_flags(p, clamp(px + int2(dx, dy), int2(0), size - 1));
        }
    }
    if (near == 0u) { discard; }

    // visible edges full, hidden ones dimmed; the highlight above the selection
    const uint center = mask_flags(p, px);
    const uint strong = (near & ~center) >> 2;
    const uint dim = near & ~center & 3u;
    OutlineOut o = {};
    if ((strong & 2u) != 0u) { o.color = float4(p.highlight_color.rgb, 1.0f); }
    else if ((strong & 1u) != 0u) { o.color = float4(p.selected_color.rgb, 1.0f); }
    else if ((dim & 2u) != 0u) { o.color = float4(p.highlight_color.rgb, p.hidden_alpha); }
    else if ((dim & 1u) != 0u) { o.color = float4(p.selected_color.rgb, p.hidden_alpha); }
    else
    {
        discard;
    }
    return o;
}
