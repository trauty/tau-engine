// the editor's selection outline: visible edges at full strength from the visibility buffer, edges behind geometry
// dimmed from a mask the outlined instances are drawn into without depth test
//   ms_outline_mask + fs_outline_mask: a workgroup per outlined level-0 meshlet into an RGBA8 mask (r selected,
//   g highlight; b, a the same for a transparent instance in front of the opaque depth: the transparent
//   domain is not in the visibility buffer)
//   vs_outline + fs_outline: full screen, blended onto the output where a flagged surface ends within 2 px
import tau_meshlet;

#include "tau/rhi/shader_shared.h"

static const int RADIUS = 2;

OutlineParams* params() { return (OutlineParams*)pc.object_buffer; }

struct MaskVertex
{
    float4 position : SV_Position;
    nointerpolation uint flag : FLAG;
};

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void ms_outline_mask(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID, out vertices MaskVertex verts[64],
                     out indices uint3 tris[124])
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
    const bool transparent = (getBufferAs<MaterialRow>(globals.material_rows)[inst.material].flags &
                              TAU_MATERIAL_DOMAIN_MASK) == TAU_MATERIAL_DOMAIN_TRANSPARENT;
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count)
    {
        const uint v = meshlet_vertex(part, m, lane);
        float* positions = (float*)part.positions;
        const float3 position = float3(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
        MaskVertex o;
        o.position = mul(globals.view_proj, float4(mul(inst.world, float4(position, 1.0f)), 1.0f));
        o.flag = e.y >> 31 | (transparent ? 2u : 0u);
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += 64) { tris[t] = meshlet_local_triangle(part, m, t); }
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
    MaskOut o;
    const float2 bit = (v.flag & 1u) == 0u ? float2(1.0f, 0.0f) : float2(0.0f, 1.0f);
    // reverse z: in front of the opaque surface
    const bool shown =
        (v.flag & 2u) != 0u && v.position.z >= getTexture(params().depth).Load(int3(int2(v.position.xy), 0)).r;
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
    const float2 uv = float2((vertex_id << 1) & 2, vertex_id & 2);
    o.position = float4(uv * 2.0f - 1.0f, 0.0f, 1.0f);
    return o;
}

[RenderTargetsConfig]
struct OutlineOut
{
    [RenderTarget("Swapchain")]
    float4 color : SV_Target0;
};

bool slot_bit(uint64_t bits, uint slot)
{ return bits != 0 && ((((uint*)bits)[slot >> 5] >> (slot & 31u)) & 1u) != 0u; }

// bit 0 selected, bit 1 highlight: the visible surface at a pixel, flagged transparent ones in front of it
uint visible_flags(OutlineParams* p, int2 q)
{
    const float2 g = getStorageImage(p.mask)[q].ba;
    const uint front = (g.x > 0.0f ? 1u : 0u) | (g.y > 0.0f ? 2u : 0u);
    const uint id = getStorageImageUint(p.vis)[q];
    if (id == TAU_VIS_NONE) { return front; }
    const uint slot = ((uint2*)p.clusters)[id >> TAU_MESHLET_TRIANGLE_BITS].x;
    if (slot >= p.slot_count) { return front; }
    return front | (slot_bit(p.selected_bits, slot) ? 1u : 0u) | (slot_bit(p.highlight_bits, slot) ? 2u : 0u);
}

// every flagged surface at a pixel, hidden ones included
uint mask_flags(OutlineParams* p, int2 q)
{
    const float2 m = getStorageImage(p.mask)[q].rg;
    return (m.r > 0.0f ? 1u : 0u) | (m.g > 0.0f ? 2u : 0u);
}

[shader("fragment")]
[Raster("vs_outline", "TransparentAlpha", 0, 0, "None")]
OutlineOut fs_outline(OutlineVertex v)
{
    OutlineParams* p = params();
    const int2 size = int2(p.render_size);
    const int2 px = clamp(int2(v.position.xy * p.scale), int2(0), size - 1);

    // the mask holds every flagged pixel: nothing near, nothing to do
    uint mask_or = 0u;
    for (int dy = -RADIUS; dy <= RADIUS; dy++)
    {
        for (int dx = -RADIUS; dx <= RADIUS; dx++)
        {
            if (dx * dx + dy * dy > RADIUS * RADIUS + 1) { continue; }
            mask_or |= mask_flags(p, clamp(px + int2(dx, dy), int2(0), size - 1));
        }
    }
    if (mask_or == 0u) { discard; }

    const uint mask_center = mask_flags(p, px);
    const uint vis_center = visible_flags(p, px);
    uint vis_or = 0u;
    for (int dy = -RADIUS; dy <= RADIUS; dy++)
    {
        for (int dx = -RADIUS; dx <= RADIUS; dx++)
        {
            if (dx * dx + dy * dy > RADIUS * RADIUS + 1) { continue; }
            vis_or |= visible_flags(p, clamp(px + int2(dx, dy), int2(0), size - 1));
        }
    }

    // visible edges full, hidden ones dimmed; the highlight above the selection
    const uint strong = vis_or & ~vis_center;
    const uint dim = mask_or & ~mask_center;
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
