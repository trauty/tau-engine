// view regions (regions.h): the main view's pixels on a link's surface become the region the link shows
//   cs_region_mask: per pixel of a level's parents (level 1: every pixel, the image's 0s written too) the region whose
//     surface instance it shows, the regions' pixel counts and rectangles
//   cs_region_args: a level's classify dispatches over their rectangles (empty: none)
//   vs / fs_region_reset: the level's pixels emptied (no cluster, depth 0) for its regions' prepasses
//   cs_region_normals: after the resolves, the region pixels' normals into the view's camera space (the G-buffer
//     holds the far side as the main camera sees it)
import tau_globals;
import tau_gbuffer;
import tau_view;

#include "tau/rhi/shader_shared.h"

RegionParams* params() { return (RegionParams*)pc.object_buffer; }

groupshared uint gs_count[TAU_REGIONS_MAX];
groupshared uint gs_min_x[TAU_REGIONS_MAX];
groupshared uint gs_min_y[TAU_REGIONS_MAX];
groupshared uint gs_max_x[TAU_REGIONS_MAX];
groupshared uint gs_max_y[TAU_REGIONS_MAX];

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_region_mask(uint3 tid: SV_DispatchThreadID, uint gi: SV_GroupIndex)
{
    RegionParams* p = params();
    if (gi < TAU_REGIONS_MAX)
    {
        gs_count[gi] = 0u;
        gs_min_x[gi] = 0xFFFFFFFFu;
        gs_min_y[gi] = 0xFFFFFFFFu;
        gs_max_x[gi] = 0u;
        gs_max_y[gi] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (all(tid.xy < globals.render_size))
    {
        RWTexture2D<uint> ids = getStorageImageUint(p.ids);
        // level 1 (first 0): the view's own pixels are every pixel's parent
        const uint parent = p.first == 0u ? 0u : ids[tid.xy];
        const uint id = getStorageImageUint(p.vis)[tid.xy];
        uint region = 0u;
        if (id != TAU_VIS_NONE)
        {
            const uint slot = ((uint2*)p.clusters)[id >> TAU_MESHLET_TRIANGLE_BITS].x;
            for (uint i = 0; i < p.link_count; i++)
            {
                const RegionLink l = ((RegionLink*)p.links)[i];
                if (l.parent == parent && slot - l.first_slot < l.slot_count)
                {
                    region = l.region;
                    break;
                }
            }
        }
        if (region != 0u)
        {
            ids[tid.xy] = region;
            InterlockedAdd(gs_count[region - 1u], 1u);
            InterlockedMin(gs_min_x[region - 1u], tid.x);
            InterlockedMin(gs_min_y[region - 1u], tid.y);
            InterlockedMax(gs_max_x[region - 1u], tid.x);
            InterlockedMax(gs_max_y[region - 1u], tid.y);
        }
        else if (p.first == 0u) { ids[tid.xy] = 0u; }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi >= p.region_count || gs_count[gi] == 0u) { return; }
    RegionCount* c = (RegionCount*)p.counts + gi;
    InterlockedAdd(c.count, gs_count[gi]);
    // the minimum inverted: a max over the cleared words finds it
    InterlockedMax(c.min_x, ~gs_min_x[gi]);
    InterlockedMax(c.min_y, ~gs_min_y[gi]);
    InterlockedMax(c.max_x, gs_max_x[gi]);
    InterlockedMax(c.max_y, gs_max_y[gi]);
}

[shader("compute")]
[numthreads(TAU_REGIONS_MAX, 1, 1)]
void cs_region_args(uint lane: SV_GroupIndex)
{
    RegionParams* p = params();
    const uint id = lane + 1u;
    if (id < p.first || id > p.last) { return; }
    RegionCount* c = (RegionCount*)p.counts + lane;
    if (c.count == 0u)
    {
        c.args[0] = 0u;
        c.args[1] = 1u;
        c.args[2] = 1u;
        return;
    }
    // the minimum's words inverted: the tiles from its tile on
    c.min_x = ~c.min_x;
    c.min_y = ~c.min_y;
    c.args[0] = c.max_x / TAU_VIS_TILE - c.min_x / TAU_VIS_TILE + 1u;
    c.args[1] = c.max_y / TAU_VIS_TILE - c.min_y / TAU_VIS_TILE + 1u;
    c.args[2] = 1u;
}

struct ResetVertex
{
    float4 position : SV_Position;
};

[shader("vertex")]
ResetVertex vs_region_reset(uint vertex_id: SV_VertexID)
{
    ResetVertex o;
    o.position = fullscreen_position(vertex_id);
    return o;
}

[RenderTargetsConfig]
struct ResetOut
{
    [RenderTarget("R32_UINT")]
    uint id : SV_Target0;
};

[shader("fragment")]
[Raster("vs_region_reset", "Opaque", 1, 1, "None")]
[DepthState("Always", 0)]
ResetOut fs_region_reset(ResetVertex v, out float depth: SV_Depth)
{
    RegionParams* p = params();
    const uint r = getStorageImageUint(p.ids)[uint2(v.position.xy)];
    if (r < p.first || r > p.last) { discard; }
    depth = 0.0f;
    ResetOut o;
    o.id = TAU_VIS_NONE;
    return o;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_region_normals(uint3 tid: SV_DispatchThreadID)
{
    RegionParams* p = params();
    if (any(tid.xy >= globals.render_size)) { return; }
    const uint r = getStorageImageUint(p.ids)[tid.xy];
    if (r == 0u) { return; }
    const ViewRegion v = getBufferAs<ViewRegion>(p.regions)[r - 1u];
    RWTexture2D<float4> normal = getStorageImage(p.normal);
    const float4 nrm = normal[tid.xy];
    // nothing drawn: its zeros stay
    if (all(nrm == 0.0f)) { return; }
    const float3 n = mul(v.to_view, float4(oct_decode(nrm.xy), 0.0f));
    const float3 ng = mul(v.to_view, float4(oct_decode(nrm.zw), 0.0f));
    normal[tid.xy] = float4(oct_encode(n), oct_encode(ng));
}
