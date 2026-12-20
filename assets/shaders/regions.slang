// view regions (regions.h): the main view's pixels on a link's surface become the region the link shows
//   cs_region_mask: per pixel of a level's parents (level 1: every pixel, the image's 0s written too) the region whose
//     surface instance it shows, the regions' pixel counts and rectangles
//   cs_region_args: a level's classify dispatches over their rectangles (empty: none)
//   vs / fs_region_reset: the level's pixels emptied (no cluster, depth 0) for its regions' prepasses
//   cs_region_normals: after the resolves, the region pixels' normals into the view's camera space (the G-buffer
//     holds the far side as the main camera sees it)
//   vs / fs_region_depth: a region's own depth over its rectangle (first; 0: the view's, the whole image): its pixels'
//     depth, a deeper link's surface where the view goes on through it, the nearest elsewhere
import tau_globals;
import tau_gbuffer;
import tau_regions;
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
    // nothing drawn: its zeros stay (zeros are +z too: the visibility buffer tells)
    if (all(nrm == 0.0f) && getStorageImageUint(p.vis)[tid.xy] == TAU_VIS_NONE) { return; }
    const float3 n = mul(v.to_view, float4(oct_decode(nrm.xy), 0.0f));
    const float3 ng = mul(v.to_view, float4(oct_decode(nrm.zw), 0.0f));
    normal[tid.xy] = float4(oct_encode(n), oct_encode(ng));
}

struct DepthVertex
{
    float4 position : SV_Position;
};

// two triangles over the region's rectangle (pixels min..max), the whole image for the view's own
[shader("vertex")]
DepthVertex vs_region_depth(uint vertex_id: SV_VertexID)
{
    RegionParams* p = params();
    float2 lo = 0.0f;
    float2 hi = float2(globals.render_size);
    if (p.first != 0u)
    {
        const RegionCount c = ((RegionCount*)p.counts)[p.first - 1u];
        lo = float2(c.min_x, c.min_y);
        hi = float2(c.max_x, c.max_y) + 1.0f;
    }
    const uint k = vertex_id < 3u ? vertex_id : 6u - vertex_id;
    const float2 px = lerp(lo, hi, float2(k & 1u, k >> 1u));
    DepthVertex o;
    o.position = float4(px * globals.inv_render_size * 2.0f - 1.0f, 0.0f, 1.0f);
    return o;
}

// the main view's globals: the links' planes and the depth in its camera space
[shader("fragment")]
[Raster("vs_region_depth", "Opaque", 1, 1, "None")]
[DepthState("Always", 0)]
void fs_region_depth(DepthVertex v, out float depth: SV_Depth)
{
    RegionParams* p = params();
    const uint2 px = uint2(v.position.xy);
    const uint q = pixel_region(px);
    if (q == p.first)
    {
        depth = getTexture(p.depth).Load(int3(px, 0)).r;
        return;
    }
    // reverse depth: the near plane, no surface passes
    depth = 1.0f;
    const uint level = p.first != 0u ? view_region(p.first).level : 0u;
    if (q == 0u || view_region(q).level <= level || chain_region(q, level) != p.first) { return; }
    // where the view's ray crosses the next link's surface
    const float4 plane = view_region(chain_region(q, level + 1u)).plane;
    const float3 dir = unproject_rel(v.position.xy * globals.inv_render_size, 0.0f).xyz;
    const float dn = dot(plane.xyz, dir);
    const float t = -(dot(plane.xyz, globals.camera_pos.xyz) + plane.w) / dn;
    if (!(t > 0.0f) || !isfinite(t)) { return; }
    const float4 c = mul(globals.view_proj, float4(globals.camera_pos.xyz + dir * t, 1.0f));
    depth = saturate(c.z / c.w);
}
