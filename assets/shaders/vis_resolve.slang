// the visibility buffer into the G-buffer (tau_gbuffer.slang)
//   cs_vis_classify: per 8x8 tile the set of surface classes in it; the tile joins each class's list, in the set of
//     lists for what else it shows: a decal's box around one of its pixels, something that bends in the wind. Pixels
//     nothing covers get the clear values and the sky's motion
//   cs_vis_resolve<C> (and cs_vis_resolve_plain for surfaces without a class): a workgroup per tile of its list; each
//     pixel of the class re-fetches its triangle, computes perspective-correct barycentrics and their screen
//     derivatives analytically (tau_vis_surface.slang), runs the class's surface() with explicit uv gradients and
//     writes the G-buffer; the albedo's alpha is 0 for a shaded class (its own pass lights it), else 1.
//     The switch DECALS blends the decals in after surface() (tau_decals.slang); off, no decal code. SWAYS bends the
//     triangles of swaying instances (tau_sway.slang)
import tau_classes;
import tau_vis_surface;
import tau_gbuffer;
import tau_decals;
import tau_glow;
import tau_globals;
import tau_history;
import tau_view;
import tau_color;

#include "tau/rhi/shader_shared.h"

static const uint TILE = TAU_VIS_TILE;

TAU_PARAMS(VisResolveParams, params);

// the list of a covered pixel: its class, or the plain list
uint pixel_list(uint64_t clusters, uint plain_list, uint id, out uint2 cluster)
{
    cluster = vis_cluster(clusters, id);
    const uint cls = instance_class(cluster.x);
    return min(cls, plain_list);
}

// the sky's: its direction at infinity through last frame's view (the camera's turn; a move does not shift it)
float2 sky_motion(uint2 px)
{
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 dir = unproject_rel(uv, 0.0f).xyz;
    return clip_motion(mul(globals.prev_view_proj, float4(dir, 0.0f)), mul(globals.view_proj, float4(dir, 0.0f)));
}

groupshared uint gs_lists;
groupshared uint gs_decals;
groupshared uint gs_sways;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_classify(uint3 dtid: SV_DispatchThreadID, uint3 group: SV_GroupID, uint gi: SV_GroupIndex)
{
    const VisResolveParams p = params;
    // a region's: the tiles of its rectangle, its own clusters, the empty pixels left to the view's
    uint3 gid = group;
    if (p.region != 0u)
    {
        RegionCount* c = (RegionCount*)p.region;
        gid.xy += uint2(c.min_x, c.min_y) / TILE;
    }
    const uint3 tid = uint3(gid.xy * TILE + dtid.xy % TILE, 0u);
    if (gi == 0u)
    {
        gs_lists = 0u;
        gs_decals = 0u;
        gs_sways = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint bit = 0u;
    bool decal = false;
    bool sways = false;
    if (all(tid.xy < globals.render_size))
    {
        const uint id = getStorageImageUint(p.vis)[tid.xy];
        const uint c = id >> TAU_MESHLET_TRIANGLE_BITS;
        if (p.region != 0u && (id == TAU_VIS_NONE || c < p.cluster_lo || c >= p.cluster_hi)) {}
        else if (id == TAU_VIS_NONE)
        {
            getStorageImage(p.albedo)[tid.xy] = 0.0f;
            getStorageImage(p.normal)[tid.xy] = 0.0f;
            getStorageImage(p.material)[tid.xy] = 0.0f;
            getStorageImage(p.emissive)[tid.xy] = 0.0f;
            getStorageImage(p.motion)[tid.xy] = float4(sky_motion(tid.xy), 0.0f, 0.0f);
        }
        else
        {
            uint2 cluster;
            bit = 1u << pixel_list(p.clusters, p.plain_list, id, cluster);
            if (p.sways != 0u)
            {
                Instance* inst = (Instance*)globals.instances + cluster.x;
                sways = (inst.flags & TAU_INSTANCE_SWAYS) != 0u;
            }
            if (p.decals.count != 0u)
            {
                const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
                const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
                const float3 pos = world_pos(uv, d);
                decal = decals_touch(p.decals, pos, TAU_DECAL_TOUCH_MARGIN);
            }
        }
    }
    const uint wave = WaveActiveBitOr(bit);
    if (WaveIsFirstLane() && wave != 0u) { InterlockedOr(gs_lists, wave); }
    if (WaveActiveAnyTrue(decal) && WaveIsFirstLane()) { gs_decals = 1u; }
    if (p.sways != 0u && WaveActiveAnyTrue(sways) && WaveIsFirstLane()) { gs_sways = 1u; }
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0u) { return; }
    uint* t = (uint*)p.tiles;
    const uint first = (gs_decals + 2u * gs_sways) * (p.plain_list + 1u);
    for (uint m = gs_lists; m != 0u; m &= m - 1u)
    {
        const uint list = firstbitlow(m) + first;
        uint n;
        InterlockedAdd(t[TAU_VIS_TILES_COUNT + list], 1u, n);
        t[TAU_VIS_TILES_HEADER + list * p.max_tiles + n] = gid.x | gid.y << 16;
    }
}

// the lists' indirect arguments, a thread per list
[shader("compute")]
[numthreads(TAU_VIS_ARGS_THREADS, 1, 1)]
void cs_vis_args(uint lane: SV_GroupIndex)
{
    const VisResolveParams p = params;
    if (lane >= TAU_VIS_SETS * (p.plain_list + 1u)) { return; }
    uint* t = (uint*)p.tiles;
    const uint n = t[TAU_VIS_TILES_COUNT + lane];
    uint* args = t + TAU_VIS_TILES_ARGS + lane * 3u;
    args[0] = min(n, p.max_dispatch);
    args[1] = n == 0u ? 1u : (n + p.max_dispatch - 1u) / p.max_dispatch;
    args[2] = 1u;
}

// a surface the resolve evaluates: a class's surface(), or the defaults of a classless one
interface ISurfaceEval
{
    MaterialSample eval(uint block, SurfaceInput s, GradLod tex);
}

struct ClassEval<C : IMaterialClass> : ISurfaceEval
{
    MaterialSample eval(uint block, SurfaceInput s, GradLod tex) { return load_material<C>(block).surface(s, tex); }
}

struct PlainEval : ISurfaceEval
{
    MaterialSample eval(uint block, SurfaceInput s, GradLod tex) { return material_sample(s); }
}

void resolve<E : ISurfaceEval, let DECALS : bool, let SWAYS : bool>(uint3 gid, uint3 ltid)
{
    const VisResolveParams p = params;
    uint* t = (uint*)p.tiles;
    const uint tile_index = gid.y * p.max_dispatch + gid.x;
    if (tile_index >= t[TAU_VIS_TILES_COUNT + p.tile_list]) { return; }
    const uint tile = t[TAU_VIS_TILES_HEADER + p.tile_list * p.max_tiles + tile_index];
    const int2 px = int2(tile & 0xFFFFu, tile >> 16) * int(TILE) + int2(ltid.xy);
    if (any(px >= int2(globals.render_size))) { return; }
    const uint id = getStorageImageUint(p.vis)[px];
    if (id == TAU_VIS_NONE) { return; }
    // the view's own clusters, or a region's (regions.h)
    const uint c = id >> TAU_MESHLET_TRIANGLE_BITS;
    if (c < p.cluster_lo || c >= p.cluster_hi) { return; }
    uint2 cluster;
    if (pixel_list(p.clusters, p.plain_list, id, cluster) != p.list) { return; }

    const VisSurface v = vis_surface<SWAYS>(cluster, id, px);
    E eval;
    MaterialSample ms = eval.eval(v.block, v.s, v.tex);
    ms.emission *= instance_glow(v.inst.flags);
    float glow = 0.0f;
    if (DECALS)
    {
        apply_decals(p.decals, globals.camera_pos.xyz, v.s, v.dpdx, v.dpdy, decal_receive(v.inst), v.tex, ms, glow);
    }

    const bool shaded = ((MATERIAL_CLASS_SHADED >> p.list) & 1u) != 0u;
    getStorageImage(p.albedo)[px] = float4(linear_to_srgb(ms.albedo), albedo_alpha(shaded, glow > 0.5f));
    getStorageImage(p.normal)[px] = float4(oct_encode(ms.normal), oct_encode(v.s.geo_normal));
    getStorageImage(p.material)[px] =
        float4(specular_aa_roughness(ms.roughness, ms.normal_len, v.var_ss), ms.metallic, 0.0f, 0.0f);
    getStorageImage(p.emissive)[px] = float4(ms.emission * globals.exposure, 0.0f);
    getStorageImage(p.motion)[px] = float4(v.motion, 0.0f, 0.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_resolve<C : IMaterialClass, let DECALS : bool, let SWAYS : bool>(uint3 gid: SV_GroupID,
                                                                             uint3 ltid: SV_GroupThreadID)
{ resolve<ClassEval<C>, DECALS, SWAYS>(gid, ltid); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_resolve_plain<let DECALS : bool, let SWAYS : bool>(uint3 gid: SV_GroupID,
                                                               uint3 ltid: SV_GroupThreadID)
{ resolve<PlainEval, DECALS, SWAYS>(gid, ltid); }
