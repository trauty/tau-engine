// the visibility buffer into the G-buffer (tau_gbuffer.slang)
//   cs_vis_classify: per 8x8 tile the set of surface classes in it; the tile joins each class's list, the second set of
//     lists when a decal's box holds one of its pixels. Pixels nothing covers get the clear values
//   cs_vis_resolve<C> (and cs_vis_resolve_plain for surfaces without a class): a workgroup per tile of its list; each
//     pixel of the class re-fetches its triangle, computes perspective-correct barycentrics and their screen
//     derivatives analytically, runs the class's surface() with explicit uv gradients and writes the G-buffer.
//     The _decals entries blend the decals in after surface() (tau_decals.slang); the others carry no decal code
import tau_classes;
import tau_meshlet;
import tau_gbuffer;
import tau_decals;

#include "tau/rhi/shader_shared.h"

static const uint TILE = TAU_VIS_TILE;

VisResolveParams* params() { return (VisResolveParams*)pc.object_buffer; }

// the list of a covered pixel: its class, or the plain list
uint pixel_list(VisResolveParams* p, uint id, out uint2 cluster)
{
    cluster = ((uint2*)p.clusters)[id >> TAU_MESHLET_TRIANGLE_BITS];
    Instance* inst = (Instance*)globals.instances + cluster.x;
    const uint cls = ((MaterialRow*)globals.material_rows)[inst.material].material_class;
    return cls < p.plain_list ? cls : p.plain_list;
}

groupshared uint gs_lists;
groupshared uint gs_decals;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_classify(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint gi: SV_GroupIndex)
{
    VisResolveParams* p = params();
    if (gi == 0u)
    {
        gs_lists = 0u;
        gs_decals = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint bit = 0u;
    bool decal = false;
    if (all(tid.xy < globals.render_size))
    {
        const uint id = getStorageImageUint(p.vis)[tid.xy];
        if (id == TAU_VIS_NONE)
        {
            getStorageImage(p.albedo)[tid.xy] = 0.0f;
            getStorageImage(p.normal)[tid.xy] = 0.0f;
            getStorageImage(p.material)[tid.xy] = 0.0f;
            getStorageImage(p.emissive)[tid.xy] = 0.0f;
            getStorageImage(p.motion)[tid.xy] = 0.0f;
        }
        else
        {
            uint2 cluster;
            bit = 1u << pixel_list(p, id, cluster);
            if (p.decals.count != 0u)
            {
                const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
                const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
                const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, d, 1.0f));
                const float3 pos = globals.camera_pos.xyz + w.xyz / w.w;
                decal = decals_touch(p.decals, pos, globals.camera_pos.xyz, TAU_DECAL_TOUCH_MARGIN);
            }
        }
    }
    const uint wave = WaveActiveBitOr(bit);
    if (WaveIsFirstLane() && wave != 0u) { InterlockedOr(gs_lists, wave); }
    if (WaveActiveAnyTrue(decal) && WaveIsFirstLane()) { gs_decals = 1u; }
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0u) { return; }
    uint* t = (uint*)p.tiles;
    if (countbits(gs_lists) >= 2u) { InterlockedAdd(t[TAU_VIS_TILES_MIXED], 1u); }
    // the tiles a decal touches: the second set of lists
    const uint half = gs_decals != 0u ? p.plain_list + 1u : 0u;
    if (gs_decals != 0u && gs_lists != 0u) { InterlockedAdd(t[TAU_VIS_TILES_DECAL], 1u); }
    for (uint m = gs_lists; m != 0u; m &= m - 1u)
    {
        const uint list = firstbitlow(m) + half;
        uint n;
        InterlockedAdd(t[TAU_VIS_TILES_COUNT + list], 1u, n);
        t[TAU_VIS_TILES_HEADER + list * p.max_tiles + n] = gid.x | gid.y << 16;
    }
}

// the lists' indirect arguments, a thread per list
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_vis_args(uint lane: SV_GroupIndex)
{
    VisResolveParams* p = params();
    if (lane >= 2u * (p.plain_list + 1u)) { return; }
    uint* t = (uint*)p.tiles;
    const uint n = t[TAU_VIS_TILES_COUNT + lane];
    uint* args = t + TAU_VIS_TILES_ARGS + lane * 3u;
    args[0] = min(n, p.max_dispatch);
    args[1] = n == 0u ? 1u : (n + p.max_dispatch - 1u) / p.max_dispatch;
    args[2] = 1u;
}

// perspective-correct barycentrics at a pixel and their change over one pixel step (the analytic ddx / ddy; Hable,
// "Visibility Buffer Rendering with Material Graphs", 2021); Vulkan's ndc y grows with the row
struct BaryDeriv
{
    float3 l;
    float3 ddx;
    float3 ddy;
};

BaryDeriv bary_derivs(float4 c0, float4 c1, float4 c2, float2 ndc, float2 size)
{
    BaryDeriv b;
    const float3 inv_w = 1.0f / float3(c0.w, c1.w, c2.w);
    const float2 n0 = c0.xy * inv_w.x;
    const float2 n1 = c1.xy * inv_w.y;
    const float2 n2 = c2.xy * inv_w.z;
    const float2 e21 = n2 - n1;
    const float2 e01 = n0 - n1;
    const float inv_det = 1.0f / (e21.x * e01.y - e21.y * e01.x);
    float3 dx = float3(n1.y - n2.y, n2.y - n0.y, n0.y - n1.y) * inv_det * inv_w;
    float3 dy = float3(n2.x - n1.x, n0.x - n2.x, n1.x - n0.x) * inv_det * inv_w;
    float dx_sum = dx.x + dx.y + dx.z;
    float dy_sum = dy.x + dy.y + dy.z;
    const float2 d = ndc - n0;
    const float interp_inv_w = inv_w.x + d.x * dx_sum + d.y * dy_sum;
    const float interp_w = 1.0f / interp_inv_w;
    b.l = interp_w * float3(inv_w.x + d.x * dx.x + d.y * dy.x, d.x * dx.y + d.y * dy.y, d.x * dx.z + d.y * dy.z);
    // one pixel = 2 / size in ndc
    dx *= 2.0f / size.x;
    dy *= 2.0f / size.y;
    dx_sum *= 2.0f / size.x;
    dy_sum *= 2.0f / size.y;
    b.ddx = (1.0f / (interp_inv_w + dx_sum)) * (b.l * interp_inv_w + dx) - b.l;
    b.ddy = (1.0f / (interp_inv_w + dy_sum)) * (b.l * interp_inv_w + dy) - b.l;
    return b;
}

float3 interp(float3 w, float3 a0, float3 a1, float3 a2) { return a0 * w.x + a1 * w.y + a2 * w.z; }
float2 interp2(float3 w, float2 a0, float2 a1, float2 a2) { return a0 * w.x + a1 * w.y + a2 * w.z; }

float3 load3(uint64_t base, uint v)
{
    float* f = (float*)base;
    return float3(f[v * 3], f[v * 3 + 1], f[v * 3 + 2]);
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

void resolve<E : ISurfaceEval, let DECALS : bool>(uint3 gid, uint3 ltid)
{
    VisResolveParams* p = params();
    uint* t = (uint*)p.tiles;
    const uint tile_index = gid.y * p.max_dispatch + gid.x;
    if (tile_index >= t[TAU_VIS_TILES_COUNT + p.tile_list]) { return; }
    const uint tile = t[TAU_VIS_TILES_HEADER + p.tile_list * p.max_tiles + tile_index];
    const int2 px = int2(tile & 0xFFFFu, tile >> 16) * int(TILE) + int2(ltid.xy);
    if (any(px >= int2(globals.render_size))) { return; }
    const uint id = getStorageImageUint(p.vis)[px];
    if (id == TAU_VIS_NONE) { return; }
    uint2 cluster;
    if (pixel_list(p, id, cluster) != p.list) { return; }

    const Instance inst = getBufferAs<Instance>(globals.instances)[cluster.x];
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[cluster.y & TAU_VIS_MESHLET_MASK];
    const uint3 tri = meshlet_triangle(part, m, id & ((1u << TAU_MESHLET_TRIANGLE_BITS) - 1u));

    const float3 o0 = load3(part.positions, tri.x);
    const float3 o1 = load3(part.positions, tri.y);
    const float3 o2 = load3(part.positions, tri.z);
    const float3 w0 = mul(inst.world, float4(o0, 1.0f));
    const float3 w1 = mul(inst.world, float4(o1, 1.0f));
    const float3 w2 = mul(inst.world, float4(o2, 1.0f));
    const float2 size = float2(globals.render_size);
    const float2 ndc = (float2(px) + 0.5f) * globals.inv_render_size * 2.0f - 1.0f;
    const BaryDeriv b = bary_derivs(mul(globals.view_proj, float4(w0, 1.0f)), mul(globals.view_proj, float4(w1, 1.0f)),
                                    mul(globals.view_proj, float4(w2, 1.0f)), ndc, size);

    const float3 world = interp(b.l, w0, w1, w2);
    const float3 dpdx = interp(b.ddx, w0, w1, w2);
    const float3 dpdy = interp(b.ddy, w0, w1, w2);
    const Buffer<float2> uvs = getBufferAs<float2>(part.uvs);
    const float2 u0 = uvs[tri.x];
    const float2 u1 = uvs[tri.y];
    const float2 u2 = uvs[tri.z];
    const float2 uv = interp2(b.l, u0, u1, u2);
    const float2 duvx = interp2(b.ddx, u0, u1, u2);
    const float2 duvy = interp2(b.ddy, u0, u1, u2);

    // the geometric normal faces the viewer; front: the winding faces it
    float3 ng = normalize(mul(inst.normal, float4(cross(o1 - o0, o2 - o0), 0.0f)));
    const bool front = dot(ng, globals.camera_pos.xyz - world) >= 0.0f;
    if (!front) { ng = -ng; }

    const float3 n0 = mul(inst.normal, float4(load3(part.normals, tri.x), 0.0f));
    const float3 n1 = mul(inst.normal, float4(load3(part.normals, tri.y), 0.0f));
    const float3 n2 = mul(inst.normal, float4(load3(part.normals, tri.z), 0.0f));
    const float3 nr = interp(b.l, n0, n1, n2);
    const float n_len = max(length(nr), 1e-8f);
    float3 n = nr / n_len;
    // the unit normal's change over a pixel step (specular AA)
    float3 dnx = interp(b.ddx, n0, n1, n2);
    float3 dny = interp(b.ddy, n0, n1, n2);
    dnx = (dnx - n * dot(n, dnx)) / n_len;
    dny = (dny - n * dot(n, dny)) / n_len;
    const float var_ss = 0.25f * (dot(dnx, dnx) + dot(dny, dny));
    if (!front) { n = -n; }
    // bad vertex normals
    if (dot(n, ng) < 0.0f) { n = reflect(n, ng); }

    // tangent frame: vertex tangents, else from the position and uv derivatives
    float3 tangent;
    float3 bitangent;
    float4 tv = 0.0f;
    if (part.tangents != 0)
    {
        const Buffer<float4> tangents = getBufferAs<float4>(part.tangents);
        tv = tangents[tri.x] * b.l.x + tangents[tri.y] * b.l.y + tangents[tri.z] * b.l.z;
    }
    if (tv.w != 0.0f)
    {
        const float3 tw = mul(inst.world, float4(tv.xyz, 0.0f));
        tangent = normalize(tw - n * dot(n, tw));
        bitangent = cross(n, tangent) * (tv.w < 0.0f ? -1.0f : 1.0f);
    }
    else
    {
        const float3 dp2perp = cross(dpdy, n);
        const float3 dp1perp = cross(n, dpdx);
        tangent = dp2perp * duvx.x + dp1perp * duvy.x;
        bitangent = dp2perp * duvx.y + dp1perp * duvy.y;
        const float inv = rsqrt(max(max(dot(tangent, tangent), dot(bitangent, bitangent)), 1e-20f));
        tangent *= inv;
        bitangent *= inv;
    }

    SurfaceInput s = surface_input(world, n, ng, uv);
    s.tangent = tangent;
    s.bitangent = bitangent;
    s.normal_map = true;
    s.instance = cluster.x;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    E eval;
    MaterialSample ms = eval.eval(row.data, s, GradLod(duvx, duvy));
    if (DECALS)
    {
        apply_decals(p.decals, globals.camera_pos.xyz, s, dpdx, dpdy, decal_receive(inst), GradLod(duvx, duvy), ms);
    }

    // motion: the pixel's position last frame, without jitter; skinned: last frame's pose beside this one
    float3 prev_o = interp(b.l, o0, o1, o2);
    if ((inst.flags & TAU_INSTANCE_DEFORMED) != 0u)
    {
        const uint3 pt = tri + inst.prev_vertex_offset;
        prev_o = interp(b.l, load3(part.positions, pt.x), load3(part.positions, pt.y), load3(part.positions, pt.z));
    }
    const float4 prev_clip = mul(globals.prev_view_proj, float4(mul(inst.prev_world, float4(prev_o, 1.0f)), 1.0f));
    const float2 motion =
        (prev_clip.xy / prev_clip.w - ndc) * 0.5f - (globals.prev_jitter - globals.jitter) * globals.inv_render_size;

    getStorageImage(p.albedo)[px] = float4(linear_to_srgb(ms.albedo), 1.0f);
    getStorageImage(p.normal)[px] = float4(oct_encode(ms.normal), oct_encode(ng));
    getStorageImage(p.material)[px] = float4(specular_aa_roughness(ms.roughness, ms.normal_len, var_ss), ms.metallic, 0.0f, 0.0f);
    getStorageImage(p.emissive)[px] = float4(ms.emission * globals.exposure, 0.0f);
    getStorageImage(p.motion)[px] = float4(motion, 0.0f, 0.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_resolve<C : IMaterialClass>(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID)
{ resolve<ClassEval<C>, false>(gid, ltid); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_resolve_plain(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID) { resolve<PlainEval, false>(gid, ltid); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_resolve_decals<C : IMaterialClass>(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID)
{ resolve<ClassEval<C>, true>(gid, ltid); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_resolve_plain_decals(uint3 gid: SV_GroupID, uint3 ltid: SV_GroupThreadID)
{ resolve<PlainEval, true>(gid, ltid); }
