// the surface under a visibility-buffer pixel: the resolve writes the G-buffer from it, a shaded class's lighting
// rebuilds it for shade() (what shade() does not read is optimised out)
module tau_vis_surface;

__exported import tau_material;
import tau_history;
import tau_meshlet;
import tau_sway;

#include "tau/rhi/shader_shared.h"

// the visible cluster of a vis id: instance, meshlet | lod << 27 | phase << 30
public uint2 vis_cluster(uint64_t clusters, uint id) { return ((uint2*)clusters)[id >> TAU_MESHLET_TRIANGLE_BITS]; }

// the class of the instance's material, ~0: none
public uint instance_class(uint instance)
{
    Instance* inst = (Instance*)globals.instances + instance;
    return ((MaterialRow*)globals.material_rows)[inst.material].material_class;
}

// perspective-correct barycentrics at a pixel and their change over one pixel step (the analytic ddx / ddy); Vulkan's
// ndc y grows with the row
struct BaryDeriv
{
    float3 l;
    float3 ddx;
    float3 ddy;
};

// without a divide by w: exact for vertices on or behind the camera's plane
BaryDeriv bary_derivs(float4 c0, float4 c1, float4 c2, float2 ndc, float2 size)
{
    // the pixel at the origin
    const float3 w = float3(c0.w, c1.w, c2.w);
    const float3 x = float3(c0.x, c1.x, c2.x) - ndc.x * w;
    const float3 y = float3(c0.y, c1.y, c2.y) - ndc.y * w;
    // the edge functions, their change over a pixel (2 / size in ndc)
    const float3 e = x.yzx * y.zxy - x.zxy * y.yzx;
    const float3 dx = (y.yzx * w.zxy - y.zxy * w.yzx) * (2.0f / size.x);
    const float3 dy = (w.yzx * x.zxy - w.zxy * x.yzx) * (2.0f / size.y);
    const float sum = e.x + e.y + e.z;
    const float dx_sum = dx.x + dx.y + dx.z;
    const float dy_sum = dy.x + dy.y + dy.z;
    BaryDeriv b;
    b.l = e / sum;
    b.ddx = (dx - b.l * dx_sum) / (sum + dx_sum);
    b.ddy = (dy - b.l * dy_sum) / (sum + dy_sum);
    return b;
}

float3 interp(float3 w, float3 a0, float3 a1, float3 a2) { return a0 * w.x + a1 * w.y + a2 * w.z; }
float2 interp2(float3 w, float2 a0, float2 a1, float2 a2) { return a0 * w.x + a1 * w.y + a2 * w.z; }

float3 load3(uint64_t base, uint v)
{
    float* f = (float*)base;
    return float3(f[v * 3], f[v * 3 + 1], f[v * 3 + 2]);
}

public struct VisSurface
{
    public SurfaceInput s;
    // the analytic uv gradients
    public GradLod tex;
    // the position's change over a pixel step (decal projection)
    public float3 dpdx;
    public float3 dpdy;
    // the vertex normal's variance over the pixel (specular AA)
    public float var_ss;
    // uv offset to the pixel's position last frame, jitter-free
    public float2 motion;
    public Instance inst;
    // the material's parameter block (MaterialRow.data)
    public uint block;
};

// cluster: vis_cluster(id); px: the pixel; SWAYS: its instance may bend (TAU_INSTANCE_SWAYS), off: none does
public VisSurface vis_surface<let SWAYS : bool>(uint2 cluster, uint id, int2 px)
{
    return vis_surface_from<SWAYS>(cluster, id, px, globals.view_proj, globals.prev_view_proj,
                                   globals.camera_pos.xyz);
}

// through another camera than the view's (a region's, regions.h): its view_proj, last frame's, its position
public VisSurface vis_surface_from<let SWAYS : bool>(uint2 cluster, uint id, int2 px, float4x4 view_proj,
                                                     float4x4 prev_view_proj, float3 camera)
{
    VisSurface o;
    o.inst = getBufferAs<Instance>(globals.instances)[cluster.x];
    const MeshPart part = getBufferAs<MeshPart>(globals.mesh_parts)[o.inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[cluster.y & TAU_VIS_MESHLET_MASK];
    const uint3 tri = meshlet_triangle(part, m, id & ((1u << TAU_MESHLET_TRIANGLE_BITS) - 1u));

    const float3 o0 = part_position(part, tri.x);
    const float3 o1 = part_position(part, tri.y);
    const float3 o2 = part_position(part, tri.z);
    float3 w0 = mul(o.inst.world, float4(o0, 1.0f));
    float3 w1 = mul(o.inst.world, float4(o1, 1.0f));
    float3 w2 = mul(o.inst.world, float4(o2, 1.0f));
    const bool sways = SWAYS && (o.inst.flags & TAU_INSTANCE_SWAYS) != 0u;
    if (SWAYS && sways)
    {
        const SwayPose pose = sway_now(o.inst.deform);
        w0 = swayed(pose, w0);
        w1 = swayed(pose, w1);
        w2 = swayed(pose, w2);
    }
    // the derivatives over the texture levels' grid (render_size, finer where the view upscales)
    const float2 size = float2(globals.lod_size);
    const float2 ndc = (float2(px) + 0.5f) * globals.inv_render_size * 2.0f - 1.0f;
    const BaryDeriv b = bary_derivs(mul(view_proj, float4(w0, 1.0f)), mul(view_proj, float4(w1, 1.0f)),
                                    mul(view_proj, float4(w2, 1.0f)), ndc, size);

    const float3 world = interp(b.l, w0, w1, w2);
    o.dpdx = interp(b.ddx, w0, w1, w2);
    o.dpdy = interp(b.ddy, w0, w1, w2);
    const Buffer<float2> uvs = getBufferAs<float2>(part.uvs);
    const float2 u0 = uvs[tri.x];
    const float2 u1 = uvs[tri.y];
    const float2 u2 = uvs[tri.z];
    const float2 uv = interp2(b.l, u0, u1, u2);
    const float2 duvx = interp2(b.ddx, u0, u1, u2);
    const float2 duvy = interp2(b.ddy, u0, u1, u2);
    o.tex = GradLod(duvx, duvy);

    // the geometric normal faces the viewer; front: the winding faces it
    float3 ng = mul(o.inst.normal, float4(cross(o1 - o0, o2 - o0), 0.0f));
    if (SWAYS && sways) { ng = swayed_normal(o.inst.world, w1 - w0, w2 - w0); }
    ng = normalize(ng);
    const bool front = dot(ng, camera - world) >= 0.0f;
    if (!front) { ng = -ng; }

    const float3 n0 = mul(o.inst.normal, float4(load3(part.normals, tri.x), 0.0f));
    const float3 n1 = mul(o.inst.normal, float4(load3(part.normals, tri.y), 0.0f));
    const float3 n2 = mul(o.inst.normal, float4(load3(part.normals, tri.z), 0.0f));
    const float3 nr = interp(b.l, n0, n1, n2);
    const float n_len = max(length(nr), 1e-8f);
    float3 n = nr / n_len;
    // the unit normal's change over a pixel step (specular AA)
    float3 dnx = interp(b.ddx, n0, n1, n2);
    float3 dny = interp(b.ddy, n0, n1, n2);
    dnx = (dnx - n * dot(n, dnx)) / n_len;
    dny = (dny - n * dot(n, dny)) / n_len;
    o.var_ss = 0.25f * (dot(dnx, dnx) + dot(dny, dny));
    // bent: all of it at the pixel here, little of it kept for later
    float4 turn = 0.0f;
    float2 sway_motion = 0.0f;
    if (SWAYS && sways)
    {
        const float4 rest = float4(interp(b.l, o0, o1, o2), 1.0f);
        const float3 now = swayed(sway_now(o.inst.deform), mul(o.inst.world, rest), turn);
        const float3 last = swayed(sway_last(o.inst.deform), mul(o.inst.prev_world, rest));
        sway_motion = clip_motion(mul(prev_view_proj, float4(last, 1.0f)), mul(view_proj, float4(now, 1.0f)));
        n = sway_turned(turn, n);
    }
    if (!front) { n = -n; }
    // bad vertex normals
    if (dot(n, ng) < 0.0f) { n = reflect(n, ng); }

    // tangent frame: vertex tangents, else from the triangle's edges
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
        float3 tw = mul(o.inst.world, float4(tv.xyz, 0.0f));
        if (SWAYS && sways) { tw = sway_turned(turn, tw); }
        tangent = normalize(tw - n * dot(n, tw));
        // cross() turns over with the normal: against the front's here, what the back's needs
        bitangent = cross(n, tangent) * (tv.w < 0.0f ? -1.0f : 1.0f);
    }
    else
    {
        uv_frame(w1 - w0, w2 - w0, u1 - u0, u2 - u0, n, tangent, bitangent);
        if (!front) { bitangent = -bitangent; }
    }
    // a back face shows the front's bumps from behind: the whole normal turned over
    if (!front) { tangent = -tangent; }

    o.s = surface_input(world, n, ng, uv, normalize(camera - world));
    o.s.tangent = tangent;
    o.s.bitangent = bitangent;
    o.s.normal_map = true;
    o.s.instance = cluster.x;
    o.block = getBufferAs<MaterialRow>(globals.material_rows)[o.inst.material].data;

    // motion: the pixel's position last frame, without jitter; skinned: last frame's pose beside this one
    float3 prev_o = interp(b.l, o0, o1, o2);
    if ((o.inst.flags & TAU_INSTANCE_DEFORMED) != 0u)
    {
        const uint3 pt = tri + o.inst.deform;
        prev_o = interp(b.l, part_position(part, pt.x), part_position(part, pt.y), part_position(part, pt.z));
    }
    const float4 prev_clip = mul(prev_view_proj, float4(mul(o.inst.prev_world, float4(prev_o, 1.0f)), 1.0f));
    // against the same reconstructed point this frame, not the pixel centre: the barycentrics' error (large triangles
    // reaching behind the camera) cancels, a still surface reads zero
    const float4 cur_clip = mul(view_proj, float4(mul(o.inst.world, float4(interp(b.l, o0, o1, o2), 1.0f)), 1.0f));
    o.motion = clip_motion(prev_clip, cur_clip);
    if (SWAYS && sways) { o.motion = sway_motion; }
    return o;
}
