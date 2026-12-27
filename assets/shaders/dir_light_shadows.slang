// the directional light cascades (dir_light_shadows.cpp), each frame after the visibility buffer's depth and before the
// lighting:
//   cs_depth_reduce: the visible depth range (sky excluded) of the view's own pixels, or of a view region's
//   cs_dir_light_fit: TAU_DIR_LIGHT_CASCADES cascades over that range, which of them render this frame
//   per cascade: geometry_cull.slang in cascade mode, a conditional clear of its quadrant (when it renders), the
//   casters
//   cs_shadow_minmax (shadow_minmax.slang, PCSS): the rendered quadrants' min / max pyramid
// depth 0 is towards the directional light; tau_shadow.slang samples them
import tau_classes;
import tau_cull;
import tau_meshlet;
import tau_gbuffer;
import tau_shadow;
import tau_sway;
import tau_view;
import tau_color;
import tau_regions;
import tau_tier;

#include "tau/rhi/shader_shared.h"

groupshared uint gs_min;
groupshared uint gs_max;

// min / max of the reverse-z depth as float bits (positive floats order like uints), one pixel of four: a farther one
// missed reads outside the cascades (a ray)
[shader("compute")]
[numthreads(16, 16, 1)]
void cs_depth_reduce(uint3 tid: SV_DispatchThreadID, uint gi: SV_GroupIndex)
{
    const DepthReduceParams p = getBufferAs<DepthReduceParams>(pc.object_buffer)[0];
    uint* out = (uint*)p.out;
    if (gi == 0u)
    {
        gs_min = 0xFFFFFFFFu;
        gs_max = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint lo = 0xFFFFFFFFu;
    uint hi = 0u;
    const uint2 px = tid.xy * 2u + (tid.yx & 1u);
    if (all(px < p.size))
    {
        const float d = getTexture(p.depth).Load(int3(px, 0)).r;
        const bool ours = p.region_ids == TAU_BINDLESS_NONE || getStorageImageUint(p.region_ids)[px] == p.region;
        if (d > 0.0f && ours)
        {
            lo = asuint(d);
            hi = lo;
        }
    }
    // one shared-memory atomic per subgroup
    lo = WaveActiveMin(lo);
    hi = WaveActiveMax(hi);
    if (WaveIsFirstLane())
    {
        InterlockedMin(gs_min, lo);
        InterlockedMax(gs_max, hi);
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0u && gs_max != 0u)
    {
        InterlockedMin(out[0], gs_min);
        InterlockedMax(out[1], gs_max);
    }
}

// right-handed look-at, zero-to-one orthographic: row-major, mul(M, v)
float4x4 look_at(float3 eye, float3 center, float3 up)
{
    const float3 f = normalize(center - eye);
    const float3 s = normalize(cross(f, up));
    const float3 u = cross(s, f);
    return float4x4(float4(s, -dot(s, eye)), float4(u, -dot(u, eye)), float4(-f, dot(f, eye)), float4(0, 0, 0, 1));
}

float4x4 ortho(float l, float r, float b, float t, float n, float f)
{
    return float4x4(float4(2.0f / (r - l), 0.0f, 0.0f, -(r + l) / (r - l)),
                    float4(0.0f, 2.0f / (t - b), 0.0f, -(t + b) / (t - b)),
                    float4(0.0f, 0.0f, -1.0f / (f - n), -n / (f - n)), float4(0.0f, 0.0f, 0.0f, 1.0f));
}

// one thread: the splits over the visible range, a cascade per slice (its bounding sphere and a margin, snapped to
// texels), the caster range up to the scene's top towards the directional light. A cascade renders again only once its
// slice left the drawn rect, it got too coarse for its slice, the light turned enough to show, or a caster in it
// changed (then cascade 2 on odd frames, 3 on every 4th even one)

// the map reaches this far past its slice's sphere (share of the radius): what the camera may move before it renders
static const float FIT_MARGIN = 0.15f;
// a slice this much smaller than its cascade was fitted for renders it again
static const float FIT_COARSE = 1.3f;
// a cascade is fitted to the light's new direction once a shadow this far (m) from its caster is half a texel off, and
// at the latest after an 18th of the disc the sun shows: far casters' shadows step by a small part of their penumbra
// (10 cm 200 m away). A little apart per cascade, so they do not all render in one frame
static const float TURN_REACH = 20.0f;
static const float TURN_MAX = 5e-4f;

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_dir_light_fit()
{
    const DirLightFitParams p = getBufferAs<DirLightFitParams>(pc.object_buffer)[0];
    DirLightCascades* sc = (DirLightCascades*)p.cascades;
    const uint interval[TAU_DIR_LIGHT_CASCADES] = {1u, 1u, 2u, 4u};
    const uint phase[TAU_DIR_LIGHT_CASCADES] = {0u, 0u, 1u, 0u};
    const float3 to_light = p.direction.xyz;
    const bool all_render = (p.flags & TAU_DIR_LIGHT_FIT_RESET) != 0u || sc.fitted == 0u;
    // a staggered cascade skipping the frame of a change still renders it at its next turn
    uint stale = (p.flags & TAU_DIR_LIGHT_FIT_CASTERS_CHANGED) != 0u ? 0xFu : sc.stale_mask;
    for (uint c = 0; c < TAU_DIR_LIGHT_CASCADES && !all_render; c++)
    {
        const DirLightCascade cas = sc.cascades[c];
        // geometry_cull.slang's test for its casters
        for (uint i = 0; i < p.box_count && ((stale >> c) & 1u) == 0u; i++)
        {
            // w: 0, or the one cascade it counts for + 1
            const float4 box = ((float4*)p.boxes)[2u * i];
            if (box.w > 0.0f && uint(box.w) != c + 1u) { continue; }
            const float3 lo = box.xyz;
            const float3 hi = ((float4*)p.boxes)[2u * i + 1u].xyz;
            const float3 e = hi - lo;
            if (max(e.x, max(e.y, e.z)) >= 2.0f * cas.info.x && cascade_box_visible(cas, lo, hi)) { stale |= 1u << c; }
        }
    }
    const uint2 range = *(uint2*)p.range;
    // a view region without pixels in range: nothing renders, the quadrants keep what they hold (a pending reset or
    // change waits for its pixels)
    if ((p.flags & TAU_DIR_LIGHT_FIT_REGION) != 0u && range.y == 0u)
    {
        if (all_render) { sc.fitted = 0u; }
        sc.stale_mask = stale;
        for (uint c = 0; c < TAU_DIR_LIGHT_CASCADES; c++) { sc.renders[c] = 0u; }
        return;
    }
    sc.fitted = 1u;

    // split only the depth range on screen, quantised to quarter octaves so small changes don't resize the cascades
    float lo = TAU_DIR_LIGHT_SPLIT_NEAR;
    float hi = p.max_dist;
    if (range.y != 0u)
    {
        const float range_near = p.near_z / asfloat(range.y);
        const float range_far = p.near_z / max(asfloat(range.x), 1e-12f);
        lo = max(exp2(floor(log2(range_near) * 4.0f) / 4.0f), TAU_DIR_LIGHT_SPLIT_NEAR);
        hi = clamp(exp2(ceil(log2(range_far) * 4.0f) / 4.0f), lo * 2.0f, p.max_dist);
        lo = min(lo, hi * 0.5f);
    }
    float split[TAU_DIR_LIGHT_CASCADES + 1];
    for (uint i = 0; i <= TAU_DIR_LIGHT_CASCADES; i++)
    {
        const float t = float(i) / float(TAU_DIR_LIGHT_CASCADES);
        split[i] = p.split_lambda * lo * pow(hi / lo, t) + (1.0f - p.split_lambda) * (lo + (hi - lo) * t);
    }
    const float3 eye = float3(p.inv_view[0].w, p.inv_view[1].w, p.inv_view[2].w);
    const float res = float(p.res);

    uint mask = 0u;
    for (uint c = 0; c < TAU_DIR_LIGHT_CASCADES; c++)
    {
        const DirLightCascade cas = sc.cascades[c];
        // the slice's corners; anything closer than the visible range (glass, particles) reads the first cascade
        float3 corner[9];
        float3 center = 0.0f;
        for (uint k = 0; k < 8; k++)
        {
            const float dist = (k & 4u) != 0u ? split[c + 1] : split[c];
            const float4 pv = float4((k & 1u) != 0u ? p.tan_x * dist : -p.tan_x * dist,
                                     (k & 2u) != 0u ? p.tan_y * dist : -p.tan_y * dist, -dist, 1.0f);
            corner[k] = mul(p.inv_view, pv).xyz;
            center += corner[k] * 0.125f;
        }
        corner[8] = c == 0u ? eye : corner[0];
        // its bounding sphere: rotation invariant, the cascade's size never changes while turning
        float r = 0.0f;
        for (uint k = 0; k < 9; k++) { r = max(r, length(corner[k] - center)); }
        r = ceil(r * 8.0f) / 8.0f * (1.0f + FIT_MARGIN);

        const bool turned = all_render || length(to_light - cas.direction.xyz) >
                                              min(0.5f * cas.info.x / TURN_REACH, TURN_MAX * (0.7f + 0.1f * float(c)));
        bool renders = turned || cas.info.x * res * 0.5f > r * FIT_COARSE;
        // a caster changed: each cascade at its turn
        renders = renders || (((stale >> c) & 1u) != 0u && p.frame % interval[c] == phase[c]);
        // the slice left what was drawn, lookups staying their reach inside it
        const float2 pad = TAU_DIR_LIGHT_SHADOW_REACH / res;
        for (uint k = 0; k < 9 && !renders; k++)
        {
            const float3 q = mul(cas.view_proj, float4(corner[k], 1.0f)).xyz;
            const float2 uv = q.xy * 0.5f + 0.5f;
            renders = any(uv < cas.rect.xy + pad) || any(uv > cas.rect.zw - pad) || q.z >= 1.0f;
        }
        if (!renders) { continue; }

        const float3 dir = turned ? to_light : cas.direction.xyz;
        const float3 up = abs(dir.y) > 0.99f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
        // light-space axes: x, y across, -z along the directional light
        const float4x4 rot = look_at(0.0f, -dir, up);
        // the centre snapped to whole texels across the directional light: static edges stay put as the camera moves
        const float texel = 2.0f * r / res;
        float3 cl = mul(rot, float4(center, 1.0f)).xyz;
        cl.xy = floor(cl.xy / texel) * texel;
        center = mul(transpose((float3x3)rot), cl);
        // the eye above every caster (towards the directional light), depth over the receivers in the sphere
        float h = r;
        for (uint k = 0; k < 8; k++)
        {
            const float3 sk = float3((k & 1u) != 0u ? p.bounds_max.x : p.bounds_min.x,
                                     (k & 2u) != 0u ? p.bounds_max.y : p.bounds_min.y,
                                     (k & 4u) != 0u ? p.bounds_max.z : p.bounds_min.z);
            h = max(h, dot(sk - center, dir));
        }
        h += 1.0f;
        // drawn: the slice across the light (casters outside it can't shadow it) and the margin, the map stays
        float2 slice_lo = 1e30f;
        float2 slice_hi = -1e30f;
        for (uint k = 0; k < 9; k++)
        {
            const float2 l = mul(rot, float4(corner[k], 1.0f)).xy - cl.xy;
            slice_lo = min(slice_lo, l);
            slice_hi = max(slice_hi, l);
        }
        const float margin = FIT_MARGIN * r + TAU_DIR_LIGHT_SHADOW_REACH * texel;
        const float2 rlo = max(slice_lo - margin, -r);
        const float2 rhi = min(slice_hi + margin, r);
        DirLightCascade next;
        next.view_proj = mul(ortho(-r, r, -r, r, 0.0f, h + r), look_at(center + dir * h, center, up));
        next.info = float4(texel, h + r, 0.0f, 0.0f);
        next.rect = float4(rlo, rhi) / (2.0f * r) + 0.5f;
        next.direction = float4(dir, 0.0f);
        sc.cascades[c] = next;
        mask |= 1u << c;
    }
    sc.stale_mask = stale & ~mask & 0xFu;
    for (uint c = 0; c < TAU_DIR_LIGHT_CASCADES; c++) { sc.renders[c] = (mask >> c) & 1u; }
}

struct ShadowVertex
{
    float4 position : SV_Position;
};

struct ShadowMaskedVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

// the masked fragment's input: the vertex path adds the cluster (the mesh path's comes as SV_PrimitiveID); last, so
// the shared fields keep their locations in a kernel that drops it
struct ShadowMaskedInput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint cluster : TEXCOORD1;
};

struct ShadowPrimitive
{
    uint id : SV_PrimitiveID;
};

// the cluster a mesh group draws: false past the bucket's count
bool shadow_cluster(VisParams* p, uint3 gid, out uint cluster, out Instance* inst, out MeshPart part, out Meshlet m)
{
    inst = nullptr;
    part = {};
    m = {};
    uint2 e;
    if (!bucket_cluster(p.counters, p.buckets, p.clusters, p.mesh_groups_x, gid, pc.custom_data & 0xFFu, 0u,
                        cluster, e))
    {
        return false;
    }
    inst = (Instance*)globals.instances + e.x;
    part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
    return true;
}

float4 shadow_position(VisParams* p, Instance* inst, MeshPart part, uint v)
{
    const float4x4 vp = ((DirLightCascades*)globals.dir_light_cascades).cascades[p.cascade].view_proj;
    return mul(vp, float4(instance_vertex(inst, part_position(part, v)), 1.0f));
}

// opaque casters: position only, no fragment work
[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[Raster("ms_shadow", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
[VertexFallback("vs_shadow")]
void ms_shadow(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
               out vertices ShadowVertex verts[TAU_MESHLET_MAX_VERTICES],
               out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    uint cluster;
    Instance* inst;
    MeshPart part;
    Meshlet m;
    if (!shadow_cluster(p, gid, cluster, inst, part, m))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count)
    {
        ShadowVertex o;
        o.position = shadow_position(p, inst, part, meshlet_vertex(part, m, lane));
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
    }
}

// masked casters: the uv and the cluster for the alpha test
[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_shadow_masked")]
void ms_shadow_masked(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                      out vertices ShadowMaskedVertex verts[TAU_MESHLET_MAX_VERTICES],
                      out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
                      out primitives ShadowPrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    uint cluster;
    Instance* inst;
    MeshPart part;
    Meshlet m;
    if (!shadow_cluster(p, gid, cluster, inst, part, m))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count)
    {
        const uint v = meshlet_vertex(part, m, lane);
        ShadowMaskedVertex o;
        o.position = shadow_position(p, inst, part, v);
        o.uv = getBufferAs<float2>(part.uvs)[v];
        verts[lane] = o;
    }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster;
    }
}

// the vertex path: a corner of the cluster's triangle slots (tau_meshlet); false: an empty slot
bool shadow_corner(VisParams* p, uint vid, out SlotCorner s, out Instance* inst, out MeshPart part, out uint v)
{
    s = slot_corner(p.clusters, vid);
    inst = (Instance*)globals.instances + s.entry.x;
    part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    const Meshlet m = ((Meshlet*)part.meshlets)[s.entry.y & TAU_VIS_MESHLET_MASK];
    return slot_vertex(part, m, s, v);
}

[shader("vertex")]
ShadowVertex vs_shadow(uint vid: SV_VulkanVertexID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    SlotCorner s;
    Instance* inst;
    MeshPart part;
    uint v;
    ShadowVertex o;
    o.position = SLOT_CULLED;
    if (shadow_corner(p, vid, s, inst, part, v)) { o.position = shadow_position(p, inst, part, v); }
    return o;
}

[shader("vertex")]
ShadowMaskedInput vs_shadow_masked(uint vid: SV_VulkanVertexID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    SlotCorner s;
    Instance* inst;
    MeshPart part;
    uint v;
    const bool filled = shadow_corner(p, vid, s, inst, part, v);
    ShadowMaskedInput o;
    o.position = SLOT_CULLED;
    o.uv = float2(0.0f);
    o.cluster = s.group;
    if (filled)
    {
        o.position = shadow_position(p, inst, part, v);
        o.uv = getBufferAs<float2>(part.uvs)[v];
    }
    return o;
}

// the class's alpha test at mip 0, like the traced one: a shadow texel spans many texels, a coarse mip's averaged alpha
// drops below the cutoff and thins foliage
[shader("fragment")]
[Raster("ms_shadow_masked", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
void fs_shadow_masked<C : IMaterialClass>(ShadowMaskedInput v, uint cluster: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const uint instance = ((uint2*)p.clusters)[TAU_VERTEX_RASTER ? v.cluster : cluster].x;
    Instance* inst = (Instance*)globals.instances + instance;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    if (load_material<C>(row.data).alpha(v.uv, FixedLod(0.0f)) < row.alpha_cutoff) { discard; }
}

// TAU_INSTANCE_CLIPPED casters (any material): their plane (pc.material_buffer: float4 per slot) as a clip distance,
// the masked domain by the rays' alpha test (the class is not known here)
struct ShadowClippedVertex
{
    float4 position : SV_Position;
    float clip : SV_ClipDistance0;
    float2 uv : TEXCOORD0;
};

struct ShadowClippedInput
{
    float4 position : SV_Position;
    float clip : SV_ClipDistance0;
    float2 uv : TEXCOORD0;
    nointerpolation uint cluster : TEXCOORD1;
};

ShadowClippedVertex shadow_clipped_vertex(VisParams* p, uint instance, Instance* inst, MeshPart part, uint v)
{
    const float3 w = instance_vertex(inst, part_position(part, v));
    const float4 plane = ((float4*)pc.material_buffer)[instance];
    ShadowClippedVertex o;
    o.position = mul(((DirLightCascades*)globals.dir_light_cascades).cascades[p.cascade].view_proj, float4(w, 1.0f));
    o.clip = dot(plane.xyz, w) + plane.w;
    o.uv = getBufferAs<float2>(part.uvs)[v];
    return o;
}

[shader("mesh")]
[numthreads(TAU_MESHLET_MAX_VERTICES, 1, 1)]
[outputtopology("triangle")]
[VertexFallback("vs_shadow_clipped")]
void ms_shadow_clipped(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID,
                       out vertices ShadowClippedVertex verts[TAU_MESHLET_MAX_VERTICES],
                       out indices uint3 tris[TAU_MESHLET_MAX_TRIANGLES],
                       out primitives ShadowPrimitive prims[TAU_MESHLET_MAX_TRIANGLES])
{
    VisParams* p = (VisParams*)pc.object_buffer;
    uint cluster;
    Instance* inst;
    MeshPart part;
    Meshlet m;
    if (!shadow_cluster(p, gid, cluster, inst, part, m))
    {
        SetMeshOutputCounts(0, 0);
        return;
    }
    const uint instance = ((uint2*)p.clusters)[cluster].x;
    const uint vertex_count = meshlet_vertex_count(m);
    const uint triangle_count = meshlet_triangle_count(m);
    SetMeshOutputCounts(vertex_count, triangle_count);
    if (lane < vertex_count) { verts[lane] = shadow_clipped_vertex(p, instance, inst, part, meshlet_vertex(part, m, lane)); }
    for (uint t = lane; t < triangle_count; t += TAU_MESHLET_MAX_VERTICES)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster;
    }
}

[shader("vertex")]
ShadowClippedInput vs_shadow_clipped(uint vid: SV_VulkanVertexID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    SlotCorner s;
    Instance* inst;
    MeshPart part;
    uint v;
    const bool filled = shadow_corner(p, vid, s, inst, part, v);
    ShadowClippedInput o;
    o.position = SLOT_CULLED;
    o.clip = 1.0f;
    o.uv = float2(0.0f);
    o.cluster = s.group;
    if (filled)
    {
        const ShadowClippedVertex c = shadow_clipped_vertex(p, s.entry.x, inst, part, v);
        o.position = c.position;
        o.clip = c.clip;
        o.uv = c.uv;
    }
    return o;
}

[shader("fragment")]
[Raster("ms_shadow_clipped", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
void fs_shadow_clipped(ShadowClippedInput v, uint cluster: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const uint instance = ((uint2*)p.clusters)[TAU_VERTEX_RASTER ? v.cluster : cluster].x;
    Instance* inst = (Instance*)globals.instances + instance;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    if (!row_alpha_kept(FixedLod(0.0f), row, v.uv)) { discard; }
}

static const float3 CASCADE_TINT[TAU_DIR_LIGHT_CASCADES] = {float3(0.95f, 0.25f, 0.2f), float3(0.25f, 0.85f, 0.3f),
                                                     float3(0.25f, 0.45f, 0.95f), float3(0.95f, 0.85f, 0.2f)};

// TAU_DEBUG_VIEW_SHADOW_CASCADES: the cascade each pixel reads (grey: none, a ray), its texels as a checker, over the
// shaded normal; a region pixel in its world with the cascades it reads, alpha its region id (0: the view's own)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_cascade_view(uint3 tid: SV_DispatchThreadID)
{
    const GbufferViewParams p = getBufferAs<GbufferViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    float3 c = 0.0f;
    if (d > 0.0f)
    {
        const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
        const RegionFrame f = region_frame(tid.xy);
        const float3 pos = f.point(world_pos(uv, d));
        const float4 nrm = getStorageImage(p.normal)[tid.xy];
        const float3 ng = f.dir(oct_decode(nrm.zw));
        const float shade = 0.35f + 0.65f * saturate(dot(f.dir(oct_decode(nrm.xy)), globals.dir_light_direction.xyz));
        DirLightCascade sc;
        float4 q;
        const int ci = dir_light_cascade_at(region_dir_light_maps(f.region), pos, ng,
                                            4.0f / float(globals.dir_light_shadow_res), sc, q);
        if (ci < 0) { c = 0.25f * shade; }
        else
        {
            const int2 texel = int2(floor((q.xy * 0.5f + 0.5f) * float(globals.dir_light_shadow_res)));
            const float checker = ((texel.x + texel.y) & 1) != 0 ? 1.0f : 0.8f;
            c = CASCADE_TINT[ci] * shade * checker;
        }
    }
    color[tid.xy] = float4(srgb_to_linear(c), float(pixel_region(tid.xy)));
}
