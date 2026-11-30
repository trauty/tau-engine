// the sun cascades (sun_shadows.cpp), each frame after the visibility buffer's depth and before the lighting:
//   cs_depth_reduce: the visible depth range (sky excluded)
//   cs_sun_fit: TAU_SUN_CASCADES cascades over that range, which of them render this frame
//   per cascade: geometry_cull.slang in cascade mode, a conditional clear of its quadrant (when it renders), the casters
//   cs_sun_minmax (PCSS): the rendered quadrants' min / max pyramid
// depth 0 is towards the sun; tau_shadow.slang samples them
import tau_classes;
import tau_meshlet;
import tau_gbuffer;
import tau_shadow;

#include "tau/rhi/shader_shared.h"

groupshared uint gs_min;
groupshared uint gs_max;

// min / max of the reverse-z depth as float bits (positive floats order like uints)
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
    if (all(tid.xy < p.size))
    {
        const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
        if (d > 0.0f)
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
                    float4(0.0f, 2.0f / (t - b), 0.0f, -(t + b) / (t - b)), float4(0.0f, 0.0f, -1.0f / (f - n), -n / (f - n)),
                    float4(0.0f, 0.0f, 0.0f, 1.0f));
}

bool same(float4x4 a, float4x4 b) { return all(a[0] == b[0]) && all(a[1] == b[1]) && all(a[2] == b[2]) && all(a[3] == b[3]); }

// one thread: the splits over the visible range, a texel-snapped bounding sphere per slice, the caster range up to the
// scene's top towards the sun. Cascade 2 renders on odd frames, 3 on every 4th even one; a cascade whose matrix is
// unchanged (a still camera) and no caster changed keeps its quadrant; one whose slice left its drawn rect renders
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_sun_fit()
{
    const SunFitParams p = getBufferAs<SunFitParams>(pc.object_buffer)[0];
    SunCascades* sc = (SunCascades*)p.cascades;
    const uint interval[TAU_SUN_CASCADES] = {1u, 1u, 2u, 4u};
    const uint phase[TAU_SUN_CASCADES] = {0u, 0u, 1u, 0u};
    const float3 sun_dir = p.sun_dir.xyz;
    const bool reset = (p.flags & TAU_SUN_FIT_RESET) != 0u;
    bool all_render = reset || sc.sun_dir.w == 0.0f || any(sc.sun_dir.xyz != sun_dir);
    // a staggered cascade skipping the frame of a change still renders it at its next turn
    const uint stale = (p.flags & TAU_SUN_FIT_CASTERS_CHANGED) != 0u ? 0xFu : sc.stale_mask;
    sc.sun_dir = float4(sun_dir, 1.0f);

    // split only the depth range on screen, quantised to quarter octaves so small changes don't resize the cascades
    const uint2 range = *(uint2*)p.range;
    float lo = TAU_SUN_SPLIT_NEAR;
    float hi = p.max_dist;
    if (range.y != 0u)
    {
        const float range_near = p.near_z / asfloat(range.y);
        const float range_far = p.near_z / max(asfloat(range.x), 1e-12f);
        lo = max(exp2(floor(log2(range_near) * 4.0f) / 4.0f), TAU_SUN_SPLIT_NEAR);
        hi = clamp(exp2(ceil(log2(range_far) * 4.0f) / 4.0f), lo * 2.0f, p.max_dist);
        lo = min(lo, hi * 0.5f);
    }
    if (lo != sc.split_near || hi != sc.split_far) { all_render = true; }
    sc.split_near = lo;
    sc.split_far = hi;
    float split[TAU_SUN_CASCADES + 1];
    for (uint i = 0; i <= TAU_SUN_CASCADES; i++)
    {
        const float t = float(i) / float(TAU_SUN_CASCADES);
        split[i] = p.split_lambda * lo * pow(hi / lo, t) + (1.0f - p.split_lambda) * (lo + (hi - lo) * t);
    }
    const float3 up = abs(sun_dir.y) > 0.99f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
    // light-space axes: x, y across, -z along the sun
    const float4x4 rot = look_at(0.0f, -sun_dir, up);
    const float res = float(p.res);

    uint mask = 0u;
    for (uint c = 0; c < TAU_SUN_CASCADES; c++)
    {
        SunCascade cas = sc.cascades[c];
        // the slice's bounding sphere: rotation invariant, the cascade's size never changes while turning
        float3 corner[8];
        float3 center = 0.0f;
        // the slice across the sun: casters outside it can't shadow it
        float2 slice_lo = 1e30f;
        float2 slice_hi = -1e30f;
        for (uint k = 0; k < 8; k++)
        {
            const float dist = (k & 4u) != 0u ? split[c + 1] : split[c];
            const float4 pv = float4((k & 1u) != 0u ? p.tan_x * dist : -p.tan_x * dist,
                                     (k & 2u) != 0u ? p.tan_y * dist : -p.tan_y * dist, -dist, 1.0f);
            corner[k] = mul(p.inv_view, pv).xyz;
            center += corner[k] * 0.125f;
            const float2 l = mul(rot, float4(corner[k], 1.0f)).xy;
            slice_lo = min(slice_lo, l);
            slice_hi = max(slice_hi, l);
        }
        // anything closer than the visible range (glass, particles) reads the first cascade
        if (c == 0u)
        {
            const float2 l = mul(rot, float4(p.inv_view[0].w, p.inv_view[1].w, p.inv_view[2].w, 1.0f)).xy;
            slice_lo = min(slice_lo, l);
            slice_hi = max(slice_hi, l);
        }
        // the slice left what was drawn (a stale far cascade while turning): out of turn
        const float pad = (TAU_SUN_SHADOW_MAX_RADIUS + 2.0f) * cas.info.x;
        const bool escaped = cas.cast_rect.x + pad > slice_lo.x || cas.cast_rect.y + pad > slice_lo.y ||
                             cas.cast_rect.z - pad < slice_hi.x || cas.cast_rect.w - pad < slice_hi.y;
        if (!(all_render || escaped || p.frame % interval[c] == phase[c])) { continue; }

        float r = 0.0f;
        for (uint k = 0; k < 8; k++) { r = max(r, length(corner[k] - center)); }
        r = ceil(r * 8.0f) / 8.0f;
        // the centre snapped to whole texels across the sun: static edges stay put as the camera moves
        const float texel = 2.0f * r / res;
        float3 cl = mul(rot, float4(center, 1.0f)).xyz;
        cl.x = floor(cl.x / texel) * texel;
        cl.y = floor(cl.y / texel) * texel;
        center = mul(transpose((float3x3)rot), cl);
        // the eye above every caster (towards the sun), depth over the receivers in the sphere
        float h = r;
        for (uint k = 0; k < 8; k++)
        {
            const float3 sk = float3((k & 1u) != 0u ? p.bounds_max.x : p.bounds_min.x,
                                     (k & 2u) != 0u ? p.bounds_max.y : p.bounds_min.y,
                                     (k & 4u) != 0u ? p.bounds_max.z : p.bounds_min.z);
            h = max(h, dot(sk - center, sun_dir));
        }
        h += 1.0f;
        const float4x4 lv = look_at(center + sun_dir * h, center, up);
        const float4x4 vp = mul(ortho(-r, r, -r, r, 0.0f, h + r), lv);
        // the drawn rect in the cascade's light view: the map and the sphere stay, only what is drawn changes
        const float margin = 0.1f * r + (TAU_SUN_SHADOW_MAX_RADIUS + 2.0f) * texel;
        const float2 rlo = max(slice_lo - margin - cl.xy, -r);
        const float2 rhi = min(slice_hi + margin - cl.xy, r);
        const float4 cast_rect = float4(cl.xy + rlo, cl.xy + rhi);
        // cached: the quadrant holds this exact projection and no caster changed; escaped against a side clamped to
        // the sphere redraws the same rect, so that is cached too
        if (!all_render && ((stale >> c) & 1u) == 0u && same(vp, cas.view_proj) &&
            (!escaped || all(cast_rect == cas.cast_rect)))
        {
            continue;
        }
        mask |= 1u << c;
        cas.view_proj = vp;
        cas.info = float4(texel, h + r, split[c + 1], 0.0f);
        cas.rect = float4(rlo, rhi) / (2.0f * r) + 0.5f;
        cas.cast_rect = cast_rect;
        sc.cascades[c] = cas;
    }
    sc.update_mask = mask;
    sc.stale_mask = stale & ~mask & 0xFu;
    for (uint c = 0; c < TAU_SUN_CASCADES; c++)
    {
        sc.renders[c] = (mask >> c) & 1u;
    }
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

struct ShadowPrimitive
{
    uint id : SV_PrimitiveID;
};

// the cluster a mesh group draws: false past the bucket's count
bool shadow_cluster(VisParams* p, uint3 gid, out uint cluster, out Instance* inst, out MeshPart part, out Meshlet m)
{
    const uint bucket = pc.custom_data & 0xFFu;
    uint* cc = (uint*)p.counters;
    const CullBucket b = ((CullBucket*)p.buckets)[bucket];
    const uint count = min(cc[TAU_CC_VISIBLE + bucket], b.capacity);
    const uint index = gid.y * p.mesh_groups_x + gid.x;
    cluster = b.offset + index;
    inst = nullptr;
    part = {};
    m = {};
    if (index >= count) { return false; }
    const uint2 e = ((uint2*)p.clusters)[cluster];
    inst = (Instance*)globals.instances + e.x;
    part = getBufferAs<MeshPart>(globals.mesh_parts)[inst.part];
    m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
    return true;
}

float4 shadow_position(VisParams* p, Instance* inst, MeshPart part, uint v)
{
    float* positions = (float*)part.positions;
    const float3 position = float3(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    const float4x4 vp = ((SunCascades*)globals.sun_cascades).cascades[p.cascade].view_proj;
    return mul(vp, float4(mul(inst.world, float4(position, 1.0f)), 1.0f));
}

// opaque casters: position only, no fragment work
[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
[Raster("ms_shadow", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
void ms_shadow(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID, out vertices ShadowVertex verts[64],
               out indices uint3 tris[124])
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
    for (uint t = lane; t < triangle_count; t += 64) { tris[t] = meshlet_local_triangle(part, m, t); }
}

// masked casters: the uv and the cluster for the alpha test
[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void ms_shadow_masked(uint lane: SV_GroupThreadID, uint3 gid: SV_GroupID, out vertices ShadowMaskedVertex verts[64],
                      out indices uint3 tris[124], out primitives ShadowPrimitive prims[124])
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
    for (uint t = lane; t < triangle_count; t += 64)
    {
        tris[t] = meshlet_local_triangle(part, m, t);
        prims[t].id = cluster;
    }
}

// the class's alpha test at mip 0, like the traced one: a shadow texel spans many texels, a coarse mip's averaged alpha
// drops below the cutoff and thins foliage
[shader("fragment")]
[Raster("ms_shadow_masked", "Opaque", 1, 1, "None")]
[DepthState("LessEqual", 1)]
void fs_shadow_masked<C : IMaterialClass>(ShadowMaskedVertex v, uint cluster: SV_PrimitiveID)
{
    VisParams* p = (VisParams*)pc.object_buffer;
    const uint instance = ((uint2*)p.clusters)[cluster].x;
    Instance* inst = (Instance*)globals.instances + instance;
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
    if (load_material<C>(row.data).alpha(v.uv, FixedLod(0.0f)) < row.alpha_cutoff) { discard; }
}

static const float3 CASCADE_TINT[TAU_SUN_CASCADES] = {float3(0.95f, 0.25f, 0.2f), float3(0.25f, 0.85f, 0.3f),
                                                     float3(0.25f, 0.45f, 0.95f), float3(0.95f, 0.85f, 0.2f)};

// TAU_DEBUG_VIEW_SHADOW_CASCADES: the cascade each pixel reads (grey: none, a ray), its texels as a checker, over the
// shaded normal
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
        const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, d, 1.0f));
        const float3 pos = globals.camera_pos.xyz + w.xyz / w.w;
        const float4 nrm = getStorageImage(p.normal)[tid.xy];
        const float3 ng = oct_decode(nrm.zw);
        const float shade = 0.35f + 0.65f * saturate(dot(oct_decode(nrm.xy), globals.sun_dir.xyz));
        float4 q;
        const int ci = sun_cascade_at(pos, ng, 4.0f / float(globals.sun_shadow_res), q);
        if (ci < 0) { c = 0.25f * shade; }
        else
        {
            const int2 texel = int2(floor((q.xy * 0.5f + 0.5f) * float(globals.sun_shadow_res)));
            const float checker = ((texel.x + texel.y) & 1) != 0 ? 1.0f : 0.8f;
            c = CASCADE_TINT[ci] * shade * checker;
        }
    }
    color[tid.xy] = float4(srgb_to_linear(c), 1.0f);
}

groupshared float2 gs_minmax[16 * 16];

// one TAU_SUN_MINMAX_TILE^2 tile per group, 4x4 texels per thread, then each level's cells from the finer ones; the
// quadrants the fit did not render keep theirs
[shader("compute")]
[numthreads(16, 16, 1)]
void cs_sun_minmax(uint3 gid: SV_GroupID, uint3 gtid: SV_GroupThreadID, uint gi: SV_GroupIndex)
{
    const SunMinMaxParams p = getBufferAs<SunMinMaxParams>(pc.object_buffer)[0];
    const uint half_tiles = p.atlas_res / (2u * TAU_SUN_MINMAX_TILE);
    const uint quadrant = (gid.x >= half_tiles ? 1u : 0u) + (gid.y >= half_tiles ? 2u : 0u);
    if (p.all == 0u && ((SunCascades*)p.cascades).renders[quadrant] == 0u) { return; }

    Texture2D atlas = getTexture(p.atlas);
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    const uint2 t0 = gid.xy * TAU_SUN_MINMAX_TILE + gtid.xy * 4u;
    const float inv = 1.0f / float(p.atlas_res);
    float lo = 1.0f;
    float hi = 0.0f;
    for (uint j = 0; j < 2; j++)
    {
        for (uint i = 0; i < 2; i++)
        {
            // the gather at the shared corner of texels (2i, 2j) .. (2i + 1, 2j + 1)
            const float4 d = atlas.GatherRed(smp, float2(t0 + uint2(2u * i + 1u, 2u * j + 1u)) * inv);
            lo = min(lo, min(min(d.x, d.y), min(d.z, d.w)));
            hi = max(hi, max(max(d.x, d.y), max(d.z, d.w)));
        }
    }
    gs_minmax[gi] = float2(lo, hi);
    GroupMemoryBarrierWithGroupSync();

    // level l: a cell spans 2 << l threads; its corner thread merges the 2x2 cells of the level before
    for (uint l = 0; l < TAU_SUN_MINMAX_LEVELS; l++)
    {
        const uint step = 1u << l;
        if (all((gtid.xy & (2u * step - 1u)) == 0u))
        {
            const float2 a = gs_minmax[gi];
            const float2 b = gs_minmax[gi + step];
            const float2 c = gs_minmax[gi + step * 16u];
            const float2 d = gs_minmax[gi + step * 17u];
            const float2 m = float2(min(min(a.x, b.x), min(c.x, d.x)), max(max(a.y, b.y), max(c.y, d.y)));
            gs_minmax[gi] = m;
            const uint2 cell = gid.xy * (TAU_SUN_MINMAX_TILE / (TAU_SUN_MINMAX_CELL << l)) + gtid.xy / (2u * step);
            getStorageImage(p.out[l])[cell] = float4(m, 0.0f, 0.0f);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
