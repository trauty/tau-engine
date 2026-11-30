// two-phase GPU culling of the visibility buffer's geometry
//   phase 0: instances in the frustum whose last-frame box passes last frame's Hi-Z become batches (<= 64 meshlets),
//            their clusters are tested (frustum, normal cone, Hi-Z) and go to their bucket's range; what the Hi-Z
//            rejects waits for phase 1
//   (the prepass draws phase 0, the Hi-Z is rebuilt from that depth)
//   phase 1: the waiting instances and clusters against this frame's Hi-Z, appended after phase 0
// the Hi-Z built between the phases is next frame's (one depth read per frame; phase 1's clusters are missing from
// it, so next frame's phase 0 may draw a few clusters they occlude)
// one-phase modes: a sun cascade's casters (TAU_CULL_CASCADE), the local shadow atlas's faces (TAU_CULL_LIGHT_FACES:
// the face rides in the instance word's top bits of batches and clusters)
import tau_cull;
import tau_shadow;

#include "tau/rhi/shader_shared.h"

static const uint GROUP = 64;

uint* counters(CullParams* p) { return (uint*)p.counters; }

void add_stat(CullParams* p, uint word, uint value)
{
    if (value > 0u) { InterlockedAdd(counters(p)[word], value); }
}

// the level's meshlets of one instance as batches of the phase's list
void emit_batches(CullParams* p, uint instance, uint lod, uint meshlets)
{
    const uint n = (meshlets + TAU_CULL_BATCH - 1u) / TAU_CULL_BATCH;
    if (n == 0u) { return; }
    uint base;
    InterlockedAdd(counters(p)[TAU_CC_BATCHES + p.phase], n, base);
    uint4* batches = (uint4*)p.batches + p.phase * p.batch_capacity;
    for (uint b = 0; b < n; b++)
    {
        if (base + b >= p.batch_capacity)
        {
            add_stat(p, TAU_CC_STAT_OVERFLOW, 1u);
            return;
        }
        const uint first = b * TAU_CULL_BATCH;
        batches[base + b] = uint4(instance, lod, first, min(TAU_CULL_BATCH, meshlets - first));
    }
}

// a face's side planes through the light (inward normals): sf x fwd -+ right, sf x fwd -+ up
void face_planes(Light light, uint face, out float3 planes[4])
{
    float3 fwd, right, up;
    light_face_basis(light, face, fwd, right, up);
    const float s = light_face_scale(light);
    planes[0] = s * fwd - right;
    planes[1] = s * fwd + right;
    planes[2] = s * fwd - up;
    planes[3] = s * fwd + up;
}

// a sphere (c, r) can cast into the face: inside the light's range and the face's pyramid
bool face_sphere_visible(Light light, uint face, float3 c, float r)
{
    const float3 d = c - light.position;
    if (dot(d, d) > (light.range + r) * (light.range + r)) { return false; }
    float3 planes[4];
    face_planes(light, face, planes);
    for (uint k = 0; k < 4; k++)
    {
        if (dot(planes[k], d) < -r * length(planes[k])) { return false; }
    }
    return true;
}

// TAU_CULL_LIGHT_FACES: one thread per pair (the CPU tested its box against the face); the level from a face texel at
// the box's nearest point to the light
void light_face_instance(CullParams* p, uint k)
{
    if (k >= p.slot_count) { return; }
    const uint pair = ((uint*)p.pairs)[k];
    const uint i = pair & TAU_LIGHT_FACE_INSTANCE_MASK;
    const LightFace f = ((LightFace*)p.faces)[pair >> TAU_LIGHT_FACE_SHIFT];
    const Light light = ((Light*)p.lights)[f.light];
    const CullRecord rec = ((CullRecord*)p.cull)[i];
    if (rec.bucket == TAU_CULL_BUCKET_NONE || rec.meshlets == 0u) { return; }
    Instance* inst = (Instance*)globals.instances + i;
    MeshPart* part = (MeshPart*)globals.mesh_parts + inst.part;
    const float dist = length(clamp(light.position, rec.aabb_min, rec.aabb_max) - light.position);
    const float texel = 2.0f * light_face_scale(light) * dist / float(globals.light_shadow_tile);
    const uint level = p.forced_lod >= 0       ? min(uint(p.forced_lod), max(part.lod_count, 1u) - 1u)
                       : p.lod_texels > 0.0f ? lod_for_error(part, p.lod_texels * texel / max(rec.scale, 1e-6f))
                                             : 0u;
    add_stat(p, TAU_CC_STAT_INSTANCES, 1u);
    emit_batches(p, pair, level, part.lods[level].meshlet_count);
}

// phase 0: one thread per slot; phase 1: one per waiting instance; light faces: one per pair
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_cull_instances(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    CullParams* p = cull_params();
    uint* cc = counters(p);
    if ((p.flags & TAU_CULL_LIGHT_FACES) != 0u)
    {
        light_face_instance(p, linear_group(gid, p.max_dispatch) * GROUP + lane);
        return;
    }
    uint i;
    if (p.phase == 0u)
    {
        i = linear_group(gid, p.max_dispatch) * GROUP + lane;
        if (i >= p.slot_count) { return; }
    }
    else
    {
        const uint k = linear_group(gid, p.max_dispatch) * GROUP + lane;
        if (k >= min(cc[TAU_CC_OCCLUDED_INSTANCES], p.slot_count)) { return; }
        i = ((uint*)p.occluded_instances)[k];
    }

    const CullRecord rec = ((CullRecord*)p.cull)[i];
    if (rec.bucket == TAU_CULL_BUCKET_NONE || rec.meshlets == 0u) { return; }
    Instance* inst = (Instance*)globals.instances + i;
    MeshPart* part = (MeshPart*)globals.mesh_parts + inst.part;
    uint* lods = (uint*)p.lods;

    if ((p.flags & TAU_CULL_CASCADE) != 0u)
    {
        // casters that can shadow the cascade's rect, at least 2 texels wide (the filter averages smaller ones away)
        SunCascades* sun = (SunCascades*)globals.sun_cascades;
        if ((inst.flags & TAU_INSTANCE_NO_SHADOW) != 0u || ((sun.update_mask >> p.cascade) & 1u) == 0u) { return; }
        const SunCascade c = sun.cascades[p.cascade];
        const float texel = c.info.x;
        const float3 e = rec.aabb_max - rec.aabb_min;
        if (max(e.x, max(e.y, e.z)) < 2.0f * texel || !cascade_box_visible(c, rec.aabb_min, rec.aabb_max)) { return; }
        const uint level = p.forced_lod >= 0       ? min(uint(p.forced_lod), max(part.lod_count, 1u) - 1u)
                           : p.lod_texels > 0.0f ? lod_for_error(part, p.lod_texels * texel / max(rec.scale, 1e-6f))
                                                 : 0u;
        add_stat(p, TAU_CC_STAT_INSTANCES, 1u);
        emit_batches(p, i, level, part.lods[level].meshlet_count);
        return;
    }

    uint lod;
    if (p.phase == 0u)
    {
        if ((p.flags & TAU_CULL_FRUSTUM) != 0u && !box_in_frustum(p, rec.aabb_min, rec.aabb_max)) { return; }
        const uint last = (p.flags & TAU_CULL_LOD_HISTORY) != 0u ? lods[i] : 0u;
        lod = select_lod(p, part, rec.aabb_min, rec.aabb_max, rec.scale, last);
        lods[i] = lod;
        if ((p.flags & TAU_CULL_OCCLUSION) != 0u)
        {
            // where it was when last frame's depth was drawn
            float3 bmin = rec.aabb_min;
            float3 bmax = rec.aabb_max;
            if ((inst.flags & TAU_INSTANCE_MOVING) != 0u)
            {
                xform_box(inst.prev_world, part.aabb_min, part.aabb_max, bmin, bmax);
            }
            if (!box_unoccluded(p, p.prev_view_proj, bmin, bmax))
            {
                uint k;
                InterlockedAdd(cc[TAU_CC_OCCLUDED_INSTANCES], 1u, k);
                ((uint*)p.occluded_instances)[k] = i;
                return;
            }
        }
    }
    else
    {
        lod = lods[i];
        if (!box_unoccluded(p, p.view_proj, rec.aabb_min, rec.aabb_max)) { return; }
    }
    add_stat(p, TAU_CC_STAT_INSTANCES + p.phase, 1u);
    emit_batches(p, i, lod, part.lods[lod].meshlet_count);
}

groupshared uint gs_visible;
groupshared uint gs_occluded;
groupshared uint gs_triangles;
groupshared uint gs_visible_base;
groupshared uint gs_occluded_base;

// the start of the phase's run in a bucket's range: phase 1 appends after phase 0
uint phase_start(CullParams* p, uint bucket, uint phase)
{
    if (phase == 0u) { return 0u; }
    const CullBucket b = ((CullBucket*)p.buckets)[bucket];
    return min(counters(p)[TAU_CC_VISIBLE + bucket], b.capacity);
}

void store_cluster(CullParams* p, uint bucket, uint index, uint2 entry)
{
    const CullBucket b = ((CullBucket*)p.buckets)[bucket];
    const uint at = phase_start(p, bucket, p.phase) + index;
    if (at < b.capacity) { ((uint2*)p.clusters)[b.offset + at] = entry; }
    else
    {
        add_stat(p, TAU_CC_STAT_OVERFLOW, 1u);
    }
}

// one workgroup per batch, a thread per meshlet
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_cull_clusters(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    CullParams* p = cull_params();
    uint* cc = counters(p);
    const uint group = linear_group(gid, p.max_dispatch);
    if (group >= min(cc[TAU_CC_BATCHES + p.phase], p.batch_capacity)) { return; }

    if (lane == 0u)
    {
        gs_visible = 0u;
        gs_occluded = 0u;
        gs_triangles = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint4 batch = ((uint4*)p.batches)[p.phase * p.batch_capacity + group];
    const bool faces = (p.flags & TAU_CULL_LIGHT_FACES) != 0u;
    const uint instance = faces ? batch.x & TAU_LIGHT_FACE_INSTANCE_MASK : batch.x;
    const uint lod = batch.y;
    const CullRecord rec = ((CullRecord*)p.cull)[instance];
    Instance* inst = (Instance*)globals.instances + instance;
    MeshPart* part = (MeshPart*)globals.mesh_parts + inst.part;

    const uint meshlet = part.lods[lod].first_meshlet + batch.z + lane;
    bool visible = lane < batch.w;
    bool occluded = false;
    uint triangles = 0u;
    if (visible)
    {
        const Meshlet m = ((Meshlet*)part.meshlets)[meshlet];
        triangles = meshlet_triangle_count(m);
        // skinned: the instance box covers it, the rest-pose sphere does not
        if ((rec.flags & TAU_CULL_DEFORMED) == 0u)
        {
            const float3 c = xform_point(inst.world, m.center);
            const float r = m.radius * rec.scale;
            if ((p.flags & TAU_CULL_FRUSTUM) != 0u) { visible = sphere_in_frustum(p, c, r); }
            if ((p.flags & TAU_CULL_CASCADE) != 0u)
            {
                visible = cascade_box_visible(((SunCascades*)globals.sun_cascades).cascades[p.cascade], c - r, c + r);
            }
            if (faces)
            {
                const LightFace f = ((LightFace*)p.faces)[batch.x >> TAU_LIGHT_FACE_SHIFT];
                visible = face_sphere_visible(((Light*)p.lights)[f.light], f.face, c, r);
            }
            const bool single_sided = rec.bucket / TAU_CULL_KINDS != TAU_CULL_TWO_SIDED_MODE;
            if (visible && (p.flags & TAU_CULL_CONES) != 0u && single_sided && (rec.flags & TAU_CULL_NON_UNIFORM) == 0u)
            {
                visible = !cone_culled(m, inst.world, c, r, p.camera.xyz);
            }
            if (visible && (p.flags & TAU_CULL_OCCLUSION) != 0u)
            {
                if (p.phase == 0u)
                {
                    const float3 pc =
                        (inst.flags & TAU_INSTANCE_MOVING) != 0u ? xform_point(inst.prev_world, m.center) : c;
                    occluded = !box_unoccluded(p, p.prev_view_proj, pc - r, pc + r);
                }
                else
                {
                    occluded = !box_unoccluded(p, p.view_proj, c - r, c + r);
                }
                visible = !occluded;
                // phase 1 has no later chance: rejected for good
                if (p.phase != 0u) { occluded = false; }
            }
        }
    }

    uint local = 0u;
    uint occluded_local = 0u;
    if (visible)
    {
        InterlockedAdd(gs_visible, 1u, local);
        InterlockedAdd(gs_triangles, triangles);
    }
    if (occluded) { InterlockedAdd(gs_occluded, 1u, occluded_local); }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        if (gs_visible > 0u)
        {
            InterlockedAdd(cc[TAU_CC_VISIBLE + p.phase * TAU_CULL_BUCKETS + rec.bucket], gs_visible, gs_visible_base);
            add_stat(p, TAU_CC_STAT_CLUSTERS + p.phase, gs_visible);
            add_stat(p, TAU_CC_STAT_TRIANGLES + p.phase, gs_triangles);
        }
        if (gs_occluded > 0u) { InterlockedAdd(cc[TAU_CC_OCCLUDED_CLUSTERS], gs_occluded, gs_occluded_base); }
    }
    GroupMemoryBarrierWithGroupSync();

    const uint entry = meshlet | lod << TAU_VIS_LOD_SHIFT;
    if (visible)
    {
        store_cluster(p, rec.bucket, gs_visible_base + local, uint2(batch.x, entry | p.phase << TAU_VIS_PHASE_SHIFT));
    }
    if (occluded)
    {
        const uint k = gs_occluded_base + occluded_local;
        if (k < p.cluster_capacity) { ((uint2*)p.occluded_clusters) [k] = uint2(instance, entry); }
        else
        {
            add_stat(p, TAU_CC_STAT_OVERFLOW, 1u);
        }
    }
}

// phase 1: the clusters phase 0's Hi-Z rejected, against this frame's
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_cull_occluded(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    CullParams* p = cull_params();
    uint* cc = counters(p);
    const uint k = linear_group(gid, p.max_dispatch) * GROUP + lane;
    if (k >= min(cc[TAU_CC_OCCLUDED_CLUSTERS], p.cluster_capacity)) { return; }

    const uint2 e = ((uint2*)p.occluded_clusters)[k];
    const CullRecord rec = ((CullRecord*)p.cull)[e.x];
    Instance* inst = (Instance*)globals.instances + e.x;
    MeshPart* part = (MeshPart*)globals.mesh_parts + inst.part;
    const Meshlet m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
    const float3 c = xform_point(inst.world, m.center);
    const float r = m.radius * rec.scale;
    if (!box_unoccluded(p, p.view_proj, c - r, c + r)) { return; }

    uint index;
    InterlockedAdd(cc[TAU_CC_VISIBLE + TAU_CULL_BUCKETS + rec.bucket], 1u, index);
    add_stat(p, TAU_CC_STAT_CLUSTERS + 1u, 1u);
    add_stat(p, TAU_CC_STAT_TRIANGLES + 1u, meshlet_triangle_count(m));
    store_cluster(p, rec.bucket, index, uint2(e.x, e.y | 1u << TAU_VIS_PHASE_SHIFT));
}

void write_groups(uint* args, uint n, uint max_x)
{
    args[0] = min(n, max_x);
    args[1] = n == 0u ? 1u : (n + max_x - 1u) / max_x;
    args[2] = 1u;
}

// indirect arguments between the steps; pc.custom_data: 0 after phase 0's instances, 1 after its clusters,
// 2 after phase 1's instances, 3 after its clusters
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_cull_args(uint lane: SV_GroupIndex)
{
    CullParams* p = cull_params();
    uint* cc = counters(p);
    const uint step = pc.custom_data;
    if (step == 0u && lane == 0u)
    {
        write_groups(cc + TAU_CC_DISPATCH + TAU_CC_DISPATCH_CLUSTERS_0 * 3u, min(cc[TAU_CC_BATCHES], p.batch_capacity),
                     p.max_dispatch);
        const uint waiting = min(cc[TAU_CC_OCCLUDED_INSTANCES], p.slot_count);
        write_groups(cc + TAU_CC_DISPATCH + TAU_CC_DISPATCH_INSTANCES_1 * 3u, (waiting + GROUP - 1u) / GROUP,
                     p.max_dispatch);
    }
    if (step == 2u && lane == 0u)
    {
        write_groups(cc + TAU_CC_DISPATCH + TAU_CC_DISPATCH_CLUSTERS_1 * 3u,
                     min(cc[TAU_CC_BATCHES + 1u], p.batch_capacity), p.max_dispatch);
    }
    if (step == 1u && lane == 0u)
    {
        const uint waiting = min(cc[TAU_CC_OCCLUDED_CLUSTERS], p.cluster_capacity);
        write_groups(cc + TAU_CC_DISPATCH + TAU_CC_DISPATCH_OCCLUDED * 3u, (waiting + GROUP - 1u) / GROUP,
                     p.max_dispatch);
    }
    if ((step == 1u || step == 3u) && lane < TAU_CULL_BUCKETS)
    {
        const uint phase = step == 1u ? 0u : 1u;
        const CullBucket b = ((CullBucket*)p.buckets)[lane];
        const uint start = phase_start(p, lane, phase);
        const uint n = min(cc[TAU_CC_VISIBLE + phase * TAU_CULL_BUCKETS + lane], b.capacity - start);
        write_groups(cc + TAU_CC_DRAWS + (phase * TAU_CULL_BUCKETS + lane) * 3u, n, p.max_mesh_groups);
    }
}

// Hi-Z levels: the farthest (reverse z: smallest) depth of the 2x2 texels above; sizes round up, so the edge
// texels clamp and every texel above is covered
// - one group: a 16x16 tile of the first level (one texel per thread), then down to 1x1 in groupshared (count levels)
// - texels past a level's edge hold +inf, so a clamped 2x2 equals the min over the in-range texels
#define HIZ_TILE 16u
#define HIZ_FAR 3.4e38f
groupshared float gs_hiz[HIZ_TILE * HIZ_TILE];

[shader("compute")]
[numthreads(16, 16, 1)]
void cs_hiz_reduce(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uint3 tid: SV_DispatchThreadID)
{
    const HizParams h = getBufferAs<HizParams>(pc.object_buffer)[0];
    float d = HIZ_FAR;
    if (all(tid.xy < h.dst_size[0]))
    {
        const int2 s0 = int2(tid.xy) * 2;
        const int2 s1 = min(s0 + 1, int2(h.src_size) - 1);
        if (h.from_depth != 0u)
        {
            Texture2D src = getTexture(h.src);
            d = min(min(src.Load(int3(s0, 0)).r, src.Load(int3(s1.x, s0.y, 0)).r),
                    min(src.Load(int3(s0.x, s1.y, 0)).r, src.Load(int3(s1, 0)).r));
        }
        else
        {
            RWTexture2D<float4> src = getStorageImage(h.src);
            d = min(min(src[s0].r, src[int2(s1.x, s0.y)].r), min(src[int2(s0.x, s1.y)].r, src[s1].r));
        }
        getStorageImage(h.dst[0])[tid.xy] = float4(d, 0.0f, 0.0f, 0.0f);
    }
    gs_hiz[local.y * HIZ_TILE + local.x] = d;

    for (uint level = 1u; level < h.count; level++)
    {
        const uint n = HIZ_TILE >> level;
        const bool active = all(local.xy < n);
        GroupMemoryBarrierWithGroupSync();
        if (active)
        {
            const uint i = 2u * local.y * HIZ_TILE + 2u * local.x;
            d = min(min(gs_hiz[i], gs_hiz[i + 1u]), min(gs_hiz[i + HIZ_TILE], gs_hiz[i + HIZ_TILE + 1u]));
        }
        GroupMemoryBarrierWithGroupSync();
        if (active)
        {
            gs_hiz[local.y * HIZ_TILE + local.x] = d;
            const uint2 dst = group.xy * n + local.xy;
            if (all(dst < h.dst_size[level])) { getStorageImage(h.dst[level])[dst] = float4(d, 0.0f, 0.0f, 0.0f); }
        }
    }
}
