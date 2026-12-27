// two-phase GPU culling of the visibility buffer's geometry
//   phase 0: instances in the frustum whose last-frame box passes last frame's Hi-Z become batches (<= 64 meshlets),
//            their clusters are tested (frustum, normal cone, Hi-Z) and go to their bucket's range; what the Hi-Z
//            rejects waits for phase 1
//   (the prepass draws phase 0, the Hi-Z is rebuilt from that depth)
//   phase 1: the waiting instances and clusters against this frame's Hi-Z, appended after phase 0
// the Hi-Z built between the phases is next frame's (one depth read per frame; phase 1's clusters are missing from
// it, so next frame's phase 0 may draw a few clusters they occlude)
// one-phase modes: a directional light cascade's casters (TAU_CULL_CASCADE), the local shadow atlas's faces
// (TAU_CULL_LIGHT_FACES: the face rides in the instance word's top bits of batches and clusters)
// the main view's lists keep their input order (TAU_CULL_ORDERED): the prepass draws them in list order and an exact
// depth tie goes to the later cluster, so atomic appends would pick another surface each run; the shadow modes
// write depth only and append in any order
import tau_cull;
import tau_shadow;
import tau_sway;
import tau_tier;

#include "tau/rhi/shader_shared.h"

static const uint GROUP = TAU_CULL_GROUP;

uint* counters(CullParams* p) { return (uint*)p.counters; }

void add_stat(CullParams* p, uint word, uint value)
{
    if (value > 0u) { InterlockedAdd(counters(p)[word], value); }
}

// the counters only a stats reader wants (the overflow word is always counted)
void count_stat(CullParams* p, uint word, uint value)
{
    if ((p.flags & TAU_CULL_STATS) != 0u) { add_stat(p, word, value); }
}

uint batch_count(uint meshlets) { return (meshlets + TAU_CULL_BATCH - 1u) / TAU_CULL_BATCH; }

// the level's meshlets of one instance as batches of the phase's list, from base
void write_batches(CullParams* p, uint base, uint instance, uint lod, uint meshlets)
{
    uint4* batches = (uint4*)p.batches + p.phase * p.batch_capacity;
    for (uint b = 0; b < batch_count(meshlets); b++)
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

// appended wherever the counter is (the shadow modes)
void emit_batches(CullParams* p, uint instance, uint lod, uint meshlets)
{
    const uint n = batch_count(meshlets);
    if (n == 0u) { return; }
    uint base;
    InterlockedAdd(counters(p)[TAU_CC_BATCHES + p.phase], n, base);
    write_batches(p, base, instance, lod, meshlets);
}

// ordered appends: a dispatch's workgroups take tickets in launch order and add their counts to the lists' running
// totals in ticket order (decoupled look-back), whatever order they run in. A status word per (ticket, counter):
// ORD_AGG | count once counted, ORD_INC | the total up to and with it once the groups before are in; a group waits
// only on lower tickets, groups that already run
static const uint ORD_AGG = 1u << 30u;
static const uint ORD_INC = 2u << 30u;
static const uint ORD_VALUE = ORD_AGG - 1u;

groupshared uint gs_ticket;
groupshared uint gs_count[GROUP];
groupshared uint gs_base[GROUP];
groupshared uint2 gs_scan[GROUP];

uint take_ticket(CullParams* p, uint site, uint lane)
{
    if (lane == 0u)
    {
        uint t;
        InterlockedAdd(counters(p)[TAU_CC_TICKETS + site], 1u, t);
        gs_ticket = t;
    }
    GroupMemoryBarrierWithGroupSync();
    return gs_ticket;
}

// every lane: v's exclusive prefix in lane order, the group's total
uint2 group_prefix(uint2 v, uint lane, out uint2 total)
{
    gs_scan[lane] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint d = 1u; d < GROUP; d <<= 1u)
    {
        const uint2 add = lane >= d ? gs_scan[lane - d] : uint2(0u, 0u);
        GroupMemoryBarrierWithGroupSync();
        gs_scan[lane] += add;
        GroupMemoryBarrierWithGroupSync();
    }
    total = gs_scan[GROUP - 1u];
    const uint2 inclusive = gs_scan[lane];
    GroupMemoryBarrierWithGroupSync();
    return inclusive - v;
}

// every lane (a group-uniform call): gs_base[c] = counter c's counts of the tickets before this one, gs_count[c]
// this group's; groups past the region (no work) publish nothing
void ordered_bases(CullParams* p, uint region, uint groups, uint ticket, uint n, uint lane)
{
    if (ticket >= groups) { return; }
    if (lane < n)
    {
        uint* status = (uint*)p.order + region;
        const uint count = gs_count[lane];
        uint old;
        InterlockedExchange(status[ticket * n + lane], (ticket == 0u ? ORD_INC : ORD_AGG) | count, old);
        uint prefix = 0u;
        uint waits = 0u;
        uint j = ticket;
        while (j > 0u)
        {
            uint st;
            InterlockedOr(status[(j - 1u) * n + lane], 0u, st);
            // not counted yet: the group runs, wait
            if (st == 0u)
            {
                waits++;
                continue;
            }
            prefix += st & ORD_VALUE;
            if ((st & ORD_INC) != 0u) { break; }
            j--;
        }
        if (ticket != 0u) { InterlockedExchange(status[ticket * n + lane], ORD_INC | (prefix + count), old); }
        if (waits > 0u && (p.flags & TAU_CULL_STATS) != 0u)
        {
            InterlockedAdd(counters(p)[TAU_CC_STAT_WAITS], waits);
            InterlockedMax(counters(p)[TAU_CC_STAT_WAIT_MAX], waits);
        }
        gs_base[lane] = prefix;
    }
    GroupMemoryBarrierWithGroupSync();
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
    count_stat(p, TAU_CC_STAT_INSTANCES, 1u);
    emit_batches(p, pair, level, part.lods[level].meshlet_count);
}

// the main view's step for one input (phase 0: a slot, phase 1: a waiting instance): its level and batches, or that
// it waits for phase 1
struct ViewInstance
{
    uint slot;
    uint lod;
    uint meshlets;
    bool waits;
};

ViewInstance view_instance(CullParams* p, uint k)
{
    ViewInstance r = {0u, 0u, 0u, false};
    uint* cc = counters(p);
    uint i;
    if (p.phase == 0u)
    {
        if (k >= p.slot_count) { return r; }
        i = k;
    }
    else
    {
        if (k >= min(cc[TAU_CC_OCCLUDED_INSTANCES], p.slot_count)) { return r; }
        i = ((uint*)p.occluded_instances)[k];
    }
    r.slot = i;
    const CullRecord rec = ((CullRecord*)p.cull)[i];
    if (rec.bucket == TAU_CULL_BUCKET_NONE || rec.meshlets == 0u) { return r; }
    Instance* inst = (Instance*)globals.instances + i;
    MeshPart* part = (MeshPart*)globals.mesh_parts + inst.part;
    uint* lods = (uint*)p.lods;

    uint lod;
    if (p.phase == 0u)
    {
        if ((p.flags & TAU_CULL_FRUSTUM) != 0u && !box_in_frustum(p, rec.aabb_min, rec.aabb_max)) { return r; }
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
                r.waits = true;
                return r;
            }
        }
    }
    else
    {
        lod = lods[i];
        if (!box_unoccluded(p, p.view_proj, rec.aabb_min, rec.aabb_max)) { return r; }
    }
    count_stat(p, TAU_CC_STAT_INSTANCES + p.phase, 1u);
    r.lod = lod;
    r.meshlets = part.lods[lod].meshlet_count;
    return r;
}

// the main view: batches and waiting instances in input order
void view_instances(CullParams* p, uint lane)
{
    const uint ticket = take_ticket(p, TAU_CC_SITE_INSTANCES + p.phase, lane);
    const ViewInstance r = view_instance(p, ticket * GROUP + lane);
    uint2 total;
    const uint2 at = group_prefix(uint2(batch_count(r.meshlets), r.waits ? 1u : 0u), lane, total);
    if (lane == 0u)
    {
        gs_count[0] = total.x;
        gs_count[1] = total.y;
        // the totals for the args (sums: any order)
        add_stat(p, TAU_CC_BATCHES + p.phase, total.x);
        add_stat(p, TAU_CC_OCCLUDED_INSTANCES, total.y);
    }
    GroupMemoryBarrierWithGroupSync();
    ordered_bases(p, p.order_instances, (p.slot_count + GROUP - 1u) / GROUP, ticket, 2u, lane);
    if (r.meshlets > 0u) { write_batches(p, gs_base[0] + at.x, r.slot, r.lod, r.meshlets); }
    if (r.waits) { ((uint*)p.occluded_instances)[gs_base[1] + at.y] = r.slot; }
}

// phase 0: one thread per slot; phase 1: one per waiting instance; light faces: one per pair
[shader("compute")]
[numthreads(TAU_CULL_GROUP, 1, 1)]
void cs_cull_instances(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    CullParams* p = cull_params();
    if ((p.flags & TAU_CULL_ORDERED) != 0u)
    {
        view_instances(p, lane);
        return;
    }
    if ((p.flags & TAU_CULL_LIGHT_FACES) != 0u)
    {
        light_face_instance(p, linear_group(gid, p.max_dispatch) * GROUP + lane);
        return;
    }

    // a directional light cascade's casters, one thread per slot: those that can shadow the cascade's rect, at least
    // 2 texels wide (the filter averages smaller ones away)
    const uint i = linear_group(gid, p.max_dispatch) * GROUP + lane;
    if (i >= p.slot_count) { return; }
    const CullRecord rec = ((CullRecord*)p.cull)[i];
    if (rec.bucket == TAU_CULL_BUCKET_NONE || rec.meshlets == 0u) { return; }
    Instance* inst = (Instance*)globals.instances + i;
    MeshPart* part = (MeshPart*)globals.mesh_parts + inst.part;
    if ((inst.flags & TAU_INSTANCE_NO_SHADOW) != 0u) { return; }
    const DirLightCascade c = ((DirLightCascades*)globals.dir_light_cascades).cascades[p.cascade];
    const float texel = c.info.x;
    const float3 e = rec.aabb_max - rec.aabb_min;
    if (max(e.x, max(e.y, e.z)) < 2.0f * texel || !cascade_box_visible(c, rec.aabb_min, rec.aabb_max)) { return; }
    const uint level = p.forced_lod >= 0       ? min(uint(p.forced_lod), max(part.lod_count, 1u) - 1u)
                       : p.lod_texels > 0.0f ? lod_for_error(part, p.lod_texels * texel / max(rec.scale, 1e-6f))
                                             : 0u;
    count_stat(p, TAU_CC_STAT_INSTANCES, 1u);
    emit_batches(p, i, level, part.lods[level].meshlet_count);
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
[numthreads(TAU_CULL_GROUP, 1, 1)]
void cs_cull_clusters(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    CullParams* p = cull_params();
    uint* cc = counters(p);
    const bool ordered = (p.flags & TAU_CULL_ORDERED) != 0u;
    const uint group = ordered ? take_ticket(p, TAU_CC_SITE_CLUSTERS + p.phase, lane) : linear_group(gid, p.max_dispatch);
    // an ordered group past the list still counts (nothing) for the ones after it
    const bool live = group < min(cc[TAU_CC_BATCHES + p.phase], p.batch_capacity);
    if (!ordered && !live) { return; }

    if (lane == 0u)
    {
        gs_visible = 0u;
        gs_occluded = 0u;
        gs_triangles = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint4 batch = live ? ((uint4*)p.batches)[p.phase * p.batch_capacity + group] : uint4(0u, 0u, 0u, 0u);
    const bool faces = (p.flags & TAU_CULL_LIGHT_FACES) != 0u;
    const uint instance = faces ? batch.x & TAU_LIGHT_FACE_INSTANCE_MASK : batch.x;
    const uint lod = batch.y;
    const CullRecord rec = ((CullRecord*)p.cull)[instance];
    Instance* inst = (Instance*)globals.instances + instance;
    MeshPart* part = (MeshPart*)globals.mesh_parts + inst.part;

    const uint meshlet = part.lods[lod].first_meshlet + batch.z + lane;
    bool visible = live && lane < batch.w;
    bool occluded = false;
    uint triangles = 0u;
    if (visible)
    {
        const Meshlet m = ((Meshlet*)part.meshlets)[meshlet];
        triangles = meshlet_triangle_count(m);
        // skinned: the instance box covers it, the rest-pose sphere does not
        if ((rec.flags & TAU_CULL_DEFORMED) == 0u)
        {
            float3 c = xform_point(inst.world, m.center);
            float r = m.radius * rec.scale;
            const bool sways = (rec.flags & TAU_CULL_SWAYS) != 0u;
            if (sways) { c = swayed_sphere(sway_now(inst.deform), c, r); }
            if ((p.flags & TAU_CULL_FRUSTUM) != 0u) { visible = sphere_in_frustum(p, c, r); }
            if ((p.flags & TAU_CULL_CASCADE) != 0u)
            {
                DirLightCascades* cascades = (DirLightCascades*)globals.dir_light_cascades;
                visible = cascade_box_visible(cascades.cascades[p.cascade], c - r, c + r);
            }
            if (faces)
            {
                const LightFace f = ((LightFace*)p.faces)[batch.x >> TAU_LIGHT_FACE_SHIFT];
                visible = face_sphere_visible(((Light*)p.lights)[f.light], f.face, c, r);
            }
            const bool single_sided = rec.bucket / TAU_CULL_KINDS != TAU_CULL_TWO_SIDED_MODE;
            if (visible && (p.flags & TAU_CULL_CONES) != 0u && single_sided &&
                (rec.flags & (TAU_CULL_NON_UNIFORM | TAU_CULL_SWAYS)) == 0u)
            {
                visible = !cone_culled(m, inst.world, c, r, p.camera.xyz);
            }
            if (visible && (p.flags & TAU_CULL_OCCLUSION) != 0u)
            {
                if (p.phase == 0u)
                {
                    const float3 pc =
                        (inst.flags & TAU_INSTANCE_MOVING) != 0u && !sways ? xform_point(inst.prev_world, m.center) : c;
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
    if (ordered)
    {
        // a batch is one instance's: one bucket; its counter, the waiting list's after the buckets'
        uint2 total;
        const uint2 at = group_prefix(uint2(visible ? 1u : 0u, occluded ? 1u : 0u), lane, total);
        local = at.x;
        occluded_local = at.y;
        if (visible) { InterlockedAdd(gs_triangles, triangles); }
        const uint n = p.order_lanes;
        const uint own = live ? ((CullBucket*)p.buckets)[rec.bucket].lane : ~0u;
        if (lane < n) { gs_count[lane] = lane == own ? total.x : lane == n - 1u ? total.y : 0u; }
        GroupMemoryBarrierWithGroupSync();
        ordered_bases(p, p.order_clusters, p.batch_capacity, group, n, lane);
        if (lane == 0u)
        {
            // no lane: a bucket clamped to no range (store_cluster counts the overflow)
            gs_visible_base = own < n ? gs_base[own] : 0u;
            gs_occluded_base = gs_base[n - 1u];
            // the totals for the args (sums: any order)
            if (total.x > 0u)
            {
                InterlockedAdd(cc[TAU_CC_VISIBLE + p.phase * TAU_CULL_BUCKETS + rec.bucket], total.x);
                count_stat(p, TAU_CC_STAT_CLUSTERS + p.phase, total.x);
                count_stat(p, TAU_CC_STAT_TRIANGLES + p.phase, gs_triangles);
            }
            add_stat(p, TAU_CC_OCCLUDED_CLUSTERS, total.y);
        }
    }
    else
    {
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
                InterlockedAdd(cc[TAU_CC_VISIBLE + p.phase * TAU_CULL_BUCKETS + rec.bucket], gs_visible,
                               gs_visible_base);
                count_stat(p, TAU_CC_STAT_CLUSTERS + p.phase, gs_visible);
                count_stat(p, TAU_CC_STAT_TRIANGLES + p.phase, gs_triangles);
            }
            if (gs_occluded > 0u) { InterlockedAdd(cc[TAU_CC_OCCLUDED_CLUSTERS], gs_occluded, gs_occluded_base); }
        }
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

groupshared uint gs_bucket[GROUP];

// phase 1: the clusters phase 0's Hi-Z rejected, against this frame's; after phase 1's batches in each bucket
[shader("compute")]
[numthreads(TAU_CULL_GROUP, 1, 1)]
void cs_cull_occluded(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    CullParams* p = cull_params();
    uint* cc = counters(p);
    const uint ticket = take_ticket(p, TAU_CC_SITE_WAITING, lane);
    const uint k = ticket * GROUP + lane;
    const uint n = p.order_lanes - 1u;
    if (lane < n) { gs_count[lane] = 0u; }

    uint bucket = TAU_CULL_BUCKET_NONE;
    uint2 e = uint2(0u, 0u);
    uint triangles = 0u;
    if (k < min(cc[TAU_CC_OCCLUDED_CLUSTERS], p.cluster_capacity))
    {
        e = ((uint2*)p.occluded_clusters)[k];
        const CullRecord rec = ((CullRecord*)p.cull)[e.x];
        Instance* inst = (Instance*)globals.instances + e.x;
        MeshPart* part = (MeshPart*)globals.mesh_parts + inst.part;
        const Meshlet m = ((Meshlet*)part.meshlets)[e.y & TAU_VIS_MESHLET_MASK];
        const float3 c = xform_point(inst.world, m.center);
        const float r = m.radius * rec.scale;
        if (box_unoccluded(p, p.view_proj, c - r, c + r))
        {
            bucket = rec.bucket;
            triangles = meshlet_triangle_count(m);
        }
    }
    gs_bucket[lane] = bucket;
    GroupMemoryBarrierWithGroupSync();
    // the lanes before in the same bucket (any order of the group's buckets, lane order within each)
    uint local = 0u;
    const uint own = bucket != TAU_CULL_BUCKET_NONE ? ((CullBucket*)p.buckets)[bucket].lane : ~0u;
    if (bucket != TAU_CULL_BUCKET_NONE)
    {
        for (uint l = 0u; l < lane; l++) { local += gs_bucket[l] == bucket ? 1u : 0u; }
        if (own < n) { InterlockedAdd(gs_count[own], 1u); }
        // phase 1's totals for the args, phase 1's visible count is final (sums: any order)
        InterlockedAdd(cc[TAU_CC_WAITING + bucket], 1u);
        count_stat(p, TAU_CC_STAT_CLUSTERS + 1u, 1u);
        count_stat(p, TAU_CC_STAT_TRIANGLES + 1u, triangles);
    }
    GroupMemoryBarrierWithGroupSync();
    ordered_bases(p, p.order_waiting, (p.cluster_capacity + GROUP - 1u) / GROUP, ticket, n, lane);
    if (bucket != TAU_CULL_BUCKET_NONE)
    {
        const uint before = cc[TAU_CC_VISIBLE + TAU_CULL_BUCKETS + bucket];
        store_cluster(p, bucket, before + (own < n ? gs_base[own] : 0u) + local, uint2(e.x, e.y | 1u << TAU_VIS_PHASE_SHIFT));
    }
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
[numthreads(TAU_CULL_GROUP, 1, 1)]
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
        // phase 1's waiting clusters went after its batches' (the readers see one count)
        if (step == 3u) { cc[TAU_CC_VISIBLE + TAU_CULL_BUCKETS + lane] += cc[TAU_CC_WAITING + lane]; }
        const CullBucket b = ((CullBucket*)p.buckets)[lane];
        const uint start = phase_start(p, lane, phase);
        const uint n = min(cc[TAU_CC_VISIBLE + phase * TAU_CULL_BUCKETS + lane], b.capacity - start);
        if (TAU_VERTEX_RASTER)
        {
            // the list's triangle slots, its first cluster's first (tau_meshlet's slot_corner)
            uint* args = cc + TAU_CC_VERTEX_DRAWS + (phase * TAU_CULL_BUCKETS + lane) * 4u;
            args[0] = n * TAU_MESHLET_SLOT_VERTICES;
            args[1] = 1u;
            args[2] = (b.offset + start) * TAU_MESHLET_SLOT_VERTICES;
            args[3] = 0u;
        }
        else
        {
            write_groups(cc + TAU_CC_DRAWS + (phase * TAU_CULL_BUCKETS + lane) * 3u, n, p.max_mesh_groups);
        }
    }
}
