module tau_trace;

import tau_globals;
import tau_meshlet;
import tau_material;
import tau_software_trace;
import tau_tier;
__exported import tau_hit_record;

#include "tau/rhi/shader_shared.h"

// tmin: past an earlier hit on the same ray (past_hit)
public bool trace_closest(float3 origin, float3 dir, float tmax, uint mask, out TraceHit hit, float tmin = 0.0f)
{
    hit = { tmax, TAU_INSTANCE_NONE, 0u, float2(0.0f), true, float3(0.0f) };
    if (globals.trace_root == 0) { return false; }
    if (TAU_SOFTWARE_RAYS)
    { return software_trace_closest(globals.trace_root, origin, dir, tmin, tmax, mask, RayAlpha(), hit); }

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tmin;
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(RaytracingAccelerationStructure(globals.trace_root), RAY_FLAG_NONE, mask, ray);
    while (q.Proceed())
    {
        // only masked instances are non opaque
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            alpha_test(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
        {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) { return false; }

    hit.t = q.CommittedRayT();
    hit.instance = q.CommittedInstanceID();
    hit.prim = q.CommittedPrimitiveIndex();
    hit.bary = q.CommittedTriangleBarycentrics();
    hit.front_face = q.CommittedTriangleFrontFace();
    // here, not in hit_geo_normal: its way is instance, part, meshlet, indices, positions, each load after the last
    const float3 v[3] = q.CommittedGetIntersectionTriangleVertexPositions();
    hit.ng = mul(cross(v[1] - v[0], v[2] - v[0]), q.CommittedWorldToObject3x4()).xyz;
    return true;
}

// the ray's next tmin after a hit at t: the same triangle again lies at t exactly, the next surface anywhere beyond
// (layers of thin glass however close)
public float past_hit(float t) { return t + 1e-5f * t + 1e-5f; }

// nothing blocks the ray before tmax: any hit ends it
public bool trace_visible(float3 origin, float3 dir, float tmax, uint mask)
{
    if (globals.trace_root == 0) { return true; }
    if (TAU_SOFTWARE_RAYS) { return software_trace_visible(globals.trace_root, origin, dir, tmax, mask, RayAlpha()); }

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0f;
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(RaytracingAccelerationStructure(globals.trace_root), RAY_FLAG_NONE, mask, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            alpha_test(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
        {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    return q.CommittedStatus() == COMMITTED_NOTHING;
}

// a hit triangle: its instance, part, vertex indices into the part's streams and barycentric weights
struct HitTriangle
{
    Instance inst;
    MeshPart part;
    uint3 v;
    float3 w;
}

HitTriangle hit_triangle(uint instance, uint prim, float2 bary)
{
    HitTriangle h;
    h.inst = getBufferAs<Instance>(globals.instances)[instance];
    h.part = getBufferAs<MeshPart>(globals.mesh_parts)[h.inst.part];
    h.v = primitive_triangle(h.part, prim);
    h.w = float3(1.0f - bary.x - bary.y, bary.x, bary.y);
    return h;
}

float2 interp_uv(HitTriangle h)
{
    const Buffer<float2> uvs = getBufferAs<float2>(h.part.uvs);
    return uvs[h.v.x] * h.w.x + uvs[h.v.y] * h.w.y + uvs[h.v.z] * h.w.z;
}

// the hit triangle's world normal, its winding's side
public float3 hit_geo_normal(TraceHit hit)
{
    if (!TAU_SOFTWARE_RAYS && any(hit.ng != 0.0f)) { return normalize(hit.ng); }
    const HitTriangle h = hit_triangle(hit.instance, hit.prim, hit.bary);
    const Buffer<float3> positions = getBufferAs<float3>(h.part.positions);
    const float3 p0 = positions[h.v.x];
    return normalize(mul(h.inst.normal, float4(cross(positions[h.v.y] - p0, positions[h.v.z] - p0), 0.0f)));
}

// facing a ray along dir
public float3 hit_facing_normal(TraceHit hit, float3 dir)
{
    const float3 n = hit_geo_normal(hit);
    return dot(n, dir) > 0.0f ? -n : n;
}

// how far the hit's point came since last frame with its instance (not by a deformation)
public float3 hit_moved(TraceHit hit)
{
    if ((getBufferAs<Instance>(globals.instances)[hit.instance].flags & TAU_INSTANCE_MOVING) == 0u) { return 0.0f; }
    const HitTriangle h = hit_triangle(hit.instance, hit.prim, hit.bary);
    const Buffer<float3> positions = getBufferAs<float3>(h.part.positions);
    const float4 p = float4(positions[h.v.x] * h.w.x + positions[h.v.y] * h.w.y + positions[h.v.z] * h.w.z, 1.0f);
    return mul(h.inst.world, p) - mul(h.inst.prev_world, p);
}

// the first blocker found before tmax (any hit ends the search, not the closest): its distance in t, tmax without one
public bool trace_occluder(float3 origin, float3 dir, float tmax, uint mask, out float t)
{
    t = tmax;
    if (globals.trace_root == 0) { return false; }
    if (TAU_SOFTWARE_RAYS)
    { return software_trace_occluder(globals.trace_root, origin, dir, tmax, mask, RayAlpha(), t); }

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0f;
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(RaytracingAccelerationStructure(globals.trace_root), RAY_FLAG_NONE, mask, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            alpha_test(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
        {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    if (q.CommittedStatus() == COMMITTED_NOTHING) { return false; }
    t = q.CommittedRayT();
    return true;
}

// the surface at a hit: geometric normal facing the ray, vertex normal on its side
// normal_map: the tangent frame from vertex tangents, else from the triangle (uv_frame)
public SurfaceInput hit_surface(TraceHit hit, float3 dir, bool normal_map)
{
    const HitTriangle h = hit_triangle(hit.instance, hit.prim, hit.bary);
    const Buffer<float3> positions = getBufferAs<float3>(h.part.positions);
    const Buffer<float3> normals = getBufferAs<float3>(h.part.normals);
    const float3 p0 = positions[h.v.x];
    const float3 p1 = positions[h.v.y];
    const float3 p2 = positions[h.v.z];
    const float3 vn = normals[h.v.x] * h.w.x + normals[h.v.y] * h.w.y + normals[h.v.z] * h.w.z;

    float3 geo = normalize(mul(h.inst.normal, float4(cross(p1 - p0, p2 - p0), 0.0f)));
    float3 n = dot(vn, vn) > 0.0f ? normalize(mul(h.inst.normal, float4(vn, 0.0f))) : geo;
    const bool front = dot(geo, dir) <= 0.0f;
    if (!front) { geo = -geo; }
    if (dot(n, geo) < 0.0f) { n = -n; }
    const float3 position = mul(h.inst.world, float4(p0 * h.w.x + p1 * h.w.y + p2 * h.w.z, 1.0f));

    SurfaceInput s = surface_input(position, n, geo, interp_uv(h), -dir);
    s.instance = hit.instance;
    if (!normal_map) { return s; }

    const float4 t0 = h.part.tangents != 0 ? getBufferAs<float4>(h.part.tangents) [h.v.x] : float4(0.0f);
    if (t0.w != 0.0f)
    {
        const Buffer<float4> tangents = getBufferAs<float4>(h.part.tangents);
        const float3 tv = t0.xyz * h.w.x + tangents[h.v.y].xyz * h.w.y + tangents[h.v.z].xyz * h.w.z;
        const float3 tw = mul(h.inst.world, float4(tv, 0.0f));
        s.tangent = normalize(tw - n * dot(n, tw));
        // turned over with the normal on a back face, as the visibility resolve's
        s.bitangent = cross(n, s.tangent) * (t0.w < 0.0f ? -1.0f : 1.0f);
    }
    else
    {
        const Buffer<float2> uvs = getBufferAs<float2>(h.part.uvs);
        const float3 e1 = mul(h.inst.world, float4(p1 - p0, 0.0f));
        const float3 e2 = mul(h.inst.world, float4(p2 - p0, 0.0f));
        const float2 d1 = uvs[h.v.y] - uvs[h.v.x];
        const float2 d2 = uvs[h.v.z] - uvs[h.v.x];
        if (abs(d1.x * d2.y - d2.x * d1.y) < 1e-12f) { return s; }
        uv_frame(e1, e2, d1, d2, n, s.tangent, s.bitangent);
        if (!front) { s.bitangent = -s.bitangent; }
    }
    if (!front) { s.tangent = -s.tangent; }
    s.normal_map = true;
    return s;
}

// a ray cone `width` m wide at the hit as its texture lookup (Akenine-Moller et al. 2021, "Improved Shader and Texture
// Level of Detail Using Ray Cones"): the cone's ellipse on the triangle's plane, its axes (world, out) into uv
// gradients, so each texture takes its level and anisotropy by its own size; dir: the ray's, unit
public GradLod hit_cone_lod(TraceHit hit, float3 dir, float width, out float3 axis_x, out float3 axis_y)
{
    const HitTriangle h = hit_triangle(hit.instance, hit.prim, hit.bary);
    const Buffer<float3> positions = getBufferAs<float3>(h.part.positions);
    const Buffer<float2> uvs = getBufferAs<float2>(h.part.uvs);
    const float3 p0 = positions[h.v.x];
    const float3 e1 = mul(h.inst.world, float4(positions[h.v.y] - p0, 0.0f));
    const float3 e2 = mul(h.inst.world, float4(positions[h.v.z] - p0, 0.0f));
    const float3 c = cross(e1, e2);
    const float c2 = dot(c, c);
    axis_x = 0.0f;
    axis_y = 0.0f;
    if (!(c2 > 1e-24f)) { return GradLod(float2(0.0f), float2(0.0f)); }
    const float3 f = c * rsqrt(c2);
    // the major axis along the ray's projection, stretched by 1 / cos (held below 64), the minor across it
    const float cos_t = max(abs(dot(f, dir)), 1.0f / 64.0f);
    const float3 along = dir - f * dot(f, dir);
    const float3 a = abs(f.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    const float3 t = dot(along, along) > 1e-8f ? normalize(along) : normalize(cross(a, f));
    axis_x = t * (width / cos_t);
    axis_y = cross(f, t) * width;
    // a world offset's barycentric weights: dot with these
    const float3 g1 = cross(e2, c) / c2;
    const float3 g2 = cross(c, e1) / c2;
    const float2 d1 = uvs[h.v.y] - uvs[h.v.x];
    const float2 d2 = uvs[h.v.z] - uvs[h.v.x];
    return GradLod(d1 * dot(axis_x, g1) + d2 * dot(axis_x, g2), d1 * dot(axis_y, g1) + d2 * dot(axis_y, g2));
}

// ray queries have no any-hit shader: the masked domain's test on the row's [RayAlpha] values (no class code), at the
// top mip
bool alpha_test(uint instance, uint prim, float2 bary)
{
    const HitTriangle h = hit_triangle(instance, prim, bary);
    const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[h.inst.material];
    return sample_or(FixedLod(0.0f), row.alpha_tex, row.alpha_sampler, interp_uv(h), 1.0f).a * row.alpha_scale >=
           row.alpha_cutoff;
}

// the software walk's alpha test
struct RayAlpha : IRayAlpha
{
    bool accept(uint instance, uint prim, float2 bary) { return alpha_test(instance, prim, bary); }
}

public MaterialRow hit_row(uint instance)
{
    const Instance inst = getBufferAs<Instance>(globals.instances)[instance];
    return getBufferAs<MaterialRow>(globals.material_rows)[inst.material];
}

// the ray reached the surface from outside: a front face, or either face of a double-sided material (a back face
// otherwise: the ray started inside geometry); the row is read for back faces only
public bool hit_from_outside(TraceHit hit)
{ return hit.front_face || (hit_row(hit.instance).flags & TAU_MATERIAL_DOUBLE_SIDED) != 0u; }
