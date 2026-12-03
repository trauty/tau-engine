// geometry culling: frustum, Hi-Z and normal cone tests and LOD selection (geometry_cull.slang)
module tau_cull;

__exported import tau_meshlet;

#include "tau/rhi/shader_shared.h"

public CullParams* cull_params() { return (CullParams*)pc.object_buffer; }

// a 2D-split indirect dispatch as one group index
public uint linear_group(uint3 gid, uint max_x) { return gid.y * max_x + gid.x; }

public float3 xform_point(float3x4 m, float3 p) { return mul(m, float4(p, 1.0f)); }

// a part-space box in world space
public void xform_box(float3x4 m, float3 bmin, float3 bmax, out float3 out_min, out float3 out_max)
{
    const float3 c = xform_point(m, (bmin + bmax) * 0.5f);
    const float3 h = (bmax - bmin) * 0.5f;
    float3 ext;
    ext.x = dot(abs(m[0].xyz), h);
    ext.y = dot(abs(m[1].xyz), h);
    ext.z = dot(abs(m[2].xyz), h);
    out_min = c - ext;
    out_max = c + ext;
}

public bool box_in_frustum(CullParams* p, float3 bmin, float3 bmax)
{
    const float3 c = (bmin + bmax) * 0.5f;
    const float3 e = (bmax - bmin) * 0.5f;
    for (uint i = 0; i < 6; i++)
    {
        const float4 pl = p.frustum[i];
        if (dot(pl.xyz, c) + dot(abs(pl.xyz), e) + pl.w < 0.0f) { return false; }
    }
    return true;
}

public bool sphere_in_frustum(CullParams* p, float3 c, float r)
{
    for (uint i = 0; i < 6; i++)
    {
        const float4 pl = p.frustum[i];
        if (dot(pl.xyz, c) + pl.w < -r) { return false; }
    }
    return true;
}

// false: the box lies behind the Hi-Z's occluders seen through view_proj
// the nearest corner depth against the farthest occluder over the box's screen rectangle, read at the mip where
// the rectangle spans at most 2x2 texels; reverse z, boxes reaching behind the camera count as visible
public bool box_unoccluded(CullParams* p, float4x4 view_proj, float3 bmin, float3 bmax)
{
    float2 lo = 1e30f;
    float2 hi = -1e30f;
    float zmax = 0.0f;
    for (uint k = 0; k < 8; k++)
    {
        const float3 v = float3((k & 1u) != 0u ? bmax.x : bmin.x, (k & 2u) != 0u ? bmax.y : bmin.y,
                                (k & 4u) != 0u ? bmax.z : bmin.z);
        const float4 c = mul(view_proj, float4(v, 1.0f));
        if (c.w <= 1e-4f) { return true; }
        const float2 ndc = c.xy / c.w;
        lo = min(lo, ndc);
        hi = max(hi, ndc);
        zmax = max(zmax, c.z / c.w);
    }
    const float2 size = p.render_size;
    // off screen: the frustum test's business
    if (any(hi < -1.0f) || any(lo > 1.0f)) { return true; }
    const float2 px_lo = clamp((lo * 0.5f + 0.5f) * size, 0.0f, size - 1.0f);
    const float2 px_hi = clamp((hi * 0.5f + 0.5f) * size, 0.0f, size - 1.0f);
    const float extent = max(px_hi.x - px_lo.x, px_hi.y - px_lo.y);
    // mip m texels are 2^(m+1) pixels wide
    const int mip = clamp(int(ceil(log2(max(extent, 1.0f)))) - 1, 0, int(p.hiz_mips) - 1);
    const int2 t_lo = int2(px_lo) >> (mip + 1);
    const int2 t_hi = int2(px_hi) >> (mip + 1);
    Texture2D hiz = getTexture(p.hiz);
    const float occ = min(min(hiz.Load(int3(t_lo, mip)).r, hiz.Load(int3(t_hi.x, t_lo.y, mip)).r),
                          min(hiz.Load(int3(t_lo.x, t_hi.y, mip)).r, hiz.Load(int3(t_hi, mip)).r));
    return zmax >= occ;
}

// the projected error of the level at the box's nearest point stays below the budget; a coarser level needs 20 %
// headroom so a camera at a threshold does not flip
public uint select_lod(CullParams* p, MeshPart* part, float3 bmin, float3 bmax, float scale, uint last)
{
    const uint count = max(part.lod_count, 1u);
    if (p.forced_lod >= 0) { return min(uint(p.forced_lod), count - 1u); }
    if (p.camera.w <= 0.0f || count <= 1u) { return 0u; }
    const float3 cam = p.camera.xyz;
    const float allowed = p.camera.w * length(clamp(cam, bmin, bmax) - cam) / max(scale, 1e-6f);
    uint hi = 0u;
    uint lo = 0u;
    for (uint k = 1u; k < count; k++)
    {
        const float e = part.lods[k].error;
        if (e <= allowed) { hi = k; }
        if (e <= allowed * 0.8f) { lo = k; }
    }
    return clamp(last, lo, hi);
}

// a box can shadow the cascade's drawn rect, widened by what PCSS reads beyond it
public bool cascade_box_visible(DirLightCascade c, float3 bmin, float3 bmax)
{
    const float margin = TAU_DIR_LIGHT_CULL_MARGIN / float(max(globals.dir_light_shadow_res, 1u));
    float2 lo = 1e30f;
    float2 hi = -1e30f;
    float zmin = 1e30f;
    for (uint k = 0; k < 8; k++)
    {
        const float3 v = float3((k & 1u) != 0u ? bmax.x : bmin.x, (k & 2u) != 0u ? bmax.y : bmin.y,
                                (k & 4u) != 0u ? bmax.z : bmin.z);
        const float4 q = mul(c.view_proj, float4(v, 1.0f));
        const float2 uv = q.xy * 0.5f + 0.5f;
        lo = min(lo, uv);
        hi = max(hi, uv);
        zmin = min(zmin, q.z);
    }
    return !(hi.x < c.rect.x - margin || hi.y < c.rect.y - margin || lo.x > c.rect.z + margin ||
             lo.y > c.rect.w + margin || zmin > 1.0f);
}

// the coarsest level whose error (mesh units) stays within allowed
public uint lod_for_error(MeshPart* part, float allowed)
{
    uint level = 0u;
    for (uint k = 1u; k < part.lod_count; k++)
    {
        if (part.lods[k].error <= allowed) { level = k; }
    }
    return level;
}

// the meshlet's triangles all face away from the camera; uniform scale only (mirrors included)
public bool cone_culled(Meshlet m, float3x4 world, float3 center, float radius, float3 cam)
{
    const int3 a = int3(int(m.cone << 24) >> 24, int(m.cone << 16) >> 24, int(m.cone << 8) >> 24);
    const float cutoff = float(int(m.cone) >> 24) / 127.0f;
    if (cutoff >= 1.0f) { return false; }
    const float3 axis = normalize(mul(world, float4(float3(a) / 127.0f, 0.0f)));
    const float3 d = center - cam;
    return dot(d, axis) >= cutoff * length(d) + radius;
}

// LOD tint: white is level 0
public float3 lod_tint(uint lod)
{
    switch (lod)
    {
    case 0: return float3(1.0f, 1.0f, 1.0f);
    case 1: return float3(0.2f, 0.9f, 0.2f);
    case 2: return float3(0.2f, 0.7f, 1.0f);
    case 3: return float3(1.0f, 0.9f, 0.1f);
    case 4: return float3(1.0f, 0.55f, 0.1f);
    case 5: return float3(1.0f, 0.15f, 0.1f);
    default: return float3(0.8f, 0.2f, 0.9f);
    }
}

public uint hash_u32(uint id)
{
    uint h = id * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return h;
}

public float3 hash_color(uint id)
{
    const uint h = hash_u32(id);
    return float3(h & 0xFFu, (h >> 8) & 0xFFu, (h >> 16) & 0xFFu) / 255.0f * 0.8f + 0.2f;
}
