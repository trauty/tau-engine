// the material class contract: a class is one surface function every context calls (the visibility resolve, ray
// hits, transparency, the path tracer); the context supplies the surface and how textures filter there
module tau_material;

__exported import tau_globals;

#include "tau/rhi/shader_shared.h"

// a texture slot holding nothing
public static const uint NULL_HANDLE = TAU_NULL_HANDLE;

// texture filtering of the calling context
public interface ITexLookup
{
    float4 sample(uint tex, uint sampler, float2 uv);
    // the lookup's footprint in uv units (box filter width for procedural patterns)
    float2 uv_width(float2 uv);
}

// fragment shaders: hardware derivatives
public struct ImplicitLod : ITexLookup
{
    public float4 sample(uint tex, uint sampler, float2 uv) { return getTexture(tex).Sample(getSampler(sampler), uv); }
    public float2 uv_width(float2 uv) { return abs(ddx(uv)) + abs(ddy(uv)); }
}

// ray hits: one mip level for every texture; the footprint assumes ~1024^2 textures
public struct FixedLod : ITexLookup
{
    public float lod;
    public __init(float l) { lod = l; }
    public float4 sample(uint tex, uint sampler, float2 uv)
    { return getTexture(tex).SampleLevel(getSampler(sampler), uv, lod); }
    public float2 uv_width(float2 uv) { return float2(exp2(lod) / 1024.0f); }
}

// compute with analytic uv derivatives (the visibility resolve)
public struct GradLod : ITexLookup
{
    public float2 dx;
    public float2 dy;
    public __init(float2 x, float2 y)
    {
        dx = x;
        dy = y;
    }
    public float4 sample(uint tex, uint sampler, float2 uv)
    { return getTexture(tex).SampleGrad(getSampler(sampler), uv, dx, dy); }
    public float2 uv_width(float2 uv) { return abs(dx) + abs(dy); }
}

// a material's parameter struct, `block` bytes into the material heap (MaterialRow.data)
public T load_material<T>(uint block) { return getBufferAs<T>(globals.material_heap).load_at(block); }

// a texture slot that may hold nothing: the class's default then
public float4 sample_or<L : ITexLookup>(L lookup, uint tex, uint sampler, float2 uv, float4 fallback)
{ return tex == NULL_HANDLE ? fallback : lookup.sample(tex, sampler, uv); }

public struct SurfaceInput
{
    public float3 position;
    // interpolated vertex normal on the viewer's side
    public float3 normal;
    public float3 geo_normal;
    // tangent frame for normal maps, used when normal_map is set
    public float3 tangent;
    public float3 bitangent;
    public bool normal_map;
    public float2 uv;
    // the instance at the surface, ~0 where the context does not know it
    public uint instance;
};

public SurfaceInput surface_input(float3 position, float3 normal, float3 geo_normal, float2 uv)
{
    SurfaceInput s;
    s.position = position;
    s.normal = normal;
    s.geo_normal = geo_normal;
    s.tangent = 0.0f;
    s.bitangent = 0.0f;
    s.normal_map = false;
    s.uv = uv;
    s.instance = NULL_HANDLE;
    return s;
}

// how the surface takes part in light transport
public struct MaterialSample
{
    public float3 albedo;
    public float alpha;
    // nits
    public float3 emission;
    public float roughness;
    public float metallic;
    // shading normal (SurfaceInput.normal without a normal map)
    public float3 normal;
    // length of the filtered normal map texel (1: no variance)
    public float normal_len;
};

public MaterialSample material_sample(SurfaceInput s)
{
    MaterialSample o;
    o.albedo = 0.8f;
    o.alpha = 1.0f;
    o.emission = 0.0f;
    o.roughness = 0.5f;
    o.metallic = 0.0f;
    o.normal = s.normal;
    o.normal_len = 1.0f;
    return o;
}

// tangent space normal map on the vertex normal; degenerate frames keep the vertex normal
public float3 apply_normal_map(SurfaceInput s, float3 tn)
{
    const float3 n = normalize(s.tangent * tn.x + s.bitangent * tn.y + s.normal * max(tn.z, 1e-3f));
    return any(isnan(n)) ? s.normal : n;
}

// a [MaterialClass] struct implements it: its fields are the material's parameters
// never sample through raw Sample(): no derivatives at ray hits, go through the lookup
public interface IMaterialClass
{
    MaterialSample surface<L : ITexLookup>(SurfaceInput s, L tex);
    // the masked domain's test, cheap: no normal, no lighting
    float alpha<L : ITexLookup>(float2 uv, L tex);
}
