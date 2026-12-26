// the material class contract: a class is one surface function every context calls (the visibility resolve, ray
// hits, transparency, the path tracer); the context supplies the surface and how textures filter there. A shaded class
// (IShadedClass) also has its own lighting response, shade(), in place of the engine's model
module tau_material;

__exported import tau_brdf;
__exported import tau_globals;

#include "tau/rhi/shader_shared.h"

// a texture slot holding nothing: a [Texture] field's default (no initialiser), sample_or gives the class's value
public static const uint BINDLESS_NONE = TAU_BINDLESS_NONE;
// SurfaceInput.instance where the context does not know it
public static const uint INSTANCE_NONE = TAU_INSTANCE_NONE;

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
{ return tex == BINDLESS_NONE ? fallback : lookup.sample(tex, sampler, uv); }

// a kernel without the class (a clipped instance's raster): the masked domain's test as rays take it, the row's
// alpha_tex x alpha_scale against alpha_cutoff; every other domain passes
public bool row_alpha_kept<L : ITexLookup>(L lookup, MaterialRow row, float2 uv)
{
    if ((row.flags & TAU_MATERIAL_DOMAIN_MASK) != TAU_MATERIAL_DOMAIN_MASKED) { return true; }
    return sample_or(lookup, row.alpha_tex, row.alpha_sampler, uv, 1.0f).a * row.alpha_scale >= row.alpha_cutoff;
}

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
    // unit, towards the viewer (the camera, a ray's origin)
    public float3 view;
    // the instance at the surface, INSTANCE_NONE where the context does not know it
    public uint instance;
};

public SurfaceInput surface_input(float3 position, float3 normal, float3 geo_normal, float2 uv, float3 view)
{
    SurfaceInput s;
    s.position = position;
    s.normal = normal;
    s.geo_normal = geo_normal;
    s.tangent = 0.0f;
    s.bitangent = 0.0f;
    s.normal_map = false;
    s.uv = uv;
    s.view = view;
    s.instance = INSTANCE_NONE;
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
    // length of the filtered normal map texel (1: no variance, or not known: a compressed map holds no length)
    public float normal_len;
    // the transparent domain: the covered share's light passing through tinted by the albedo (thin, no refraction)
    public float transmission;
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
    o.transmission = 0.0f;
    return o;
}

// the frame of a normal map on a triangle without vertex tangents, as a mesh's tangents give it (glTF, MikkTSpace): x
// along u, y up the image, against v. e, d: the edges from one corner to the others, in the world and in uv; n: either
// side's normal
public void uv_frame(float3 e1, float3 e2, float2 d1, float2 d2, float3 n, out float3 tangent, out float3 bitangent)
{
    const float side = d1.x * d2.y < d2.x * d1.y ? -1.0f : 1.0f;
    const float3 along_u = (e1 * d2.y - e2 * d1.y) * side;
    const float3 against_v = (e1 * d2.x - e2 * d1.x) * side;
    tangent = normalize(along_u - n * dot(n, along_u));
    const float3 b = cross(n, tangent);
    bitangent = dot(b, against_v) < 0.0f ? -b : b;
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
    // the masked domain's test on raster (the prepass, shadow maps), cheap: no normal, no lighting; rays run no class
    // code and test the fields marked [RayAlpha] instead, which should give the same value
    float alpha<L : ITexLookup>(float2 uv, L tex);
}

public static const uint LIGHT_KIND_DIRECTIONAL = 0u;
public static const uint LIGHT_KIND_POINT = 1u;
public static const uint LIGHT_KIND_SPOT = 2u;
// rectangles, tubes and emissive decals: one direction (to the centre) for the whole shape
public static const uint LIGHT_KIND_AREA = 3u;

// one light at the surface as a shaded class sees it
public struct LightSample
{
    // unit, towards the light
    public float3 l;
    // lux on a plane facing the light, unshadowed
    public float3 illuminance;
    // the engine's shadowing in [0, 1]; 0 where the light is below the geometric surface
    public float visibility;
    // m, a large value for the directional light
    public float distance;
    // radians, the light's size as seen from the surface (area lights: the disc of the same area), for widening a
    // highlight that a single direction would make too sharp
    public float angular_radius;
    public uint kind;
    // an emissive decal's light: no highlight
    public bool diffuse_only;
};

public interface ILightVisitor
{
    [mutating]
    void light(LightSample s);
}

// the light at one surface, implemented by the engine per context: the screen, reflection and probe capture hits, the
// GI's radiance cache (seen head-on there: s.view = the shading normal, the cell serves every direction)
public interface ILightContext
{
    // v.light() once per light reaching the surface: the directional light, then the light grid's lights
    void each_light<V : ILightVisitor>(inout V v);
    // indirect diffuse: irradiance / pi arriving around n, unoccluded (the engine's model takes it x occlusion())
    float3 diffuse_ambient(float3 n);
    // indirect specular: prefiltered radiance from dir at the GGX roughness, under its specular occlusion
    float3 specular_ambient(float3 dir, float roughness);
    // the factor the engine's model takes the diffuse ambient by (the screen GI's directional occlusion), 1: none
    float occlusion();
    // what the engine's own model gives for m here (direct + ambient, no emission)
    float3 standard(MaterialSample m);
    // the exposure the result is viewed at (radiance x exposure = display value before tone mapping)
    float exposure();
}

// a class with its own look: shade() lights it everywhere the engine shades a surface (the screen, mirrors, reflection
// probes and the GI's bounce); the path tracer stays physical with surface()
public interface IShadedClass : IMaterialClass
{
    // outgoing radiance (nits) towards s.view, emission excluded (the engine adds it); m: surface()'s result after
    // decals and specular AA
    float3 shade<L : ITexLookup, C : ILightContext>(SurfaceInput s, MaterialSample m, L tex, C light);
}
