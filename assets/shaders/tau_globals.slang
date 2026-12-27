module tau_globals;

__exported import tau_gpu;
__exported import tau_math;

#include "tau/rhi/shader_shared.h"

[[vk::binding(0, 0)]]
public SamplerState global_samplers[];
[[vk::binding(0, 0)]]
public SamplerComparisonState global_compare_samplers[];
[[vk::binding(1, 0)]]
public Texture2D global_textures[];
[[vk::binding(1, 0)]]
public Texture3D global_textures_3d[];
[[vk::binding(1, 0)]]
public TextureCube global_textures_cube[];
[[vk::binding(2, 0)]]
public RWTexture2D<float4> global_storage_images[];
[[vk::binding(2, 0)]]
public RWTexture2D<uint> global_storage_images_uint[];
[[vk::binding(2, 0)]]
public RWTexture2D<uint4> global_storage_images_uint4[];
[[vk::binding(2, 0)]]
public RWTexture3D<float4> global_storage_images_3d[];
[[vk::binding(2, 0)]]
public RWTexture2DArray<float4> global_storage_images_array[];
[[vk::binding(2, 0)]]
public RWTexture2DArray<uint> global_storage_images_array_uint[];

[[vk::binding(0, 1)]]
public ConstantBuffer<GlobalData> globals;

// the traced reflections' weight at a surface: 1, fading to 0 over the top refl_fade of the roughness they reach. A
// metal shows little else: theirs reaches further
public float traced_weight(float roughness, float metallic)
{
    const float reach = lerp(globals.refl_rough_max, globals.refl_metal_rough_max, metallic);
    return saturate((reach - roughness) / max(globals.refl_fade * reach, 1e-4f));
}

// sampler_type_e
public static const uint SAMPLER_LINEAR_REPEAT = TAU_SAMPLER_LINEAR_REPEAT;
public static const uint SAMPLER_LINEAR_CLAMP = TAU_SAMPLER_LINEAR_CLAMP;
public static const uint SAMPLER_NEAREST_REPEAT = TAU_SAMPLER_NEAREST_REPEAT;
public static const uint SAMPLER_NEAREST_CLAMP = TAU_SAMPLER_NEAREST_CLAMP;

public Texture2D getTexture(uint id) { return global_textures[NonUniformResourceIndex(id)]; }
public Texture3D getTexture3D(uint id) { return global_textures_3d[NonUniformResourceIndex(id)]; }
public TextureCube getTextureCube(uint id) { return global_textures_cube[NonUniformResourceIndex(id)]; }
public RWTexture2D<float4> getStorageImage(uint id) { return global_storage_images[NonUniformResourceIndex(id)]; }
public RWTexture2D<uint> getStorageImageUint(uint id)
{ return global_storage_images_uint[NonUniformResourceIndex(id)]; }
public RWTexture2D<uint4> getStorageImageUint4(uint id)
{ return global_storage_images_uint4[NonUniformResourceIndex(id)]; }
public RWTexture3D<float4> getStorageImage3D(uint id) { return global_storage_images_3d[NonUniformResourceIndex(id)]; }
public RWTexture2DArray<float4> getStorageImageArray(uint id)
{ return global_storage_images_array[NonUniformResourceIndex(id)]; }
public RWTexture2DArray<uint> getStorageImageArrayUint(uint id)
{ return global_storage_images_array_uint[NonUniformResourceIndex(id)]; }
public SamplerState getSampler(uint id) { return global_samplers[NonUniformResourceIndex(id)]; }
public SamplerComparisonState getDepthCompareSampler()
{ return global_compare_samplers[TAU_SAMPLER_DEPTH_COMPARE]; }

public struct Buffer<T>
{
    public uint64_t address;

    public __subscript(uint i)->T
    {
        get {
            return load_at(i * sizeof(T));
        }
    }

    public T load_at(uint byte_offset)
    {
        Ptr<T> p = (Ptr<T>)(address + byte_offset);
        return *p;
    }
}

public Buffer<T> getBufferAs<T>(uint64_t address)
{
    Buffer<T> b;
    b.address = address;
    return b;
}

[[vk::push_constant]]
public ConstantBuffer<PushConstants> pc;

// a pass's parameter struct at pc.material_buffer + byte_offset
public T getMaterial<T>(uint byte_offset) { return getBufferAs<T>(pc.material_buffer).load_at(byte_offset); }

// a material class: its fields are the material's parameters, surface() runs wherever a material is shaded, alpha() in
// the raster's alpha test (rays read its [RayAlpha] fields)
[__AttributeUsage(_AttributeTargets.Struct)]
public struct MaterialClassAttribute
{
};

// a decal material's class: its fields are the decal's parameters, the decal code reads them (engine only)
[__AttributeUsage(_AttributeTargets.Struct)]
public struct DecalClassAttribute
{
};

// post effects (tau_post.slang): the struct's fields are the effect's parameters; [HdrEffect] runs on the pre-exposed
// HDR before the tonemap (RGBA16F), [DisplayEffect] on the sRGB-encoded image after the tonemap and the anti-aliasing
// (RGB10A2: it reads and writes encoded values)
[__AttributeUsage(_AttributeTargets.Struct)]
public struct HdrEffectAttribute
{
};

[__AttributeUsage(_AttributeTargets.Struct)]
public struct DisplayEffectAttribute
{
};

// a raster pipeline, on its fragment entry (or on a vertex entry: depth only)
// vertex: the vertex entry's name, empty: the file's only vertex entry
// blend: Opaque, TransparentAlpha, TransparentAdd, TransparentMult, TransparentDual (the second target the
// transmittance, its alpha scales the image's), TransparentPremultiplied, TransparentLayer (premultiplied, the image's
// alpha keeps the share of it still seen)
// cull: None, Back, Front, Dynamic (set per draw); front faces are counter-clockwise
// without the attribute a fragment entry pairs with the file's only vertex entry: opaque, no depth, no culling
[__AttributeUsage(_AttributeTargets.Function)]
public struct RasterAttribute
{
    public string vertex;
    public string blend;
    public int depth_test;
    public int depth_write;
    public string cull;
};

// on a mesh entry: the vertex entry drawing in its place without mesh shaders (same class parameter and switches);
// each kernel of the mesh entry gets a twin with it, its fragment entry seeing TAU_VERTEX_RASTER
[__AttributeUsage(_AttributeTargets.Function)]
public struct VertexFallbackAttribute
{
    public string vertex;
};

// on an entry: kernels for devices without ray queries only (their software rays' own passes); devices with ray queries
// neither build nor look for them
[__AttributeUsage(_AttributeTargets.Function)]
public struct SoftwareRaysOnlyAttribute
{
};

// beside [Raster]: compare GreaterEqual (the default, reverse z), LessEqual or Always; clamp 1: depth clamp
[__AttributeUsage(_AttributeTargets.Function)]
public struct DepthStateAttribute
{
    public string compare;
    public int clamp;
};

// beside [Raster]: the depth attachment's format, D16 or D32 (default: the device's depth format)
[__AttributeUsage(_AttributeTargets.Function)]
public struct DepthFormatAttribute
{
    public string format;
};

[__AttributeUsage(_AttributeTargets.Struct)]
public struct RenderTargetsConfigAttribute
{
};

[__AttributeUsage(_AttributeTargets.Var)]
public struct RenderTargetAttribute
{
    public string format_alias;
};

[__AttributeUsage(_AttributeTargets.Var)]
[__AttributeUsage(_AttributeTargets.Param)]
public struct HiddenAttribute
{
};

[__AttributeUsage(_AttributeTargets.Var)]
[__AttributeUsage(_AttributeTargets.Param)]
public struct TextureAttribute
{
};

[__AttributeUsage(_AttributeTargets.Var)]
public struct SamplerAttribute
{
};

[__AttributeUsage(_AttributeTargets.Var)]
[__AttributeUsage(_AttributeTargets.Param)]
public struct ColorAttribute
{
};

// a material class's alpha on rays (shadow, GI, reflection, path-traced), which run no class code: the marked
// [Texture]'s alpha (1 without one) sampled with the marked [Sampler], x the marked float or float4's alpha; the
// masked domain tests it against the cutoff, as the raster tests the class's alpha()
[__AttributeUsage(_AttributeTargets.Var)]
public struct RayAlphaAttribute
{
};

[__AttributeUsage(_AttributeTargets.Var)]
[__AttributeUsage(_AttributeTargets.Param)]
public struct EnumAttribute
{
    public string labels;
};

[__AttributeUsage(_AttributeTargets.Var)]
[__AttributeUsage(_AttributeTargets.Param)]
public struct RangeAttribute
{
    public float min;
    public float max;
};

[__AttributeUsage(_AttributeTargets.Var)]
[__AttributeUsage(_AttributeTargets.Param)]
[__AttributeUsage(_AttributeTargets.Function)]
public struct TooltipAttribute
{
    public string text;
};
