module tau_globals;

__exported import tau_gpu;

#include "tau/rhi/shader_shared.h"

[[vk::binding(0, 0)]]
public SamplerState global_samplers[];
[[vk::binding(0, 0)]]
public SamplerComparisonState global_cmp_samplers[];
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
public RWTexture3D<float4> global_storage_images_3d[];
[[vk::binding(2, 0)]]
public RWTexture2DArray<float4> global_storage_images_array[];
[[vk::binding(2, 0)]]
public RWTexture2DArray<uint> global_storage_images_array_uint[];

[[vk::binding(0, 1)]]
public ConstantBuffer<GlobalData> globals;

// a clip position without this frame's jitter (GlobalData.jitter): overlays drawn after the anti-aliasing stay still
public float4 unjittered(float4 clip)
{
    clip.xy -= 2.0f * globals.jitter * globals.inv_render_size * clip.w;
    return clip;
}

// the jitter-free uv offset to last frame (the G-buffer's motion) of a point at these clip positions, last frame's
// (prev_view_proj) and this frame's
public float2 clip_motion(float4 prev_clip, float4 clip)
{
    return (prev_clip.xy / prev_clip.w - clip.xy / clip.w) * 0.5f -
           (globals.prev_jitter - globals.jitter) * globals.inv_render_size;
}

// where a history finds a point at prev_clip last frame (prev_view_proj): as uv + motion of the pixel showing it now
public float2 history_uv(float4 prev_clip)
{
    return prev_clip.xy / prev_clip.w * 0.5f + 0.5f - (globals.prev_jitter - globals.jitter) * globals.inv_render_size;
}

// where a history read finds the surface of the pixel at uv, in last frame's pixels (centres on integers): a history
// texel holds what its pixel showed, so a still camera reads its own texel; resampling at the jitter's offset would
// blur a history a little every frame (and bias it at edges)
public float2 history_pixel(float2 uv, float2 motion) { return (uv + motion) * float2(globals.render_size) - 0.5f; }

// sampler_type_e
public static const uint SAMPLER_LINEAR_REPEAT = TAU_SAMPLER_LINEAR_REPEAT;
public static const uint SAMPLER_LINEAR_CLAMP = TAU_SAMPLER_LINEAR_CLAMP;
public static const uint SAMPLER_NEAREST_REPEAT = TAU_SAMPLER_NEAREST_REPEAT;
public static const uint SAMPLER_NEAREST_CLAMP = TAU_SAMPLER_NEAREST_CLAMP;
public static const uint SAMPLER_SHADOW_CMP = TAU_SAMPLER_SHADOW_CMP;

public Texture2D getTexture(uint id) { return global_textures[NonUniformResourceIndex(id)]; }
public Texture3D getTexture3D(uint id) { return global_textures_3d[NonUniformResourceIndex(id)]; }
public TextureCube getTextureCube(uint id) { return global_textures_cube[NonUniformResourceIndex(id)]; }
public RWTexture2D<float4> getStorageImage(uint id) { return global_storage_images[NonUniformResourceIndex(id)]; }
public RWTexture2D<uint> getStorageImageUint(uint id)
{ return global_storage_images_uint[NonUniformResourceIndex(id)]; }
public RWTexture3D<float4> getStorageImage3D(uint id) { return global_storage_images_3d[NonUniformResourceIndex(id)]; }
public RWTexture2DArray<float4> getStorageImageArray(uint id)
{ return global_storage_images_array[NonUniformResourceIndex(id)]; }
public RWTexture2DArray<uint> getStorageImageArrayUint(uint id)
{ return global_storage_images_array_uint[NonUniformResourceIndex(id)]; }
public SamplerState getSampler(uint id) { return global_samplers[NonUniformResourceIndex(id)]; }
public SamplerComparisonState getCmpSampler(uint id) { return global_cmp_samplers[NonUniformResourceIndex(id)]; }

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

public struct Texture
{
    public uint tex;
    public uint sampler;

    public Texture2D tex2d() { return getTexture(tex); }
    public SamplerState samplerState() { return getSampler(sampler); }
    public float4 sample(float2 uv) { return getTexture(tex).Sample(getSampler(sampler), uv); }
}

[[vk::push_constant]]
public ConstantBuffer<PushConstants> pc;

// a pass's parameter struct at pc.material_buffer + byte_offset
public T getMaterial<T>(uint byte_offset) { return getBufferAs<T>(pc.material_buffer).load_at(byte_offset); }

// a material class: its fields are the material's parameters, surface() / alpha() run wherever a material is shaded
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
// blend: Opaque, TransparentAlpha, TransparentAdd, TransparentMult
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
public struct HiddenAttribute
{
};

[__AttributeUsage(_AttributeTargets.Var)]
public struct TextureAttribute
{
};

[__AttributeUsage(_AttributeTargets.Var)]
public struct SamplerAttribute
{
};

[__AttributeUsage(_AttributeTargets.Var)]
public struct ColorAttribute
{
};

[__AttributeUsage(_AttributeTargets.Var)]
public struct EnumAttribute
{
    public string labels;
};

[__AttributeUsage(_AttributeTargets.Var)]
public struct RangeAttribute
{
    public float min;
    public float max;
};

[__AttributeUsage(_AttributeTargets.Var)]
public struct TooltipAttribute
{
    public string text;
};
