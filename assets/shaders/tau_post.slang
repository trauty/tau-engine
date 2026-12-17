// post effects ([HdrEffect] / [DisplayEffect], post.h): an effect is its parameter struct and one fragment entry taking
// a PostVertex; the engine draws the fullscreen triangle (post_vertex, made each effect's vertex entry by the cooker)
// and hands the effect its input through post_*(). The globals match the input: jitter-free where the anti-aliasing
// resolved it (HDR effects under TAA, display effects)
module tau_post;

__exported import tau_globals;
import tau_view;

#include "tau/rhi/shader_shared.h"

public struct PostVertex
{
    public float4 position : SV_Position;
    // [0, 1] across the image, y down
    public float2 uv : TEXCOORD0;
};

// no entry of this module (it cooks as a library): the cooker links it as each effect's vertex entry
public PostVertex post_vertex(uint vertex_id: SV_VertexID)
{
    PostVertex o;
    o.uv = fullscreen_uv(vertex_id);
    o.position = fullscreen_position(vertex_id);
    return o;
}

PostEffectInput post_context() { return getBufferAs<PostEffectInput>(pc.object_buffer)[0]; }

// the stage's image so far: the pre-exposed HDR, or the sRGB-encoded display image
public Texture2D post_input() { return getTexture(post_context().input); }

public uint2 post_size() { return post_context().size; }

// a texel of the input, clamped to the image
public float4 post_load(int2 px)
{
    const int2 last = int2(post_size()) - 1;
    return post_input().Load(int3(clamp(px, int2(0), last), 0));
}

public float4 post_sample(float2 uv) { return post_input().SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), uv, 0.0f); }

// the depth's and motion's texel under an input pixel: the same pixel, or its render pixel after an upscaling resolve
int2 post_scene_texel(int2 px)
{
    const PostEffectInput c = post_context();
    const int2 last = int2(c.scene_size) - 1;
    if (all(c.scene_size == c.size)) { return clamp(px, int2(0), last); }
    return clamp(int2((float2(px) + 0.5f) * float2(c.scene_size) / float2(c.size)), int2(0), last);
}

// the scene's device depth at a pixel (reverse z: 0 is the far plane): this frame's raster, under TAA / T2x shifted by
// its jitter (up to half a pixel) against a resolved input, the nearest render pixel's after an upscaling one
public float post_depth(int2 px) { return getTexture(post_context().depth).Load(int3(post_scene_texel(px), 0)).r; }

// where the surface at a pixel was last frame: its uv + post_motion (jitter-free; the sky reprojected too); 0 without
// a G-buffer (a debug view)
public float2 post_motion(int2 px)
{
    const uint motion = post_context().motion;
    if (motion == TAU_BINDLESS_NONE) { return float2(0.0f); }
    return getTexture(motion).Load(int3(post_scene_texel(px), 0)).xy;
}

// the effect's parameter struct as the material holds it (volumes' overrides blended in)
public T post_params<T>() { return getMaterial<T>(0); }
