// how the sprites are drawn over the fogged image (render/particles.h), far to near, six vertices each: dst = colour +
// dst x (1 - opacity), so opacity 0 with emission only adds; the image's alpha keeps the share of it they leave
// uncovered, for the anti-aliasing. Depth-tested, faded where a sprite meets a surface or the camera, cut at a view
// region's exit. tau_particle_entries.slangh makes the entries: of particle_draw.slang with the engine's pixel alone, of
// the shader the cooker makes for a project (tau/particles/compile.h) with its emitters' own ones too
module tau_particle_draw;

__exported import tau_particle;
import tau_gbuffer;
import tau_math;
import tau_particle_layers;
import tau_rgb9e5;
import tau_view;

#include "tau/rhi/shader_shared.h"

ParticleDrawParams* params() { return (ParticleDrawParams*)pc.object_buffer; }

public struct ParticleVertex
{
    public float4 position : SV_Position;
    public float clip : SV_ClipDistance;
    public float2 uv : TEXCOORD0;
    // the light's main direction in the sprite's frame (right, up, towards the viewer) x 2
    public nointerpolation float3 light_dir : TEXCOORD1;
    // what the engine's pixel needs of the sprite; pre exposed, dimmed by the fog in front: its colour x its light |
    // opacity, emission | softness, the fog's in-scatter | the flipbook's frame
    public nointerpolation float4 lit : TEXCOORD2;
    public nointerpolation float4 emission : TEXCOORD3;
    public nointerpolation float4 fog : TEXCOORD4;
    public nointerpolation uint texture_id : TEXCOORD5;
    public nointerpolation uint sprite : TEXCOORD6;
};

float2 halves(uint v) { return float2(half_value(v), half_value(v >> 16)); }

float snorm10(uint v) { return max(float(int(v << 22) >> 22) / 511.0f, -1.0f); }

public ParticleVertex particle_vertex(uint vid)
{
    static const float2 CORNERS[6] = { float2(-1.0f, -1.0f), float2(1.0f, -1.0f), float2(1.0f, 1.0f),
                                       float2(-1.0f, -1.0f), float2(1.0f, 1.0f),  float2(-1.0f, 1.0f) };
    const uint index = ((uint2*)params().order)[vid / 6u].y;
    ParticleSprite* s = (ParticleSprite*)params().sprites + index;
    const float2 corner = CORNERS[vid % 6u];
    const float2 size = halves(s.size);
    const float rotation = half_value(s.turn);
    const float3 axis =
        oct_decode(float2(float(s.axis & 0xFFFFu), float(s.axis >> 16)) / 65535.0f * 2.0f - 1.0f);
    const float3 center = s.center;
    const float3 view = normalize(globals.camera_pos.xyz - center);

    float3 right, up, front;
    const uint facing = s.light_dir >> 30;
    if (facing == TAU_PARTICLE_STRETCHED)
    {
        const float3 side = cross(axis, view);
        right = side / max(length(side), 1e-5f);
        up = axis;
        front = cross(right, up);
    }
    else
    {
        if (facing == TAU_PARTICLE_ORIENTED)
        {
            front = axis;
            make_basis(front, right, up);
        }
        else
        {
            // the camera's up, turned to face it
            front = view;
            right = normalize(cross(globals.view[1].xyz, front));
            up = cross(front, right);
        }
        const float c = cos(rotation);
        const float n = sin(rotation);
        const float3 r = right * c + up * n;
        up = up * c - right * n;
        right = r;
    }

    ParticleVertex o;
    const float3 pos = center + right * (corner.x * 0.5f * size.x) + up * (corner.y * 0.5f * size.y);
    o.position = mul(globals.view_proj, float4(pos, 1.0f));
    if (params().steady != 0u) { o.position.xy -= 2.0f * globals.jitter / float2(globals.render_size) * o.position.w; }
    o.clip = dot(params().clip.xyz, pos) + params().clip.w;
    o.uv = float2(corner.x, -corner.y) * 0.5f + 0.5f;
    const float3 dir = 2.0f * float3(snorm10(s.light_dir), snorm10(s.light_dir >> 10), snorm10(s.light_dir >> 20));
    o.light_dir = float3(dot(dir, right), dot(dir, up), dot(dir, front));
    const float2 cover = halves(s.cover);
    o.lit = float4(unpack_rgb9e5(s.color) * unpack_rgb9e5(s.light) * cover.y, cover.x);
    o.emission = float4(unpack_rgb9e5(s.emission) * cover.y, half_value(s.turn >> 16));
    o.fog = float4(unpack_rgb9e5(s.fog), half_value(s.frame));
    o.texture_id = s.texture_id;
    o.sprite = index;
    return o;
}

// the sprite's texture: the flipbook's cells in its id
void set_texture(inout ParticlePixelInput i, uint texture_id, float frame)
{
    i.texture = texture_id & 0x3FFFFu;
    i.cells = uint2((texture_id >> 18) & 0x7Fu, texture_id >> 25) + 1u;
    i.frame = frame;
}

// the particle a pixel is of, read where the pixel's steps ask
public struct ParticleOfPixel
{
    public ParticleEmitterData* emitter;
    public uint sprite;

    public Particle particle()
    {
        const ParticleGroup g = ((ParticleGroup*)params().groups)[sprite / TAU_PARTICLE_BLOCK];
        return ((Particle*)emitter.slots)[g.first + sprite % TAU_PARTICLE_BLOCK];
    }

    public ParticleFrame frame()
    {
        ParticleFrame f;
        f.dt = 0.0f;
        f.time = params().time;
        f.down = emitter.down;
        return f;
    }
};

// an emitter's steps of Pixel, its fields their inputs
public interface IParticlePixelSteps
{
    ParticlePixel pixel(ParticlePixelInput s, ParticleOfPixel at);
}

public interface IParticlePixels
{
    // false: every sprite's pixel is the engine's
    static const bool OWN;
    // program: ParticleEmitterData.pixel
    static ParticlePixel pixel(uint program, ParticlePixelInput s, ParticleOfPixel at);
}

public struct EnginePixels : IParticlePixels
{
    public static const bool OWN = false;
    public static ParticlePixel pixel(uint program, ParticlePixelInput s, ParticleOfPixel at) { return particle_pixel(s); }
};

// colour x light, opacity, emission, the normal: before the light's direction and the fades
void sprite_pixel<P : IParticlePixels>(ParticleVertex v, out float3 lit, out float opacity, out float3 emission,
                                       out float3 normal)
{
    bool own = false;
    if (P.OWN)
    {
        const ParticleSprite s = ((ParticleSprite*)params().sprites)[v.sprite];
        ParticleEmitterData* e = (ParticleEmitterData*)params().emitters + (s.emitter & 0xFFFFu);
        own = (e.flags & TAU_PARTICLE_PIXEL) != 0u;
        if (own)
        {
            const float2 cover = halves(s.cover);
            ParticlePixelInput i;
            i.uv = v.uv;
            i.color = unpack_rgb9e5(s.color);
            i.opacity = cover.x;
            i.emission = unpack_rgb9e5(s.emission) / globals.exposure;
            set_texture(i, s.texture_id, v.fog.w);
            i.age = float(s.frame >> 16) / 65535.0f;
            i.random = float(s.emitter >> 16) / 65536.0f;
            const ParticlePixel px = P.pixel(e.pixel, i, { e, v.sprite });
            lit = px.color * unpack_rgb9e5(s.light) * cover.y;
            opacity = px.opacity;
            emission = px.emission * (globals.exposure * cover.y);
            normal = px.normal;
        }
    }
    if (!own)
    {
        ParticlePixelInput i;
        i.uv = v.uv;
        set_texture(i, v.texture_id, v.fog.w);
        const float4 t = particle_texture(i);
        lit = v.lit.rgb * t.rgb;
        opacity = v.lit.a * t.a;
        emission = v.emission.rgb * t.rgb * t.a;
        normal = particle_ball(v.uv);
    }
}

// at the camera, d its view depth
float near_fade(float d, float softness)
{
    const float near = globals.projection[2][3];
    return saturate((d - near) / max(softness, near));
}

// the sprite's pixel, premultiplied and pre exposed, its opacity in a; glow: its emission alone
float4 particle_color<P : IParticlePixels>(ParticleVertex v, out float3 glow)
{
    float3 lit;
    float opacity;
    float3 emission;
    float3 n;
    sprite_pixel<P>(v, lit, opacity, emission, n);
    lit *= max(1.0f + dot(n / max(length(n), 1.0f), v.light_dir), 0.0f);

    const float d = view_depth(v.position.z);
    const float behind = getTexture(params().depth).Load(int3(int2(v.position.xy), 0)).r;
    const float softness = max(v.emission.w, 1e-4f);
    float fade = behind > 0.0f ? saturate((view_depth(behind) - d) / softness) : 1.0f;
    fade *= near_fade(d, softness);

    const float alpha = saturate(opacity) * fade;
    glow = emission * fade;
    const float4 o = float4((lit + v.fog.rgb) * alpha + glow, alpha);
    return all(isfinite(o)) ? o : 0.0f;
}

[RenderTargetsConfig]
public struct ParticleOut
{
    [RenderTarget("RGBA16_FLOAT")]
    [[vk::location(0)]]
    public float4 color : SV_Target0;
};

public ParticleOut particle_over<P : IParticlePixels>(ParticleVertex v)
{
    float3 glow;
    ParticleOut o;
    o.color = particle_color<P>(v, glow);
    return o;
}

[RenderTargetsConfig]
public struct ParticleMaskedOut
{
    [RenderTarget("RGBA16_FLOAT")]
    [[vk::location(0)]]
    public float4 color : SV_Target0;
    [[vk::location(0), vk::index(1)]]
    public float4 trans : SV_Target1;
};

public ParticleMaskedOut particle_masked<P : IParticlePixels>(ParticleVertex v)
{
    float3 glow;
    const float4 c = particle_color<P>(v, glow);
    // as bright as a white surface in a well exposed image: half covered
    const float g = luminance(glow);
    ParticleMaskedOut o;
    o.color = float4(c.rgb, 0.0f);
    o.trans = float4(float3(1.0f - c.a), 1.0f - max(c.a, isfinite(g) ? g / (g + 0.1f) : 0.0f));
    return o;
}

[RenderTargetsConfig]
public struct ParticleFrontOut
{
    [RenderTarget("RGBA16_FLOAT")]
    [[vk::location(0)]]
    public float4 near : SV_Target0;
    [RenderTarget("RGBA16_FLOAT")]
    [[vk::location(1)]]
    public float4 far : SV_Target1;
};

// its optical depth into the slices behind it; pc.custom_data: the layer
public ParticleFrontOut particle_front<P : IParticlePixels>(ParticleVertex v)
{
    float3 lit;
    float opacity;
    float3 emission;
    float3 normal;
    sprite_pixel<P>(v, lit, opacity, emission, normal);
    const float d = view_depth(v.position.z);
    const float alpha = saturate(opacity) * near_fade(d, max(v.emission.w, 1e-4f));
    const float depth = isfinite(alpha) ? -log(1.0f - min(alpha, 0.999f)) : 0.0f;

    ParticleSprite* s = (ParticleSprite*)params().sprites + v.sprite;
    const float2 size = halves(s.size);
    // almost a card, as the sort has it; a ball's whole thickness left sparks at the back too bright
    const float thickness = max(0.25f * min(size.x, size.y), 1e-3f);
    const float dist = distance(s.center, globals.camera_pos.xyz);
    const ParticleLayer layer = particle_layer(params().counters, pc.custom_data);
    float4 z[2];
    for (uint k = 0; k < TAU_PARTICLE_FRONT_SLICES; ++k) { z[k / 4u][k % 4u] = layer.slice_distance(float(k + 1u)); }
    ParticleFrontOut o;
    o.near = depth * saturate((z[0] - dist) / thickness + 0.5f);
    o.far = depth * saturate((z[1] - dist) / thickness + 0.5f);
    return o;
}