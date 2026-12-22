// the particles over the fogged image (render/particles.h), far to near, six vertices a sprite: dst = colour + dst x
// transmittance (dual source), so opacity 0 with emission only adds. Depth-tested, and faded where a sprite meets a
// surface or the camera
import tau_gbuffer;
import tau_math;
import tau_particle_classes;
import tau_rgb9e5;
import tau_view;

#include "tau/rhi/shader_shared.h"

ParticleDrawParams* params() { return (ParticleDrawParams*)pc.object_buffer; }

struct ParticleVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    // the light's main direction in the sprite's frame (right, up, towards the viewer) x 2
    nointerpolation float3 light_dir : TEXCOORD1;
    nointerpolation uint sprite : TEXCOORD2;
};

float2 halves(uint v) { return float2(half_value(v), half_value(v >> 16)); }

float snorm10(uint v) { return max(float(int(v << 22) >> 22) / 511.0f, -1.0f); }

[shader("vertex")]
ParticleVertex vs_particle(uint vid: SV_VulkanVertexID)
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
    o.uv = float2(corner.x, -corner.y) * 0.5f + 0.5f;
    const float3 dir = 2.0f * float3(snorm10(s.light_dir), snorm10(s.light_dir >> 10), snorm10(s.light_dir >> 20));
    o.light_dir = float3(dot(dir, right), dot(dir, up), dot(dir, front));
    o.sprite = index;
    return o;
}

[RenderTargetsConfig]
struct ParticleOut
{
    // premultiplied, pre exposed
    [RenderTarget("RGBA16_FLOAT")]
    [[vk::location(0)]]
    float4 color : SV_Target0;
    [[vk::location(0), vk::index(1)]]
    float4 trans : SV_Target1;
};

[shader("fragment")]
[Raster("vs_particle", "TransparentDual", 1, 0, "None")]
ParticleOut fs_particle(ParticleVertex v)
{
    const ParticleSprite s = ((ParticleSprite*)params().sprites)[v.sprite];
    const float2 cover = halves(s.cover);
    ParticlePixelInput i;
    i.uv = v.uv;
    i.color = unpack_rgb9e5(s.color);
    i.opacity = cover.x;
    i.emission = unpack_rgb9e5(s.emission) / globals.exposure;
    i.texture = s.texture_id & 0x3FFFFu;
    i.cells = uint2((s.texture_id >> 18) & 0x7Fu, s.texture_id >> 25) + 1u;
    i.frame = half_value(s.frame);
    i.age = float(s.frame >> 16) / 65535.0f;
    i.random = float(s.emitter >> 16) / 65536.0f;
    ParticleEmitterData* e = (ParticleEmitterData*)params().emitters + (s.emitter & 0xFFFFu);
    ParticlePixel px;
    if ((e.flags & TAU_PARTICLE_PIXEL) != 0u) { px = any_particle_pixel(e.particle_class, e.params, i); }
    else { px = particle_pixel(i); }

    // a ball bulging towards the viewer
    const float2 q = float2(v.uv.x, 1.0f - v.uv.y) * 2.0f - 1.0f;
    const float3 n = float3(q, sqrt(max(1.0f - dot(q, q), 0.0f)));
    const float3 light = unpack_rgb9e5(s.light) * max(1.0f + dot(n / max(length(n), 1.0f), v.light_dir), 0.0f);

    const float d = view_depth(v.position.z);
    const float behind = getTexture(params().depth).Load(int3(int2(v.position.xy), 0)).r;
    const float softness = max(half_value(s.turn >> 16), 1e-4f);
    float fade = behind > 0.0f ? saturate((view_depth(behind) - d) / softness) : 1.0f;
    const float near = globals.projection[2][3];
    fade *= saturate((d - near) / max(softness, near));

    const float alpha = saturate(px.opacity) * fade;
    const float3 lit = (px.color * light * alpha + px.emission * (globals.exposure * fade)) * cover.y +
                       unpack_rgb9e5(s.fog) * alpha;
    ParticleOut o;
    o.color = float4(all(isfinite(lit)) ? lit : 0.0f, 0.0f);
    o.trans = isfinite(alpha) ? 1.0f - alpha : 1.0f;
    return o;
}
