// what the nodes of the particle effects' graphs work with. An emitter's steps say how its particles are born, move and
// look; the engine moves a particle by its velocity, ages it, sorts, lights, fogs and draws the sprites. Few need steps
// for their pixels too: while such an emitter plays every sprite is drawn by a heavier shader
module tau_particle;

__exported import tau_curve;
__exported import tau_globals;
import tau_force_field;
import tau_gbuffer;
import tau_math;

#include "tau/rhi/shader_shared.h"

// a texture slot holding nothing: a [Texture] field's default
public static const uint PARTICLE_NO_TEXTURE = TAU_BINDLESS_NONE;

// ParticleLook.facing: towards the camera; along axis and turned to the camera around it; flat, axis its normal
public static const uint PARTICLE_BILLBOARD = TAU_PARTICLE_BILLBOARD;
public static const uint PARTICLE_STRETCHED = TAU_PARTICLE_STRETCHED;
public static const uint PARTICLE_ORIENTED = TAU_PARTICLE_ORIENTED;

// a function that is a node of the effects' graphs, "Group/Name" in their menus. What it takes says where it fits:
//   inout Particle                      a step of Update (with ParticleFrame), of Spawn (with inout ParticleRandom), of both
//   inout ParticleSurfaces              a step of Update: what the scene's surfaces do to it
//   inout ParticleStart                 a step of Start Others: at a hit with ParticleHit, at the end of its life with
//                                       ParticleEnd, else as long as it lives
//   inout ParticleLook                  a step of Look
//   inout ParticlePixel                 a step of Pixel (with ParticlePixelInput, and Particle to read)
//   none, with a result or out ones     a value, for the inputs of others
// every other parameter is an input: its default, [Range], [Color], [Texture], [Enum], [Tooltip] are the editor's; a
// Curve or a Gradient is one too, its keys set in the graph
[__AttributeUsage(_AttributeTargets.Function)]
public struct ParticleNodeAttribute
{
    public string path;
};

// a uint the engine fills in, another one for each node: particle_random's k
[__AttributeUsage(_AttributeTargets.Param)]
public struct SaltAttribute
{
};

public struct ParticleRandom
{
    uint state;

    public __init(uint seed) { state = seed; }

    // [0, 1)
    [mutating]
    public float next()
    {
        state = pcg_hash(state);
        return float(state >> 8) * (1.0f / 16777216.0f);
    }

    [mutating]
    public float range(float a, float b) { return lerp(a, b, next()); }

    // unit, all directions alike
    [mutating]
    public float3 direction()
    {
        const float z = next() * 2.0f - 1.0f;
        const float phi = next() * 2.0f * PI;
        return float3(sqrt(max(1.0f - z * z, 0.0f)) * float2(cos(phi), sin(phi)), z);
    }

    // inside the unit ball
    [mutating]
    public float3 ball()
    {
        const float3 d = direction();
        return d * pow(next(), 1.0f / 3.0f);
    }

    // unit, within angle (radians) of the emitter's +y
    [mutating]
    public float3 cone(float angle)
    {
        const float c = lerp(1.0f, cos(angle), next());
        const float s = sqrt(max(1.0f - c * c, 0.0f));
        const float phi = next() * 2.0f * PI;
        return float3(s * cos(phi), c, s * sin(phi));
    }
};

// [0, 1), the same for this particle all its life; another k another number
public float particle_random(Particle p, uint k)
{ return float(pcg_hash(p.seed + k * 0x9E3779B9u) >> 8) * (1.0f / 16777216.0f); }

// 0 at its birth, 1 at its death
public float particle_age(Particle p) { return saturate(p.age / max(p.lifetime, 1e-6f)); }

public struct ParticleFrame
{
    // seconds, 0 in look()
    public float dt;
    // seconds of the world's particles, stops with the game's time
    public float time;
    // the world's down in the particles' space, unit
    public float3 down;
    // the camera in the particles' space: the view's in look() and pixel(), the world's main one in update()
    public float3 camera;
    // the engine's
    public ParticleEmitterData* emitter;
};

// what becomes of a particle that hits the scene's surfaces (opaque, masked, glass). A step of Update says it, each time:
// the engine then moves the particle along them, after the last step. Emitters without such a step pass through all
public struct ParticleSurfaces
{
    // PARTICLE_PASS ..
    public uint on_hit;
    // metres its middle keeps from a surface, times its scale
    public float radius;
    // the share of its speed it keeps away from the surface; too slow to leave it, it stays on it
    public float bounce;
    // of the push into the surface, taken from its speed along it
    public float friction;
    // the share of its life a hit costs
    public float life_lost;
};

// ParticleSurfaces.on_hit
public static const uint PARTICLE_PASS = 0u;
public static const uint PARTICLE_BOUNCE = 1u;
public static const uint PARTICLE_STICK = 2u;
public static const uint PARTICLE_DIE = 3u;

public ParticleSurfaces particle_surfaces()
{
    ParticleSurfaces s;
    s.on_hit = PARTICLE_PASS;
    s.radius = 0.02f;
    s.bounce = 0.0f;
    s.friction = 0.0f;
    s.life_lost = 0.0f;
    return s;
}

// the surface it hit in this frame, the hardest hit of them
public struct ParticleHit
{
    // where its middle was, in the particles' space; the surface's side it came from
    public float3 position;
    public float3 normal;
    // metres a second into it; 0: it hit none
    public float speed;
    // of the frame, after it
    public float seconds_left;
};

public ParticleHit particle_no_hit() { return { float3(0.0f), float3(0.0f), 0.0f, 0.0f }; }

// whether its life came to its end in this frame, by its age, a surface or a step
public struct ParticleEnd
{
    public bool ended;
    // of the frame, after it
    public float seconds_left;
};

// what a particle starts of the emitters linked to a step of Start Others: born where it is, their steps of Spawn in a
// frame of its own as if it were their source. The step says it each time, once the particle has moved
public struct ParticleStart
{
    // the share of their Burst (at a hit, at its end) or of their Rate (while it lives), [0, 1]
    public float amount;
    // the share of its speed they start with
    public float speed;
    // their up is the way it goes; else away from the surface it is on, in the air the world's up
    public bool along_motion;
};

public uint particle_contact(Particle p) { return (p.surface >> TAU_PARTICLE_CONTACT_SHIFT) & 3u; }

// how many surfaces it hit, at most 63
public uint particle_hits(Particle p) { return p.surface >> TAU_PARTICLE_HITS_SHIFT; }
// it rests, slides or sticks on one
public bool particle_on_surface(Particle p) { return particle_contact(p) >= TAU_PARTICLE_CONTACT_RESTING; }
// of the last one it hit, in the particles' space; up before
public float3 particle_surface_normal(Particle p, ParticleFrame f)
{ return particle_hits(p) == 0u ? -f.down : unpack_normal(p.surface); }

// Particle.surface's
public float3 unpack_normal(uint surface)
{ return oct_decode(float2(surface & 0xFFFu, (surface >> 12) & 0xFFFu) * (2.0f / 4095.0f) - 1.0f); }

public uint pack_surface(uint hits, uint contact, float3 normal)
{
    const uint2 n = uint2(saturate(oct_encode(normal) * 0.5f + 0.5f) * 4095.0f + 0.5f);
    return (min(hits, TAU_PARTICLE_HITS_MAX) << TAU_PARTICLE_HITS_SHIFT) | (contact << TAU_PARTICLE_CONTACT_SHIFT) |
           (n.y << 12) | n.x;
}

// a way or a speed of the world in the particles' space
public float3 to_particles(ParticleEmitterData* e, float3 v)
{
    const float3x3 m = (float3x3)e.to_world;
    const float3 x = float3(m[0][0], m[1][0], m[2][0]);
    const float3 y = float3(m[0][1], m[1][1], m[2][1]);
    const float3 z = float3(m[0][2], m[1][2], m[2][2]);
    return mul(v, m) / max(float3(dot(x, x), dot(y, y), dot(z, z)), 1e-12f);
}

// how fast a place among the particles moves through the world: a local emitter's go with their source
public float3 particle_space_velocity(ParticleEmitterData* e, float3 position)
{
    const float4 p = float4(position, 1.0f);
    return (mul(e.to_world, p) - mul(e.prev_to_world, p)) * e.inv_dt;
}

public ParticleFrame particle_frame(ParticleEmitterData* e, float dt, float time, float3 camera)
{
    ParticleFrame f;
    f.dt = dt;
    f.time = time;
    f.down = e.down;
    f.camera = to_particles(e, camera - float3(e.to_world[0].w, e.to_world[1].w, e.to_world[2].w));
    f.emitter = e;
    return f;
}

// the speed of the air at the particle by the world's force fields, in the particles' space; share: how much of it
// there is, 0 outside of all of them
public float3 particle_air(Particle p, ParticleFrame f, out float share)
{
    ParticleEmitterData* e = f.emitter;
    const float3 air = air_velocity((ForceField*)e.fields, e.field_count, mul(e.to_world, float4(p.position, 1.0f)),
                                    share);
    return share > 0.0f ? to_particles(e, air - particle_space_velocity(e, p.position)) : float3(0.0f, 0.0f, 0.0f);
}

public struct ParticleLook
{
    // metres, x its particle's scale; stretched: x across, y along the axis
    public float2 size;
    // of the light it scatters
    public float3 color;
    public float opacity;
    // nits; seen at opacity 0 too: light only
    public float3 emission;
    // PARTICLE_NO_TEXTURE: a soft round dot
    public uint texture;
    // a flipbook's columns and rows, row by row; frame wraps, between two they blend
    public uint2 cells;
    public float frame;
    // PARTICLE_BILLBOARD ..
    public uint facing;
    public float3 axis;
    // radians
    public float rotation;
    // metres in front of a surface it fades over
    public float softness;
};

public ParticleLook particle_look(Particle p)
{
    ParticleLook o;
    o.size = 0.1f;
    o.color = 1.0f;
    o.opacity = 1.0f;
    o.emission = 0.0f;
    o.texture = PARTICLE_NO_TEXTURE;
    o.cells = uint2(1u);
    o.frame = 0.0f;
    o.facing = PARTICLE_BILLBOARD;
    o.axis = float3(0.0f, 1.0f, 0.0f);
    o.rotation = p.rotation;
    o.softness = 0.1f;
    return o;
}

// a sprite's pixel before the light, the fog and the fade at surfaces
public struct ParticlePixel
{
    public float3 color;
    public float opacity;
    // nits
    public float3 emission;
    // how much of it is inside of the sprite's shape, its texture's or a step's: what is put on it later keeps to it
    public float shape;
    // what the light sees, in the sprite's frame (right, up, towards the viewer); made unit where longer
    public float3 normal;
};

public struct ParticlePixelInput
{
    // [0, 1] across the sprite, y down
    public float2 uv;
    // look()'s, the texture not applied
    public float3 color;
    public float opacity;
    public float3 emission;
    public uint texture;
    public uint2 cells;
    public float frame;
    // 0 at its birth, 1 at its death
    public float age;
    // [0, 1), the particle's
    public float random;
};

// a texture as the sprite's own is laid over it: its two flipbook frames blended
public float4 particle_sample(ParticlePixelInput s, uint texture)
{
    const Texture2D t = getTexture(texture);
    const SamplerState linear = getSampler(TAU_SAMPLER_LINEAR_CLAMP);
    if (all(s.cells == 1u)) { return t.Sample(linear, s.uv); }
    const float2 cells = float2(s.cells);
    const float2 dx = ddx(s.uv) / cells;
    const float2 dy = ddy(s.uv) / cells;
    const uint count = s.cells.x * s.cells.y;
    const uint first = uint(s.frame) % count;
    const uint second = (first + 1u) % count;
    const float4 a = t.SampleGrad(linear, (float2(first % s.cells.x, first / s.cells.x) + s.uv) / cells, dx, dy);
    const float4 b = t.SampleGrad(linear, (float2(second % s.cells.x, second / s.cells.x) + s.uv) / cells, dx, dy);
    return lerp(a, b, frac(s.frame));
}

// the sprite's own; without one the soft dot
public float4 particle_texture(ParticlePixelInput s)
{
    if (s.texture == PARTICLE_NO_TEXTURE)
    {
        const float2 q = s.uv * 2.0f - 1.0f;
        const float a = saturate(1.0f - dot(q, q));
        return float4(1.0f, 1.0f, 1.0f, a * a);
    }
    return particle_sample(s, s.texture);
}

// a ball bulging towards the viewer, longer than 1 outside of it
public float3 particle_ball(float2 uv)
{
    const float2 q = float2(uv.x, 1.0f - uv.y) * 2.0f - 1.0f;
    return float3(q, sqrt(max(1.0f - dot(q, q), 0.0f)));
}

// the engine's pixel, what the steps of Pixel start from: the texture over look()'s values
public ParticlePixel particle_pixel(ParticlePixelInput s)
{
    const float4 t = particle_texture(s);
    ParticlePixel o;
    o.color = s.color * t.rgb;
    o.opacity = s.opacity * t.a;
    o.emission = s.emission * t.rgb * t.a;
    o.shape = t.a;
    o.normal = particle_ball(s.uv);
    return o;
}

// smooth, a hill or a valley per unit, any height in [0, 1] about as often; detail: finer ones on top, each half as high
public float particle_noise(float3 p, uint detail)
{
    float sum = 0.0f;
    float most = 0.0f;
    float share = 1.0f;
    const uint count = clamp(detail, 1u, 4u);
    for (uint k = 0; k < count; ++k)
    {
        sum += share * lattice_noise(p);
        most += share;
        share *= 0.5f;
        p = 2.0f * p + 17.3f;
    }
    // the sum's heights gather in the middle
    const float w = count == 1u ? 0.35f : 0.25f;
    return smoothstep(0.5f - w, 0.5f + w, sum / most);
}

float lattice(int3 at) { return float(pcg3d(uint3(at)).x >> 8) * (1.0f / 16777216.0f); }

float lattice_noise(float3 p)
{
    const int3 at = int3(floor(p));
    const float3 f = p - floor(p);
    const float3 w = f * f * (3.0f - 2.0f * f);
    const float4 near = float4(lattice(at), lattice(at + int3(1, 0, 0)), lattice(at + int3(0, 1, 0)),
                               lattice(at + int3(1, 1, 0)));
    const float4 far = float4(lattice(at + int3(0, 0, 1)), lattice(at + int3(1, 0, 1)), lattice(at + int3(0, 1, 1)),
                              lattice(at + int3(1, 1, 1)));
    const float4 z = lerp(near, far, w.z);
    const float2 y = lerp(z.xy, z.zw, w.y);
    return lerp(y.x, y.y, w.x);
}

// an emitter's parameters
public T particle_params<T>(uint64_t params) { return getBufferAs<T>(params).load_at(0u); }