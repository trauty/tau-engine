// the particle class contract: a [ParticleClass] struct says how particles are born, move and look, its fields are the
// emitter's parameters (a material names it). The engine moves a particle by its velocity, ages it, sorts, lights, fogs
// and draws the sprites; most classes need no pixel code, one that does implements IParticlePixel
module tau_particle;

__exported import tau_curve;
__exported import tau_globals;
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
//   inout ParticleLook                  a step of Look
//   neither, with a result or out ones  a value, for the inputs of others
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
};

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

// a [ParticleClass] struct implements it
public interface IParticleClass
{
    // the source's frame, for a local emitter and the world's alike: at its origin, +y its up; the engine carries it to
    // the world after. The lifetime is drawn already: shorter counts, longer does not
    void spawn(inout Particle p, inout ParticleRandom random);
    // the engine then moves it by its velocity; age >= lifetime ends it
    void update(inout Particle p, ParticleFrame f);
    ParticleLook look(Particle p, ParticleFrame f);
}

// a sprite's pixel before the light, the fog and the fade at surfaces
public struct ParticlePixel
{
    public float3 color;
    public float opacity;
    // nits
    public float3 emission;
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

// the texture at uv, its two flipbook frames blended; without one the soft dot
public float4 particle_texture(ParticlePixelInput s)
{
    if (s.texture == PARTICLE_NO_TEXTURE)
    {
        const float2 q = s.uv * 2.0f - 1.0f;
        const float a = saturate(1.0f - dot(q, q));
        return float4(1.0f, 1.0f, 1.0f, a * a);
    }
    const Texture2D t = getTexture(s.texture);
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

// the engine's pixel: the texture over look()'s values
public ParticlePixel particle_pixel(ParticlePixelInput s)
{
    const float4 t = particle_texture(s);
    ParticlePixel o;
    o.color = s.color * t.rgb;
    o.opacity = s.opacity * t.a;
    o.emission = s.emission * t.rgb * t.a;
    return o;
}

// a class whose pixels need code of their own; each is compiled into the one shader that draws every sprite, so few
// should
public interface IParticlePixel : IParticleClass
{
    ParticlePixel pixel(ParticlePixelInput s);
}

// an emitter's parameters
public T load_particle_class<T>(uint64_t params) { return getBufferAs<T>(params).load_at(0u); }
