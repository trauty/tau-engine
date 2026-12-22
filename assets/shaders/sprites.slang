// particles for the common cases without a shader of one's own: smoke, dust, sparks, embers, splashes
import tau_particle;

[ParticleClass]
public struct Sprites : IParticleClass
{
    [Tooltip("Metres around the source they are born in")]
    float radius;
    [Tooltip("Metres per second away from the source, drawn between the two")]
    float speed_min = 1.0f;
    float speed_max = 1.0f;
    [Range(0.0, 180.0)]
    [Tooltip("Degrees around the source's up they leave in; 180: every direction")]
    float spread = 20.0f;

    [Tooltip("Metres per second squared down; below 0 they rise")]
    float gravity;
    [Tooltip("The share of their speed they lose a second, as air takes it")]
    float drag;
    [Tooltip("Metres per second squared of drifting about")]
    float turbulence;
    [Tooltip("Metres across a swirl of it")]
    float turbulence_size = 1.0f;

    [Texture]
    uint texture;
    [Tooltip("A flipbook's columns and rows, played once over their life")]
    uint columns = 1u;
    uint rows = 1u;
    [Tooltip("Metres across at birth and at death")]
    float size_start = 0.1f;
    float size_end = 0.1f;
    [Range(0.0, 1.0)]
    [Tooltip("The share of the size drawn at random")]
    float size_random;
    [Color]
    float4 color_start = float4(1.0f, 1.0f, 1.0f, 1.0f);
    [Color]
    float4 color_end = float4(1.0f, 1.0f, 1.0f, 0.0f);
    [Range(0.0, 1.0)]
    [Tooltip("The share of their life they fade in over")]
    float fade_in;
    [Color]
    float4 emission_color = float4(1.0f, 1.0f, 1.0f, 1.0f);
    [Tooltip("Nits at birth and at death")]
    float emission_start;
    float emission_end;
    [Tooltip("Turned at random at birth, then this many degrees a second either way")]
    float spin;
    [Tooltip("Drawn along their way, this many seconds of it long; 0: facing the camera")]
    float stretch;
    [Tooltip("Metres in front of a surface they fade over")]
    float softness = 0.1f;

    public void spawn(inout Particle p, inout ParticleRandom random)
    {
        p.position = random.ball() * radius;
        p.velocity = random.cone(radians(spread)) * random.range(speed_min, speed_max);
        p.rotation = spin != 0.0f ? random.next() * 6.2831853f : 0.0f;
        p.scale = 1.0f - size_random * random.next();
    }

    public void update(inout Particle p, ParticleFrame f)
    {
        p.velocity += f.down * (gravity * f.dt);
        if (turbulence > 0.0f) { p.velocity += swirl(p, f.time) * (turbulence * f.dt); }
        p.velocity *= exp(-drag * f.dt);
        p.rotation += radians(spin) * (particle_random(p, 0u) * 2.0f - 1.0f) * f.dt;
    }

    public ParticleLook look(Particle p, ParticleFrame f)
    {
        const float t = particle_age(p);
        const float4 c = lerp(color_start, color_end, t);
        ParticleLook o = particle_look(p);
        o.size = lerp(size_start, size_end, t);
        o.color = c.rgb;
        o.opacity = c.a * (fade_in > 0.0f ? saturate(t / fade_in) : 1.0f);
        o.emission = emission_color.rgb * lerp(emission_start, emission_end, t);
        o.texture = texture;
        o.cells = max(uint2(columns, rows), 1u);
        o.frame = t * float(o.cells.x * o.cells.y - 1u);
        o.softness = softness;
        if (stretch > 0.0f)
        {
            o.facing = PARTICLE_STRETCHED;
            o.axis = p.velocity;
            o.size.y += length(p.velocity) * stretch;
        }
        return o;
    }

    // crossed waves: smooth, about unit length, nearby particles drift together
    float3 swirl(Particle p, float time)
    {
        const float3 q = p.position * (6.2831853f / max(turbulence_size, 1e-3f)) + time * float3(0.7f, 0.9f, 0.8f);
        return 0.7f * (sin(q.yzx) + cos(1.7f * q.zxy + 1.3f));
    }
};
