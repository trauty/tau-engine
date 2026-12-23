// particles that start others: born by another one's hit, its end or as it goes, in slots of the other emitter's ring.
// Only its emitter knows its steps of Spawn: here a particle is left where and when it starts, its lifetime below 0; its
// own kernel, a level later in the same frame, bears it and moves it for what is left of the frame
module tau_particle_start;

__exported import tau_particle_sim;
import tau_math;

#include "tau/rhi/shader_shared.h"

public struct ParticleStarts
{
    public ParticleStart of[TAU_PARTICLE_STARTS];
};

// an emitter with steps of Start Others
public interface IParticleStarter : IParticleEmitter
{
    // the particle as the frame left it; each step fills in its own place
    void start(Particle p, ParticleFrame f, ParticleHit hit, ParticleEnd end, inout ParticleStarts o);
}

// up to so many a lane writes itself: more are shared out over its wave
static const uint OWN_STARTS = 4u;

// when in the frame its particle hit and ended
struct ParticleTimes
{
    // seconds into the frame
    float hit_at;
    float end_at;
    bool hit;
    bool ended;

    __init(Particle p, ParticleWay w)
    {
        const float natural = w.lifetime - w.age;
        hit_at = w.dt - w.hit.seconds_left;
        hit = w.hit.speed > 0.0f && hit_at <= natural;
        ended = !(p.age < p.lifetime);
        // a hit may end it, or cost it some of its life
        end_at = clamp(hit ? max(p.lifetime - (p.age - w.dt), hit_at) : natural, 0.0f, w.dt);
    }
};

// what those it starts of one emitter need of a particle, in the world
struct ParticleSource
{
    // its way: as it began, at its hit, at the frame's end, as if it had gone with its own source all the time
    float3 from;
    float3 turn;
    float3 to;
    float turn_at;
    float dt;
    // what it goes with its source, a second
    float3 across;
    // what they start with
    float3 velocity;
    uint up;
    float scale;
    float custom;
    // number k: at first + k * step into the frame
    float first;
    float step;
    float end_at;
    uint seed;

    float3 at(float t)
    {
        if (t <= turn_at) { return lerp(from, turn, turn_at > 0.0f ? t / turn_at : 1.0f); }
        return lerp(turn, to, (t - turn_at) / max(dt - turn_at, 1e-9f));
    }

    ParticleSource of_lane(uint lane)
    {
        ParticleSource s;
        s.from = WaveReadLaneAt(from, lane);
        s.turn = WaveReadLaneAt(turn, lane);
        s.to = WaveReadLaneAt(to, lane);
        s.turn_at = WaveReadLaneAt(turn_at, lane);
        s.dt = WaveReadLaneAt(dt, lane);
        s.across = WaveReadLaneAt(across, lane);
        s.velocity = WaveReadLaneAt(velocity, lane);
        s.up = WaveReadLaneAt(up, lane);
        s.scale = WaveReadLaneAt(scale, lane);
        s.custom = WaveReadLaneAt(custom, lane);
        s.first = WaveReadLaneAt(first, lane);
        s.step = WaveReadLaneAt(step, lane);
        s.end_at = WaveReadLaneAt(end_at, lane);
        s.seed = WaveReadLaneAt(seed, lane);
        return s;
    }
};

// its number k, into its slot
void start_one(ParticleSource s, uint k, ParticleEmitterData* e, uint slot, float speed)
{
    const float when = clamp(s.first + float(k) * s.step, 0.0f, s.end_at);
    Particle c;
    c.age = s.dt - when;
    // back to where the sources were then
    const float3 origin = float3(e.to_world[0].w, e.to_world[1].w, e.to_world[2].w);
    const float3 now = s.at(when) - s.across * c.age - origin;
    const float3 ride = particle_space_velocity(e, to_particles(e, now));
    c.position = to_particles(e, now + ride * c.age);
    c.velocity = to_particles(e, (s.velocity - ride) * speed);
    c.lifetime = -1.0f;
    c.scale = s.scale;
    c.rotation = 0.0f;
    c.custom = s.custom;
    c.seed = pcg_hash(s.seed + k);
    c.surface = s.up;
    Particle* at = (Particle*)e.slots + slot;
    // the ring is full
    if (at.age < at.lifetime || at.lifetime < 0.0f) { return; }
    *at = c;
}

// a kernel as particle_update's, which then writes what its particles start
public void particle_update_and_start<E : IParticleStarter, M : IParticleMove>(uint3 gid, uint lane)
{
    const ParticleGroup g = ((ParticleGroup*)params().groups)[pc.custom_data + gid.x];
    ParticleEmitterData* emitters = (ParticleEmitterData*)params().emitters;
    ParticleEmitterData* e = emitters + g.emitter;
    const E steps = particle_params<E>(e.params);
    Particle p;
    ParticleFrame f;
    ParticleWay way;
    const bool there = update_lane<E, M>(steps, g, lane, p, f, way) && way.dt > 0.0f;
    if (e.start_count == 0u) { return; }

    const ParticleTimes times = ParticleTimes(p, way);
    ParticleStarts o = {};
    if (there)
    {
        ParticleHit hit = way.hit;
        if (!times.hit) { hit = particle_no_hit(); }
        const ParticleEnd end = { times.ended, times.ended ? way.dt - times.end_at : 0.0f };
        steps.start(p, f, hit, end, o);
    }
    float3 away = -f.down;
    if (times.hit) { away = way.hit.normal; }
    else if (particle_on_surface(p)) { away = particle_surface_normal(p, f); }

    ParticleSource s;
    s.from = mul(e.to_world, float4(way.from, 1.0f));
    s.to = mul(e.to_world, float4(p.position, 1.0f));
    s.turn = times.hit ? mul(e.to_world, float4(way.hit.position, 1.0f)) : s.to;
    s.turn_at = times.hit ? times.hit_at : way.dt;
    s.dt = way.dt;
    s.across = particle_space_velocity(e, p.position);
    s.velocity = mul((float3x3)e.to_world, p.velocity) + s.across;
    s.scale = p.scale;
    s.custom = p.custom;
    s.end_at = times.end_at;
    const float speed = length(s.velocity);

    for (uint i = 0; i < e.start_count; ++i)
    {
        const ParticleStarted t = ((ParticleStarted*)e.starts)[i];
        ParticleStart start = o.of[t.step];
        start.amount = saturate(start.amount);
        s.seed = pcg_hash(p.seed ^ pcg_hash(asuint(way.age) + (i + 1u) * 0x9E3779B9u));
        s.first = t.on == TAU_PARTICLE_ON_HIT ? times.hit_at : times.end_at;
        s.step = 0.0f;
        uint count = 0u;
        if (there && t.on == TAU_PARTICLE_ALIVE)
        {
            // number n of its life at (n - phase) / rate
            const float rate = t.rate * start.amount;
            const float phase = particle_random(p, 0xFFF0u + i);
            const float before = floor(rate * way.age + phase);
            count = uint(max(floor(rate * (way.age + times.end_at) + phase) - before, 0.0f));
            s.step = 1.0f / max(rate, 1e-9f);
            s.first = (before + 1.0f - phase) * s.step - way.age;
        }
        else if (there && (t.on == TAU_PARTICLE_ON_HIT ? times.hit && way.hits < t.hits : times.ended))
        {
            ParticleRandom random = ParticleRandom(s.seed);
            count = uint(t.burst * start.amount + random.next());
        }
        count = min(count, t.capacity);
        const uint all = WaveActiveSum(count);
        if (all == 0u) { continue; }

        uint head = 0u;
        if (WaveIsFirstLane()) { InterlockedAdd(*(uint*)t.head, all, head); }
        head = WaveReadLaneFirst(head);
        const uint before = WavePrefixSum(count);
        const float3 up = start.along_motion && speed > 1e-6f ? s.velocity / speed
                                                              : normalize(mul((float3x3)e.to_world, away));
        s.up = pack_surface(0u, 0u, up);
        ParticleEmitterData* to = emitters + t.emitter;
        if (WaveActiveMax(count) <= OWN_STARTS)
        {
            for (uint k = 0; k < count; ++k) { start_one(s, k, to, (head + before + k) % t.capacity, start.speed); }
            continue;
        }
        // every lane stays until the last round: the others read from it
        const uint lanes = WaveActiveCountBits(true);
        for (uint n = WaveGetLaneIndex(); n - WaveGetLaneIndex() < all; n += lanes)
        {
            // whose number n is: the last lane whose begin there or before
            uint of = 0u;
            for (uint skip = lanes >> 1; skip > 0u; skip >>= 1)
            {
                if (WaveReadLaneAt(before, of + skip) <= n) { of += skip; }
            }
            const ParticleSource from = s.of_lane(of);
            const uint k = n - WaveReadLaneAt(before, of);
            const float kept = WaveReadLaneAt(start.speed, of);
            if (n < all) { start_one(from, k, to, (head + n) % t.capacity, kept); }
        }
    }
}
