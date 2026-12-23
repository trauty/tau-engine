// the particles' simulation and their look in a view, for the kernels made from an emitter's graph
// (tau/particles/compile.h)
module tau_particle_sim;

__exported import tau_particle;
import tau_gbuffer;
import tau_math;
import tau_particle_layers;
import tau_rgb9e5;

#include "tau/rhi/shader_shared.h"

// an emitter's steps, its fields their inputs
public interface IParticleEmitter
{
    // the source's frame, for a local emitter and the world's alike: at its origin, +y its up; the engine carries it to
    // the world after. The lifetime is drawn already: shorter counts, longer does not
    void spawn(inout Particle p, inout ParticleRandom random);
    // the engine then moves it by its velocity, along the surfaces where s says so; age >= lifetime ends it
    void update(inout Particle p, ParticleFrame f, inout ParticleSurfaces s);
    ParticleLook look(Particle p, ParticleFrame f);
}

// what moves the particles after their steps of Update
public interface IParticleMove
{
    // before: its velocity as the steps found it
    static void move(inout Particle p, ParticleSurfaces s, ParticleFrame f, float3 before, out ParticleHit hit);
}

// nothing is in the way (else tau_particle_collide.slang's)
public struct ParticleFree : IParticleMove
{
    public static void move(inout Particle p, ParticleSurfaces s, ParticleFrame f, float3 before, out ParticleHit hit)
    {
        p.position += (before + p.velocity) * (0.5f * f.dt);
        hit = particle_no_hit();
    }
};

public ParticleParams* params() { return (ParticleParams*)pc.object_buffer; }

bool lane_used(ParticleGroup g, uint lane)
{
    const uint mask = (1u << TAU_PARTICLE_LANE_BITS) - 1u;
    return lane >= (g.lanes & mask) && lane < ((g.lanes >> TAU_PARTICLE_LANE_BITS) & mask);
}

// where and when a particle is born
struct ParticleBirth
{
    // its source's frame to the particles' space
    float3x4 to_space;
    // the source's, which has moved on since; what the particle starts with on top of its steps'
    float3 source_velocity;
    float3 velocity;
    float scale;
    float custom;
    // seconds ago
    float age;
    float lifetime;
    float lifetime_random;
    uint seed;
};

// from a source
ParticleBirth birth_of(ParticleSpawn* s, uint slot)
{
    const uint k = (slot + s.capacity - s.slot) % s.capacity;
    ParticleBirth b;
    b.to_space = s.to_space;
    b.source_velocity = s.velocity;
    b.velocity = s.start;
    b.scale = s.scale;
    b.custom = 0.0f;
    b.age = s.age - s.age_step * float(k);
    b.lifetime = s.lifetime;
    b.lifetime_random = s.lifetime_random;
    b.seed = pcg_hash(s.seed + pcg_hash(s.index + k));
    return b;
}

// started by another particle (tau_particle_start.slang), as that one left it
ParticleBirth birth_of(ParticleEmitterData* e, Particle p)
{
    // the world's, as particles::burst makes a frame of its up
    const float3 up = unpack_normal(p.surface);
    const float3 z = normalize(cross(abs(up.x) < 0.9f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f), up));
    const float3 x = to_particles(e, cross(up, z) * p.scale);
    const float3 y = to_particles(e, up * p.scale);
    const float3 w = to_particles(e, z * p.scale);
    ParticleBirth b;
    b.to_space = float3x4(float4(x.x, y.x, w.x, p.position.x), float4(x.y, y.y, w.y, p.position.y),
                          float4(x.z, y.z, w.z, p.position.z));
    b.source_velocity = 0.0f;
    b.velocity = p.velocity;
    b.scale = p.scale;
    b.custom = p.custom;
    b.age = p.age;
    b.lifetime = e.lifetime;
    b.lifetime_random = e.lifetime_random;
    b.seed = p.seed;
    return b;
}

// born in the source's frame, carried to the particles' space
Particle born<E : IParticleEmitter>(E steps, ParticleBirth b)
{
    ParticleRandom random = ParticleRandom(b.seed);
    Particle p;
    p.position = 0.0f;
    p.age = b.age;
    p.velocity = 0.0f;
    p.lifetime = b.lifetime * (1.0f - b.lifetime_random * random.next());
    p.scale = 1.0f;
    p.rotation = 0.0f;
    p.custom = b.custom;
    p.seed = pcg_hash(b.seed ^ 0xA511E9B3u);
    p.surface = 0u;
    const float lifetime = p.lifetime;
    steps.spawn(p, random);
    p.lifetime = min(p.lifetime, lifetime);
    // where the source was then
    p.position = mul(b.to_space, float4(p.position, 1.0f)) - b.source_velocity * p.age;
    p.velocity = mul(b.to_space, float4(p.velocity, 0.0f)) + b.velocity;
    p.scale *= b.scale;
    return p;
}

// a particle's way through a frame
public struct ParticleWay
{
    // seconds of the frame it was there, 0: it does not live
    public float dt;
    // as it began; its lifetime as its steps left it
    public float3 from;
    public float age;
    public float lifetime;
    public uint hits;
    public ParticleHit hit;
};

// a lane's particle: moved and aged, or born and moved for the rest of the frame; false: none lives there
public bool update_lane<E : IParticleEmitter, M : IParticleMove>(E steps, ParticleGroup g, uint lane, out Particle p,
                                                                 out ParticleFrame f, out ParticleWay way)
{
    ParticleEmitterData* e = (ParticleEmitterData*)params().emitters + g.emitter;
    p = {};
    f = {};
    way = {};
    if (!lane_used(g, lane)) { return false; }
    const uint slot = g.first + lane;
    Particle* at = (Particle*)e.slots + slot;

    float dt = params().dt;
    p = *at;
    const bool spawned = g.spawn != TAU_PARTICLE_SPAWN_NONE;
    if (spawned || p.lifetime < 0.0f)
    {
        ParticleBirth b;
        if (spawned) { b = birth_of((ParticleSpawn*)params().spawns + g.spawn, slot); }
        else { b = birth_of(e, p); }
        p = born(steps, b);
        dt = p.age;
        p.age = 0.0f;
    }
    else if (!(p.age < p.lifetime)) { return false; }
    f = particle_frame(e, dt, params().time, params().camera);
    way.from = p.position;
    way.age = p.age;
    way.hits = particle_hits(p);
    if (dt > 0.0f)
    {
        const float3 before = p.velocity;
        ParticleSurfaces s = particle_surfaces();
        steps.update(p, f, s);
        way.lifetime = p.lifetime;
        M::move(p, s, f, before, way.hit);
        p.age += dt;
        way.dt = dt;
    }
    // a value that ran away ends it
    if (!all(isfinite(p.position)) || !all(isfinite(p.velocity)))
    {
        p.lifetime = 0.0f;
        way.dt = 0.0f;
    }
    *at = p;
    return true;
}

// a kernel of TAU_PARTICLE_BLOCK lanes: the living move and age, this frame's are born
public void particle_update<E : IParticleEmitter, M : IParticleMove>(uint3 gid, uint lane)
{
    const ParticleGroup g = ((ParticleGroup*)params().groups)[pc.custom_data + gid.x];
    const E steps = particle_params<E>(((ParticleEmitterData*)params().emitters + g.emitter).params);
    Particle p;
    ParticleFrame f;
    ParticleWay way;
    update_lane<E, M>(steps, g, lane, p, f, way);
}

uint unorm16(float x) { return uint(saturate(x) * 65535.0f + 0.5f); }
uint pack_halves(float2 v) { return half_bits(v.x) | (half_bits(v.y) << 16); }

uint pack_axis(float3 v)
{
    const float len = length(v);
    const float2 o = len > 1e-6f ? oct_encode(v / len) : float2(0.0f, 0.0f);
    return unorm16(o.x * 0.5f + 0.5f) | (unorm16(o.y * 0.5f + 0.5f) << 16);
}

groupshared uint group_ranges[TAU_PARTICLE_RANGES];
groupshared uint group_layers[TAU_PARTICLE_LAYERS * TAU_PARTICLE_LAYER_WORDS];

// the same: look() into a sprite per slot of a group
public void particle_look_group<E : IParticleEmitter>(uint3 gid, uint lane)
{
    group_ranges[lane] = 0u;
    if (lane < TAU_PARTICLE_LAYERS * TAU_PARTICLE_LAYER_WORDS) { group_layers[lane] = 0u; }
    GroupMemoryBarrierWithGroupSync();

    ParticleParams* pp = params();
    const uint group = pc.custom_data + gid.x;
    const uint index = group * TAU_PARTICLE_BLOCK + lane;
    const uint key = look_at<E>(pp, ((ParticleGroup*)pp.groups)[group], lane, index);
    ((uint2*)pp.keys)[index] = uint2(key, index);
    if (key != TAU_PARTICLE_KEY_NONE)
    {
        InterlockedAdd(group_ranges[particle_range(key, pp.piece_bits, pp.layered)], 1u);
    }

    GroupMemoryBarrierWithGroupSync();
    ParticleCounters* c = (ParticleCounters*)pp.counters;
    if (group_ranges[lane] > 0u) { InterlockedAdd(c.pieces[lane], group_ranges[lane]); }
    if (pp.layered != 0u && lane < TAU_PARTICLE_LAYERS * TAU_PARTICLE_LAYER_WORDS && group_layers[lane] > 0u)
    {
        InterlockedMax(c.layers[lane], group_layers[lane]);
    }
}

// a sprite's ball into its layer's extent
void add_to_layer(uint layer, float3 center, float dist, float radius)
{
    const float4 c = mul(globals.view_proj, float4(center, 1.0f));
    const float near = globals.projection[2][3];
    const float2 z = float2(c.w - radius, c.w + radius);
    const float2 last = float2(globals.render_size) - 1.0f;
    float2 lo = 0.0f;
    float2 hi = last;
    if (z.x > near)
    {
        const float2 r = radius * float2(length(globals.view_proj[0].xyz), length(globals.view_proj[1].xyz));
        lo = min((c.xy - r) / z.x, (c.xy - r) / z.y) * 0.5f + 0.5f;
        hi = max((c.xy + r) / z.x, (c.xy + r) / z.y) * 0.5f + 0.5f;
        // a pixel more: drawn without the jitter or with it
        lo = clamp(lo * float2(globals.render_size) - 1.0f, 0.0f, last);
        hi = clamp(hi * float2(globals.render_size) + 1.0f, 0.0f, last);
    }
    const uint at = layer * TAU_PARTICLE_LAYER_WORDS;
    InterlockedMax(group_layers[at], ~uint(lo.x));
    InterlockedMax(group_layers[at + 1u], ~uint(lo.y));
    InterlockedMax(group_layers[at + 2u], uint(hi.x));
    InterlockedMax(group_layers[at + 3u], uint(hi.y));
    InterlockedMax(group_layers[at + 4u], ~asuint(max(dist - radius, near)));
    InterlockedMax(group_layers[at + 5u], asuint(max(dist + radius, near)));
}

// the piece a particle is drawn in: by its distance, but behind every surface its sight line crosses before it and in
// front of those it would reach after it (a wide pane's centre may be nearer or farther than both)
uint piece_of(ParticleParams* pp, float3 center, float dist)
{
    const float3 eye = globals.camera_pos.xyz;
    const float3 dir = (center - eye) / max(dist, 1e-6f);
    uint at = 0u;
    uint first = 0u;
    uint last = pp.surface_count;
    for (uint i = 0; i < pp.surface_count; ++i)
    {
        const ParticleSurface s = ((ParticleSurface*)pp.surfaces)[i];
        if (s.distance >= dist) { at = i + 1u; }
        const float3 to = s.center - eye;
        const bool flat = any(s.normal != 0.0f);
        const float slope = flat ? dot(dir, s.normal) : 1.0f;
        if (abs(slope) < 1e-4f) { continue; }
        const float t = (flat ? dot(to, s.normal) : dot(to, dir)) / slope;
        const float3 off = dir * t - to;
        if (t <= 0.0f || dot(off, off) >= s.radius * s.radius) { continue; }
        if (t >= dist) { first = i + 1u; }
        else { last = min(last, i); }
    }
    return min(max(at, first), last);
}

// the sprite of a slot, its sort key; TAU_PARTICLE_KEY_NONE: nothing to see
uint look_at<E : IParticleEmitter>(ParticleParams* pp, ParticleGroup g, uint lane, uint index)
{
    if (!lane_used(g, lane)) { return TAU_PARTICLE_KEY_NONE; }
    ParticleEmitterData* e = (ParticleEmitterData*)pp.emitters + g.emitter;
    const Particle p = ((Particle*)e.slots)[g.first + lane];
    if (!(p.age < p.lifetime)) { return TAU_PARTICLE_KEY_NONE; }

    ParticleLook l = particle_params<E>(e.params).look(p, particle_frame(e, 0.0f, pp.time, globals.camera_pos.xyz));
    l.opacity = saturate(l.opacity);
    l.size *= p.scale;
    if ((l.opacity <= 0.0f && all(l.emission <= 0.0f)) || !(l.size.x > 0.0f) || !(l.size.y > 0.0f))
    {
        return TAU_PARTICLE_KEY_NONE;
    }

    const float3 center = mul(e.to_world, float4(p.position, 1.0f));
    const float radius = 0.5f * length(l.size);
    for (uint i = 0; i < pp.plane_count; ++i)
    {
        if (dot(pp.planes[i].xyz, center) + pp.planes[i].w < -radius) { return TAU_PARTICLE_KEY_NONE; }
    }

    // below a pixel: a pixel wide, fainter by as much
    const float dist = distance(center, globals.camera_pos.xyz);
    const float2 seen = max(l.size, dist * globals.pixel_spread);
    const float share = (l.size.x * l.size.y) / (seen.x * seen.y);

    ParticleSprite s;
    s.center = center;
    s.size = pack_halves(seen);
    s.axis = pack_axis(mul(e.to_world, float4(l.axis, 0.0f)));
    s.turn = pack_halves(float2(l.rotation, max(l.softness, 0.0f)));
    s.color = pack_rgb9e5(max(l.color, 0.0f));
    s.emission = pack_rgb9e5(max(l.emission, 0.0f) * (share * globals.exposure));
    s.cover = pack_halves(float2(l.opacity * share, 1.0f));
    const uint2 cells = clamp(l.cells, 1u, 128u) - 1u;
    s.texture_id = l.texture | (cells.x << 18) | (cells.y << 25);
    s.frame = half_bits(max(l.frame, 0.0f)) | (unorm16(particle_age(p)) << 16);
    s.emitter = g.emitter | (unorm16(particle_random(p, 0xFFFFu)) << 16);
    s.light = 0u;
    s.light_dir = l.facing << 30;
    s.fog = 0u;
    s._pad = 0u;
    ((ParticleSprite*)pp.sprites)[index] = s;

    // 2^-6 .. 2^14 metres in even steps of their logarithm, the farthest first
    const float far = saturate((log2(max(dist, 1e-3f)) + 6.0f) / 20.0f);
    const uint piece = pp.surface_count > 0u ? piece_of(pp, center, dist) : 0u;
    const uint bits = TAU_PARTICLE_KEY_BITS - pp.piece_bits - (pp.layered != 0u ? 1u : 0u);
    uint key = (piece << (TAU_PARTICLE_KEY_BITS - pp.piece_bits)) | uint((1.0f - far) * float((1u << bits) - 2u));
    if (pp.layered == 0u) { return key; }
    if ((e.flags & TAU_PARTICLE_HALF) != 0u && has_layer(pp.layered, piece) &&
        min(seen.x, seen.y) >= TAU_PARTICLE_HALF_PIXELS * dist * globals.pixel_spread)
    {
        add_to_layer(layer_of(pp.layered, piece), center, dist, radius);
        return key;
    }
    return key | (1u << bits);
}
