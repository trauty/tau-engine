// the particles' simulation and their look in a view (render/particles.h), a kernel per [ParticleClass] over groups of up
// to TAU_PARTICLE_BLOCK slots:
//   cs_particle_update  the living move and age, this frame's are born (aged to where in the frame they were)
//   cs_particle_look    look() into a sprite per slot of a group, the ones seen counted by range, the layers' extents;
//                       (key, sprite) for the sort
//   cs_particle_args    what sorts, lights and draws the ones seen
import tau_gbuffer;
import tau_math;
import tau_particle_classes;
import tau_particle_layers;
import tau_rgb9e5;

#include "tau/rhi/shader_shared.h"

ParticleParams* params() { return (ParticleParams*)pc.object_buffer; }

bool lane_used(ParticleGroup g, uint lane)
{
    const uint mask = (1u << TAU_PARTICLE_LANE_BITS) - 1u;
    return lane >= (g.lanes & mask) && lane < ((g.lanes >> TAU_PARTICLE_LANE_BITS) & mask);
}

ParticleFrame particle_frame(ParticleEmitterData* e, float dt)
{
    ParticleFrame f;
    f.dt = dt;
    f.time = params().time;
    f.down = e.down;
    return f;
}

// born in the source's frame, carried to the particles' space
Particle born<C : IParticleClass>(C cls, ParticleSpawn* s, uint slot)
{
    const uint k = (slot + s.capacity - s.slot) % s.capacity;
    const uint seed = pcg_hash(s.seed + pcg_hash(s.index + k));
    ParticleRandom random = ParticleRandom(seed);
    Particle p;
    p.position = 0.0f;
    p.age = s.age - s.age_step * float(k);
    p.velocity = 0.0f;
    p.lifetime = s.lifetime * (1.0f - s.lifetime_random * random.next());
    p.scale = 1.0f;
    p.rotation = 0.0f;
    p.custom = 0.0f;
    p.seed = pcg_hash(seed ^ 0xA511E9B3u);
    const float lifetime = p.lifetime;
    cls.spawn(p, random);
    p.lifetime = min(p.lifetime, lifetime);
    // where the source was then
    p.position = mul(s.to_space, float4(p.position, 1.0f)) - s.velocity * p.age;
    p.velocity = mul(s.to_space, float4(p.velocity, 0.0f));
    p.scale *= s.scale;
    return p;
}

[shader("compute")]
[numthreads(TAU_PARTICLE_BLOCK, 1, 1)]
void cs_particle_update<C : IParticleClass>(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    const ParticleGroup g = ((ParticleGroup*)params().groups)[pc.custom_data + gid.x];
    if (!lane_used(g, lane)) { return; }
    ParticleEmitterData* e = (ParticleEmitterData*)params().emitters + g.emitter;
    const uint slot = g.first + lane;
    Particle* at = (Particle*)e.slots + slot;
    const C cls = load_particle_class<C>(e.params);

    Particle p;
    float dt = params().dt;
    if (g.spawn != TAU_PARTICLE_SPAWN_NONE)
    {
        p = born(cls, (ParticleSpawn*)params().spawns + g.spawn, slot);
        dt = p.age;
        p.age = 0.0f;
    }
    else
    {
        p = *at;
        if (!(p.age < p.lifetime)) { return; }
    }
    if (dt > 0.0f)
    {
        cls.update(p, particle_frame(e, dt));
        p.position += p.velocity * dt;
        p.age += dt;
    }
    // a value that ran away ends it
    if (!all(isfinite(p.position)) || !all(isfinite(p.velocity))) { p.lifetime = 0.0f; }
    *at = p;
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

[shader("compute")]
[numthreads(TAU_PARTICLE_BLOCK, 1, 1)]
void cs_particle_look<C : IParticleClass>(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    group_ranges[lane] = 0u;
    if (lane < TAU_PARTICLE_LAYERS * TAU_PARTICLE_LAYER_WORDS) { group_layers[lane] = 0u; }
    GroupMemoryBarrierWithGroupSync();

    ParticleParams* pp = params();
    const uint group = pc.custom_data + gid.x;
    const uint index = group * TAU_PARTICLE_BLOCK + lane;
    const uint key = look_at<C>(pp, ((ParticleGroup*)pp.groups)[group], lane, index);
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
uint look_at<C : IParticleClass>(ParticleParams* pp, ParticleGroup g, uint lane, uint index)
{
    if (!lane_used(g, lane)) { return TAU_PARTICLE_KEY_NONE; }
    ParticleEmitterData* e = (ParticleEmitterData*)pp.emitters + g.emitter;
    const Particle p = ((Particle*)e.slots)[g.first + lane];
    if (!(p.age < p.lifetime)) { return TAU_PARTICLE_KEY_NONE; }

    ParticleLook l = load_particle_class<C>(e.params).look(p, particle_frame(e, 0.0f));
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

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_particle_args()
{
    ParticleParams* p = params();
    ParticleCounters* c = (ParticleCounters*)p.counters;
    uint visible = 0u;
    for (uint i = 0; i < 2u * (p.surface_count + 1u); ++i)
    {
        c.draws[4u * i] = c.pieces[i] * 6u;
        c.draws[4u * i + 1u] = 1u;
        c.draws[4u * i + 2u] = visible * 6u;
        c.draws[4u * i + 3u] = 0u;
        visible += c.pieces[i];
    }
    c.visible = visible;
    for (uint k = 0; k <= p.surface_count; ++k)
    {
        if (!has_layer(p.layered, k)) { continue; }
        const uint at = 4u * layer_of(p.layered, k);
        c.front[at] = c.pieces[2u * k + 1u] > 0u ? c.draws[8u * k] : 0u;
        c.front[at + 1u] = 1u;
        c.front[at + 2u] = c.draws[8u * k + 2u];
        c.front[at + 3u] = 0u;
        c.over[at] = c.pieces[2u * k] > 0u ? 6u : 0u;
        c.over[at + 1u] = 1u;
        c.over[at + 2u] = 0u;
        c.over[at + 3u] = 0u;
    }
    const uint tiles = (visible + TAU_SORT_TILE - 1u) / TAU_SORT_TILE;
    c.light_groups = { (visible + TAU_PARTICLE_BLOCK - 1u) / TAU_PARTICLE_BLOCK, 1u, 1u };
    c.sort_tiles = { tiles, 1u, 1u };
    c.sort_blocks = { (tiles * TAU_SORT_DIGITS + TAU_SORT_SCAN - 1u) / TAU_SORT_SCAN, 1u, 1u };
}
