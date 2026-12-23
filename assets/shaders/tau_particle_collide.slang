// particles against the world's scene, for the emitters whose steps ask for it (ParticleSurfaces): a ray along a
// particle's way, one down to the surface it is on
module tau_particle_collide;

import tau_globals;
import tau_particle;
import tau_particle_sim;
import tau_trace;

#include "tau/rhi/shader_shared.h"

static const uint SURFACES = TAU_RAY_MASK_OPAQUE | TAU_RAY_MASK_TRANSPARENT;
// away from a surface slower than this (m/s): it stays on it
static const float REST_SPEED = 0.2f;
// in radii: how far past its way it looks, so what it nears at a slant is found before it is in it
static const float AHEAD = 4.0f;
// metres, the least a ray down to a surface starts above it
static const float LIFT = 0.005f;

// the first surface seen from its outside; one before `begin` counts only if it moved there
bool find_surface(float3 origin, float3 dir, float begin, float tmax, out TraceHit hit, out float3 moved)
{
    float tmin = 0.0f;
    moved = 0.0f;
    for (uint i = 0u; i < 2u; ++i)
    {
        if (!trace_closest(origin, dir, tmax, SURFACES, hit, tmin)) { return false; }
        moved = hit_moved(hit);
        if (hit_from_outside(hit) && (hit.t >= begin || any(moved != 0.0f))) { return true; }
        tmin = max(past_hit(hit.t), begin);
    }
    return false;
}

public struct ParticleOnSurfaces : IParticleMove
{
    public static void move(inout Particle p, ParticleSurfaces s, ParticleFrame f, float3 before, out ParticleHit hit)
    {
        if (s.on_hit == PARTICLE_PASS)
        {
            ParticleFree::move(p, s, f, before, hit);
            return;
        }
        // in the world until the end
        hit = particle_no_hit();
        ParticleEmitterData* e = f.emitter;
        const float3 origin = float3(e.to_world[0].w, e.to_world[1].w, e.to_world[2].w);
        const float radius = max(s.radius * p.scale, 1e-3f);
        // the world's, from where it was before its source moved on
        const float3 carry = particle_space_velocity(e, p.position);
        float3 x = mul(e.to_world, float4(p.position, 1.0f)) - carry * f.dt;
        float3 v = mul(e.to_world, float4(p.velocity, 0.0f)) + carry;
        // what the steps did to its speed, a second: none once a surface holds it
        float3 pull = mul(e.to_world, float4(p.velocity - before, 0.0f)) / f.dt;
        float3 normal = normalize(mul(e.to_world, float4(particle_surface_normal(p, f), 0.0f)));
        uint contact = particle_contact(p);
        uint hits = particle_hits(p);
        bool on = contact >= TAU_PARTICLE_CONTACT_RESTING;
        bool alive = true;
        // of the surface it touches: it is carried along
        float3 ride = 0.0f;
        float left = f.dt;

        // the surface it is on, its way, what is left of it after a hit
        for (uint i = on ? 0u : 1u; i < 3u; ++i)
        {
            const bool down = i == 0u;
            const float3 go = v - ride - pull * (0.5f * left);
            const float speed = length(go);
            const float way = down ? 0.0f : speed * left;
            if (!down && way < 1e-6f) { break; }
            const float3 dir = down ? -normal : go / speed;
            // where it flew in the last update: what is there now moved into it
            float back = contact == TAU_PARTICLE_CONTACT_FLYING ? way : 0.0f;
            float ahead = way + AHEAD * radius;
            if (down)
            {
                back = max(0.5f * radius, LIFT) + abs(dot(v, normal)) * f.dt;
                ahead = back + radius;
            }

            TraceHit seen;
            float3 moved;
            const float3 from = x - dir * back;
            const bool found = find_surface(from, dir, down ? 0.0f : back, back + ahead, seen, moved);
            float3 m = -dir;
            float touch = way;
            float3 surface = 0.0f;
            if (found)
            {
                m = hit_geo_normal(seen);
                if (dot(m, dir) > 0.0f) { m = -m; }
                touch = seen.t - back - radius / max(-dot(m, dir), 1.0f / AHEAD);
                surface = moved * e.inv_dt;
            }
            if (down)
            {
                contact = TAU_PARTICLE_CONTACT_NONE;
                if (!found) { continue; }
                x += surface * f.dt;
                pull = 0.0f;
            }
            else
            {
                // nothing, or it flees
                if (touch >= way || dot(v - surface, m) >= 0.0f)
                {
                    x += go * left;
                    if (contact < TAU_PARTICLE_CONTACT_RESTING)
                    {
                        contact = i == 1u ? TAU_PARTICLE_CONTACT_FLYING : TAU_PARTICLE_CONTACT_NONE;
                    }
                    break;
                }
                touch = max(touch, 0.0f);
                x += dir * touch;
                left -= touch / speed;
                // as fast as it was there
                v -= pull * left;
            }
            const float gap = dot(x - (from + dir * seen.t), m);
            if (down || gap < radius) { x += m * (radius - gap); }
            ride = surface;
            normal = m;

            const float into = -dot(v - surface, m);
            const ParticleHit one = { x, m, into, left };
            if (s.on_hit == PARTICLE_STICK)
            {
                if (!on)
                {
                    hits++;
                    if (into > hit.speed) { hit = one; }
                }
                v = surface;
                contact = TAU_PARTICLE_CONTACT_STUCK;
                break;
            }
            // it leaves it by itself
            if (into <= 0.0f)
            {
                contact = TAU_PARTICLE_CONTACT_NONE;
                v += pull * left;
                continue;
            }
            const float away = down ? 0.0f : s.bounce * into;
            const bool rests = away < REST_SPEED;
            const float3 along = v - surface + m * into;
            const float slide = length(along);
            const float hold = s.friction * into * (rests ? 1.0f : 1.0f + s.bounce);
            v = surface + along * (slide > hold ? 1.0f - hold / slide : 0.0f);
            if (rests) { pull = 0.0f; }
            else
            {
                v += m * away + pull * left;
            }
            contact = rests ? TAU_PARTICLE_CONTACT_RESTING : TAU_PARTICLE_CONTACT_NONE;
            if (!on || !rests)
            {
                hits++;
                if (into > hit.speed) { hit = one; }
                p.age += s.life_lost * p.lifetime;
                if (s.on_hit == PARTICLE_DIE)
                {
                    alive = false;
                    break;
                }
            }
            on = rests;
        }

        p.position = to_particles(e, x - origin);
        p.velocity = to_particles(e, v - particle_space_velocity(e, p.position));
        p.surface = pack_surface(hits, contact, normalize(to_particles(e, normal)));
        if (hit.speed > 0.0f)
        {
            hit.position = to_particles(e, hit.position - origin);
            hit.normal = normalize(to_particles(e, hit.normal));
        }
        if (!alive) { p.lifetime = 0.0f; }
    }
};
