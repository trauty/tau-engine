// the particles' simulation and their look in a view (render/particles.h), a kernel per [ParticleClass] over groups of up
// to TAU_PARTICLE_BLOCK slots:
//   cs_particle_update  the living move and age, this frame's are born (aged to where in the frame they were)
//   cs_particle_look    look() into a sprite per slot of a group, the ones seen counted by range, the layers' extents;
//                       (key, sprite) for the sort
//   cs_particle_args    what sorts, lights and draws the ones seen
import tau_particle_classes;
import tau_particle_layers;
import tau_particle_sim;

#include "tau/rhi/shader_shared.h"

ParticleParams* params() { return (ParticleParams*)pc.object_buffer; }

[shader("compute")]
[numthreads(TAU_PARTICLE_BLOCK, 1, 1)]
void cs_particle_update<C : IParticleClass>(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{ particle_update<C>(gid, lane); }

[shader("compute")]
[numthreads(TAU_PARTICLE_BLOCK, 1, 1)]
void cs_particle_look<C : IParticleClass>(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{ particle_look_group<C>(gid, lane); }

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
