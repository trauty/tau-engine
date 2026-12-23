// what sorts, lights and draws the sprites seen, after the emitters' own kernels looked (render/particles.h)
import tau_particle_layers;
import tau_globals;

#include "tau/rhi/shader_shared.h"

ParticleParams* params() { return (ParticleParams*)pc.object_buffer; }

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