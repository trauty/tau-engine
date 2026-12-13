// a depth atlas's (min, max) cells (the shadow filters' exact early-out), rebuilt for what was rendered this frame:
// the directional light's quadrants (dir_light_shadows.cpp) or a list of the local atlas's blocks (light_shadows.cpp)
import tau_globals;

#include "tau/rhi/shader_shared.h"

groupshared float2 gs_minmax[16 * 16];

// one TAU_SHADOW_MINMAX_TILE^2 block per group, 4x4 texels per thread, then each level's cells from the finer ones
[shader("compute")]
[numthreads(16, 16, 1)]
void cs_shadow_minmax(uint3 gid: SV_GroupID, uint3 gtid: SV_GroupThreadID, uint gi: SV_GroupIndex)
{
    const ShadowMinMaxParams p = getBufferAs<ShadowMinMaxParams>(pc.object_buffer)[0];
    uint2 block = gid.xy;
    if (p.blocks != 0u)
    {
        const uint b = ((uint*)p.blocks)[gid.x];
        block = uint2(b & 0xFFFFu, b >> 16);
    }
    else
    {
        // the quadrants the fit did not render keep theirs
        const uint half_tiles = p.atlas_res / (2u * TAU_SHADOW_MINMAX_TILE);
        const uint quadrant = (gid.x >= half_tiles ? 1u : 0u) + (gid.y >= half_tiles ? 2u : 0u);
        if (p.all == 0u && ((DirLightCascades*)p.cascades).renders[quadrant] == 0u) { return; }
    }

    Texture2D atlas = getTexture(p.atlas);
    SamplerState smp = getSampler(SAMPLER_LINEAR_CLAMP);
    const uint2 t0 = block * TAU_SHADOW_MINMAX_TILE + gtid.xy * 4u;
    const float inv = 1.0f / float(p.atlas_res);
    float lo = 1.0f;
    float hi = 0.0f;
    for (uint j = 0; j < 2; j++)
    {
        for (uint i = 0; i < 2; i++)
        {
            // the gather at the shared corner of texels (2i, 2j) .. (2i + 1, 2j + 1)
            const float4 d = atlas.GatherRed(smp, float2(t0 + uint2(2u * i + 1u, 2u * j + 1u)) * inv);
            lo = min(lo, min(min(d.x, d.y), min(d.z, d.w)));
            hi = max(hi, max(max(d.x, d.y), max(d.z, d.w)));
        }
    }
    gs_minmax[gi] = float2(lo, hi);
    GroupMemoryBarrierWithGroupSync();

    // level l: a cell spans 2 << l threads; its corner thread merges the 2x2 cells of the level before
    for (uint l = 0; l < p.levels; l++)
    {
        const uint step = 1u << l;
        if (all((gtid.xy & (2u * step - 1u)) == 0u))
        {
            const float2 a = gs_minmax[gi];
            const float2 b = gs_minmax[gi + step];
            const float2 c = gs_minmax[gi + step * 16u];
            const float2 d = gs_minmax[gi + step * 17u];
            const float2 m = float2(min(min(a.x, b.x), min(c.x, d.x)), max(max(a.y, b.y), max(c.y, d.y)));
            gs_minmax[gi] = m;
            if (l >= p.first_level)
            {
                const uint2 cell =
                    block * (TAU_SHADOW_MINMAX_TILE / (TAU_SHADOW_MINMAX_BASE_CELL << l)) + gtid.xy / (2u * step);
                getStorageImage(p.out[l - p.first_level])[cell] = float4(m, 0.0f, 0.0f);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
