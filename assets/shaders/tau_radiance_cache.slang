// the world radiance cache (shader_shared.h TAU_GI_CACHE_*): a spatial hash with checksums, linear probing, cells
// growing with the distance to the main view, shading claimed per entry and frame; radiance x the world exposure
module tau_radiance_cache;

import tau_globals;
import tau_probes;
import tau_rgb9e5;
import tau_sampling;

#include "tau/rhi/shader_shared.h"

public struct CacheKey
{
    // home slot
    public uint index;
    // never 0
    public uint checksum;
    public float cell_size;
};

// the checksum's hash, independent of the slot's (lowbias32)
uint hash_lowbias(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

public CacheKey cache_key(GiData* gi, float3 pos, float3 normal)
{
    const float dist = length(pos - gi.center);
    const float level = floor(log2(1.0f + dist / TAU_GI_CACHE_LOD_DISTANCE));
    CacheKey k;
    k.cell_size = TAU_GI_CACHE_BASE_CELL * exp2(level);
    const int3 q = int3(floor(pos / k.cell_size));
    const uint octant = (normal.x >= 0.0f ? 1u : 0u) | (normal.y >= 0.0f ? 2u : 0u) | (normal.z >= 0.0f ? 4u : 0u);
    const uint extra = uint(level) | (octant << 8);

    const uint h1 = pcg_hash(uint(q.x) + pcg_hash(uint(q.y) + pcg_hash(uint(q.z) + pcg_hash(extra))));
    const uint h2 =
        hash_lowbias(uint(q.x) * 73856093u ^ uint(q.y) * 19349663u ^ uint(q.z) * 83492791u ^ extra * 2654435761u);
    k.index = h1 & (TAU_GI_CACHE_ENTRIES - 1u);
    k.checksum = max(h2, 1u);
    return k;
}

// an entry's words: checksum, radiance, touched, shaded
uint* cache_word(GiData* gi, uint slot, uint word) { return (uint*)gi.cache + slot * 4u + word; }

public uint cache_now(GiData* gi) { return gi.frame + 1u; }

// the key's slot, inserted if needed; ~0u: the window holds other live entries only
public uint cache_find_or_insert(GiData* gi, CacheKey k)
{
    // the key further along the window: a stale slot before it is not taken over (a second copy, its history lost)
    for (uint i = 0; i < TAU_GI_CACHE_WINDOW; ++i)
    {
        const uint slot = (k.index + i) & (TAU_GI_CACHE_ENTRIES - 1u);
        const uint checksum = *cache_word(gi, slot, 0u);
        if (checksum == k.checksum) { return slot; }
        if (checksum == 0u) { break; }
    }
    const uint now = cache_now(gi);
    for (uint i = 0; i < TAU_GI_CACHE_WINDOW; ++i)
    {
        const uint slot = (k.index + i) & (TAU_GI_CACHE_ENTRIES - 1u);
        uint prev;
        InterlockedCompareExchange(*cache_word(gi, slot, 0u), 0u, k.checksum, prev);
        if (prev == 0u || prev == k.checksum) { return slot; }
        // a stale entry (untouched for EVICT frames) is taken over
        const uint touched = *cache_word(gi, slot, 2u);
        if (now - touched > TAU_GI_CACHE_EVICT)
        {
            uint seen;
            InterlockedCompareExchange(*cache_word(gi, slot, 0u), prev, k.checksum, seen);
            // won it: the entry starts from scratch
            if (seen == prev)
            {
                *cache_word(gi, slot, 1u) = 0u;
                *cache_word(gi, slot, 3u) = 0u;
                return slot;
            }
            // someone else inserted the same key meanwhile
            if (seen == k.checksum) { return slot; }
        }
    }
    return ~0u;
}

// a hit into the cache; an entry due for shading is claimed and queued as job `job` in bin `bin`
public void cache_insert_and_request(GiData* gi, float3 pos, float3 normal, uint job, uint bin)
{
    const CacheKey k = cache_key(gi, pos, normal);
    const uint slot = cache_find_or_insert(gi, k);
    if (slot == ~0u) { return; }
    const uint now = cache_now(gi);
    *cache_word(gi, slot, 2u) = now;

    const uint shaded = *cache_word(gi, slot, 3u);
    // shaded lately, and no region holding it changed since
    if (shaded != 0u && now - shaded <= TAU_GI_CACHE_REUSE &&
        (gi.region_count == 0u || !region_changed_after(gi, pos, shaded)))
    {
        return;
    }
    uint* counters = (uint*)gi.counters;
    // cheap early-out, the atomic below decides
    if (counters[0] >= gi.cache_budget) { return; }
    uint prev;
    InterlockedCompareExchange(*cache_word(gi, slot, 3u), shaded, now, prev);
    // claimed by another hit this frame
    if (prev != shaded) { return; }
    uint n;
    InterlockedAdd(counters[0], 1u, n);
    const uint age = shaded == 0u ? 0u : min(now - shaded, TAU_GI_JOB_AGE_MAX);
    if (n < gi.cache_budget)
    {
        ((uint2*)gi.jobs)[n] =
            uint2(slot, job | (age << TAU_GI_JOB_AGE_SHIFT) | (shaded == 0u ? TAU_GI_JOB_FIRST : 0u));
        uint k_bin;
        InterlockedAdd(counters[TAU_GI_BIN_FIRST + bin * TAU_GI_BIN_WORDS + 3u], 1u, k_bin);
        ((uint*)gi.job_bin)[n] = (bin << 24) | k_bin;
    }
    else
    {
        // over budget: unclaimed, tried again (and never read as shaded)
        *cache_word(gi, slot, 3u) = shaded;
    }
}

// the entry at pos without inserting, valid once shaded; slot ~0u on a miss
public bool cache_lookup(GiData* gi, float3 pos, float3 normal, out float3 radiance, out uint slot)
{
    radiance = 0.0f;
    slot = ~0u;
    const CacheKey k = cache_key(gi, pos, normal);
    for (uint i = 0; i < TAU_GI_CACHE_WINDOW; ++i)
    {
        const uint s = (k.index + i) & (TAU_GI_CACHE_ENTRIES - 1u);
        const uint4 e = ((uint4*)gi.cache)[s];
        if (e.x == k.checksum)
        {
            if (e.w == 0u) { return false; }
            radiance = unpack_rgb9e5(e.y);
            slot = s;
            return true;
        }
        if (e.x == 0u) { return false; }
    }
    return false;
}
