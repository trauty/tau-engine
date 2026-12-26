// the world radiance cache (shader_shared.h TAU_GI_CACHE_*): a spatial hash with checksums, linear probing, cells
// growing with the distance to the nearest anchor (a view), shading claimed per entry and frame (the same claim
// whatever the order of requests); radiance x the world exposure
module tau_radiance_cache;

import tau_globals;
import tau_probes;
import tau_rgb9e5;
import tau_sampling;

#include "tau/rhi/shader_shared.h"

// the checksum of a swept entry: free, but keys may lie past it in its window
public static const uint CACHE_SWEPT = 1u;

public struct CacheKey
{
    // home slot
    public uint index;
    // above CACHE_SWEPT
    public uint checksum;
    public float cell_size;
};

// the distance the cells grow with: to the nearest anchor, x its scale (every reader and writer computes the same)
float anchor_distance(GiData* gi, float3 pos)
{
    float d = length(pos - gi.anchors[0].xyz) * gi.anchors[0].w;
    for (uint i = 1; i < min(gi.anchor_count, TAU_GI_ANCHORS); ++i)
    {
        d = min(d, length(pos - gi.anchors[i].xyz) * gi.anchors[i].w);
    }
    return d;
}

// the view region the anchor nearest pos is the view of (GiData.anchor_regions; 0: the main view's own): the view the
// GI at pos serves (a far side's probes and cache cells its region's pixels)
public uint anchor_region(GiData* gi, float3 pos)
{
    if (gi.anchor_regions == 0u) { return 0u; }
    uint nearest = 0u;
    float d = length(pos - gi.anchors[0].xyz) * gi.anchors[0].w;
    for (uint i = 1; i < min(gi.anchor_count, TAU_GI_ANCHORS); ++i)
    {
        const float di = length(pos - gi.anchors[i].xyz) * gi.anchors[i].w;
        if (di < d)
        {
            d = di;
            nearest = i;
        }
    }
    return (gi.anchor_regions >> (8u * nearest)) & 0xFFu;
}

public CacheKey cache_key(GiData* gi, float3 pos, float3 normal)
{
    const float dist = anchor_distance(gi, pos);
    const float level = floor(log2(1.0f + dist / TAU_GI_CACHE_LOD_DISTANCE));
    CacheKey k;
    k.cell_size = TAU_GI_CACHE_BASE_CELL * exp2(level);
    const int3 q = int3(floor(pos / k.cell_size));
    // the normal's face: its dominant axis and sign (an axis-aligned face keeps one key whatever the signs of its
    // zero components)
    const float3 a = abs(normal);
    const uint axis = a.x >= a.y && a.x >= a.z ? 0u : (a.y >= a.z ? 1u : 2u);
    const float along = axis == 0u ? normal.x : (axis == 1u ? normal.y : normal.z);
    const uint face = axis * 2u + (along < 0.0f ? 1u : 0u);
    const uint extra = uint(level) | (face << 8);

    const uint h1 = pcg_hash(uint(q.x) + pcg_hash(uint(q.y) + pcg_hash(uint(q.z) + pcg_hash(extra))));
    const uint h2 =
        hash_lowbias(uint(q.x) * 73856093u ^ uint(q.y) * 19349663u ^ uint(q.z) * 83492791u ^ extra * 2654435761u);
    k.index = h1 & (TAU_GI_CACHE_ENTRIES - 1u);
    k.checksum = max(h2, CACHE_SWEPT + 1u);
    return k;
}

// an entry's words: checksum, radiance, touched, shaded
public uint* cache_word(GiData* gi, uint slot, uint word) { return (uint*)gi.cache + slot * 4u + word; }

public uint cache_now(GiData* gi) { return gi.frame + 1u; }

public bool cache_expired(uint touched, uint now) { return now - touched > TAU_GI_CACHE_EVICT; }

// the key's slot, inserted if needed (its other words 0); ~0u: the window holds other keys only. Entries are only freed
// by the sweep before the frame's inserts: which keys live does not depend on the inserts' order
public uint cache_find_or_insert(GiData* gi, CacheKey k)
{
    // the key further along the window, past a swept entry
    for (uint i = 0; i < TAU_GI_CACHE_WINDOW; ++i)
    {
        const uint slot = (k.index + i) & (TAU_GI_CACHE_ENTRIES - 1u);
        const uint checksum = *cache_word(gi, slot, 0u);
        if (checksum == k.checksum) { return slot; }
        if (checksum == 0u) { break; }
    }
    for (uint i = 0; i < TAU_GI_CACHE_WINDOW; ++i)
    {
        const uint slot = (k.index + i) & (TAU_GI_CACHE_ENTRIES - 1u);
        uint prev = *cache_word(gi, slot, 0u);
        if (prev <= CACHE_SWEPT)
        {
            const uint free = prev;
            InterlockedCompareExchange(*cache_word(gi, slot, 0u), free, k.checksum, prev);
            if (prev == free) { return slot; }
        }
        // someone else inserted the same key meanwhile
        if (prev == k.checksum) { return slot; }
    }
    return ~0u;
}

// a hit into the cache (request `job`: this frame's traced probe << TAU_GI_JOB_RAY_BITS | ray); an entry due for
// shading is claimed: the highest claim wins whatever order the requests arrive in, and the entry's first claim lists
// it for the budget (gi_cache.slang cs_gi_cache_rank .. _accept)
public void cache_insert_and_request(GiData* gi, float3 pos, float3 normal, uint job)
{
    uint* counters = (uint*)gi.counters;
    const CacheKey k = cache_key(gi, pos, normal);
    const uint slot = cache_find_or_insert(gi, k);
    if (slot == ~0u)
    {
        InterlockedAdd(counters[TAU_GI_COUNTER_DROPPED], 1u);
        return;
    }
    const uint now = cache_now(gi);
    if (*cache_word(gi, slot, 2u) != now)
    {
        uint touched;
        InterlockedExchange(*cache_word(gi, slot, 2u), now, touched);
        // the sweep frees it some frames after its time, by its slot: until then it starts over just as well
        if (touched != now && cache_expired(touched, now)) { *cache_word(gi, slot, 3u) = 0u; }
    }

    const uint shaded = *cache_word(gi, slot, 3u);
    // shaded lately, and no region holding it changed since
    if (shaded != 0u && now - shaded <= TAU_GI_CACHE_REUSE &&
        (gi.region_count == 0u || !region_changed_after(gi, pos, shaded)))
    {
        return;
    }
    const bool region = gi.region_count > 0u && region_weight(gi, pos, 0.0f) > 0.0f;
    const uint claim = (region ? TAU_GI_CLAIM_REGION : 0u) |
                       ((pcg_hash(job + pcg_hash(gi.frame)) >> 24) << TAU_GI_CLAIM_RANK_SHIFT) | (job + 1u);
    uint prev;
    InterlockedMax(((uint*)gi.claims)[slot], claim, prev);
    if (prev != 0u) { return; }
    uint n;
    InterlockedAdd(counters[TAU_GI_COUNTER_REQUESTS], 1u, n);
    ((uint*)gi.requests)[n] = slot;
    // the rank and accept passes' dispatch, the ranking's predicate
    if (n % TAU_GI_CACHE_GROUP == 0u) { InterlockedAdd(counters[TAU_GI_COUNTER_REQUEST_ARGS], 1u); }
    if (n == gi.cache_budget) { counters[TAU_GI_COUNTER_OVER] = 1u; }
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

// the entry at pos without inserting, valid once shaded
public bool cache_lookup(GiData* gi, float3 pos, float3 normal, out float3 radiance)
{
    radiance = 0.0f;
    const CacheKey k = cache_key(gi, pos, normal);
    for (uint i = 0; i < TAU_GI_CACHE_WINDOW; ++i)
    {
        const uint4 e = ((uint4*)gi.cache)[(k.index + i) & (TAU_GI_CACHE_ENTRIES - 1u)];
        if (e.x == k.checksum)
        {
            if (e.w == 0u || cache_expired(e.z, cache_now(gi))) { return false; }
            radiance = unpack_rgb9e5(e.y);
            return true;
        }
        if (e.x == 0u) { return false; }
    }
    return false;
}
