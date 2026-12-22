// a stable radix sort of (key, value) pairs, TAU_SORT_BITS a pass (render/particles.cpp): equal keys keep their order, so
// equal input gives equal output. The first pass leaves the elements with the key `skip` out, the later ones run over
// what is left
//   cs_sort_count    the digits of each tile
//   cs_sort_scan     the counts, digit major, summed within blocks of TAU_SORT_SCAN; the blocks' totals
//   cs_sort_sums     the totals summed (one group)
//   cs_sort_scatter  each element to its place: its digit's start in its tile plus its rank there
import tau_globals;

#include "tau/rhi/shader_shared.h"

static const uint LANES = 256u;
static const uint PER_LANE = TAU_SORT_TILE / LANES;

SortParams* params() { return (SortParams*)pc.object_buffer; }

struct SortSize
{
    uint count;
    uint tiles;
    // of TAU_SORT_SCAN counts
    uint blocks;
};

SortSize size_of(SortParams* p)
{
    SortSize s;
    s.count = p.live != 0u ? *(uint*)p.live : p.count;
    s.tiles = (s.count + TAU_SORT_TILE - 1u) / TAU_SORT_TILE;
    s.blocks = (s.tiles * TAU_SORT_DIGITS + TAU_SORT_SCAN - 1u) / TAU_SORT_SCAN;
    return s;
}


groupshared uint counts[TAU_SORT_DIGITS];

[shader("compute")]
[numthreads(LANES, 1, 1)]
void cs_sort_count(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    SortParams* p = params();
    const SortSize size = size_of(p);
    if (lane < TAU_SORT_DIGITS) { counts[lane] = 0u; }
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 0; k < PER_LANE; ++k)
    {
        const uint i = gid.x * TAU_SORT_TILE + k * LANES + lane;
        const uint key = i < size.count ? ((uint2*)p.src)[i].x : p.skip;
        if (key != p.skip) { InterlockedAdd(counts[(key >> p.shift) & (TAU_SORT_DIGITS - 1u)], 1u); }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < TAU_SORT_DIGITS) { ((uint*)p.counts)[lane * size.tiles + gid.x] = counts[lane]; }
}

groupshared uint sums[TAU_SORT_SCAN];

// sums[] to its exclusive prefix sums; its total
uint scan_group(uint lane)
{
    uint own = sums[lane];
    for (uint step = 1u; step < TAU_SORT_SCAN; step <<= 1u)
    {
        GroupMemoryBarrierWithGroupSync();
        const uint before = lane >= step ? sums[lane - step] : 0u;
        GroupMemoryBarrierWithGroupSync();
        own += before;
        sums[lane] = own;
    }
    GroupMemoryBarrierWithGroupSync();
    return sums[TAU_SORT_SCAN - 1u];
}

[shader("compute")]
[numthreads(TAU_SORT_SCAN, 1, 1)]
void cs_sort_scan(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    SortParams* p = params();
    const uint used = size_of(p).tiles * TAU_SORT_DIGITS;
    const uint i = gid.x * TAU_SORT_SCAN + lane;
    const uint own = i < used ? ((uint*)p.counts)[i] : 0u;
    sums[lane] = own;
    const uint total = scan_group(lane);
    if (i < used) { ((uint*)p.counts)[i] = sums[lane] - own; }
    if (lane == 0u) { ((uint*)p.sums)[gid.x] = total; }
}

[shader("compute")]
[numthreads(TAU_SORT_SCAN, 1, 1)]
void cs_sort_sums(uint lane: SV_GroupIndex)
{
    SortParams* p = params();
    const uint blocks = size_of(p).blocks;
    const uint own = lane < blocks ? ((uint*)p.sums)[lane] : 0u;
    sums[lane] = own;
    scan_group(lane);
    if (lane < blocks) { ((uint*)p.sums)[lane] = sums[lane] - own; }
}

static const uint WORDS = TAU_SORT_TILE / 32u;
// per digit a bit for each element of the tile that has it
groupshared uint masks[TAU_SORT_DIGITS * WORDS];

[shader("compute")]
[numthreads(LANES, 1, 1)]
void cs_sort_scatter(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)
{
    SortParams* p = params();
    const SortSize size = size_of(p);
    for (uint m = lane; m < TAU_SORT_DIGITS * WORDS; m += LANES) { masks[m] = 0u; }
    GroupMemoryBarrierWithGroupSync();

    uint2 element[PER_LANE];
    for (uint k = 0; k < PER_LANE; ++k)
    {
        const uint local = k * LANES + lane;
        const uint i = gid.x * TAU_SORT_TILE + local;
        element[k] = i < size.count ? ((uint2*)p.src)[i] : uint2(p.skip, 0u);
        if (element[k].x == p.skip) { continue; }
        const uint digit = (element[k].x >> p.shift) & (TAU_SORT_DIGITS - 1u);
        InterlockedOr(masks[digit * WORDS + local / 32u], 1u << (local % 32u));
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint k = 0; k < PER_LANE; ++k)
    {
        const uint local = k * LANES + lane;
        if (element[k].x == p.skip) { continue; }
        const uint digit = (element[k].x >> p.shift) & (TAU_SORT_DIGITS - 1u);
        uint rank = countbits(masks[digit * WORDS + local / 32u] & ((1u << (local % 32u)) - 1u));
        for (uint w = 0; w < local / 32u; ++w) { rank += countbits(masks[digit * WORDS + w]); }
        const uint c = digit * size.tiles + gid.x;
        ((uint2*)p.dst)[((uint*)p.sums)[c / TAU_SORT_SCAN] + ((uint*)p.counts)[c] + rank] = element[k];
    }
}
