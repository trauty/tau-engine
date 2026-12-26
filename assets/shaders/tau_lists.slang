// lists a pass fills for an indirect dispatch: heads (groups x, y, z, count) at the buffer's start, filled with
// (0, 1, 1, 0) before (graph::clear_lists), then the entries; a row of groups is at most LIST_ROW wide,
// the least limit a device may have
module tau_lists;

#include "tau/rhi/shader_shared.h"

static const uint LIST_ROW = 65535u;

// room for n more entries, per_group of them a group; where they start
public uint list_grow(uint* lists, uint list, uint n, uint per_group)
{
    uint* head = lists + list * TAU_LIST_HEAD;
    uint at;
    InterlockedAdd(head[3], n, at);
    const uint groups = (at + n + per_group - 1u) / per_group;
    InterlockedMax(head[0], min(groups, LIST_ROW));
    if (groups > LIST_ROW) { InterlockedMax(head[1], (groups + LIST_ROW - 1u) / LIST_ROW); }
    return at;
}

public uint list_count(uint* lists, uint list) { return lists[list * TAU_LIST_HEAD + 3u]; }

// a group's place in the dispatch
public uint list_group(uint2 gid) { return gid.y * LIST_ROW + gid.x; }

public uint pack_px(uint2 px) { return px.x | px.y << 16u; }
public uint2 unpack_px(uint v) { return uint2(v & 0xFFFFu, v >> 16u); }
