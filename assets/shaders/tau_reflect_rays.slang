// what the reflections' kernels (reflect_trace.slang, reflect_gather.slang, reflect_resolve.slang) share: which pixel a
// ray leaves from, the lists of what there is to do, the lobe and how a ray holds it
module tau_reflect_rays;

import tau_globals;
import tau_lists;
import tau_noise;

#include "tau/rhi/shader_shared.h"

// the pixel of block q tracing this frame: it cycles through the block in an ordered-dither order (consecutive frames
// far apart), shifted per block, so every pixel gets its own ray once per scale^2 frames (a curved mirror changes
// faster than one fixed ray per block can follow)
public int2 ray_pixel(ReflectParams p, uint2 q)
{
    const uint frame = globals.noise_frame + globals.noise_offset;
    const uint i = (frame + pcg_hash(q.x + pcg_hash(q.y))) % (p.scale * p.scale);
    uint x = 0u, y = 0u;
    for (uint b = 0u; (1u << (2u * b)) < p.scale * p.scale; ++b)
    {
        const uint d = (i >> (2u * b)) & 3u;
        x = (x << 1u) | ((d ^ (d >> 1u)) & 1u);
        y = (y << 1u) | (d & 1u);
    }
    return int2(min(q * p.scale + uint2(x, y), globals.render_size - 1u));
}

// ReflectParams.lists: the blocks with a ray, the gather's groups with one in them (behind them a word per group:
// listed), the tiles of 8 x 8 pixels the resolve works on, the groups of blocks full of rays: those go as they are, not
// block by block
public static const uint LIST_RAYS = 0u;
public static const uint LIST_GATHER = 1u;
public static const uint LIST_TILES = 2u;
public static const uint LIST_DENSE = 3u;
public static const uint LIST_HEAD = 4u * TAU_LIST_HEAD;

public uint2 ray_grid(ReflectParams p) { return (globals.render_size + p.scale - 1u) / p.scale; }
// its groups lie elsewhere every frame, else their edges would show: one more on both axes
public uint2 gather_grid(ReflectParams p) { return (ray_grid(p) + 2u * TAU_REFL_GROUP - 1u) / TAU_REFL_GROUP; }
public uint2 gather_shift() { return r2(noise_index(NOISE_HIT_GATHER)) >> 29u; }

public uint list_base(ReflectParams p, uint list)
{
    const uint2 rays = ray_grid(p);
    const uint2 groups = gather_grid(p);
    const uint gather = LIST_HEAD + rays.x * rays.y;
    const uint2 tiles = (globals.render_size + TAU_REFL_GROUP - 1u) / TAU_REFL_GROUP;
    const uint tile = gather + 2u * groups.x * groups.y;
    return list == LIST_RAYS     ? LIST_HEAD
           : list == LIST_GATHER ? gather
           : list == LIST_TILES  ? tile
                                 : tile + tiles.x * tiles.y;
}

// the entry of a list for a thread (rays) or a group; false: past its end
public bool list_entry(ReflectParams p, uint list, uint at, out uint2 entry)
{
    uint* lists = (uint*)p.lists;
    entry = 0u;
    if (at >= list_count(lists, list)) { return false; }
    entry = unpack_px(lists[list_base(p, list) + at]);
    return true;
}

// ray_b's distance where no ray was traced
public static const float NO_RAY = -2.0f;

// the block of a thread that works on a ray, from the list PushConstants.custom_data names (LIST_RAYS, LIST_DENSE);
// false: none
public bool ray_entry(ReflectParams p, uint2 gid, uint thread, out uint2 q)
{
    if (pc.custom_data == LIST_RAYS) { return list_entry(p, LIST_RAYS, list_group(gid) * 64u + thread, q); }
    if (!list_entry(p, LIST_DENSE, list_group(gid), q)) { return false; }
    q = q * TAU_REFL_GROUP + uint2(thread % TAU_REFL_GROUP, thread / TAU_REFL_GROUP);
    return all(q < ray_grid(p));
}

public float lobe_alpha(float roughness)
{
    const float r = max(roughness, TAU_REFL_ALPHA_MIN);
    return r * r;
}

// a lobe's roughness as ray_a holds it: 7 bits, up to 0.508
public static const float RAY_ROUGHNESS_STEPS = 250.0f;

// its alpha, from ray_a's
public float ray_alpha(float a)
{
    const float roughness = float(uint(a + 0.5f) >> 4u) / RAY_ROUGHNESS_STEPS;
    return roughness * roughness;
}
