// the local lights (point, spot, rect, tube; emissive decals as rects): their records, their falloff and the light
// grid's lists. Raw radiance, the callers apply the exposure
module tau_lights;

import tau_globals;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

public bool light_is_area(Light light) { return (light.flags & TAU_LIGHT_AREA) != 0u; }
public bool light_is_spot(Light light) { return (light.flags & TAU_LIGHT_SPOT) != 0u; }

// an area light's emitting area (m^2), held in spot_scale
public float light_area(Light light) { return light.spot_scale; }

// no emitting sphere overlapping a surface: a light's radius held below its clearance (none to read for a point)
public float capped_light_radius(LightRefs r, uint id, float radius)
{ return radius > 0.0f ? min(radius, 0.9f * ((float*)r.clearance)[id]) : 0.0f; }

// the falloff's range window without the 1 / d^2
public float range_window(float d2, float range)
{
    const float r4 = (d2 * d2) / (range * range * range * range);
    const float w = saturate(1.0 - r4);
    return w * w;
}

// the unit direction and distance from pos to a light's centre; returns the squared distance
public float light_towards(Light light, float3 pos, out float3 l, out float dist)
{
    float3 to = light.position - pos;
    float d2 = dot(to, to);
    dist = sqrt(d2);
    l = to / max(dist, 1e-4);
    return d2;
}

// unshadowed radiance arriving from one point/spot light, l and dist returned for the shadow ray
public float3 local_light_incident(Light light, float3 pos, out float3 l, out float dist)
{
    const float d2 = light_towards(light, pos, l, dist);
    if (dist >= light.range) { return 0.0; }
    float atten = range_window(d2, light.range) / max(d2, 0.01);
    if ((light.flags & TAU_LIGHT_SPOT) != 0)
    {
        float s = saturate(dot(-l, light.direction) * light.spot_scale + light.spot_offset);
        atten *= s * s;
    }
    return light.color * atten;
}

// in a medium (the froxels, particles): local_light_incident with an area light's far field (its projected area seen
// from pos over d^2, the distance held at the light's size)
public float3 local_light_incident_medium(Light light, float3 pos, out float3 l, out float dist)
{
    if ((light.flags & TAU_LIGHT_AREA) == 0u) { return local_light_incident(light, pos, l, dist); }
    const float3 to = light.position - pos;
    const float d2 = dot(to, to);
    dist = sqrt(d2);
    l = to / max(dist, 1e-4f);
    if (dist >= light.range) { return 0.0f; }
    const float r4 = (d2 * d2) / (light.range * light.range * light.range * light.range);
    const float window = saturate(1.0f - r4);
    const float c = dot(light.direction, l);
    const float cosf = (light.flags & TAU_LIGHT_RECT) != 0u ? -c : sqrt(max(1.0f - c * c, 0.0f));
    if (cosf <= 0.0f) { return 0.0f; }
    return light.color * (window * window * cosf / max(d2, max(light_area(light) * (1.0f / PI), 0.01f)));
}

public uint light_grid_cell(LightRefs r, float3 pos)
{ return world_grid_cell(pos, r.center, TAU_LIGHT_GRID_BASE_CELL, TAU_LIGHT_GRID_CELL_WORDS); }

// the lights the grid lists at pos, overflow: more touch its cell (debug view)
public uint light_grid_listed(LightRefs r, float3 pos, out bool overflow)
{
    const uint cell = r.count == 0u ? ~0u : light_grid_cell(r, pos);
    overflow = world_grid_overflow((uint*)r.grid, cell);
    return world_grid_count((uint*)r.grid, cell);
}

// a point's lights: the grid's list, its point / spot lights at k < count and its area lights up to listed (listed
// last). every: every slot instead, both kinds mixed (is_area tells them apart; light_cell_walk)
public struct LightCell
{
    public uint* grid;
    public uint cell;
    public uint listed;
    public uint count;
    public bool every;

    public uint id(uint k) { return every ? k : world_grid_id(grid, cell, k); }
    public bool is_area(uint k, Light light) { return every ? light_is_area(light) : k >= count; }
};

public LightCell light_cell(LightRefs r, float3 pos)
{
    LightCell c = light_cell_all_kinds(r, pos);
    c.count = c.listed - min(world_grid_extra(c.grid, c.cell), c.listed);
    return c;
}

// light_cell without the point / area split (count = listed): the media's loops take both kinds alike
public LightCell light_cell_all_kinds(LightRefs r, float3 pos)
{
    LightCell c;
    c.grid = (uint*)r.grid;
    c.every = false;
    c.cell = light_grid_cell(r, pos);
    c.listed = world_grid_count(c.grid, c.cell);
    c.count = c.listed;
    return c;
}

// the path tracer's: none unless on, every slot where the cell overflows (its list keeps only the most important)
public LightCell light_cell_walk(LightRefs r, float3 pos, bool on)
{
    LightCell c;
    c.grid = (uint*)r.grid;
    c.cell = !on ? ~0u : light_grid_cell(r, pos);
    c.every = world_grid_overflow(c.grid, c.cell);
    c.listed = !on ? 0u : c.every ? r.count : world_grid_count(c.grid, c.cell);
    c.count = c.every ? c.listed : c.listed - min(world_grid_extra(c.grid, c.cell), c.listed);
    return c;
}

// a pixel's lights among its cell's list, a bit each: its light tile's (cs_light_tiles) where the tile names the cell,
// else all of them
public struct LightTiles
{
    // the pixel's tile, null: without tiles
    public uint* tile;
    public uint region;

    public uint2 mask(uint cell)
    {
        if (tile == nullptr) { return ~0u; }
        const uint key = cell | (region << TAU_LIGHT_TILE_REGION_SHIFT);
        const bool4 at = *(uint4*)tile == key;
        if (!any(at)) { return ~0u; }
        return ((uint2*)(tile + TAU_LIGHT_TILE_CELLS))[at.x ? 0u : at.y ? 1u : at.z ? 2u : 3u];
    }
};

public LightTiles light_tiles(uint64_t tiles, uint2 px, uint width, uint region)
{
    const uint2 t = px / TAU_LIGHT_TILE;
    const uint i = t.y * ((width + TAU_LIGHT_TILE - 1u) / TAU_LIGHT_TILE) + t.x;
    LightTiles l;
    l.tile = nullptr;
    if (tiles != 0u) { l.tile = (uint*)tiles + i * TAU_LIGHT_TILE_WORDS; }
    l.region = region;
    return l;
}

// every light of the cell
public LightTiles no_light_tiles()
{
    LightTiles l;
    l.tile = nullptr;
    l.region = 0u;
    return l;
}

public bool light_bit(uint2 bits, uint k) { return ((k < 32u ? bits.x >> k : bits.y >> (k - 32u)) & 1u) != 0u; }

// the bits below n (n <= 64)
public uint2 light_bits_below(uint n)
{ return uint2(n >= 32u ? ~0u : (1u << n) - 1u, n >= 64u ? ~0u : n > 32u ? (1u << (n - 32u)) - 1u : 0u); }

// the lowest set bit of a mask that has one, cleared
public uint light_bits_next(inout uint2 bits)
{
    if (bits.x != 0u)
    {
        const uint k = firstbitlow(bits.x);
        bits.x &= bits.x - 1u;
        return k;
    }
    const uint k = firstbitlow(bits.y);
    bits.y &= bits.y - 1u;
    return 32u + k;
}
