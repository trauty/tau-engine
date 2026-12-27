// the simulated fog volumes (render/fog_sim.h): a grid of cells over the volume's box. Density per cell (1: full), speeds
// and walls per face: texel c holds its lower faces', so those images are one larger than the cells along each axis
// 1. cs_sim_walls: a ray across each face from cell centre to cell centre: blocked where it meets a surface
// 2. cs_sim_advect: the air's speeds carried along with it, full cells pulled down, the force fields' air taken on
// 3. cs_sim_divergence, cs_sim_pressure (red-black, from the last step's), cs_sim_project: what flows into a cell flows
//    out of it
// 4. cs_sim_move, once per axis: the density; what leaves a cell enters the next. Then the sources and the fading
import tau_force_field;
import tau_globals;
import tau_trace;

#include "tau/rhi/shader_shared.h"

static const int3 STEP[3] = { int3(1, 0, 0), int3(0, 1, 0), int3(0, 0, 1) };
// less is none
static const float EMPTY = 1e-5f;
// a source fills no cell further: one inside a wall gets rid of nothing
static const float MOST = 2.0f;
// what a cell too full gives up, per second
static const float RELIEF = 12.0f;
// towards an open side of the box it thins out over this many metres, at most by this much per second
static const float SIDE = 0.75f;
static const float SIDE_LOSS = 6.0f;
// over-relaxation
static const float RELAX = 1.5f;

FogSimParams sim_params() { return getBufferAs<FogSimParams>(pc.object_buffer)[0]; }

bool inside(FogSimParams p, int3 c) { return all(c >= 0) && all(c < int3(p.dims)); }

float density(FogSimParams p, int3 c) { return inside(p, c) ? getStorageImage3D(p.density_in)[uint3(c)].r : 0.0f; }

// the faces of c that are blocked, a bit each
uint walls(FogSimParams p, int3 c)
{
    const float4 at = getStorageImage3D(p.walls)[uint3(c)];
    return (at.x > 0.0f ? 1u : 0u) | (at.y > 0.0f ? 2u : 0u) | (at.z > 0.0f ? 4u : 0u);
}

// a texel's component a (no pointer into the image)
float speed(RWTexture3D<float4> velocity, int3 c, uint a)
{
    const float4 v = velocity[uint3(c)];
    return v[a];
}

// c in cells from the box's corner
float3 to_world(FogSimParams p, float3 c)
{
    const float4 q = float4(c / float3(p.dims) * 2.0f - 1.0f, 1.0f);
    return float3(dot(p.local_to_world[0], q), dot(p.local_to_world[1], q), dot(p.local_to_world[2], q));
}

// at most to the next cell in a step
float3 limited(FogSimParams p, float3 v) { return clamp(v, -0.95f * p.cell / p.dt, 0.95f * p.cell / p.dt); }

[shader("compute")]
[numthreads(4, 4, 4)]
void cs_sim_clear(uint3 tid: SV_DispatchThreadID)
{
    const FogSimParams p = sim_params();
    if (any(tid > p.dims)) { return; }
    getStorageImage3D(p.velocity_out)[tid] = 0.0f;
    if (any(tid >= p.dims)) { return; }
    getStorageImage3D(p.density_out)[tid] = 0.0f;
    getStorageImage3D(p.pressure)[tid] = 0.0f;
}

// per face 0: open, else how far from the neighbour's centre to c's the surface stands (at least 1 / 255)
[shader("compute")]
[numthreads(4, 4, 4)]
void cs_sim_walls(uint3 tid: SV_DispatchThreadID)
{
    const FogSimParams p = sim_params();
    const uint3 c = uint3(tid.xy, tid.z + p.first);
    if (any(c > p.dims) || tid.z >= p.count) { return; }
    const float3 x = to_world(p, float3(c) + 0.5f);
    float4 at = 0.0f;
    for (uint a = 0u; a < 3u; ++a)
    {
        TraceHit hit;
        if (trace_closest(x, -p.axes[a].xyz, p.cell[a], TAU_RAY_MASK_AIR, hit))
        {
            at[a] = clamp(1.0f - hit.t / p.cell[a], 1.0f / 255.0f, 1.0f);
        }
    }
    getStorageImage3D(p.walls)[c] = at;
}

// a component of the last step's speeds at x (cells from the box's corner)
float sample_speed(FogSimParams p, float3 x, uint a)
{
    const float3 uvw = (x + 0.5f * float3(STEP[a])) / float3(p.dims + 1u);
    return getTexture3D(p.velocity_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), uvw, 0.0f)[a];
}

[shader("compute")]
[numthreads(4, 4, 4)]
void cs_sim_advect(uint3 tid: SV_DispatchThreadID)
{
    const FogSimParams p = sim_params();
    if (any(tid > p.dims)) { return; }
    const int3 c = int3(tid);
    const uint w = walls(p, c);
    float share = 0.0f;
    float3 air = 0.0f;
    if (p.field_count > 0u && p.drag > 0.0f)
    {
        const float3 at = air_velocity((ForceField*)p.fields, p.field_count, to_world(p, float3(c) + 0.5f), share);
        air = float3(dot(at, p.axes[0].xyz), dot(at, p.axes[1].xyz), dot(at, p.axes[2].xyz));
    }
    float3 v = 0.0f;
    [ForceUnroll]
    for (uint a = 0u; a < 3u; ++a)
    {
        if ((w & (1u << a)) != 0u) { continue; }
        const float3 x = float3(c) + 0.5f - 0.5f * float3(STEP[a]);
        const float3 u = float3(sample_speed(p, x, 0u), sample_speed(p, x, 1u), sample_speed(p, x, 2u));
        v[a] = sample_speed(p, x - u * p.dt / p.cell, a) * p.damp;
        // down in the world, however the box lies
        const float down = p.axes[a].y;
        if (down != 0.0f) { v[a] -= p.weight * down * p.dt * 0.5f * (density(p, c) + density(p, c - STEP[a])); }
        if (share > 0.0f) { v[a] = lerp(v[a], air[a], 1.0f - exp(-p.drag * share * length(air - u) * p.dt)); }
    }
    getStorageImage3D(p.velocity_out)[tid] = float4(limited(p, v), 0.0f);
}

// r: what flows out of the cell per second less what a cell too full gives up, g: its open faces (lower, upper << 3)
[shader("compute")]
[numthreads(4, 4, 4)]
void cs_sim_divergence(uint3 tid: SV_DispatchThreadID)
{
    const FogSimParams p = sim_params();
    if (any(tid >= p.dims)) { return; }
    const int3 c = int3(tid);
    RWTexture3D<float4> velocity = getStorageImage3D(p.velocity);
    const float3 lower = velocity[tid].xyz;
    uint open = ~walls(p, c) & 7u;
    float div = -RELIEF * max(density(p, c) - 1.0f, 0.0f);
    [ForceUnroll]
    for (uint a = 0u; a < 3u; ++a)
    {
        const int3 n = c + STEP[a];
        div += (speed(velocity, n, a) - lower[a]) / p.cell[a];
        if ((walls(p, n) & (1u << a)) == 0u) { open |= 8u << a; }
    }
    getStorageImage3D(p.divergence)[tid] = float4(div, float(open), 0.0f, 0.0f);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void cs_sim_pressure(uint3 tid: SV_DispatchThreadID)
{
    const FogSimParams p = sim_params();
    // every other cell, the colour's
    const uint3 t = uint3(tid.x * 2u + ((tid.y + tid.z + p.first) & 1u), tid.yz);
    if (any(t >= p.dims)) { return; }
    const int3 c = int3(t);
    RWTexture3D<float4> pressure = getStorageImage3D(p.pressure);
    const float2 d = getStorageImage3D(p.divergence)[t].rg;
    const uint open = uint(d.g + 0.5f);
    const float3 k = 1.0f / (p.cell * p.cell);
    float sum = -d.r;
    float norm = 0.0f;
    [ForceUnroll]
    for (uint a = 0u; a < 3u; ++a)
    {
        const int3 lo = c - STEP[a];
        const int3 hi = c + STEP[a];
        // outside the box: 0
        if ((open & (1u << a)) != 0u)
        {
            norm += k[a];
            if (lo[a] >= 0) { sum += k[a] * pressure[uint3(lo)].r; }
        }
        if ((open & (8u << a)) != 0u)
        {
            norm += k[a];
            if (hi[a] < int(p.dims[a])) { sum += k[a] * pressure[uint3(hi)].r; }
        }
    }
    if (norm <= 0.0f) { return; }
    pressure[t] = lerp(pressure[t].r, sum / norm, RELAX);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void cs_sim_project(uint3 tid: SV_DispatchThreadID)
{
    const FogSimParams p = sim_params();
    if (any(tid > p.dims)) { return; }
    const int3 c = int3(tid);
    RWTexture3D<float4> pressure = getStorageImage3D(p.pressure);
    const uint w = walls(p, c);
    const float p1 = inside(p, c) ? pressure[tid].r : 0.0f;
    float3 v = getStorageImage3D(p.velocity)[tid].xyz;
    [ForceUnroll]
    for (uint a = 0u; a < 3u; ++a)
    {
        const int3 n = c - STEP[a];
        const float p0 = inside(p, n) ? pressure[uint3(n)].r : 0.0f;
        v[a] = (w & (1u << a)) != 0u ? 0.0f : v[a] - (p1 - p0) / p.cell[a];
    }
    getStorageImage3D(p.velocity_out)[tid] = float4(limited(p, v), 0.0f);
}

// the density's change across a cell along an axis, none across a wall (van Leer)
float slope(FogSimParams p, int3 c, uint a, float here)
{
    const int3 e = STEP[a];
    const float lo = (walls(p, c) & (1u << a)) != 0u ? 0.0f : here - density(p, c - e);
    const float hi = (walls(p, c + e) & (1u << a)) != 0u ? 0.0f : density(p, c + e) - here;
    return lo * hi > 0.0f ? 2.0f * lo * hi / (lo + hi) : 0.0f;
}

// through c's lower face along an axis into c, in shares of a full cell; both cells of a face find the same
float flux(FogSimParams p, RWTexture3D<float4> velocity, int3 c, uint a)
{
    const float k = p.dt / p.cell[a];
    const float v = speed(velocity, c, a) * k;
    const int3 from = v > 0.0f ? c - STEP[a] : c;
    const float r = density(p, from);
    if (r <= 0.0f || v == 0.0f) { return 0.0f; }
    // what it gives both ways is at most what it has
    const float both = max(-speed(velocity, from, a), 0.0f) + max(speed(velocity, from + STEP[a], a), 0.0f);
    const float edge = r + 0.5f * (1.0f - abs(v)) * slope(p, from, a, r) * sign(v);
    return sign(v) * min(abs(v) * edge, r * abs(v) / max(both * k, 1e-6f));
}

float source_share(FogSource* s, float3 at)
{
    const float4 x = float4(at, 1.0f);
    const float3 q = abs(float3(dot(s.world_to_local[0], x), dot(s.world_to_local[1], x), dot(s.world_to_local[2], x)));
    const float d = s.shape == TAU_FOG_SHAPE_ELLIPSOID ? length(q) : max(q.x, max(q.y, q.z));
    return saturate((1.0f - d) * s.inv_edge);
}

// how near c is to a side of the box the air passes through: 1 at it, 0 inside or behind a wall
float open_side(FogSimParams p, int3 c)
{
    float near = 0.0f;
    [ForceUnroll]
    for (uint a = 0u; a < 3u; ++a)
    {
        const int3 e = STEP[a];
        const int up = int(p.dims[a]) - 1 - c[a];
        const int n = min(c[a], up);
        const float share = 1.0f - (float(n) + 0.5f) * p.cell[a] / SIDE;
        if (share <= near) { continue; }
        bool open = true;
        for (int k = 0; k <= n && open; ++k)
        {
            open = (walls(p, up < c[a] ? c + (k + 1) * e : c - k * e) & (1u << a)) == 0u;
        }
        if (open) { near = share; }
    }
    return near;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void cs_sim_move(uint3 tid: SV_DispatchThreadID)
{
    const FogSimParams p = sim_params();
    if (any(tid >= p.dims)) { return; }
    const int3 c = int3(tid);
    RWTexture3D<float4> velocity = getStorageImage3D(p.velocity);
    float r = density(p, c) + flux(p, velocity, c, p.axis) - flux(p, velocity, c + STEP[p.axis], p.axis);
    if (p.last != 0u)
    {
        const float3 at = to_world(p, float3(c) + 0.5f);
        float taken = 0.0f;
        for (uint i = 0u; i < p.source_count; ++i)
        {
            FogSource* s = (FogSource*)p.sources + i;
            const float give = source_share(s, at) * s.rate * p.dt;
            r += clamp(give, 0.0f, max(MOST - r, 0.0f));
            taken -= min(give, 0.0f);
        }
        if (r > 0.0f) { r *= p.keep * exp(-taken - SIDE_LOSS * open_side(p, c) * p.dt); }
        if (r < EMPTY) { r = 0.0f; }
    }
    getStorageImage3D(p.density_out)[tid] = r;
}
