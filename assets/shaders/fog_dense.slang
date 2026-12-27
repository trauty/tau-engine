// the dense fog volumes (volumetrics.h, fog_volume_t mode DENSE; the lookups are tau_fog.slang's)
// 1. cs_dense_bake: the density's share per voxel over the box: the shape's edge fade x the height gradient x layered
//    noise (gradient-noise fBm rounded by Worley cells into billows, the coverage carving them, fine Worley noise
//    eroding their edges; the noise tiles every 256 cells, so the wind's offset wraps), rebaked while animated.
//    cs_dense_bake_simulated: the simulation's density (fog_sim.slang) read smoothly, but not through walls, the noise
//    eating its thin parts first
// 2. cs_dense_bricks: the largest share among each brick's voxels and their neighbours (what trilinear reads there):
//    the march skips empty bricks
// 3. cs_dense_grid: each texel's transmittance towards the directional light through this volume, or its mean
//    extinction along the segment towards a local light's position inside the box (smooth up to a light inside it,
//    where the transmittance has a cusp), the texels from face to face: what every lookup of the light through the
//    volume reads where its segment enters the box
// 4. cs_dense_march: each texel's view ray through the dense boxes up to its block's nearest surface, in steps about
//    a voxel (empty bricks skipped), shifted every frame; each step lit by the directional light (cascades x the
//    medium), every local light (the per-pixel lights leave the dense volumes to it) and the GI, both from a grid of
//    their own (froxels.slang's cs_froxel_dense). Past a link's surface light by light, there at every step while the
//    transmittance is above 0.5, every 2nd above 0.25, every 4th below. It stops below 0.01. The grid's in-scatter is
//    read along the way: out the march's in-scatter less the grid's it hides and its transmittance (fog apply:
//    colour x T_grid x T + S_grid + that), blended into its own history (5) at the medium's mean depth, and the dense
//    extinction's mean depth and spread (the transparent surfaces and the per-pixel lights take the share before
//    theirs). With view regions (switch REGIONS) a texel takes its block's nearest pixel's region (beside its guide):
//    its ray is cut where it crosses the region's surfaces, each piece marched in its world (the directional light
//    through that world's cascades), the grid read from the virtual one
// 5. cs_dense_history: every texel from the quarter marched this frame around it (fog_quad), blended into its history
//    clamped to theirs
import tau_fog;
import tau_globals;
import tau_lighting;
import tau_lights;
import tau_noise;
import tau_regions;
import tau_shadow;
import tau_view;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

FogDenseBakeParams bake_params() { return getBufferAs<FogDenseBakeParams>(pc.object_buffer)[0]; }

float3 to_world(FogDenseBakeParams p, float3 q)
{
    return float3(dot(p.local_to_world[0].xyz, q) + p.local_to_world[0].w,
                  dot(p.local_to_world[1].xyz, q) + p.local_to_world[1].w,
                  dot(p.local_to_world[2].xyz, q) + p.local_to_world[2].w);
}

// a lattice point's hash; the lattice tiles every 256 cells
uint lattice_hash(int3 c)
{
    const uint3 u = uint3(c) & 255u;
    return pcg_hash(u.x + pcg_hash(u.y + pcg_hash(u.z)));
}

// one of the 12 cube-edge directions
float3 lattice_gradient(uint h)
{
    const uint k = h % 12u;
    const float a = (h & 16u) != 0u ? -1.0f : 1.0f;
    const float b = (h & 32u) != 0u ? -1.0f : 1.0f;
    return k < 4u ? float3(a, b, 0.0f) : (k < 8u ? float3(a, 0.0f, b) : float3(0.0f, a, b));
}

// gradient noise (Perlin 2002), about [-1, 1]
float gradient_noise(float3 p)
{
    const int3 c = int3(floor(p));
    const float3 f = p - float3(c);
    const float3 w = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float v[8];
    for (uint i = 0; i < 8u; ++i)
    {
        const int3 o = int3(int(i & 1u), int((i >> 1u) & 1u), int(i >> 2u));
        v[i] = dot(lattice_gradient(lattice_hash(c + o)), f - float3(o));
    }
    const float x0 = lerp(v[0], v[1], w.x);
    const float x1 = lerp(v[2], v[3], w.x);
    const float x2 = lerp(v[4], v[5], w.x);
    const float x3 = lerp(v[6], v[7], w.x);
    return lerp(lerp(x0, x1, w.y), lerp(x2, x3, w.y), w.z);
}

// Worley (cellular) noise inverted: 1 at a cell's feature point, 0 a cell's width away
float worley(float3 p)
{
    const int3 c = int3(floor(p));
    const float3 f = p - float3(c);
    float d2 = 1.0f;
    for (int z = -1; z <= 1; ++z)
    {
        for (int y = -1; y <= 1; ++y)
        {
            for (int x = -1; x <= 1; ++x)
            {
                const int3 o = int3(x, y, z);
                const uint h = lattice_hash(c + o);
                const float3 fp = float3(h & 1023u, (h >> 10u) & 1023u, (h >> 20u) & 1023u) / 1023.0f;
                const float3 r = float3(o) + fp - f;
                d2 = min(d2, dot(r, r));
            }
        }
    }
    return 1.0f - sqrt(d2);
}

// the billows in [0, 1] at noise coordinates x (the fine noise at xd)
float billows(FogDenseBakeParams p, float3 x, float3 xd)
{
    float sum = 0.0f;
    float norm = 0.0f;
    float a = 1.0f;
    float s = 1.0f;
    for (uint i = 0; i < p.octaves; ++i)
    {
        sum += a * gradient_noise(x * s);
        norm += a;
        a *= 0.5f;
        s *= 2.0f;
    }
    const float g = saturate(0.5f + 0.5f * sum / norm * 1.4f);
    const float cells = 0.625f * worley(x) + 0.25f * worley(x * 2.0f) + 0.125f * worley(x * 4.0f);
    // the gradient noise rounded by the cells (Schneider 2015's Perlin-Worley)
    const float pw = cells + g * (1.0f - cells);
    // the coverage: the share above the threshold, rescaled
    float b = saturate((pw - (1.0f - p.coverage)) / max(p.coverage, 1e-3f));
    // the fine cells bite the thin edges first
    const float erode = p.detail * (1.0f - worley(xd * 4.0f)) * (1.0f - b);
    return saturate((b - erode) / max(1.0f - erode, 1e-3f));
}

[shader("compute")]
[numthreads(TAU_FOG_DENSE_BAKE_GROUP, TAU_FOG_DENSE_BAKE_GROUP, TAU_FOG_DENSE_BAKE_GROUP)]
void cs_dense_bake(uint3 tid: SV_DispatchThreadID)
{
    const FogDenseBakeParams p = bake_params();
    if (any(tid >= p.dims)) { return; }
    const float3 q = (float3(tid) + 0.5f) / float3(p.dims) * 2.0f - 1.0f;
    const float r = p.shape == TAU_FOG_SHAPE_ELLIPSOID ? length(q) : max(abs(q.x), max(abs(q.y), abs(q.z)));
    float share = 0.0f;
    if (r < 1.0f)
    {
        share = p.edge > 0.0f ? saturate((1.0f - r) / p.edge) : 1.0f;
        share *= saturate(1.0f - p.height_gradient * (q.y * 0.5f + 0.5f));
        if (p.frequency > 0.0f && p.amount > 0.0f && share > 0.0f)
        {
            const float3 x = to_world(p, q) * p.frequency - p.wind_offset;
            share *= 1.0f - p.amount + p.amount * billows(p, x, x - p.detail_offset);
        }
    }
    getStorageImage3D(p.out)[tid] = float4(share, 0.0f, 0.0f, 0.0f);
}

// the noise bites as hard as it can where the fog around is fuller than this share of its amount
static const float BITE_FULL = 0.55f;

// the fullest the fog is within two cells: at the edge of thick fog more than there
float fog_around(FogDenseBakeParams p, float3 uvw, float here)
{
    const float3 off = 2.0f / float3(p.cells);
    float most = here;
    [ForceUnroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        float3 at = uvw;
        at[i >> 1u] += (i & 1u) != 0u ? off[i >> 1u] : -off[i >> 1u];
        most = max(most, getTexture3D(p.density).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), at, 0.0f).r);
    }
    return most;
}

// tex at uvw through a cubic B-spline: 8 linear taps (Sigg and Hadwiger 2005)
float cubic_tap(uint tex, float3 uvw)
{
    Texture3D t = getTexture3D(tex);
    float3 dims;
    t.GetDimensions(dims.x, dims.y, dims.z);
    const float3 x = uvw * dims - 0.5f;
    const float3 c = floor(x);
    const float3 f = x - c;
    const float3 g = 1.0f - f;
    const float3 w0 = g * g * g / 6.0f;
    const float3 w1 = (4.0f - 6.0f * f * f + 3.0f * f * f * f) / 6.0f;
    const float3 w3 = f * f * f / 6.0f;
    const float3 s0 = w0 + w1;
    const float3 s1 = 1.0f - s0;
    const float3 a = (c - 0.5f + w1 / s0) / dims;
    const float3 b = (c + 1.5f + w3 / s1) / dims;
    const SamplerState s = getSampler(SAMPLER_LINEAR_CLAMP);
    float r = 0.0f;
    for (uint i = 0; i < 8u; ++i)
    {
        const bool3 up = bool3((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u);
        const float3 w = select(up, s1, s0);
        r += w.x * w.y * w.z * t.SampleLevel(s, select(up, b, a), 0.0f).r;
    }
    return r;
}

// what bit i of the 4 x 4 x 4 cells around a voxel has below it along an axis
static const uint64_t LOWER_X = 0x1111111111111111ull;
static const uint64_t LOWER_Y = 0x000F000F000F000Full;
static const uint64_t LOWER_Z = 0x000000000000FFFFull;

// cubic_tap's density from the cells the air reaches from uvw alone: past a wall lies another room's. most: the
// fullest of them, fade: 0 at a wall, 1 from a voxel before it on: the march reads between the voxels, through a thin
// wall too
float reached_tap(FogDenseBakeParams p, float3 uvw, out float most, out float fade)
{
    Texture3D density = getTexture3D(p.density);
    Texture3D walls = getTexture3D(p.walls);
    const float3 x = uvw * float3(p.cells) - 0.5f;
    const int3 c = int3(floor(x)) - 1;
    const float3 f = frac(x);
    const float3 g = 1.0f - f;
    const float3 w[4] = { g * g * g / 6.0f, (4.0f - 6.0f * f * f + 3.0f * f * f * f) / 6.0f,
                          (4.0f - 6.0f * g * g + 3.0f * g * g * g) / 6.0f, f * f * f / 6.0f };
    // the cells of the box, their lower faces that are open
    uint64_t in_box = 0u;
    uint64_t open[3] = { 0u, 0u, 0u };
    for (uint i = 0u; i < 64u; ++i)
    {
        const int3 at = c + int3(int(i & 3u), int((i >> 2u) & 3u), int(i >> 4u));
        if (any(at < 0) || any(at >= int3(p.cells))) { continue; }
        const uint64_t bit = 1ull << i;
        const float3 wall = walls.Load(int4(at, 0)).xyz;
        in_box |= bit;
        if (wall.x <= 0.0f) { open[0] |= bit; }
        if (wall.y <= 0.0f) { open[1] |= bit; }
        if (wall.z <= 0.0f) { open[2] |= bit; }
    }
    open[0] &= ~LOWER_X;
    open[1] &= ~LOWER_Y;
    open[2] &= ~LOWER_Z;
    // from the cell whose centre is nearest, on this side of a wall between two centres
    int3 s = select(f >= 0.5f, int3(1), int3(0));
    for (uint a = 0u; a < 3u; ++a)
    {
        int3 upper = s;
        upper[a] = 1;
        const float wall = walls.Load(int4(clamp(c + 1 + upper, int3(0), int3(p.cells)), 0))[a];
        if (wall > 0.0f) { s[a] = f[a] >= wall ? 1 : 0; }
    }
    s = clamp(c + 1 + s, int3(0), int3(p.cells) - 1);
    // along each axis the walls below, beside and above. At the box's sides those that stand inside it alone, past them
    // is nothing
    fade = 1.0f;
    for (uint a = 0u; a < 3u; ++a)
    {
        const float voxel = float(p.cells[a]) / float(p.dims[a]);
        for (int k = 0; k < 3; ++k)
        {
            int3 upper = s;
            upper[a] = c[a] + 1 + k;
            if (upper[a] < 0 || upper[a] > int(p.cells[a])) { continue; }
            const float wall = walls.Load(int4(upper, 0))[a];
            const bool low = upper[a] == 0;
            const bool high = upper[a] == int(p.cells[a]);
            if (wall <= 0.0f || (low && wall < 0.51f) || (high && wall > 0.49f)) { continue; }
            const float from = f[a] - (float(k - 1) + wall);
            const bool past = (low && from < 0.0f) || (high && from > 0.0f);
            fade = past ? 0.0f : min(fade, abs(from) / voxel);
        }
    }
    s -= c;
    uint64_t reached = 1ull << uint(s.x + 4 * s.y + 16 * s.z);
    for (uint k = 0u; k < 5u; ++k)
    {
        reached |= ((reached << 1u) & open[0]) | ((reached & open[0]) >> 1u);
        reached |= ((reached << 4u) & open[1]) | ((reached & open[1]) >> 4u);
        reached |= ((reached << 16u) & open[2]) | ((reached & open[2]) >> 16u);
        reached &= in_box;
    }
    float sum = 0.0f;
    float weight = 0.0f;
    most = 0.0f;
    for (uint i = 0u; i < 64u; ++i)
    {
        if ((reached & (1ull << i)) == 0u) { continue; }
        const uint3 o = uint3(i & 3u, (i >> 2u) & 3u, i >> 4u);
        const float k = w[o.x].x * w[o.y].y * w[o.z].z;
        const float here = density.Load(int4(c + int3(o), 0)).r;
        most = max(most, here);
        sum += k * here;
        weight += k;
    }
    return weight > 0.0f ? sum / weight : 0.0f;
}

// some wall stands between the cells cubic_tap reads
bool walls_near(FogDenseBakeParams p, float3 uvw)
{
    const float3 x = uvw * float3(p.cells) - 0.5f;
    const float3 lo = floor(x) / float3(p.cells + 1u);
    const float3 step = 2.0f / float3(p.cells + 1u);
    float3 sum = 0.0f;
    [ForceUnroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        const float3 o = float3(i & 1u, (i >> 1u) & 1u, i >> 2u);
        sum += getTexture3D(p.walls).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), lo + o * step, 0.0f).xyz;
    }
    return any(sum > 0.0f);
}

[shader("compute")]
[numthreads(TAU_FOG_DENSE_BAKE_GROUP, TAU_FOG_DENSE_BAKE_GROUP, TAU_FOG_DENSE_BAKE_GROUP)]
void cs_dense_bake_simulated(uint3 tid: SV_DispatchThreadID)
{
    const FogDenseBakeParams p = bake_params();
    if (any(tid >= p.dims)) { return; }
    const float3 uvw = (float3(tid) + 0.5f) / float3(p.dims);
    float share = cubic_tap(p.density, uvw);
    float fade = 1.0f;
    float around = -1.0f;
    if (share > 0.0f && walls_near(p, uvw)) { share = reached_tap(p, uvw, around, fade); }
    if (p.frequency > 0.0f && p.amount > 0.0f && share > 0.0f)
    {
        const float3 x = to_world(p, uvw * 2.0f - 1.0f) * p.frequency - p.wind_offset;
        // softer in fog that is thin all around, or all that has spread would be gone
        if (around < 0.0f) { around = fog_around(p, uvw, share); }
        const float bite = min(p.amount, around / BITE_FULL) * (1.0f - billows(p, x, x - p.detail_offset));
        share = saturate((share - bite) / max(1.0f - bite, 1e-3f));
    }
    getStorageImage3D(p.out)[tid] = float4(share * fade, 0.0f, 0.0f, 0.0f);
}

[shader("compute")]
[numthreads(TAU_FOG_DENSE_BAKE_GROUP, TAU_FOG_DENSE_BAKE_GROUP, TAU_FOG_DENSE_BAKE_GROUP)]
void cs_dense_bricks(uint3 tid: SV_DispatchThreadID)
{
    const FogDenseBakeParams p = bake_params();
    if (any(tid >= p.out_dims)) { return; }
    Texture3D tex = getTexture3D(p.density);
    const int3 lo = max(int3(tid * TAU_FOG_DENSE_BRICK) - 1, 0);
    const int3 hi = min(int3(tid * TAU_FOG_DENSE_BRICK + TAU_FOG_DENSE_BRICK), int3(p.dims) - 1);
    float m = 0.0f;
    for (int z = lo.z; z <= hi.z; ++z)
    {
        for (int y = lo.y; y <= hi.y; ++y)
        {
            for (int x = lo.x; x <= hi.x; ++x) { m = max(m, tex.Load(int4(x, y, z, 0)).r); }
        }
    }
    getStorageImage3D(p.out)[tid] = float4(m, 0.0f, 0.0f, 0.0f);
}

[shader("compute")]
[numthreads(TAU_FOG_DENSE_BAKE_GROUP, TAU_FOG_DENSE_BAKE_GROUP, TAU_FOG_DENSE_BAKE_GROUP)]
void cs_dense_grid(uint3 tid: SV_DispatchThreadID)
{
    const FogDenseBakeParams p = bake_params();
    if (any(tid >= p.out_dims)) { return; }
    FogDenseVolume* v = fog_dense(fog_data(), p.volume);
    // the texels from face to face (fog_dense_grid_at)
    const float3 q0 = float3(tid) / float3(p.out_dims - 1u) * 2.0f - 1.0f;
    const float3 o = to_world(p, q0);
    float3 d = globals.dir_light_direction.xyz;
    float t1 = TAU_FOG_FAR;
    if (p.light != ~0u)
    {
        // up to the light's emitting sphere's visible cap (light_medium_transmittance_dense)
        const float3 to = p.light_pos - o;
        const float dist = length(to);
        d = dist > 1e-4f ? to / dist : float3(0.0f, 1.0f, 0.0f);
        t1 = max(dist - TAU_FOG_LIGHT_CAP * p.light_radius, 0.0f);
    }
    // the directional light: the transmittance; a local light: the mean extinction (no chord, on the face it leaves
    // by or at the light: its limit, the extinction here)
    float value = p.light == ~0u ? 1.0f : v.density * fog_dense_tex(v.density_tex, q0);
    float3 ol, dl;
    float en, ex;
    if (t1 > 1e-4f && fog_dense_chord(v, o, d, 0.0f, t1, ol, dl, en, ex))
    {
        // about a voxel per step
        const uint n = clamp(uint(ceil((ex - en) / v.voxel)), 1u, 256u);
        const float dt = (ex - en) / float(n);
        float share = 0.0f;
        for (uint k = 0; k < n; ++k)
        {
            share += fog_dense_tex(v.density_tex, clamp(ol + dl * (en + (float(k) + 0.5f) * dt), -1.0f, 1.0f));
        }
        value = p.light == ~0u ? exp(-v.density * share * dt) : v.density * share / float(n);
    }
    getStorageImage3D(p.out)[tid] = float4(value, 0.0f, 0.0f, 0.0f);
}

TAU_PARAMS(FogDenseParams, march_params);

// the directional light scattered towards wo per unit sigma_s at pos (raw radiance) through dm's cascades and the
// medium, with the Henyey-Greenstein phase
float3 dense_dir_light(FogDenseParams p, FogData* f, DirLightMaps dm, float3 pos, float3 wo, float g)
{
    if ((p.flags & TAU_FROXEL_DIR_LIGHT) != 0u && (globals.dir_light_flags & TAU_DIR_LIGHT_VALID) != 0u &&
        globals.dir_light_direction.y > -0.1f)
    {
        const float vis = dir_light_visibility_volume(dm, pos);
        if (vis > 0.0f)
        {
            return globals.dir_light_illuminance.xyz *
                   (vis * fog_dir_light_transmittance_dense(pos) * f.dir_light_volumetric *
                    hg_phase(dot(-globals.dir_light_direction.xyz, wo), g));
        }
    }
    return 0.0f;
}

// the local lights' (r's grid), each through its shadow and the medium
float3 dense_local_lights(FogDenseParams p, LightMedium lm, LightRefs r, float3 pos, float3 wo, float g)
{
    float3 L = 0.0f;
    // the lights the per-pixel layer takes too: it leaves the dense volumes to the march
    if ((p.flags & TAU_FROXEL_LOCAL) == 0u || r.count == 0u) { return L; }
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    const LightCell lc = light_cell_all_kinds(r, pos);
    for (uint k = 0; k < lc.listed; ++k)
    {
        const uint id = lc.id(k);
        const Light light = lights[id];
        float3 l;
        float dist;
        const float3 li = local_light_incident_medium(light, pos, l, dist);
        if (all(li <= 0.0f)) { continue; }
        const float w = hg_phase(dot(-l, wo), g) * shapes[id].volumetric;
        if (w <= 0.0f) { continue; }
        const float vis = local_light_visibility_volume(light, pos);
        if (vis <= 0.0f) { continue; }
        L += li * (w * vis * light_medium_transmittance_dense(lm, pos, light, id));
    }
    return L;
}

// whether q's brick of v holds density
bool brick_full(FogDenseVolume* v, float3 q)
{
    const int3 bd = int3((v.dims + TAU_FOG_DENSE_BRICK - 1u) / TAU_FOG_DENSE_BRICK);
    const int3 b = clamp(int3(floor((q * 0.5f + 0.5f) * float3(v.dims) / float(TAU_FOG_DENSE_BRICK))), 0, bd - 1);
    return getTexture3D(v.bricks).Load(int4(b, 0)).r > 0.0f;
}

// the distance along d (local per metre: dl) from local q to where it leaves q's brick of v
float brick_exit(FogDenseVolume* v, float3 q, float3 dl)
{
    const float3 dims = float3(v.dims);
    const float3 vc = (q * 0.5f + 0.5f) * dims;
    const float3 b = floor(vc / float(TAU_FOG_DENSE_BRICK)) * float(TAU_FOG_DENSE_BRICK);
    const float3 dv = dl * 0.5f * dims;
    const float3 bound = select(dv > 0.0f, b + float(TAU_FOG_DENSE_BRICK), b);
    const float3 t = select(abs(dv) > 1e-9f, (bound - vc) / dv, float3(1e30f));
    return max(min(t.x, min(t.y, t.z)), 0.0f);
}

// the march over the dense boxes along the texel's ray over [t0, t1] (t: the view's ray's length) in one world: cam,
// the unit ray d, the cascades dm and the light grid lights are the camera, the ray, the directional light's cascades
// and the local lights there (REGIONS: a piece of a region's ray), fv the grid read along the view's ray at screen uv.
// own: the view's own world, the local lights and the GI read from their grid (cs_froxel_dense).
// Adds to the in-scatter S, the grid's in-scatter it hides H, the transmittance T, the extinction's moments mom;
// grid_prev: the grid where the march left it (set: started), up to t1 when it marched
void dense_span<let REGIONS : bool>(FogDenseParams p, FogData* f, FogData* fv, bool own, uint2 px, float2 uv,
                                    float ray_scale, float3 cam, float3 d, DirLightMaps dm, LightRefs lights, float t0,
                                    float t1, inout float3 S,
                                    inout float3 H, inout float T, inout float3 mom, inout float4 grid_prev,
                                    inout bool started)
{
    const float3 wo = -d;
    // the dense volumes the ray crosses and the hull of their chords
    uint mask = 0u;
    float h0 = t1;
    float h1 = t0;
    float voxel = 1e30f;
    for (uint i = 0; i < f.dense_count; ++i)
    {
        FogDenseVolume* v = fog_dense(f, i);
        float3 ol, dl;
        float en, ex;
        if (!fog_dense_chord(v, cam, d, t0, t1, ol, dl, en, ex)) { continue; }
        mask |= 1u << i;
        h0 = min(h0, en);
        h1 = max(h1, ex);
        voxel = min(voxel, v.voxel);
    }
    if (mask != 0u)
    {
        const float step = max(voxel, (h1 - h0) / float(max(p.steps, 1u)));
        const float jitter = screen_noise(px, NOISE_FOG_DENSE).x;
        LightMedium lm = no_light_medium();
        if (REGIONS) { lm = light_medium(); }
        const float4 grid_start = froxel_fog_tap(fv, uv, h0 / ray_scale);
        // the grid between the last piece's march and this one's, behind what is hidden so far
        if (REGIONS && started) { H += (1.0f - T) * (grid_start.rgb - grid_prev.rgb); }
        grid_prev = grid_start;
        started = true;
        float3 lit = 0.0f;
        uint since = 4u;
        float ts = h0;
        // the first step a random part of one, so all of them lie elsewhere every frame: a shadow's edge crossing
        // steps that stay where they are shows as lines beside it
        const float first = max(jitter, 0.05f) * step;
        float next = first;
        for (uint it = 0u; ts < h1 && it < 4u * p.steps; ++it)
        {
            const float len = min(next, h1 - ts);
            const float tm = ts + 0.5f * len;
            next = step;
            const float3 pos = cam + d * tm;
            float sigma = 0.0f;
            float3 sig_s = 0.0f;
            float3 emis = 0.0f;
            float gs = 0.0f;
            // empty here: how far to the next brick holding density or the next box
            float skip = 1e30f;
            uint m = mask;
            while (m != 0u)
            {
                const uint i = firstbitlow(m);
                m &= m - 1u;
                FogDenseVolume* v = fog_dense(f, i);
                const float3 q = fog_dense_local(v, pos);
                const float3 dl = dense_local_dir(v, d);
                if (any(abs(q) >= 1.0f))
                {
                    float3 ol2, dl2;
                    float en, ex;
                    if (fog_dense_chord(v, pos, d, 0.0f, h1 - tm, ol2, dl2, en, ex)) { skip = min(skip, en); }
                    continue;
                }
                if (!brick_full(v, q))
                {
                    skip = min(skip, brick_exit(v, q, dl));
                    continue;
                }
                skip = 0.0f;
                const float s = v.density * fog_dense_tex(v.density_tex, q);
                if (s <= 0.0f) { continue; }
                sigma += s;
                sig_s += s * v.albedo;
                emis += v.emission * (s / v.density);
                gs += s * v.anisotropy;
            }
            if (skip > 0.0f)
            {
                // nothing to march until there: the grid behind what is hidden so far
                ts = min(tm + max(skip, 1e-3f), h1);
                next = first;
                const float4 grid_cur = froxel_fog_tap(fv, uv, ts / ray_scale);
                H += (1.0f - T) * (grid_cur.rgb - grid_prev.rgb);
                grid_prev = grid_cur;
                continue;
            }
            const float te = ts + len;
            const float4 grid_cur = froxel_fog_tap(fv, uv, te / ray_scale);
            if (sigma > 0.0f)
            {
                // the light at every step (fewer leave the sun's edge speckled where it lies deep in the fog); light by
                // light, every 2nd / 4th as the transmittance falls
                const uint rate = !REGIONS || own || T > 0.5f ? 1u : (T > 0.25f ? 2u : 4u);
                if (since >= rate)
                {
                    const float g = gs / sigma;
                    float3 Ls = dense_dir_light(p, f, dm, pos, wo, g) * globals.exposure;
                    // at the sample's cell: a point in a region's world does not project
                    const float gi_slice = froxel_slice(fv, tm / ray_scale) / float(fv.dims.z);
                    bool gi = (p.flags & TAU_FROXEL_GI) != 0u && (fv.flags & TAU_FOG_GRID) != 0u;
                    if (!REGIONS || own)
                    {
                        const float slice = slice_to(f, tm / ray_scale, p.light_far) / float(f.dims.z);
                        const float4 v = getTexture3D(p.light).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP),
                                                                           float3(uv, slice), 0.0f);
                        // none of the cells counted (the first frame after a cut): the GI alone
                        if (v.a > 0.0f)
                        {
                            Ls += v.rgb / v.a;
                            gi = false;
                        }
                    }
                    else
                    {
                        Ls += dense_local_lights(p, lm, lights, pos, wo, g) * globals.exposure;
                    }
                    if (gi)
                    {
                        float4 sh[3];
                        froxel_gi_tap(fv.gi_sh, float3(uv, gi_slice), sh);
                        Ls += sh_phase_inscatter(sh, wo, g);
                    }
                    lit = Ls;
                    since = 0u;
                }
                ++since;
                const float ts_ = exp(-sigma * len);
                // the grid's transmittance at the step, the step's in-scatter against its own extinction
                const float tf = 0.5f * (grid_prev.a + grid_cur.a);
                S += tf * T * (sig_s * lit + emis * globals.exposure) * ((1.0f - ts_) / sigma);
                const float tmid = T * exp(-0.5f * sigma * len);
                H += (1.0f - tmid) * (grid_cur.rgb - grid_prev.rgb);
                const float w = T - T * ts_;
                const float z = tm / ray_scale;
                mom += w * float3(1.0f, z, z * z);
                T *= ts_;
            }
            else { H += (1.0f - T) * (grid_cur.rgb - grid_prev.rgb); }
            grid_prev = grid_cur;
            ts = te;
            if (T < 0.01f) { break; }
        }
        // behind the dense volumes up to the piece's end
        const float4 grid_end = froxel_fog_tap(fv, uv, t1 / ray_scale);
        H += (1.0f - T) * (grid_end.rgb - grid_prev.rgb);
        grid_prev = grid_end;
    }
}

// a texel of every quad (fog_quad_texel). switch REGIONS: the view has regions (this frame or last): a texel's ray
// through its block's region's surfaces, each piece marched in its world, the grid read from the virtual one
[shader("compute")]
[numthreads(TAU_FOG_DENSE_GROUP, TAU_FOG_DENSE_GROUP, 1)]
void cs_dense_march<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const FogDenseParams p = march_params;
    if (any(tid.xy >= (p.size + 1u) / 2u)) { return; }
    FogData* f = fog_data();
    const uint2 px = fog_quad_texel(tid.xy, p.size);
    const uint2 base = px * p.scale;
    const FogBlock b = fog_block(p.depth, base, p.scale);

    float3 S = 0.0f; // the dense in-scatter x exposure
    float3 H = 0.0f; // the grid's in-scatter x exposure the dense volumes hide
    float T = 1.0f;
    // the extinction's share per step and its first two moments in view depth
    float3 mom = 0.0f;
    float4 grid_prev = 0.0f;
    bool started = false;
    uint region = 0u;
    if (REGIONS)
    {
        // the ray between the surfaces it crosses, each piece in its world
        region = fog_block_region(p.depth, base, p.scale);
        const uint count = region != 0u ? min(view_region(region).level, TAU_REGION_DEPTH_MAX) : 0u;
        FogData* fv = region != 0u ? (FogData*)pc.material_buffer : f;
        const float3 cam = globals.camera_pos.xyz;
        float t0 = 0.0f;
        for (uint k = 0u; k <= count; ++k)
        {
            const float t1 = k < count
                                 ? min(plane_crossing(view_region(chain_region(region, k + 1u)).plane, cam, b.d, t0), b.t_end)
                                 : b.t_end;
            // past a march's last 1 %: nothing more to see
            if (t1 > t0 && T >= 0.01f)
            {
                const RegionFrame w = region_world(chain_region(region, k));
                dense_span<true>(p, f, fv, w.region == 0u, px, b.uv, b.ray_scale, w.point(cam), w.dir(b.d),
                                 region_dir_light_maps(w.region), region_lights(p.lights, w.region), t0, t1, S, H, T,
                                 mom, grid_prev, started);
            }
            t0 = t1;
        }
        // behind the last piece that marched, up to the surface
        if (started) { H += (1.0f - T) * (froxel_fog_tap(fv, b.uv, b.t_end / b.ray_scale).rgb - grid_prev.rgb); }
    }
    else
    {
        dense_span<false>(p, f, f, true, px, b.uv, b.ray_scale, globals.camera_pos.xyz, b.d, dir_light_maps(),
                          p.lights, 0.0f, b.t_end, S, H, T, mom, grid_prev, started);
    }
    float4 cur = float4(S - H, T);
    if (!all(isfinite(cur))) { cur = float4(0.0f, 0.0f, 0.0f, 1.0f); }
    // mean and spread as view depths (0, 0: none)
    float2 dm = 0.0f;
    if (mom.x > 1e-6f && all(isfinite(mom)))
    {
        const float mu = mom.y / mom.x;
        dm = float2(mu, sqrt(max(mom.z / mom.x - mu * mu, 0.0f)));
    }

    // rounded stochastically, as the history: the half floats truncate
    const uint3 nz = store_noise(uint3(tid.xy, 1u), NOISE_ROUND_FOG_DENSE);
    getStorageImage(p.raw)[tid.xy] = round_half_stochastic(cur, noise_bytes(nz.x));
    getStorageImage(p.raw_depth)[tid.xy] =
        float4(round_half_stochastic(dm, noise_bytes(nz.y).xy), b.guide, float(region));
}

// switch REGIONS: a texel's history and its upsample kept to its block's region
[shader("compute")]
[numthreads(TAU_FOG_DENSE_GROUP, TAU_FOG_DENSE_GROUP, 1)]
void cs_dense_history<let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const FogDenseParams p = march_params;
    if (any(tid.xy >= p.size)) { return; }
    const uint2 base = tid.xy * p.scale;
    const FogBlock b = fog_block(p.depth, base, p.scale);
    const uint region = REGIONS ? fog_block_region(p.depth, base, p.scale) : 0u;
    const FogQuad c = fog_quad<REGIONS>(p.raw, p.raw_depth, tid.xy, p.size, b.guide, region);
    const float4 cur = c.value;
    const float2 dm = c.depth;
    float4 o = cur;
    float2 od = dm;
    // last frame's at the medium's depth (the billows lie in the volume, not on the surface behind)
    if (p.hist_in != TAU_BINDLESS_NONE && p.blend < 1.0f)
    {
        float2 huv;
        float prev_guide;
        bool on;
        if (REGIONS)
        {
            // through last frame's links; a tap on another region's texel last frame is a miss
            on = fog_block_history_region(b, region, dm.x, p.scale, p.size, huv, prev_guide) &&
                 fog_block_prev_region(huv, p.scale, p.size) == region_prev_id(region);
        }
        else { on = fog_block_history(b, dm.x, p.scale, p.size, huv, prev_guide); }
        if (on)
        {
            const float4 hd = getTexture(p.hist_depth_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), huv, 0.0f);
            float4 hv = getTexture(p.hist_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), huv, 0.0f);
            if (!fog_block_other(prev_guide, hd.r) && all(isfinite(hv)) && all(isfinite(hd)))
            {
                const float blend = fog_quad_blend(p.blend, c.weight);
                hv.rgb *= history_scale();
                o = lerp(clamp(hv, c.mn, c.mx), cur, blend);
                // the depth moments blended by the extinction each side brings
                const float wh = (1.0f - blend) * (1.0f - hv.a) * float(hd.g > 0.0f);
                const float wc = blend * (1.0f - cur.a) * float(dm.x > 0.0f);
                if (wh + wc > 0.0f) { od = (hd.gb * wh + dm * wc) / (wh + wc); }
            }
        }
    }
    // rounded stochastically: the history's small blends survive the half floats
    const uint3 nz = store_noise(uint3(tid.xy, 0u), NOISE_ROUND_FOG_DENSE);
    getStorageImage(p.out)[tid.xy] =
        all(isfinite(o)) ? round_half_stochastic(o, noise_bytes(nz.x)) : float4(0.0f, 0.0f, 0.0f, 1.0f);
    // the region beside the guide (exact in a half float)
    getStorageImage(p.depth_out)[tid.xy] = float4(
        b.guide, all(isfinite(od)) ? round_half_stochastic(od, noise_bytes(nz.y).xy) : 0.0f, float(region));
}
