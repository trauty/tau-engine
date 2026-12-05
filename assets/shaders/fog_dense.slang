// the dense fog volumes (volumetrics.h, fog_volume_t mode DENSE; the lookups are tau_fog.slang's)
// 1. cs_dense_bake: the density's share per voxel over the box: the shape's edge fade x the height gradient x layered
//    noise (gradient-noise fBm rounded by Worley cells into billows, the coverage carving them, fine Worley noise
//    eroding their edges; the noise tiles every 256 cells, so the wind's offset wraps), rebaked while animated
// 2. cs_dense_bricks: the largest share among each brick's voxels and their neighbours (what trilinear reads there):
//    the march skips empty bricks
// 3. cs_dense_grid: each texel's transmittance towards the directional light through this volume, or its mean
//    extinction along the segment towards a local light's position inside the box (smooth up to a light inside it,
//    where the transmittance has a cusp), the texels from face to face: what every lookup of the light through the
//    volume reads where its segment enters the box
// 4. cs_dense_march: each texel's view ray through the dense boxes up to its block's nearest surface, in steps about
//    a voxel (empty bricks skipped), jittered every frame; each step lit by the directional light (cascades x the
//    medium), every local light (atlas x the medium; the per-pixel lights leave the dense volumes to it) and the GI
//    (the froxels' SH), the light taken at every step while
//    the transmittance is above 0.5, every 2nd above 0.25, every 4th below, stopping below 0.01. The grid's in-scatter
//    is read along the way: out the march's in-scatter less the grid's it hides and its transmittance (fog apply:
//    colour x T_grid x T + S_grid + that), blended into its own history at the medium's mean depth, and the dense
//    extinction's mean depth and spread (the transparent surfaces and the per-pixel lights take the share before
//    theirs)
import tau_fog;
import tau_globals;
import tau_lighting;
import tau_noise;
import tau_sampling;
import tau_sh;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

static const uint NOISE_FOG_DENSE = 10;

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

FogDenseParams march_params() { return getBufferAs<FogDenseParams>(pc.object_buffer)[0]; }

groupshared float4 g_cur[TAU_FOG_DENSE_GROUP * TAU_FOG_DENSE_GROUP];

// the light scattered towards wo per unit sigma_s at pos (raw radiance) by the directional light and the local lights,
// each through its shadows and the medium, with the Henyey-Greenstein phase
float3 dense_light(FogDenseParams p, FogData* f, LightMedium lm, float3 pos, float3 wo, float g)
{
    float3 L = 0.0f;
    if ((p.flags & TAU_FROXEL_DIR_LIGHT) != 0u && (globals.dir_light_flags & TAU_DIR_LIGHT_VALID) != 0u &&
        globals.dir_light_direction.y > -0.1f)
    {
        const float vis = dir_light_visibility_volume(pos);
        if (vis > 0.0f)
        {
            L += globals.dir_light_illuminance.xyz *
                 (vis * fog_dir_light_transmittance_dense(pos) * f.dir_light_volumetric *
                  hg_phase(dot(-globals.dir_light_direction.xyz, wo), g));
        }
    }
    const LightRefs r = p.lights;
    if ((p.flags & (TAU_FROXEL_LOCAL | TAU_FROXEL_SKIP_LOCAL)) != TAU_FROXEL_LOCAL || r.count == 0u) { return L; }
    Light* lights = (Light*)r.lights;
    LightShape* shapes = (LightShape*)r.shapes;
    uint* grid = (uint*)r.grid;
    const bool brute = (r.flags & TAU_LIGHT_REFS_BRUTE_FORCE) != 0u;
    const uint cell = brute ? ~0u : light_grid_cell(r, pos);
    const uint count = brute ? r.count : world_grid_count(grid, cell);
    const bool skip_pixel = (p.flags & TAU_FROXEL_SKIP_OPTED) != 0u;
    for (uint k = 0; k < count; ++k)
    {
        const uint id = brute ? k : world_grid_id(grid, cell, k);
        const Light light = lights[id];
        if (skip_pixel && (light.flags & TAU_LIGHT_VOLUMETRIC_PIXEL) != 0u) { continue; }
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

[shader("compute")]
[numthreads(TAU_FOG_DENSE_GROUP, TAU_FOG_DENSE_GROUP, 1)]
void cs_dense_march(uint3 tid: SV_DispatchThreadID, uint3 gtid: SV_GroupThreadID)
{
    const FogDenseParams p = march_params();
    FogData* f = fog_data();
    const bool valid = all(tid.xy < p.size);
    const uint2 last = globals.render_size - 1u;
    const uint2 base = min(tid.xy, p.size - 1u) * p.scale;

    // the block's nearest surface (reverse depth: the largest), its view depth (0: the sky)
    float dev = 0.0f;
    uint2 dpx = min(base, last);
    for (uint y = 0u; y < p.scale; ++y)
    {
        for (uint x = 0u; x < p.scale; ++x)
        {
            const uint2 q = min(base + uint2(x, y), last);
            const float v = getTexture(p.depth).Load(int3(q, 0)).r;
            if (v > dev)
            {
                dev = v;
                dpx = q;
            }
        }
    }
    float guide = 0.0f;
    if (dev > 0.0f)
    {
        const float2 duv = (float2(dpx) + 0.5f) * globals.inv_render_size;
        const float4 w4 = mul(globals.inv_view_proj_rel, float4(duv * 2.0f - 1.0f, dev, 1.0f));
        guide = mul(globals.view_proj, float4(globals.camera_pos.xyz + w4.xyz / w4.w, 1.0f)).w;
    }

    // the ray through the block's centre: t = view depth x scale
    const float2 uv = min(float2(base) + 0.5f * float(p.scale), float2(globals.render_size) - 0.5f) *
                      globals.inv_render_size;
    const float scale = froxel_ray_scale(uv);
    const float3 cam = globals.camera_pos.xyz;
    const float3 d = normalize(froxel_world(uv, 1.0f) - cam);
    const float3 wo = -d;
    const float t_end = guide > 0.0f ? guide * scale : TAU_FOG_FAR;

    // the dense volumes the ray crosses and the hull of their chords
    uint mask = 0u;
    float t0 = t_end;
    float t1 = 0.0f;
    float voxel = 1e30f;
    for (uint i = 0; valid && i < f.dense_count; ++i)
    {
        FogDenseVolume* v = fog_dense(f, i);
        float3 ol, dl;
        float en, ex;
        if (!fog_dense_chord(v, cam, d, 0.0f, t_end, ol, dl, en, ex)) { continue; }
        mask |= 1u << i;
        t0 = min(t0, en);
        t1 = max(t1, ex);
        voxel = min(voxel, v.voxel);
    }

    float3 S = 0.0f; // the dense in-scatter x exposure
    float3 H = 0.0f; // the grid's in-scatter x exposure the dense volumes hide
    float T = 1.0f;
    // the extinction's share per step and its first two moments in view depth
    float3 mom = 0.0f;
    if (mask != 0u)
    {
        const float step = max(voxel, (t1 - t0) / float(max(p.steps, 1u)));
        const float jitter = screen_noise(tid.xy, NOISE_FOG_DENSE).x;
        const LightMedium lm = light_medium();
        float4 grid_prev = froxel_fog_tap(f, uv, t0 / scale);
        float3 lit = 0.0f;
        uint since = 4u;
        float ts = t0;
        for (uint it = 0u; ts < t1 && it < 4u * p.steps; ++it)
        {
            const float len = min(step, t1 - ts);
            const float tm = ts + jitter * len;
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
                const float3 dl = float3(dot(v.world_to_local[0].xyz, d), dot(v.world_to_local[1].xyz, d),
                                         dot(v.world_to_local[2].xyz, d));
                if (any(abs(q) >= 1.0f))
                {
                    float3 ol2, dl2;
                    float en, ex;
                    if (fog_dense_chord(v, pos, d, 0.0f, t1 - tm, ol2, dl2, en, ex)) { skip = min(skip, en); }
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
                ts = min(tm + max(skip, 1e-3f), t1);
                const float4 grid_cur = froxel_fog_tap(f, uv, ts / scale);
                H += (1.0f - T) * (grid_cur.rgb - grid_prev.rgb);
                grid_prev = grid_cur;
                continue;
            }
            const float te = ts + len;
            const float4 grid_cur = froxel_fog_tap(f, uv, te / scale);
            if (sigma > 0.0f)
            {
                // the light at every step while bright, every 2nd / 4th as the transmittance falls
                const uint rate = T > 0.5f ? 1u : (T > 0.25f ? 2u : 4u);
                if (since >= rate)
                {
                    const float g = gs / sigma;
                    float3 Ls = dense_light(p, f, lm, pos, wo, g) * globals.exposure;
                    if ((p.flags & TAU_FROXEL_GI) != 0u)
                    {
                        float4 r, gg, b;
                        if (froxel_gi_sh(f, pos, r, gg, b))
                        {
                            Ls += float3(sh_phase_inscatter(r, wo, g), sh_phase_inscatter(gg, wo, g),
                                         sh_phase_inscatter(b, wo, g));
                        }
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
                const float z = tm / scale;
                mom += w * float3(1.0f, z, z * z);
                T *= ts_;
            }
            else { H += (1.0f - T) * (grid_cur.rgb - grid_prev.rgb); }
            grid_prev = grid_cur;
            ts = te;
            if (T < 0.01f) { break; }
        }
        // behind the dense volumes up to the surface
        const float4 grid_end = froxel_fog_tap(f, uv, t_end / scale);
        H += (1.0f - T) * (grid_end.rgb - grid_prev.rgb);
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

    // this frame's neighbourhood: the history clamped to it
    g_cur[gtid.y * TAU_FOG_DENSE_GROUP + gtid.x] = cur;
    GroupMemoryBarrierWithGroupSync();
    if (!valid) { return; }
    float4 o = cur;
    float2 od = dm;
    if (p.hist_in != 0u && p.blend < 1.0f)
    {
        // last frame's at the medium's depth (the billows lie in the volume, not on the surface behind)
        const float t_rep = dm.x > 0.0f ? dm.x * scale : (guide > 0.0f ? t_end : 100.0f);
        const float4 pc_rep = mul(globals.prev_view_proj, float4(cam + d * t_rep, 1.0f));
        // the surface behind the ray, where last frame saw it
        const float prev_guide = guide > 0.0f ? mul(globals.prev_view_proj, float4(cam + d * t_end, 1.0f)).w : 0.0f;
        if (pc_rep.w > 1e-4f)
        {
            const float2 puv = pc_rep.xy / pc_rep.w * 0.5f + 0.5f;
            if (all(puv >= 0.0f) && all(puv <= 1.0f))
            {
                const float2 huv = puv * float2(globals.render_size) / (float(p.scale) * float2(p.size));
                const float4 hd =
                    getTexture(p.hist_depth_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), huv, 0.0f);
                const bool same = prev_guide > 0.0f ? abs(hd.r - prev_guide) <= TAU_FOG_LIGHTS_DEPTH_REL * prev_guide
                                                    : hd.r <= 0.0f;
                float4 hv = getTexture(p.hist_in).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), huv, 0.0f);
                if (same && all(isfinite(hv)) && all(isfinite(hd)))
                {
                    float4 mn = cur;
                    float4 mx = cur;
                    for (int y = -1; y <= 1; ++y)
                    {
                        for (int x = -1; x <= 1; ++x)
                        {
                            const int2 q = int2(gtid.xy) + int2(x, y);
                            if (any(q < 0) || any(q >= int(TAU_FOG_DENSE_GROUP))) { continue; }
                            if (any(uint2(int2(tid.xy) + int2(x, y)) >= p.size)) { continue; }
                            const float4 v = g_cur[uint(q.y) * TAU_FOG_DENSE_GROUP + uint(q.x)];
                            mn = min(mn, v);
                            mx = max(mx, v);
                        }
                    }
                    hv.rgb *= globals.exposure / max(globals.prev_exposure, 1e-30f);
                    o = lerp(clamp(hv, mn, mx), cur, p.blend);
                    // the depth moments blended by the extinction each side brings
                    const float wh = (1.0f - p.blend) * (1.0f - hv.a) * float(hd.g > 0.0f);
                    const float wc = p.blend * (1.0f - cur.a) * float(dm.x > 0.0f);
                    if (wh + wc > 0.0f) { od = (hd.gb * wh + dm * wc) / (wh + wc); }
                }
            }
        }
    }
    getStorageImage(p.out)[tid.xy] = all(isfinite(o)) ? o : float4(0.0f, 0.0f, 0.0f, 1.0f);
    getStorageImage(p.depth_out)[tid.xy] = float4(guide, all(isfinite(od)) ? od : 0.0f, 0.0f);
}
