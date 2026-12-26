// decals: oriented boxes blended into a surface right after its class evaluated it, in every context that evaluates
// materials, with no pass or blend state of their own. Binned into a camera-centred world grid (decal_grid.slang)
// whose cascades every reader derives from the grid's own centre (DecalRefs.center: a view region's surfaces read the
// main view's grid).
module tau_decals;

__exported import tau_material;
import decal;
import tau_world_grid;

#include "tau/rhi/shader_shared.h"

uint decal_grid_cell(DecalRefs r, float3 pos)
{ return world_grid_cell(pos, r.center, TAU_DECAL_GRID_BASE_CELL, TAU_DECAL_GRID_CELL_WORDS); }

uint decal_grid_count(DecalRefs r, uint cell) { return world_grid_count((uint*)r.grid, cell); }

// the cell's k-th decal, the top of the stack first (decal_grid.slang)
uint decal_grid_id(DecalRefs r, uint cell, uint k) { return world_grid_id((uint*)r.grid, cell, k); }

float3 to_decal(DecalRecord* d, float4 p)
{ return float3(dot(d.to_decal[0], p), dot(d.to_decal[1], p), dot(d.to_decal[2], p)); }

// the receive group of an instance's surfaces
public uint decal_receive(Instance inst)
{ return (inst.flags & TAU_INSTANCE_DYNAMIC) != 0u ? TAU_DECAL_RECEIVE_DYNAMIC : TAU_DECAL_RECEIVE_STATIC; }

// a decal's box holds pos (with a margin of `margin` box sizes): the resolve's classification sends the tiles with such
// a pixel to the resolve with decal code
public bool decals_touch(DecalRefs r, float3 pos, float margin)
{
    if (r.count == 0u) { return false; }
    const uint cell = decal_grid_cell(r, pos);
    if (cell == ~0u) { return false; }
    const uint n = decal_grid_count(r, cell);
    const float4 p = float4(pos, 1.0f);
    for (uint k = 0u; k < n; k++)
    {
        const float3 q = to_decal((DecalRecord*)r.decals + decal_grid_id(r, cell, k), p);
        if (all(q > -margin) && all(q < 1.0f + margin)) { return true; }
    }
    return false;
}

// how many decals cover pos (debug view)
public uint decals_covering(DecalRefs r, float3 pos)
{
    if (r.count == 0u) { return 0u; }
    const uint cell = decal_grid_cell(r, pos);
    if (cell == ~0u) { return 0u; }
    const uint n = decal_grid_count(r, cell);
    const float4 p = float4(pos, 1.0f);
    uint covering = 0u;
    for (uint k = 0u; k < n; k++)
    {
        const float3 q = to_decal((DecalRecord*)r.decals + decal_grid_id(r, cell, k), p);
        if (all(q > 0.0f) && all(q < 1.0f)) { covering++; }
    }
    return covering;
}

// the decals the grid lists at pos, overflow: more touch its cell (debug view)
public uint decals_listed(DecalRefs r, float3 pos, out bool overflow)
{
    const uint cell = r.count == 0u ? ~0u : decal_grid_cell(r, pos);
    overflow = world_grid_overflow((uint*)r.grid, cell);
    return world_grid_count((uint*)r.grid, cell);
}

float4 decal_sample(uint tex, uint sampler, float2 uv, float2 dx, float2 dy)
{ return getTexture(tex).SampleGrad(getSampler(sampler), uv, dx, dy); }

// parallax occlusion mapping in decal space: the view ray from the surface down into the height field (1 = the surface,
// 0 = depth below it), a few steps by angle, then a linear refinement; v towards the eye in decal-space units, so the
// march is right for stretched boxes too
float2 decal_parallax(uint tex, uint sampler, float depth_q, float2 uv, float3 v, float2 dx, float2 dy)
{
    if (v.z <= 1e-5f) { return uv; }
    // v flipped: uv.y runs down
    const float2 full = float2(-v.x, v.y) / v.z * depth_q;
    const int n = int(lerp(32.0f, 8.0f, saturate(v.z / length(v))));
    const float layer = 1.0f / float(n);
    const float2 delta = full * layer;
    float2 cur = uv;
    float depth = 0.0f;
    float h = 1.0f - decal_sample(tex, sampler, cur, dx, dy).r;
    for (int i = 0; i < n && depth < h; i++)
    {
        cur += delta;
        depth += layer;
        h = 1.0f - decal_sample(tex, sampler, cur, dx, dy).r;
    }
    const float2 prev = cur - delta;
    const float after = h - depth;
    const float before = (1.0f - decal_sample(tex, sampler, prev, dx, dy).r) - (depth - layer);
    const float w = after / min(after - before, -1e-5f);
    return lerp(cur, prev, saturate(w));
}

// blends every decal covering s.position into o, in draw order; s.instance names the surface's instance, receive its
// group (decal_receive), | TAU_DECAL_CONTEXT_GI in a GI context. Texture gradients: the surface's world footprint
// (dpdx / dpdy) onto the box's axes; contexts without one (zero) get an isotropic footprint of the lookup's width and
// no parallax. eye: the parallax's (the viewer's camera); parallax false: none (a ray's footprint)
public void apply_decals<L : ITexLookup>(DecalRefs r, float3 eye, SurfaceInput s, float3 dpdx_in, float3 dpdy_in,
                                         uint receive, L tex, inout MaterialSample o, bool parallax = true)
{
    float glow = 0.0f;
    apply_decals(r, eye, s, dpdx_in, dpdy_in, receive, tex, o, glow, parallax);
}

// apply_decals, and glow: the share of the emission a light-backed decal's glow holds (blended like the emission)
public void apply_decals<L : ITexLookup>(DecalRefs r, float3 eye, SurfaceInput s, float3 dpdx_in, float3 dpdy_in,
                                         uint receive, L tex, inout MaterialSample o, inout float glow,
                                         bool parallax = true)
{
    if (r.count == 0u) { return; }
    const uint cell = decal_grid_cell(r, s.position);
    if (cell == ~0u) { return; }
    const uint n = decal_grid_count(r, cell);
    if (n == 0u) { return; }

    float3 dpdx = dpdx_in;
    float3 dpdy = dpdy_in;
    const bool screen = parallax && any(dpdx_in != 0.0f);
    if (all(dpdx_in == 0.0f) && all(dpdy_in == 0.0f))
    {
        const float w = tex.uv_width(s.uv).x;
        const float3 a = abs(s.geo_normal.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
        const float3 t = normalize(cross(a, s.geo_normal));
        dpdx = t * w;
        dpdy = cross(s.geo_normal, t) * w;
    }
    const float4 p = float4(s.position, 1.0f);
    for (uint k = 0u; k < n; k++)
    {
        // bottom to top; the box test reads only the matrix, the rest field by field where it is used
        DecalRecord* d = (DecalRecord*)r.decals + decal_grid_id(r, cell, n - 1u - k);
        const float4 r0 = d.to_decal[0];
        const float4 r1 = d.to_decal[1];
        const float4 r2 = d.to_decal[2];
        const float3 q = float3(dot(r0, p), dot(r1, p), dot(r2, p));
        if (any(q <= 0.0f) || any(q >= 1.0f)) { continue; }
        // attached: its parent's slots only; the others: a receive group shared with the surface
        const uint flags = d.flags;
        if ((flags & TAU_DECAL_ATTACHED) != 0u ? s.instance - d.parent_first >= d.parent_count
                                                : (flags & receive & TAU_DECAL_RECEIVE_ALL) == 0u)
        {
            continue;
        }
        const MaterialRow row = getBufferAs<MaterialRow>(globals.material_rows)[d.material];
        Decal* m = (Decal*)(globals.material_heap + row.data);

        const float angle_fade = d.angle_fade;
        const float cosz = dot(s.normal, normalize(r2.xyz));
        float alpha = d.opacity * m.color.a * saturate((cosz - angle_fade) / max(1.0f - angle_fade, 1e-3f)) *
                      saturate(d.end_fade * (1.0f - abs(2.0f * q.z - 1.0f)));
        if (m.round) { alpha *= saturate((0.25f - dot(q.xy - 0.5f, q.xy - 0.5f)) * 40.0f); }
        if (alpha <= 1.0f / 255.0f) { continue; }

        const uint sampler = m.tex_sampler;
        float2 uv = float2(q.x, 1.0f - q.y);
        const float2 dx = float2(dot(dpdx, r0.xyz), -dot(dpdx, r1.xyz));
        const float2 dy = float2(dot(dpdy, r0.xyz), -dot(dpdy, r1.xyz));
        const uint height_tex = m.height_tex;
        const float parallax = m.parallax_depth;
        if (screen && height_tex != BINDLESS_NONE && parallax > 0.0f)
        {
            // metres into box depths: the box is 1 / |row 2| deep
            const float3 v = eye - s.position;
            uv = decal_parallax(height_tex, sampler, parallax * length(r2.xyz), uv,
                                float3(dot(r0.xyz, v), dot(r1.xyz, v), dot(r2.xyz, v)), dx, dy);
            // the ray left the box sideways: nothing of the decal there
            if (any(uv < 0.0f) || any(uv > 1.0f)) { continue; }
        }

        float3 albedo = m.color.rgb;
        const uint albedo_tex = m.albedo_tex;
        if (albedo_tex != BINDLESS_NONE)
        {
            const float4 a = decal_sample(albedo_tex, sampler, uv, dx, dy);
            albedo *= a.rgb;
            alpha *= a.a;
            if (alpha <= 1.0f / 255.0f) { continue; }
        }
        const float4 weights = m.weights;
        o.albedo = lerp(o.albedo, albedo, alpha * weights.x);

        const uint normal_tex = m.normal_tex;
        const uint detail_tex = m.detail_tex;
        const bool has_normal = normal_tex != BINDLESS_NONE;
        const bool has_detail = detail_tex != BINDLESS_NONE && m.detail_strength > 0.0f;
        if ((has_normal || has_detail) && weights.y > 0.0f)
        {
            // the decal's tangent frame on this surface: its x axis made perpendicular to the normal, the box's -y
            // (dP/dv) for the bitangent: their normal maps have y down the image, a glTF material's up it
            float3 tn = has_normal ? decode_normal_map(decal_sample(normal_tex, sampler, uv, dx, dy))
                                   : float3(0.0f, 0.0f, 1.0f);
            if (has_detail)
            {
                // tiles per metre: the box's size along x / y is 1 / |row|
                const float2 tiles = float2(1.0f / length(r0.xyz), 1.0f / length(r1.xyz)) * m.detail_scale;
                const float3 dn =
                    decode_normal_map(decal_sample(detail_tex, sampler, uv * tiles, dx * tiles, dy * tiles));
                // UDN blend
                tn = float3(tn.xy + dn.xy * m.detail_strength, tn.z);
            }
            const float3 nrm = o.normal;
            const float3 t = normalize(r0.xyz - nrm * dot(nrm, r0.xyz));
            float3 b = cross(nrm, t);
            if (dot(b, r1.xyz) > 0.0f) { b = -b; }
            const float3 nd = normalize(t * tn.x + b * tn.y + nrm * max(tn.z, 1e-3f));
            if (!any(isnan(nd))) { o.normal = normalize(lerp(o.normal, nd, alpha * weights.y)); }
        }

        float rough = m.roughness;
        float metal = m.metallic;
        const uint orm_tex = m.orm_tex;
        if (orm_tex != BINDLESS_NONE)
        {
            const float4 mr = decal_sample(orm_tex, sampler, uv, dx, dy);
            rough *= mr.g;
            metal *= mr.b;
        }
        const float wz = alpha * weights.z;
        o.roughness = clamp(lerp(o.roughness, rough, wz), 0.02f, 1.0f);
        o.metallic = saturate(lerp(o.metallic, metal, wz));

        // no emission of its own: the surface keeps its own; a light-backed one in a GI context: its area light
        // carries it
        const float3 emission = m.emission * m.emission_nits;
        const bool light_backed = (flags & TAU_DECAL_LIGHT) != 0u && (receive & TAU_DECAL_CONTEXT_GI) != 0u;
        if (weights.w > 0.0f && any(emission > 0.0f) && !light_backed)
        {
            float3 em = emission;
            const uint emission_tex = m.emission_tex;
            if (emission_tex != BINDLESS_NONE) { em *= decal_sample(emission_tex, sampler, uv, dx, dy).rgb; }
            o.emission = lerp(o.emission, em, alpha * weights.w);
            glow = lerp(glow, (flags & TAU_DECAL_LIGHT) != 0u && any(em > 0.0f) ? 1.0f : 0.0f, alpha * weights.w);
        }
    }
}
