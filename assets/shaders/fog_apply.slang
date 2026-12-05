// the volumetric fog over the lit image (volumetrics.h): colour x transmittance + in-scattered radiance at each pixel's
// view depth (the sky at the grid's far end), the height fog beyond the grid behind it (tau_fog.slang fog_at), the
// dense volumes' march over the grid (fog_dense.slang: its in-scatter less the grid's it hides, its transmittance),
// the per-pixel lights' in-scatter (fog_lights.slang); the transparent surfaces are drawn over the result and fogged
// at their own depth (transparent.slang)
import tau_fog;
import tau_globals;

#include "tau/rhi/shader_shared.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_fog_apply(uint3 tid: SV_DispatchThreadID)
{
    const FogApplyParams p = getBufferAs<FogApplyParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    FogData* f = fog_data();
    const float4 c = getStorageImage(p.in_color)[tid.xy];
    const float depth = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
    float d = 0.0f;
    if (depth > 0.0f)
    {
        const float4 w4 = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, depth, 1.0f));
        d = mul(globals.view_proj, float4(globals.camera_pos.xyz + w4.xyz / w4.w, 1.0f)).w;
    }
    float4 fog;
    if (f != nullptr && (f.flags & TAU_FOG_DENSE_MARCH) != 0u)
    {
        // the grid, the march inside it, the height fog beyond both
        const float4 near = froxel_fog(f, uv, d);
        const float4 dense = fog_dense_at(f, tid.xy, d);
        const float4 beyond = fog_beyond(f, uv, d);
        const float t = near.a * dense.a;
        fog = float4(near.rgb + dense.rgb + t * beyond.rgb, t * beyond.a);
    }
    else { fog = fog_at(f, uv, d); }
    fog.rgb += fog_pixel_lights(f, tid.xy, d);
    float4 o;
    if (p.view == TAU_DEBUG_VIEW_FOG_INSCATTER) { o = float4(fog.rgb, 1.0f); }
    else if (p.view == TAU_DEBUG_VIEW_FOG_TRANSMITTANCE) { o = float4(fog.aaa, 1.0f); }
    else { o = float4(c.rgb * fog.a + fog.rgb, c.a); }
    getStorageImage(p.out_color)[tid.xy] = all(isfinite(o)) ? o : float4(0.0f, 0.0f, 0.0f, c.a);
}
