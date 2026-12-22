// tau's reactive mask for FSR 3.1 (render/post/fsr3.h), AMD's generated mask (the SDK's autogen reactive pass with its
// documented flags: tonemap, the largest channel, a threshold): where transparent surfaces changed the image, their
// motion is not the G-buffer's and the history weighs less. Particles by how much they cover: thin smoke changes the
// image too little for the threshold
import tau_globals;
import tau_view;

#include "tau/rhi/shader_shared.h"

#include "fsr3_bindless.hlsl"
#include "fsr3upscaler/ffx_fsr3upscaler_common.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_fsr3_reactive(uint2 tid: SV_DispatchThreadID)
{
    fsr3_begin();
    if (any(tid >= g_fsr3.render_size)) { return; }
    const FfxFloat32x3 opaque = Tonemap(getTexture(g_fsr3.s_opaque).Load(int3(tid, 0)).rgb);
    const FfxFloat32x3 composite = Tonemap(LoadInputColor(tid));
    const FfxFloat32x3 delta = abs(composite - opaque);
    const FfxFloat32 change = max(delta.x, max(delta.y, delta.z));
    FfxFloat32 reactive = change < g_fsr3.reactive_threshold ? 0.0f : g_fsr3.reactive_value;
    if (g_fsr3.covered != 0u)
    {
        const float covered = 1.0f - saturate(getTexture(g_fsr3.s_color).Load(int3(tid, 0)).a);
        reactive = max(reactive, min(covered * 1.5f, 1.0f));
    }
    getStorageImage(g_fsr3.u_reactive)[tid] = FfxFloat32x4(reactive, 0.0f, 0.0f, 0.0f);
}
