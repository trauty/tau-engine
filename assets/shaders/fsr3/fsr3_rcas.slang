// FSR 3.1's sharpening after the accumulation (render/post/fsr3.h): FSR 1's RCAS (fsr1/ffx_fsr1.h, 32-bit) on this
// frame's upscaled colour into the output, as the SDK's ffx_fsr3upscaler_rcas.h (not vendored: it includes ffx_core.h
// by the SDK's own relative path) does it: 64 threads, 16x16 pixels a group
import tau_globals;
import tau_view;

#include "tau/rhi/shader_shared.h"

#include "fsr3_bindless.hlsl"

#define FSR_RCAS_F 1
#define FSR_RCAS_DENOISE 1

// clamped: the 3x3 cross reads past the edges
FfxFloat32x4 FsrRcasLoadF(FfxInt32x2 p)
{
    const FfxInt32x2 hi = FfxInt32x2(g_fsr3.upscale_size) - 1;
    return getTexture(g_fsr3.s_rcas_input).Load(int3(clamp(p, FfxInt32x2(0, 0), hi), 0));
}
// the HDR is pre-exposed: no input scaling
void FsrRcasInputF(inout FfxFloat32 r, inout FfxFloat32 g, inout FfxFloat32 b) {}

#include "fsr1/ffx_fsr1.h"

void fsr3_rcas_pixel(FfxUInt32x2 pos)
{
    if (any(pos >= g_fsr3.upscale_size)) { return; }
    FfxFloat32x3 c;
    FsrRcasF(c.r, c.g, c.b, pos, FfxUInt32x4(asuint(g_fsr3.rcas_sharpness), 0u, 0u, 0u));
    StoreUpscaledOutput(pos, c);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_fsr3_rcas(uint3 local: SV_GroupThreadID, uint3 group: SV_GroupID)
{
    fsr3_begin();
    // a quad-friendly order inside each 8x8 quarter
    FfxUInt32x2 pos = ffxRemapForQuad(local.x) + FfxUInt32x2(group.x << 4u, group.y << 4u);
    fsr3_rcas_pixel(pos);
    pos.x += 8u;
    fsr3_rcas_pixel(pos);
    pos.y += 8u;
    fsr3_rcas_pixel(pos);
    pos.x -= 8u;
    fsr3_rcas_pixel(pos);
}
