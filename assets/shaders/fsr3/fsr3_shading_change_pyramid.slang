// FSR 3.1's shading change pyramid pass (render/post/fsr3.h)
import tau_globals;
import tau_view;

#include "tau/rhi/shader_shared.h"

#include "fsr3_bindless.hlsl"
#include "fsr3upscaler/ffx_fsr3upscaler_common.h"
#include "fsr3upscaler/ffx_fsr3upscaler_shading_change_pyramid.h"

[shader("compute")]
[numthreads(256, 1, 1)]
void cs_fsr3_shading_change_pyramid(uint3 gid: SV_GroupID, uint index: SV_GroupIndex)
{
    fsr3_begin();
    ComputeShadingChangePyramid(gid, index);
}
