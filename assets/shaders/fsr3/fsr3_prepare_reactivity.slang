// FSR 3.1's reactivity pass (render/post/fsr3.h)
import tau_globals;
import tau_view;

#include "tau/rhi/shader_shared.h"

#include "fsr3_bindless.hlsl"
#include "fsr3upscaler/ffx_fsr3upscaler_common.h"
#include "fsr3upscaler/ffx_fsr3upscaler_prepare_reactivity.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_fsr3_prepare_reactivity(int2 tid: SV_DispatchThreadID)
{
    fsr3_begin();
    PrepareReactivity(tid);
}
