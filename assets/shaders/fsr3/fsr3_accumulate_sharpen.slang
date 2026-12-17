// FSR 3.1's accumulation pass with RCAS after it (render/post/fsr3.h): the output is RCAS's to write
#define FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING 1

import tau_globals;
import tau_view;

#include "tau/rhi/shader_shared.h"

#include "fsr3_bindless.hlsl"
#include "fsr3upscaler/ffx_fsr3upscaler_common.h"
#include "fsr3upscaler/ffx_fsr3upscaler_sample.h"
#include "fsr3upscaler/ffx_fsr3upscaler_upsample.h"
#include "fsr3upscaler/ffx_fsr3upscaler_reproject.h"
#include "fsr3upscaler/ffx_fsr3upscaler_accumulate.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_fsr3_accumulate_sharpen(int2 tid: SV_DispatchThreadID)
{
    fsr3_begin();
    Accumulate(tid);
}
