// how much of its own emission a flickering instance shows (flicker_t; Instance.flags' two dim bytes), 1 for the others
module tau_glow;

#include "tau/rhi/shader_shared.h"

// now: what the screen, mirrors and the path tracer see
public float instance_glow(uint flags)
{ return 1.0f - float((flags >> TAU_INSTANCE_DIM_SHIFT) & 0xFFu) * (1.0f / 255.0f); }

// on the average: what the GI and the reflection probes keep
public float instance_steady_glow(uint flags)
{ return 1.0f - float(flags >> TAU_INSTANCE_STEADY_DIM_SHIFT) * (1.0f / 255.0f); }
