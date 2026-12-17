#pragma once

#include "tau/defines.h"

// --stability: the temporal noise of the display luma (the HDR x 2^-1 through the ACES fit, sRGB, Rec.709 luma, 0..255)
// over the measured frames after a warm-up, the GI history's frame counts
namespace tau::runner::noise
{
    struct config_t
    {
        // measured frames after the warm-up; 0: off
        u32 frames = 0;
        u32 warmup = 300;
    };

    bool start(const config_t& config);
    // counted frames (0-based) up to the last one read back
    u32 length();
    // before the counted frame builds
    void before_frame(u32 frame);
    // after each frame: takes the finished readbacks; true once the results are printed, ok false on a failure
    bool after_frame(bool& ok);
} // namespace tau::runner::noise
