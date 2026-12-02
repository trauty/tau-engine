#pragma once

#include "tau/defines.h"

#include <string>

// --stability: the temporal noise of the display luma (the HDR x 2^-1 through the ACES fit, sRGB, Rec.709 luma, 0..255)
// over the measured frames after a warm-up, the A / B noise against another seed's run on the same camera path
// (--noise-dump / --noise-ref), the moving frame against the still pose (--turn-ref), the GI history's frame counts
namespace tau::runner::noise
{
    struct config_t
    {
        // measured frames after the warm-up; 0: off
        u32_t frames = 0;
        u32_t warmup = 300;
        // the measured frames' luma, FP16 per pixel, frame after frame, no header
        std::string dump;
        // another run's dump: each frame's difference against it
        std::string ref;
        // after the measured frames: the camera stops, the pose is held for the warm-up's frames, then the last moving
        // frame is compared with the still one
        bool turn_ref = false;
    };

    bool start(const config_t& config);
    // counted frames (0-based) up to the last one read back
    u32_t length();
    // the camera stops for the turn-ref hold
    bool camera_moves(u32_t frame);
    // before the counted frame builds
    void before_frame(u32_t frame);
    // after each frame: takes the finished readbacks; true once the results are printed, ok false on a failure
    bool after_frame(bool& ok);
} // namespace tau::runner::noise
