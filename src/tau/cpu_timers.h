#pragma once

#include "tau/defines.h"

#include <vector>

// main thread time per stage of the main loop, steady clock: always measured, summed only while accumulating
// time counts to one stage at a time, the innermost: a nested scope pauses its caller's stage
// profiling builds also open a Tracy zone per stage, nested like the scopes: a zone's time without the stage zones
// inside it is its stage's row
namespace tau::cpu_timers
{
    enum class stage_e : u8_t
    {
        // the frame slot's GPU wait and the swapchain acquire
        WAIT,
        EVENTS,
        ASSETS,
        FIXED,
        // the UI callback: the editor's UI, the runner's hooks
        UI,
        // update systems, tweens, clip players, physics interpolation
        SYSTEMS,
        // animation poses, transform propagation, cameras
        TRANSFORMS,
        SCENE_SYNC,
        // settings, deletion queue, view globals, command buffer begin
        RENDER_PREP,
        // the features' build calls (table uploads included)
        GRAPH_BUILD,
        GRAPH_COMPILE,
        // globals fill-in and command recording
        GRAPH_RECORD,
        // command buffer end, submit, present
        SUBMIT,
        // the post render callback: the editor's other windows, the runner's hooks
        POST_RENDER,
        NONE,
    };

    // the stage until the scope ends, then the one before it again
    struct scope_t
    {
        explicit scope_t(stage_e stage);
        ~scope_t();
        scope_t(const scope_t&) = delete;
        scope_t& operator=(const scope_t&) = delete;

        stage_e prev;
    };

    // the main loop's top: closes the last frame, no stage runs
    void begin_frame();
    // switches the running stage at the current scope level
    void set(stage_e stage);

    struct result_t
    {
        const char* name = "";
        f64 mean_ms = 0.0;
        f64 max_ms = 0.0;
    };

    // sums only while on (a warm-up runs before), turning it on clears them
    TAU_ENGINE_API void accumulate(bool on);
    TAU_ENGINE_API u32_t frames();
    // "frame" (loop top to loop top), the stages in loop order, then "untimed" (the frame outside every stage);
    // per frame over the frames counted
    TAU_ENGINE_API std::vector<result_t> results();
} // namespace tau::cpu_timers
