#pragma once

#include "tau/defines.h"

#include <array>
#include <span>
#include <vector>

// main thread time per stage of the main loop and per game system, steady clock: always measured, kept for the last
// frames (a profiler), summed only while accumulating (reports)
// time counts to one stage at a time, the innermost: a nested scope pauses its caller's stage
// profiling builds also open a Tracy zone per stage, nested like the scopes: a zone's time without the stage zones
// inside it is its stage's row
namespace tau::cpu_timers
{
    enum class stage_e : u8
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

    constexpr u32 STAGE_COUNT = static_cast<u32>(stage_e::NONE);
    TAU_ENGINE_API const char* stage_name(stage_e stage);

    // the steady clock in ns
    u64 now_ns();
    // a game system's run (world.cpp), its name kept by its text
    void add_system(const char* name, u8 stage, u64 ns);

    // the loop's frames since the start: the running one's
    TAU_ENGINE_API u64 frame_index();

    struct system_time_t
    {
        // name(id)
        u32 name = 0;
        // game::stage_e
        u8 stage = 0;
        // a fixed stage's systems run once per step
        u16 runs = 0;
        f32 ms = 0.0f;
    };

    struct frame_t
    {
        u64 index = 0;
        // loop top to loop top
        f32 ms = 0.0f;
        std::array<f32, STAGE_COUNT> stages = {};
        // the frame outside every stage
        f32 untimed_ms = 0.0f;
        // in first-run order
        std::span<const system_time_t> systems;
    };

    constexpr u32 HISTORY = 1024;
    // the completed frames, at most HISTORY: back 0 is the newest. A frame's systems stay valid until the next frame
    // completes
    TAU_ENGINE_API u32 history_size();
    TAU_ENGINE_API frame_t history(u32 back);
    // a system's name by id, kept for the process (a game library's after its unload)
    TAU_ENGINE_API const char* name(u32 id);

    // sums only while on (a warm-up runs before), turning it on clears them
    TAU_ENGINE_API void accumulate(bool on);
    TAU_ENGINE_API u32 frames();
    // "frame" (loop top to loop top), the stages in loop order, then "untimed" (the frame outside every stage);
    // per frame over the frames counted
    TAU_ENGINE_API std::vector<result_t> results();
} // namespace tau::cpu_timers
