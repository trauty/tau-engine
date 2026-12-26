#pragma once

#include "tau-runner/noise.h"
#include "tau-runner/stress.h"
#include "tau/defines.h"
#include "tau/engine.h"
#include "tau/render/frame.h"
#include "tau/render/measure.h"

#include <string>
#include <vector>

namespace tau { struct world_t; }

// measurement runs: fixed size, frame count, HDR dump, pass and stage timings, shader statistics
namespace tau::runner
{
    // --switch-preset=FRAME,NAME: select_preset at that counted frame (0: the first)
    struct preset_switch_t
    {
        u32 frame = 0;
        std::string preset;
    };

    struct options_t
    {
        std::string scene;
        std::string camera;
        // --walk=CAMERA,SECONDS: from --camera's place to the camera tagged CAMERA over SECONDS of the frame clock
        // (position lerped, rotation slerped), then held there
        std::string walk_to;
        f32 walk_seconds = 0.0f;
        u32 width = 0;
        u32 height = 0;
        // on the frame clock after loading, then exit
        u32 frames = 0;
        // the frame clock's rate (--fps) for --frames and --stability: histories kept in seconds see this frame time
        f32 fps = 144.0f;
        // --auto-move=M_PER_S along the camera's forward, --auto-turn=RAD_PER_S about world up (positive: forward turns
        // from +x towards +z); on a 1 / camera_fps step per frame (--camera-fps, 0: the frame clock)
        f32 auto_move = 0.0f;
        f32 auto_turn = 0.0f;
        f32 camera_fps = 60.0f;
        // --cross-links=carry|cut: the auto-moved camera teleports through a view link where its near plane reaches
        // the link's surface (a test driver, not a game's crossing): carry rebases the main view (entity::teleport with
        // the link's through), cut only moves it (the history's jump detection)
        enum class cross_e
        {
            OFF,
            CUT,
            CARRY
        };
        cross_e cross_links = cross_e::OFF;
        // --seed=N (noise_seed), --exposure-mult=X
        renderer::measure::switches_t measure;
        // --stability=N
        noise::config_t stability;
        // PREFIX_hdr.bin: last SceneColor, RGBA16F, 16 B header
        std::string dump_hdr;
        // PREFIX_ldr.bin: the final output after every pass, 4 bytes per texel, 16 B header
        std::string dump_ldr;
        // the main view's debug view (--view=KEY, the debug view list's keys); none: the frame's default
        bool has_view = false;
        renderer::frame::debug_view_e view = renderer::frame::DEFAULT_DEBUG_VIEW;
        // GPU passes, CPU stages and heap allocations per frame, after a warm-up
        bool timings = false;
        // --shader-stats[=FILTER]: the compiler's statistics of every pipeline whose name holds FILTER, at the end
        bool shader_stats = false;
        std::string shader_stats_filter;
        // GPU allocations by group at the end of the run
        bool memory_table = false;
        // --user-dir=PATH: the game's user:// folder; empty: one of the runner's in the project, emptied at the start
        // (a run never depends on the last one's saves and options)
        std::string user_dir;
        // --audio=PATH: what the run mixed, a WAV (32 bit float stereo at 48 kHz) by the frame clock; nothing is heard
        std::string audio;
        // wall seconds after loading
        f64 quit_after = 0.0;
        // --timings averages from here on
        f64 timing_warmup = 0.0;
        // every clip player held at this time (seconds), negative: they play
        f64 anim_time = -1.0;
        // needs --size
        bool headless = false;
        // + sync, errors fail the run
        bool validation = false;
        // load librenderdoc
        bool renderdoc = false;
        // RenderDoc capture of this counted frame (1-based)
        u32 capture_frame = 0;
        // --churn=N, --movers=M[,AMPLITUDE], --animate-lights, --dir-light-turn=DEG_PER_S[,START_DEG[,SECONDS]]
        stress::config_t stress;
        // --preset, --set, --no-ray-query, --no-mesh-shader, --compat
        engine::args_t args;
        std::vector<preset_switch_t> preset_switches;
    };

    bool parse(i32 argc, char** argv, i32 first, options_t& out);
    // the flags after <project>
    std::string usage();

    bool select_camera(world_t& world, const std::string& name);

    // before engine::run
    void start(const options_t& options);

    // what start() made, before the engine shuts down
    void stop();
    bool succeeded();
} // namespace tau::runner
