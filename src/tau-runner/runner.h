#pragma once

#include "tau-runner/noise.h"
#include "tau-runner/stress.h"
#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/render/settings.h"

#include <string>
#include <vector>

namespace tau { struct world_t; }

// measurement runs: fixed size, frame count, HDR dump, pass timings
namespace tau::runner
{
    struct options_t
    {
        std::string scene;
        std::string camera;
        // --walk=CAMERA,SECONDS: from --camera's place to the camera tagged CAMERA over SECONDS of the frame clock
        // (position lerped, rotation slerped), then held there
        std::string walk_to;
        f32 walk_seconds = 0.0f;
        u32_t width = 0;
        u32_t height = 0;
        // on the frame clock after loading, then exit
        u32_t frames = 0;
        // the frame clock's rate (--fps) for --frames and --stability: histories kept in seconds see this frame time
        f32 fps = 144.0f;
        // --auto-move=M_PER_S along the camera's forward, --auto-turn=RAD_PER_S about world up (positive: forward turns
        // from +x towards +z); on a 1 / camera_fps step per frame (--camera-fps, 0: the frame clock)
        f32 auto_move = 0.0f;
        f32 auto_turn = 0.0f;
        f32 camera_fps = 60.0f;
        // --seed: frame::set_noise_seed
        u32_t seed = 0;
        // --history-rate=HZ: frame::set_history_rate (the histories' frame counts pinned to this rate)
        f32 history_rate = 0.0f;
        // --stability=N [--warmup=N] [--noise-dump=FILE] [--noise-ref=FILE] [--turn-ref]
        noise::config_t stability;
        // PREFIX_hdr.bin: last SceneColor, RGBA16F, 16 B header
        std::string dump_hdr;
        // PREFIX_ldr.bin: the final output after every pass, 4 bytes per texel, 16 B header
        std::string dump_ldr;
        // PREFIX_rayhit.bin: the ray view's float4 (t, geometric normal) per pixel, t = -1 on a miss, 16 B header;
        // PREFIX_rayhit_masked.bin: a byte per pixel, 1 where the hit's material is alpha masked; needs a ray view
        std::string dump_rayhit;
        // PREFIX_albedo.bin ... PREFIX_depth.bin
        std::string dump_gbuffer;
        // PREFIX_albedo.bin ... PREFIX_depth.bin as --dump-gbuffer writes them (no motion): copied over the G-buffer
        // every frame before the lighting reads it
        std::string gbuffer_from;
        // > 0: every view's exposure multiplier (the reference diffs' 1 / k)
        f32 exposure_mult = 0.0f;
        // --display-gain=X: frame::set_display_gain (the reference's display EV over the exposure)
        f32 display_gain = 1.0f;
        // --smaa-input=FILE: SMAA reads this RGBA8 image (a --dump-ldr style file, the run's size) instead of the
        // display image (smaa::set_input_override)
        std::string smaa_input;
        // --probe-query=x,y,z (repeatable, 10 at most): the GI's irradiance there for 6 normals after the last frame
        // (--frames), luminance printed, pre-exposed (the HDR dump's units)
        std::vector<vec3> probe_query;
        // --irr-volume=CX,CY,CZ,SX,SY,SZ[,NX,NY,NZ] (repeatable): a local irradiance volume entity added once loaded,
        // the box's centre and full size (axis-aligned), probes per axis (default 10)
        struct volume_t
        {
            vec3 center;
            vec3 size;
            u32_t probes[3] = {10, 10, 10};
        };
        std::vector<volume_t> volumes;
        // --refl-probe=CX,CY,CZ,SX,SY,SZ[,PX,PY,PZ] (repeatable): a reflection probe entity added once loaded, the
        // box's centre and full size (axis-aligned), the capture point (default the centre)
        struct refl_probe_t
        {
            vec3 center;
            vec3 size;
            vec3 capture;
        };
        std::vector<refl_probe_t> refl_probes;
        // the primary view's debug view (shaded, distance, normal, instance); none: the frame's default
        bool has_view = false;
        renderer::frame::debug_view_e view = renderer::frame::DEFAULT_DEBUG_VIEW;
        bool timings = false;
        // GPU allocations by group once the load settled
        bool memory_table = false;
        // wall seconds after loading
        f64 quit_after = 0.0;
        // every clip player held at this time (seconds), negative: they play
        f64 anim_time = -1.0;
        // needs --size
        bool headless = false;
        // + sync, errors fail the run
        bool validation = false;
        // load librenderdoc
        bool renderdoc = false;
        // RenderDoc capture of this counted frame (1-based)
        u32_t capture_frame = 0;
        // --churn=N, --movers=M[,AMPLITUDE]
        stress::config_t stress;
        // --preset, --set
        renderer::settings::args_t settings;
    };

    bool parse(i32 argc, char** argv, i32 first, options_t& out);

    bool select_camera(world_t& world, const std::string& name);

    // before engine::run
    void start(const options_t& options);

    // what start() made, before the engine shuts down
    void stop();
    bool succeeded();
} // namespace tau::runner
