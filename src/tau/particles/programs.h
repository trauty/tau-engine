#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/particles/compile.h"
#include "tau/rhi/pipelines.h"

#include <string>

namespace tau { struct particle_effect_t; }

// the emitters' graphs as they run: their kernels and parameters. A changed value is in the next frame's parameters; a
// changed graph runs as it was until the cooker built its kernels and its steps of Pixel draw (pixels.h). Main thread
namespace tau::particles::detail
{
    struct program_t
    {
        asset_guid_t effect = 0;
        // particle_emitter_t::id
        u32 emitter = 0;
        // the effect's version and the library's it was last made from
        u32 version = 0;
        u32 library = 0;

        // what runs, hash 0: nothing yet; made: another number for each plan of any program
        plan_t plan;
        u32 made = 0;
        renderer::pipelines::pipeline_h update;
        renderer::pipelines::pipeline_h look;

        // waits for its kernels, hash 0: none does; pipelines::version() as they were last looked for
        plan_t next;
        u64 looked = 0;
        // the issues last logged
        std::string said;

        bool playable() const { return plan.hash != 0; }
    };

    // the program of an emitter, brought up to date; last: the one this returned before, NONE at first. It
    // stays until clear_programs, whatever becomes of the effect
    u32 update_program(asset_handle_t asset, u32 version, const particle_effect_t& effect, u32 emitter, u32 last);
    const program_t& program(u32 index);

    // the same of what an effect gives one it plays
    u32 update_child(asset_handle_t asset, u32 version, const particle_effect_t& effect, u32 child, u32 last);
    const child_plan_t& child(u32 index);
    // it is left out: a circle, too many. Logged once for a version of the effect
    void report_child(u32 index, const particle_effect_t& effect, u32 child, std::string why);

    // whether code of this hash has its kernels, the project's or the engine's
    TAU_ENGINE_API bool has_kernels(u64 hash);

    void clear_programs();
} // namespace tau::particles::detail
