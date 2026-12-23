#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/particles/compile.h"
#include "tau/rhi/pipelines.h"

#include <string>
#include <vector>

namespace tau { struct particle_effect_t; }

// the emitters' graphs as they run: their kernels and parameters. A changed value is in the next frame's parameters; a
// changed graph runs as it was until the cooker built its kernels. Main thread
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

        // what runs, 0: nothing yet
        u64 hash = 0;
        renderer::pipelines::pipeline_h update;
        renderer::pipelines::pipeline_h look;
        std::vector<u8> params;
        std::vector<compiled_t::texture_ref_t> textures;

        // waits for its kernels, 0: none does; pipelines::version() as they were last looked for
        u64 next_hash = 0;
        u64 looked = 0;
        std::vector<u8> next_params;
        std::vector<compiled_t::texture_ref_t> next_textures;
        // the issues last logged
        std::string said;

        bool playable() const { return hash != 0; }
    };

    // the program of an emitter with steps, brought up to date; last: the one this returned before, NONE at first. It
    // stays until clear_programs, whatever becomes of the effect
    u32 update_program(asset_handle_t asset, u32 version, const particle_effect_t& effect, u32 emitter, u32 last);
    const program_t& program(u32 index);
    void clear_programs();
} // namespace tau::particles::detail
