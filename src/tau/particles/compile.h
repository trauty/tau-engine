#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    struct particle_effect_t;
    struct texture_t;
} // namespace tau
namespace tau::nodes { struct library_t; }

// an emitter's graph as Slang: its nodes and links are the code, every value a field of its parameters. The cooker
// builds the code's kernels, named by its hash; the engine makes the same code to find them and fills the parameters,
// so a changed value needs no build and emitters that differ in values only share theirs
namespace tau::particles::detail
{
    // the generated code's entries
    inline constexpr std::string_view KERNEL_UPDATE = "cs_update";
    inline constexpr std::string_view KERNEL_LOOK = "cs_look";

    struct issue_t
    {
        // the node or the emitter at fault
        u32 node = 0;
        std::string text;
    };

    struct compiled_t
    {
        struct texture_ref_t
        {
            // into params, the uint of its bindless id
            u32 offset = 0;
            asset_t<texture_t> texture;
        };

        // empty with issues
        std::string source;
        u64 hash = 0;
        // each source line's node, 0: none
        std::vector<u32> lines;
        std::vector<u8> params;
        // those set, all others hold none
        std::vector<texture_ref_t> textures;
        std::vector<issue_t> issues;
    };

    // of an emitter with steps
    TAU_ENGINE_API compiled_t compile(const particle_effect_t& effect, u32 emitter, const nodes::library_t& library);

    // a new id for every emitter and node without one or with another's (the later in the lists); links keep to the
    // first
    TAU_ENGINE_API void give_ids(particle_effect_t& effect);

    // the path its cooked kernels go by, as if the code were an asset of the namespace; no source is there
    TAU_ENGINE_API std::string kernels_path(std::string_view name_space, u64 hash);
    TAU_ENGINE_API bool is_kernels_path(std::string_view vfs_path);
} // namespace tau::particles::detail
