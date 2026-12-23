#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/nodes/program.h"
#include "tau/nodes/types.h"
#include "tau/particles/effect.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau::nodes
{
    struct def_t;
    struct library_t;
} // namespace tau::nodes

// an emitter's graph as Slang: the nodes and links that differ from particle to particle are the code, every other
// value a field of its parameters. The cooker builds the code's kernels, named by its hash; the engine makes the same
// code to find them and fills the parameters, so a changed value needs no build, nor one that a source or the game
// sets, and emitters that differ in values only share theirs. The steps of Pixel are code of their own: one shader
// draws the sprites of all emitters (pixels.h)
namespace tau::particles::detail
{
    using nodes::issue_t;

    // the generated code's entries
    inline constexpr std::string_view KERNEL_UPDATE = "cs_update";
    inline constexpr std::string_view KERNEL_LOOK = "cs_look";

    // an emitter's lists of steps, in the order they run
    struct list_t
    {
        const char* name;
        std::vector<nodes::node_t> particle_emitter_t::* steps;
    };
    TAU_ENGINE_API std::span<const list_t> lists();
    // whether a list has what a step of it, or a value read by one, is handed
    TAU_ENGINE_API bool works_in(const nodes::def_t& def, size_t list);
    // whether links set this field of an emitter
    TAU_ENGINE_API bool takes_link(std::string_view field);

    // a link from a step of Start Others to an emitter: its output, the emitter's input
    inline constexpr std::string_view STARTS = "starts";
    inline constexpr std::string_view STARTED_BY = "started_by";
    // the step whose particles start an emitter's, by its place; nullopt: the CPU bears them, or the link leads nowhere
    struct starter_t
    {
        // into the effect's
        u32 emitter = 0;
        // into its Start Others
        u32 step = 0;
    };
    TAU_ENGINE_API std::optional<starter_t> starter_of(const particle_effect_t& effect,
                                                       const particle_emitter_t& emitter);
    // when such a step does: TAU_PARTICLE_ON_HIT ..
    TAU_ENGINE_API u32 starts_on(const nodes::def_t& def);
    // whether a field counts for an emitter, by what starts it: a rate for those that living ones start, ..
    TAU_ENGINE_API bool applies(const particle_effect_t& effect, const particle_emitter_t& emitter,
                                std::string_view field, const nodes::library_t& library);

    // the parameters as the kernels read them, but for what is only known as they are uploaded
    struct block_t
    {
        struct texture_ref_t
        {
            // into bytes, the uint of its bindless id
            u32 offset = 0;
            asset_t<texture_t> texture;
        };
        struct curve_ref_t
        {
            // into bytes, the uint3 a Curve or a Gradient is made of
            u32 offset = 0;
            // into keys
            u32 first = 0;
            u32 count = 0;
        };

        std::vector<u8> bytes;
        std::vector<f32> keys;
        std::vector<texture_ref_t> textures;
        std::vector<curve_ref_t> curves;
    };

    // when an emitter bears how many
    struct settings_t
    {
        f32 rate = 0.0f;
        f32 burst = 0.0f;
        f32 interval = 0.0f;
        f32 hits = 0.0f;
        f32 lifetime = 0.0f;
        f32 lifetime_random = 0.0f;
        f32 delay = 0.0f;
        f32 duration = 0.0f;
    };
    settings_t settings_of(const particle_emitter_t& emitter);

    // what an emitter's graph does but for its kernels
    struct plan_t
    {
        struct feed_t
        {
            // the frame's register
            u32 from = 0;
            nodes::type_e is = nodes::type_e::FLOAT;
            nodes::type_e as = nodes::type_e::FLOAT;
            // into the block
            u32 offset = 0;
        };
        struct setting_feed_t
        {
            u32 from = 0;
            nodes::type_e is = nodes::type_e::FLOAT;
            f32 settings_t::* to = nullptr;
        };
        struct start_t
        {
            u32 node = 0;
            // TAU_PARTICLE_ON_HIT ..
            u32 on = 0;
        };

        // the kernels', 0: none
        u64 hash = 0;
        // its steps' of Pixel, 0: none; where their parameters begin in the block
        u64 pixel = 0;
        u32 pixel_offset = 0;
        // both with the exposed values as the effect has them, at its start
        block_t block;
        settings_t settings;
        nodes::program_t frame;
        std::vector<feed_t> feeds;
        std::vector<setting_feed_t> setting_feeds;
        // its steps of Start Others, as its kernels number them
        std::vector<start_t> starts;
        // what bears its particles, 0: the CPU: an emitter's id, that one's step; emitters from here to one of the
        // CPU's
        u32 started_by = 0;
        u32 started_step = 0;
        u32 level = 0;

        // whether what sets these exposed values (a bit each) needs a block and settings of its own
        bool differs(u64 set) const { return frame.moment || (frame.uses & set) != 0; }
    };
    // a plan's block and settings after its frame ran into registers; block: the plan's or one fed before, true: a
    // curve got more keys than it had, the old ones are left behind
    bool feed(const plan_t& plan, std::span<const nodes::passed_t> registers, block_t& block);
    void feed(const plan_t& plan, std::span<const nodes::passed_t> registers, settings_t& settings);

    struct code_t
    {
        std::string text;
        // each line's node, 0: none
        std::vector<u32> lines;
    };

    struct compiled_t
    {
        // empty with issues
        code_t kernels;
        // a module (pixel_name) with a struct of the same name; empty: no steps of Pixel
        code_t pixel;
        plan_t plan;
        std::vector<issue_t> issues;
    };

    TAU_ENGINE_API compiled_t compile(const particle_effect_t& effect, u32 emitter, const nodes::library_t& library);

    // what an effect gives one it plays
    struct child_plan_t
    {
        struct feed_t
        {
            // the exposed value's name
            std::string input;
            u32 from = 0;
            nodes::type_e is = nodes::type_e::FLOAT;
        };

        nodes::program_t frame;
        std::vector<feed_t> feeds;
        std::vector<issue_t> issues;
    };
    TAU_ENGINE_API child_plan_t compile_child(const particle_effect_t& effect, u32 child,
                                              const nodes::library_t& library);

    // a new id for every emitter, node, effect and exposed value without one or with another's (the later in the
    // lists); links keep to the first
    TAU_ENGINE_API void give_ids(particle_effect_t& effect);

    // a step or a value node, null: of something else or gone
    TAU_ENGINE_API const nodes::node_t* node_of(const particle_effect_t& effect, u32 id);

    // where a node, an emitter, .. is, for a message: "Smoke > Update > Gravity"; empty: none has the id
    TAU_ENGINE_API std::string place_of(const particle_effect_t& effect, u32 id, const nodes::library_t& library);

    TAU_ENGINE_API std::string pixel_name(u64 hash);

    // the path its cooked kernels go by, as if the code were an asset of the namespace; no source is there
    TAU_ENGINE_API std::string kernels_path(std::string_view name_space, u64 hash);
    // as of the shader that draws the sprites with everyone's steps of Pixel
    TAU_ENGINE_API std::string draw_path(std::string_view name_space, u64 hash);
    TAU_ENGINE_API bool is_kernels_path(std::string_view vfs_path);
} // namespace tau::particles::detail
