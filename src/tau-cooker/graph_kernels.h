#pragma once

#include "tau-cooker/cookers.h"
#include "tau/defines.h"
#include "tau/nodes/library.h"
#include "tau/particles/effect.h"

#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

// the node graphs of a tree: the functions they may use, the particle effects' emitters as shader sources
namespace tau::cooker::graphs
{
    // the .slang files with a [ParticleNode] under the include dirs (the engine's), then the input dirs, each by path
    std::vector<std::string> node_files(const cook_env_t& env);

    struct effect_t
    {
        std::filesystem::path path;
        std::string vfs_path;
        // among the run's named sources
        bool named = false;
        // from cook_env_t::unsaved: the editor shows what is wrong with it
        bool unsaved = false;
        particle_effect_t effect;
    };

    // an emitter some code is of
    struct owner_t
    {
        // into graphs_t::effects
        u32 effect = 0;
        // particle_emitter_t::id
        u32 emitter = 0;
        // each source line's node, 0: none
        std::vector<u32> lines;
    };

    // an emitter's steps as code, once for all with the same (particles/compile.h)
    struct code_t
    {
        u64 hash = 0;
        // under env.generated_dir
        std::string source;
        std::vector<owner_t> owners;
    };

    // an emitter's steps of Pixel that compiled last
    struct kept_t
    {
        std::string effect;
        u32 emitter = 0;
        u64 hash = 0;
        std::vector<u32> lines;
    };

    struct graphs_t
    {
        std::vector<effect_t> effects;
        // Spawn, Update and Look: a shader each
        std::vector<code_t> kernels;
        // Pixel, by hash: a module each of the one shader that draws the sprites; hash 0: there are none
        std::vector<code_t> pixels;
        u64 draw = 0;
        std::string draw_source;
        // of a named run: what an emitter goes on with while its graph has an issue
        std::vector<kept_t> kept;
    };

    // every effect under the input dirs, its code's sources written where they changed; the engine's effects for Pixel
    // only, their kernels are its own. A graph with an issue has none, logged for the named effects, full: for every
    // one and nothing is kept. false: a source could not be written
    bool generate(const cook_env_t& env, const nodes::library_t& library,
                  const std::vector<std::filesystem::path>& named, bool full, bool all, graphs_t& out);
    // the shader of Pixel for what is in pixels; false: as above
    bool write_draw(const cook_env_t& env, graphs_t& graphs);
    // for the next named run
    bool save_kept(const cook_env_t& env, const graphs_t& graphs);
    // generated sources no effect has any more
    void sweep(const cook_env_t& env, const graphs_t& graphs);

    // what is wrong with a node (or an emitter) of an effect
    struct issue_t
    {
        std::string effect;
        u32 node = 0;
        std::string text;
        // the code's that did not compile
        u64 code = 0;

        bool operator==(const issue_t&) const = default;
    };
    // of a kernels' source that did not compile, for each emitter it is of
    std::vector<issue_t> issues_of(const graphs_t& graphs, const nodes::library_t& library, const code_t& code,
                                   const std::string& diagnostics);

    // compiles sources on their own: what the compiler has against each, empty: nothing
    using compile_fn_t = std::function<std::vector<std::string>(std::span<const std::string> sources)>;
    // the shader of Pixel did not: the emitters at fault leave it, or go back to what is kept of them. Where the
    // compiler does not say whose fault it is, each is compiled alone
    std::vector<issue_t> drop_failed(const cook_env_t& env, const nodes::library_t& library, graphs_t& graphs,
                                     const std::string& diagnostics, const compile_fn_t& compile);
} // namespace tau::cooker::graphs
