#pragma once

#include "tau-cooker/cookers.h"
#include "tau/defines.h"
#include "tau/nodes/library.h"

#include <filesystem>
#include <string>
#include <vector>

// the node graphs of a tree: the functions they may use, the particle effects' emitters as shader sources
namespace tau::cooker::graphs
{
    // the .slang files with a [ParticleNode] under the include dirs (the engine's), then the input dirs, each by path
    std::vector<std::string> node_files(const cook_env_t& env);

    // an emitter's graph as code, once for all with the same (particles/compile.h)
    struct kernels_t
    {
        u64 hash = 0;
        // under env.generated_dir
        std::string source;
        std::string vfs_path;
        // the first effect with it
        std::filesystem::path effect;
        // one of them is among the run's named sources
        bool named = false;
    };
    // of every effect under the input dirs, their sources written where they changed; a graph with an issue has none,
    // logged for the named effects, all: for every one. false: a source could not be written
    bool generate(const cook_env_t& env, const nodes::library_t& library,
                  const std::vector<std::filesystem::path>& named, bool all, std::vector<kernels_t>& out);
    // generated sources no effect has any more
    void sweep(const cook_env_t& env, const std::vector<kernels_t>& used);
} // namespace tau::cooker::graphs
