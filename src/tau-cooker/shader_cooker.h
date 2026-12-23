#pragma once

#include "tau/defines.h"
#include "tau/nodes/library.h"

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace tau::cooker::shader
{
    // what a cooked shader depends on besides its files: the format, the Slang version and its options
    std::string identity();

    enum class cook_status_e
    {
        FAILED,
        COOKED,
        SKIPPED, // import only module, no pipeline
    };

    // one shader file of a batch
    struct job_t
    {
        std::string input_path;
        std::string output_path;
        // cook only if the module imports this file (an engine pass cooked against a project's classes)
        std::string require_import;
        // made anew at every edit of a graph: a third of the cook for less to read in a debugger
        bool quick = false;
        // each kernel's cook milliseconds from the last cook, by name<class>: the pool's order
        std::unordered_map<std::string, u32> last_ms;

        cook_status_e status = cook_status_e::FAILED;
        // every file Slang read for this module, itself included: the real dependency set
        std::vector<std::filesystem::path> dependencies;
        // a [MaterialClass] module: its struct's name, and whether it implements IShadedClass
        std::string class_name;
        bool class_shaded = false;
        // what Slang said where it failed
        std::string diagnostics;
        // this cook's milliseconds per kernel
        std::unordered_map<std::string, u32> kernel_ms;
    };

    struct batch_t
    {
        // every input dir: they and each folder below holding a .slang are the search paths
        std::vector<std::string> dirs;
        // the run's class structs in id order: what generic entries are specialised for
        std::vector<std::string> classes;
        // at most this many workers, 0: by cores and memory
        u32 max_workers = 0;
    };

    // every file's front end on this thread, every kernel on workers with their own Slang sessions (this thread one of
    // them), largest first by last_ms; each file written as a serial cook would write it
    void cook(const batch_t& batch, std::vector<job_t>& jobs);

    // the [ParticleNode] functions of files under dirs and every file Slang read for them; false: one does not compile
    // or a function cannot be a node, logged
    bool read_nodes(const std::vector<std::string>& dirs, const std::vector<std::string>& files,
                    std::vector<nodes::def_t>& out, std::vector<std::filesystem::path>& dependencies);
} // namespace tau::cooker::shader
