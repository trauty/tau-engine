#pragma once

#include "tau-cooker/cookers.h"
#include "tau/defines.h"

#include <string>
#include <vector>

// the project's material classes: found before the cook, a generated module that switches over them, the cooked list
namespace tau::cooker::classes
{
    struct class_t
    {
        std::string source;
        std::string vfs_path;
        // the [MaterialClass] struct
        std::string name;
        // what `import` names: the file's stem
        std::string module;
        u64_t guid = 0;
        // an IShadedClass
        bool shaded = false;
    };

    // [MaterialClass] files under the include dirs (the engine's), then the input dirs, each by path
    // false: over TAU_MATERIAL_CLASS_MAX or two classes share a name
    bool discover(const cook_env_t& env, std::vector<class_t>& out);

    enum class write_e
    {
        SAME,
        WRITTEN,
        FAILED, // logged, the old file kept
    };

    // writes the module only when its text changed
    write_e write_module(const std::vector<class_t>& classes, const std::string& path);

    // overrides: source paths of the engine passes cooked against the list
    write_e write_list(const std::vector<class_t>& classes, std::vector<std::string> overrides,
                       const std::string& path);
} // namespace tau::cooker::classes
