#pragma once

#include "tau-cooker/cookers.h"
#include "tau/assets/class_list_format.h"
#include "tau/defines.h"

#include <string>
#include <vector>

// the project's material and particle classes: found before the cook, a generated module per kind that switches over
// them, the cooked list
namespace tau::cooker::classes
{
    struct class_t
    {
        std::string source;
        std::string vfs_path;
        class_kind_e kind = class_kind_e::MATERIAL;
        // the attribute's struct
        std::string name;
        // what `import` names: the file's stem
        std::string module;
        u64 guid = 0;
        // an IShadedClass
        bool shaded = false;
        // an IParticlePixel
        bool pixel = false;
    };

    // [MaterialClass] and [ParticleClass] files under the include dirs (the engine's), then the input dirs, each by
    // path; a class's id is its place among its kind
    // false: too many of a kind or two classes share a name
    bool discover(const cook_env_t& env, std::vector<class_t>& out);

    enum class write_e
    {
        SAME,
        WRITTEN,
        FAILED, // logged, the old file kept
    };

    // writes the kind's module only when its text changed
    write_e write_module(const std::vector<class_t>& classes, class_kind_e kind, const std::string& path);

    // overrides: shader guids of the engine passes cooked against the list
    write_e write_list(const std::vector<class_t>& classes, std::vector<u64> overrides, const std::string& path);
} // namespace tau::cooker::classes
