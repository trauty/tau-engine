#pragma once

#include "tau/assets/shader.h"
#include "tau/assets/shader_format.h"
#include "tau/defines.h"

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace tau::cooker::shader
{
    // false if Slang cannot run the way the cooker relies on, then no shader cooks
    bool init();

    // fingerprints the shared struct sizes (gpu_structs.h) for the cook cache
    u64_t core_layout_stamp();

    struct kernel_t
    {
        shader_kernel_header_t header;
        std::vector<u32> vert;
        std::vector<u32> frag;
        std::vector<u32> comp;
    };

    struct slang_compilation_res_t
    {
        std::vector<kernel_t> kernels;
        std::vector<shader_module_info_t> shader_types;

        // a [MaterialClass] module: its layout only, no entry points
        bool is_class = false;
        // a [MaterialClass] struct implementing IShadedClass
        bool class_shaded = false;
        bool success = false;

        // a .slang others import that draws nothing, not an error
        bool no_entry_point = false;

        // every file Slang read for this module, itself included: the real dependency set
        std::vector<std::filesystem::path> dependencies;
    };

    // require_import: a file the module's import closure must hold, else it is skipped (no_entry_point)
    // classes: the run's class structs in id order, what generic entries are specialised for
    slang_compilation_res_t compile_slang_to_spirv(const std::string& module_name, const std::string& file_path,
                                                   const std::string& source_code,
                                                   const std::vector<std::string>& input_dirs,
                                                   const std::string& require_import = {},
                                                   const std::vector<std::string>& classes = {});
    // false: logged, the old file kept
    bool write_taushader(const std::string& output_path, const slang_compilation_res_t& res);

    enum class cook_status_e
    {
        COOKED,
        SKIPPED, // import only module, no pipeline
        FAILED,
    };

    struct cook_options_t
    {
        // cook only if the module imports this file (an engine pass cooked against a project's classes)
        std::string require_import;
        // a [MaterialClass] module: its struct's name
        std::string* out_class = nullptr;
        // and whether it implements IShadedClass
        bool* out_shaded = nullptr;
        // the run's class structs in id order
        const std::vector<std::string>* classes = nullptr;
    };

    cook_status_e cook_shader(const std::string& input_path, const std::string& output_path,
                              const std::vector<std::string>& input_dirs,
                              std::vector<std::filesystem::path>& out_dependencies, const cook_options_t& options = {});
} // namespace tau::cooker::shader