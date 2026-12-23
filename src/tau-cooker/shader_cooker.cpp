#include "shader_cooker.h"

#include "slang-tag-version.h"
#include "tau-cooker/cookers.h"
#include "tau/assets/shader.h"
#include "tau/assets/shader_format.h"
#include "tau/bytes.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <slang-com-ptr.h>
#include <slang.h>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

namespace tau::cooker::shader
{
    namespace
    {
        // the main thread's; each worker creates its own
        Slang::ComPtr<slang::IGlobalSession> global_session;

        // scalar, row-major (mul(M, v)), named entry points, SPIR-V 1.6
        // - compiled with debug info always: the level moves Slang's code
        // - kept by a Debug cooker or the shader_debug_info option (RenderDoc / Nsight / GPU-AV source), else stripped
        constexpr i32 OPTIMIZATION = SLANG_OPTIMIZATION_LEVEL_MAXIMAL;
        constexpr i32 DEBUG_INFO = SLANG_DEBUG_INFO_LEVEL_STANDARD;
#ifdef TAU_SHADER_DEBUG_INFO
        constexpr bool KEEP_DEBUG_INFO = true;
        constexpr i32 QUICK_DEBUG_INFO = DEBUG_INFO;
#else
        constexpr bool KEEP_DEBUG_INFO = false;
        // of a quick job: most of spirv-opt's time is the variables'
        constexpr i32 QUICK_DEBUG_INFO = SLANG_DEBUG_INFO_LEVEL_MINIMAL;
#endif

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

            // a class module: its layout only, no entry points
            bool is_class = false;
            // a [MaterialClass] struct implementing IShadedClass
            bool class_shaded = false;
            bool success = false;

            // a .slang others import that draws nothing, not an error
            bool no_entry_point = false;
        };
    } // namespace

    std::string identity()
    {
        return "shader" + std::to_string(TAU_SHADER_VERSION) + ".o" + std::to_string(OPTIMIZATION) + ".g" +
               std::to_string(DEBUG_INFO) + "." + std::to_string(QUICK_DEBUG_INFO) +
               (KEEP_DEBUG_INFO ? "" : ".stripped") + ".slang-" + SLANG_TAG_VERSION;
    }

    // validation and optimisation live in the glslang library Slang loads beside itself
    // without it Slang skips both quietly or loads a mismatched one from PATH, so the cook stops
    bool init()
    {
        // once per run, on the first shader: starting Slang is most of a run that cooks none
        static std::optional<bool> ready;
        if (ready) { return *ready; }
        ready = false;

        SlangGlobalSessionDesc global_desc = {};
        if (SLANG_FAILED(slang::createGlobalSession(&global_desc, global_session.writeRef())))
        {
            TAU_LOG_ERROR("SHADER_COOKER", "Could not create the Slang global session");
            return false;
        }

        if (SLANG_FAILED(global_session->checkPassThroughSupport(SLANG_PASS_THROUGH_GLSLANG)))
        {
            TAU_LOG_ERROR("SHADER_COOKER",
                          "Slang cannot load slang-glslang, which it validates and optimises SPIR-V with. It "
                          "belongs next to the cooker; rebuilding copies it there");
            return false;
        }

        TAU_LOG_INFO("SHADER_COOKER", "Slang {}", global_session->getBuildTagString());
        ready = true;
        return true;
    }

    // Swapchain maps to VK_FORMAT_UNDEFINED, so an unknown alias needs its own check
    bool map_alias_to_format(const std::string& alias, VkFormat& out)
    {
// the alias vocabulary lives in shader_shared.h
#define TAU_FORMAT_ALIAS(name, format)                                                                                 \
    if (alias == #name)                                                                                                \
    {                                                                                                                  \
        out = format;                                                                                                  \
        return true;                                                                                                   \
    }

        TAU_RENDER_TARGET_FORMATS(TAU_FORMAT_ALIAS)

#undef TAU_FORMAT_ALIAS

        return false;
    }

    bool parse_blend_mode(const std::string& name, blend_mode_e& out)
    {
        if (name == "Opaque")
        {
            out = blend_mode_e::SOLID;
            return true;
        }
        if (name == "TransparentAlpha")
        {
            out = blend_mode_e::TRANSPARENT_ALPHA;
            return true;
        }
        if (name == "TransparentAdd")
        {
            out = blend_mode_e::TRANSPARENT_ADD;
            return true;
        }
        if (name == "TransparentMult")
        {
            out = blend_mode_e::TRANSPARENT_MULT;
            return true;
        }
        if (name == "TransparentDual")
        {
            out = blend_mode_e::TRANSPARENT_DUAL;
            return true;
        }
        if (name == "TransparentPremultiplied")
        {
            out = blend_mode_e::TRANSPARENT_PREMULTIPLIED;
            return true;
        }
        if (name == "TransparentLayer")
        {
            out = blend_mode_e::TRANSPARENT_LAYER;
            return true;
        }
        return false;
    }

    shader_member_type_e classify_member(slang::TypeReflection* type)
    {
        using Kind = slang::TypeReflection::Kind;
        using Scalar = slang::TypeReflection::ScalarType;

        const Kind kind = type->getKind();

        auto from_scalar = [](Scalar scalar, u32 components) -> shader_member_type_e
        {
            switch (scalar)
            {
            case Scalar::Float32:
                switch (components)
                {
                case 1: return shader_member_type_e::FLOAT;
                case 2: return shader_member_type_e::FLOAT2;
                case 3: return shader_member_type_e::FLOAT3;
                case 4: return shader_member_type_e::FLOAT4;
                default: return shader_member_type_e::UNKNOWN;
                }
            case Scalar::Int32: return components == 1 ? shader_member_type_e::INT : shader_member_type_e::UNKNOWN;
            case Scalar::UInt32: return components == 1 ? shader_member_type_e::UINT : shader_member_type_e::UNKNOWN;
            case Scalar::Bool: return components == 1 ? shader_member_type_e::BOOL : shader_member_type_e::UNKNOWN;
            default: return shader_member_type_e::UNKNOWN;
            }
        };

        if (kind == Kind::Scalar) { return from_scalar(type->getScalarType(), 1); }
        if (kind == Kind::Vector)
        {
            return from_scalar(type->getScalarType(), static_cast<u32>(type->getElementCount()));
        }

        return shader_member_type_e::UNKNOWN;
    }

    std::string attribute_name(slang::UserAttribute* attr)
    {
        std::string name = attr && attr->getName() ? attr->getName() : "";
        if (name.size() > 9 && name.compare(name.size() - 9, 9, "Attribute") == 0) { name.erase(name.size() - 9); }
        return name;
    }

    // ray_alpha: set by [RayAlpha]
    void read_member_attributes(slang::VariableReflection* var, shader_member_t& member, const std::string& full_name,
                                bool& ray_alpha)
    {
        if (!var) { return; }

        const bool is_scalar_uint = (member.type == shader_member_type_e::UINT);
        const bool is_scalar_int = (member.type == shader_member_type_e::INT);
        const bool is_vec3_or_4 =
            (member.type == shader_member_type_e::FLOAT3 || member.type == shader_member_type_e::FLOAT4);

        auto set_edit = [&](shader_member_edit_e edit, const char* attr_name, bool allowed, const char* requires_what)
        {
            if (!allowed)
            {
                TAU_LOG_WARN("SHADER_COOKER", "Property '{}' is marked [{}] but is not {}, ignored", full_name,
                             attr_name, requires_what);
                return;
            }
            member.edit = edit;
        };

        for (u32 i = 0; i < var->getUserAttributeCount(); i++)
        {
            slang::UserAttribute* attr = var->getUserAttributeByIndex(i);
            if (!attr || !attr->getName()) { continue; }

            const std::string name = attribute_name(attr);
            if (name == "Hidden") { member.edit = shader_member_edit_e::HIDDEN; }
            else if (name == "RayAlpha") { ray_alpha = true; }
            else if (name == "Texture")
            {
                set_edit(shader_member_edit_e::TEXTURE, "Texture", is_scalar_uint, "a uint");
            }
            else if (name == "Sampler")
            {
                set_edit(shader_member_edit_e::SAMPLER, "Sampler", is_scalar_uint, "a uint");
            }
            else if (name == "Color")
            {
                set_edit(shader_member_edit_e::COLOR, "Color", is_vec3_or_4, "a float3 or float4");
            }
            else if (name == "Enum")
            {
                set_edit(shader_member_edit_e::ENUM, "Enum", is_scalar_uint || is_scalar_int, "an int or uint");

                size_t len = 0;
                if (const char* names = attr->getArgumentValueString(0, &len))
                {
                    member.enum_names.assign(names, len);
                    if (member.enum_names.size() >= SHADER_MEMBER_ENUM_NAMES_MAX)
                    {
                        TAU_LOG_WARN("SHADER_COOKER", "Enum labels for '{}' exceed {} chars -- truncated", full_name,
                                     SHADER_MEMBER_ENUM_NAMES_MAX - 1);
                        member.enum_names.resize(SHADER_MEMBER_ENUM_NAMES_MAX - 1);
                    }
                }
            }
            else if (name == "Range")
            {
                f32 lo = 0.0f;
                f32 hi = 0.0f;
                if (attr->getArgumentValueFloat(0, &lo) == SLANG_OK && attr->getArgumentValueFloat(1, &hi) == SLANG_OK)
                {
                    if (hi > lo)
                    {
                        member.range_min = lo;
                        member.range_max = hi;
                    }
                    else
                    {
                        TAU_LOG_WARN("SHADER_COOKER", "Range on '{}' is not increasing ({} -> {}), ignored", full_name,
                                     lo, hi);
                    }
                }
            }
            else if (name == "Tooltip")
            {
                size_t len = 0;
                if (const char* text = attr->getArgumentValueString(0, &len))
                {
                    member.tooltip.assign(text, len);
                    if (member.tooltip.size() >= SHADER_MEMBER_TOOLTIP_MAX)
                    {
                        member.tooltip.resize(SHADER_MEMBER_TOOLTIP_MAX - 1);
                    }
                }
            }
        }
    }

    // a leaf field's initialiser into `defaults` at its offset; none: zero
    void read_default(slang::VariableReflection* var, const shader_member_t& member, std::vector<u8>& defaults)
    {
        Slang::ComPtr<ISlangBlob> blob;
        if (!var || SLANG_FAILED(var->getDefaultValueBlob(blob.writeRef())) || !blob) { return; }
        if (blob->getBufferSize() != member.size || member.offset + member.size > defaults.size())
        {
            TAU_LOG_WARN("SHADER_COOKER", "The initialiser of '{}' ({} bytes) does not fit the field ({}), ignored",
                         member.name, blob->getBufferSize(), member.size);
            return;
        }
        std::memcpy(defaults.data() + member.offset, blob->getBufferPointer(), member.size);
    }

    // ray_alpha: the [RayAlpha] members' name hashes
    void flatten_members(slang::TypeLayoutReflection* type_layout, const std::string& prefix, u32 base_offset,
                         tau::flat_map_t<shader_member_t>& members, std::vector<u8>& defaults,
                         std::vector<u32>& ray_alpha)
    {
        u32 field_count = type_layout->getFieldCount();
        for (u32 i = 0; i < field_count; i++)
        {
            slang::VariableLayoutReflection* field = type_layout->getFieldByIndex(i);
            std::string field_name = field->getVariable()->getName();
            std::string full_name = prefix.empty() ? field_name : prefix + "_" + field_name;
            u32 field_offset = base_offset + static_cast<u32>(field->getOffset());
            slang::TypeLayoutReflection* field_type_layout = field->getTypeLayout();

            if (field_type_layout->getType()->getKind() == slang::TypeReflection::Kind::Struct)
            {
                flatten_members(field_type_layout, full_name, field_offset, members, defaults, ray_alpha);
            }
            else
            {
                shader_member_t member;
                member.name = full_name;
                member.offset = field_offset;
                member.size = static_cast<u32>(field_type_layout->getSize());
                member.type = classify_member(field_type_layout->getType());
                bool marked = false;
                read_member_attributes(field->getVariable(), member, full_name, marked);
                read_default(field->getVariable(), member, defaults);
                const u32 hash = tau::hash_string(full_name);
                members[hash] = member;
                if (marked) { ray_alpha.push_back(hash); }
            }
        }
    }

    // the [RayAlpha] marks into the module's three offsets; false on a misplaced mark
    bool resolve_ray_alpha(shader_module_info_t& info, const std::vector<u32>& marks)
    {
        bool ok = true;
        auto fail = [&](const std::string& why)
        {
            TAU_LOG_ERROR("SHADER_COOKER", "'{}': {}", info.name, why);
            ok = false;
        };
        if (!marks.empty() && info.kind != shader_kind_e::MATERIAL_CLASS)
        {
            fail("[RayAlpha] marks a material class's fields only");
            return false;
        }

        auto take = [&](u32& slot, const shader_member_t& member, u32 offset, const char* what)
        {
            if (slot != SHADER_NO_FIELD) { fail(std::format("a second [RayAlpha] {} ('{}')", what, member.name)); }
            slot = offset;
        };
        bool has_sampler_field = false;
        for (auto [hash, member] : info.members) { has_sampler_field |= member.edit == shader_member_edit_e::SAMPLER; }
        for (const u32 hash : marks)
        {
            const shader_member_t& member = *info.members.find(hash);
            if (member.edit == shader_member_edit_e::TEXTURE)
            {
                take(info.ray_alpha_texture, member, member.offset, "texture");
            }
            else if (member.edit == shader_member_edit_e::SAMPLER)
            {
                take(info.ray_alpha_sampler, member, member.offset, "sampler");
            }
            else if (member.type == shader_member_type_e::FLOAT)
            {
                take(info.ray_alpha_scale, member, member.offset, "scale");
            }
            else if (member.type == shader_member_type_e::FLOAT4)
            {
                take(info.ray_alpha_scale, member, member.offset + 12, "scale");
            }
            else
            {
                fail(std::format("[RayAlpha] on '{}': mark a [Texture], a [Sampler], a float or a float4 (its alpha)",
                                 member.name));
            }
        }
        if (info.ray_alpha_sampler != SHADER_NO_FIELD && info.ray_alpha_texture == SHADER_NO_FIELD)
        {
            fail("a [RayAlpha] sampler without a [RayAlpha] texture");
        }
        if (info.ray_alpha_texture != SHADER_NO_FIELD && info.ray_alpha_sampler == SHADER_NO_FIELD && has_sampler_field)
        {
            fail("a [RayAlpha] texture without its sampler: mark its [Sampler] [RayAlpha] too");
        }
        return ok;
    }

    // gpu_structs.h sizes: C++ static_asserts, Slang checked here
    namespace
    {
        struct gpu_size_t
        {
            const char* name;
            u32 size;
        };

#define TAU_GPU_SIZE_ENTRY(T, n) gpu_size_t{#T, n},
        constexpr gpu_size_t GPU_SIZES[] = {TAU_GPU_STRUCT_SIZES(TAU_GPU_SIZE_ENTRY)};
#undef TAU_GPU_SIZE_ENTRY

        bool gpu_sizes_checked = false;
        bool gpu_sizes_ok = true;
    } // namespace

    // returns false on any mismatch. runs once per process, the verdict sticks for every later shader
    bool verify_core_layouts(slang::ProgramLayout* layout)
    {
        if (layout == nullptr) { return true; }
        if (gpu_sizes_checked)
        {
            if (gpu_sizes_ok) { return true; }

            // a shader that sees none of the shared types is unaffected
            for (const gpu_size_t& entry : GPU_SIZES)
            {
                if (layout->findTypeByName(entry.name) != nullptr)
                {
                    TAU_LOG_ERROR("SHADER_COOKER", "Not cooked: the shared struct layouts disagree (see above)");
                    return false;
                }
            }
            return true;
        }

        bool all_ok = true;
        bool saw_any = false;
        for (const gpu_size_t& entry : GPU_SIZES)
        {
            slang::TypeReflection* type = layout->findTypeByName(entry.name);
            if (type == nullptr) { continue; }
            slang::TypeLayoutReflection* type_layout = layout->getTypeLayout(type, slang::LayoutRules::Default);
            if (type_layout == nullptr) { continue; }
            saw_any = true;

            const u32 size = static_cast<u32>(type_layout->getSize());
            const u32 stride = static_cast<u32>(type_layout->getStride());
            if (size != entry.size || stride != entry.size)
            {
                TAU_LOG_ERROR("SHADER_COOKER",
                              "{} is {} bytes (stride {}) in Slang but {} in gpu_structs.h: the shaders would read "
                              "its fields from the wrong place",
                              entry.name, size, stride, entry.size);
                all_ok = false;
            }
        }

        if (!saw_any) { return true; }

        gpu_sizes_checked = true;
        gpu_sizes_ok = all_ok;
        if (all_ok) { TAU_LOG_INFO("SHADER_COOKER", "Shared struct sizes agree between C++ and Slang"); }
        return all_ok;
    }

    // finds the struct carrying [MaterialClass], [DecalClass], [HdrEffect] or [DisplayEffect] by walking declarations
    // Slang lists only used parameters, and a parameter struct reached via getMaterial<T>() is not one
    std::vector<shader_module_info_t> reflect_slang_layout(slang::ProgramLayout* layout,
                                                           slang::DeclReflection* module_decl, bool& out_valid)
    {
        std::vector<shader_module_info_t> res;
        if (module_decl == nullptr) { return res; }

        const u32 child_count = module_decl->getChildrenCount();
        for (u32 i = 0; i < child_count; i++)
        {
            slang::DeclReflection* decl = module_decl->getChild(i);
            if (!decl || decl->getKind() != slang::DeclReflection::Kind::Struct) { continue; }

            slang::TypeReflection* target_type = decl->getType();
            if (!target_type) { continue; }

            bool found = false;
            shader_module_info_t info;
            info.name = target_type->getName() ? target_type->getName() : "Unknown";

            for (u32 attr_idx = 0; attr_idx < target_type->getUserAttributeCount() && !found; attr_idx++)
            {
                slang::UserAttribute* attr = target_type->getUserAttributeByIndex(attr_idx);
                const std::string name = attribute_name(attr);
                if (name == "MaterialClass")
                {
                    found = true;
                    info.kind = shader_kind_e::MATERIAL_CLASS;
                }
                else if (name == "HdrEffect" || name == "DisplayEffect")
                {
                    found = true;
                    info.kind = name == "HdrEffect" ? shader_kind_e::HDR_EFFECT : shader_kind_e::DISPLAY_EFFECT;
                }
                else if (name == "DecalClass")
                {
                    found = true;
                    info.kind = shader_kind_e::DECAL_CLASS;
                }
            }
            if (!found) { continue; }

            slang::TypeLayoutReflection* struct_layout = layout->getTypeLayout(target_type);
            if (struct_layout == nullptr)
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': could not lay out the parameter struct", info.name);
                out_valid = false;
                continue;
            }
            info.size = static_cast<u32>(struct_layout->getSize());
            info.defaults.assign(info.size, 0);
            std::vector<u32> ray_alpha;
            flatten_members(struct_layout, "", 0, info.members, info.defaults, ray_alpha);
            if (!resolve_ray_alpha(info, ray_alpha)) { out_valid = false; }
            // texture ids exist at run time only: a [Texture] field starts as none
            for (auto [name_hash, member] : info.members)
            {
                if (member.edit != shader_member_edit_e::TEXTURE) { continue; }
                u32 value = 0;
                std::memcpy(&value, info.defaults.data() + member.offset, sizeof(value));
                if (value == TAU_BINDLESS_NONE) { continue; }
                TAU_LOG_ERROR("SHADER_COOKER",
                              "'{}': [Texture] field '{}' has an initialiser ({:#x}), drop it: a texture "
                              "starts as none",
                              info.name, member.name, value);
                out_valid = false;
            }

            TAU_LOG_DEBUG("SHADER_COOKER", "Discovered parameter struct: {} (size: {} bytes)", info.name, info.size);
            res.push_back(info);
        }

        // the format holds one parameter layout, a second would vanish
        if (res.size() > 1)
        {
            TAU_LOG_ERROR("SHADER_COOKER", "'{}' and '{}' both carry a parameter attribute -- one per file",
                          res[0].name, res[1].name);
            out_valid = false;
        }

        return res;
    }

    // search paths: every input root plus every folder holding a .slang, so `import lighting;` resolves anywhere
    // module names are global, so a clash is reported here
    std::vector<std::string> collect_search_paths(const std::vector<std::string>& input_dirs)
    {
        std::vector<std::string> paths;
        std::unordered_map<std::string, std::string> first_by_name;

        auto add = [&](const std::string& dir)
        {
            if (std::find(paths.begin(), paths.end(), dir) == paths.end()) { paths.push_back(dir); }
        };

        for (const std::string& dir : input_dirs)
        {
            add(dir);

            std::error_code ec;
            if (!std::filesystem::is_directory(dir, ec)) { continue; }

            for (std::filesystem::recursive_directory_iterator it(dir, ec), end; it != end; it.increment(ec))
            {
                if (ec || !it->is_regular_file(ec) || it->path().extension() != ".slang") { continue; }

                add(it->path().parent_path().generic_string());

                const std::string name = it->path().stem().string();
                const std::string where = it->path().generic_string();
                const auto [known, inserted] = first_by_name.emplace(name, where);
                if (!inserted)
                {
                    TAU_LOG_WARN("SHADER_COOKER",
                                 "Two shader modules are named '{}': {} and {}. `import {};` can only ever reach "
                                 "one of them -- rename one",
                                 name, known->second, where, name);
                }
            }
        }

        return paths;
    }

    // the options every session of a run shares: the main thread's and each worker's
    Slang::ComPtr<slang::ISession> create_session(slang::IGlobalSession* global,
                                                  const std::vector<std::string>& search_paths,
                                                  i32 debug_info = DEBUG_INFO)
    {
        std::vector<const char*> search_path_ptrs;
        for (const std::string& dir : search_paths) { search_path_ptrs.push_back(dir.c_str()); }

        std::vector<slang::CompilerOptionEntry> compiler_options;

        auto add_int_option = [&](slang::CompilerOptionName name, int32_t val)
        {
            slang::CompilerOptionEntry entry = {};
            entry.name = name;
            entry.value.kind = slang::CompilerOptionValueKind::Int;
            entry.value.intValue0 = val;
            compiler_options.push_back(entry);
        };

        add_int_option(slang::CompilerOptionName::EmitSpirvDirectly, 1);
        add_int_option(slang::CompilerOptionName::GLSLForceScalarLayout, 1);
        add_int_option(slang::CompilerOptionName::MatrixLayoutRow, 1);
        add_int_option(slang::CompilerOptionName::VulkanUseEntryPointName, 1);
        add_int_option(slang::CompilerOptionName::DebugInformation, debug_info);
        add_int_option(slang::CompilerOptionName::Optimization, OPTIMIZATION);

        slang::TargetDesc target_desc = {};
        target_desc.format = SLANG_SPIRV;
        target_desc.profile = global->findProfile("spirv_1_6");
        target_desc.compilerOptionEntryCount = static_cast<u32>(compiler_options.size());
        target_desc.compilerOptionEntries = compiler_options.data();

        slang::SessionDesc session_desc = {};
        session_desc.searchPaths = search_path_ptrs.data();
        session_desc.searchPathCount = static_cast<SlangInt>(search_path_ptrs.size());
        session_desc.targets = &target_desc;
        session_desc.targetCount = 1;
        session_desc.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_ROW_MAJOR;

        // 41012 "profile implicitly upgraded": capabilities Slang adds itself
        slang::CompilerOptionEntry session_options[1] = {};
        session_options[0].name = slang::CompilerOptionName::DisableWarning;
        session_options[0].value.kind = slang::CompilerOptionValueKind::String;
        session_options[0].value.stringValue0 = "41012";
        session_desc.compilerOptionEntries = session_options;
        session_desc.compilerOptionEntryCount = 1;

        Slang::ComPtr<slang::ISession> session;
        global->createSession(session_desc, session.writeRef());
        return session;
    }

    bool same_file(const char* a, const std::string& b)
    {
        if (a == nullptr) { return false; }

        std::error_code ec;
        return std::filesystem::weakly_canonical(a, ec) == std::filesystem::weakly_canonical(b, ec);
    }

    slang::IModule* find_loaded_module(slang::ISession* session, const std::string& file_path)
    {
        for (SlangInt i = 0; i < session->getLoadedModuleCount(); i++)
        {
            slang::IModule* loaded = session->getLoadedModule(i);
            if (loaded != nullptr && same_file(loaded->getFilePath(), file_path)) { return loaded; }
        }
        return nullptr;
    }

    slang::IModule* find_loaded_module_by_name(slang::ISession* session, const std::string& name)
    {
        for (SlangInt i = 0; i < session->getLoadedModuleCount(); i++)
        {
            slang::IModule* loaded = session->getLoadedModule(i);
            if (loaded != nullptr && loaded->getName() != nullptr && name == loaded->getName()) { return loaded; }
        }
        return nullptr;
    }

    // an `import tau_tier;` line of the file's own (not one through another module)
    bool imports_tier(std::string_view source)
    {
        constexpr std::string_view IMPORT = "import tau_tier;";
        for (size_t at = source.find(IMPORT); at != std::string_view::npos; at = source.find(IMPORT, at + 1))
        {
            const size_t line = source.rfind('\n', at);
            const size_t from = line == std::string_view::npos ? 0 : line + 1;
            if (source.substr(from, at - from).find_first_not_of(" \t") == std::string_view::npos) { return true; }
        }
        return false;
    }

    // a twin's tau_tier values: a one-line module linked beside its entries; off: the same shape with the default
    // value, a full kernel built to compare its twin against (the same debug sections, so the same ids)
    slang::IModule* tier_module(slang::ISession* session, u32 bit, bool on = true)
    {
        const bool rays = bit == SHADER_TIER_SOFTWARE_RAYS;
        const std::string name =
            std::string(rays ? "tau_tier_software_rays" : "tau_tier_vertex_raster") + (on ? "" : "_off");
        if (slang::IModule* loaded = find_loaded_module_by_name(session, name)) { return loaded; }
        const std::string source = std::format("export static const bool {} = {};\n",
                                               rays ? "TAU_SOFTWARE_RAYS" : "TAU_VERTEX_RASTER", on ? "true" : "false");
        Slang::ComPtr<slang::IBlob> diag;
        slang::IModule* module = session->loadModuleFromSourceString(name.c_str(), (name + ".slang").c_str(),
                                                                     source.c_str(), diag.writeRef());
        if (!module) { TAU_LOG_ERROR("SHADER_COOKER", "The tier module {} failed to load", name); }
        return module;
    }

    // a [shader(...)] function of the module and its [Raster] state
    struct raster_attr_t
    {
        bool present = false;
        std::string vertex;
        blend_mode_e blend = blend_mode_e::SOLID;
        bool depth_test = false;
        bool depth_write = false;
        cull_mode_e cull = cull_mode_e::NONE;
        // [DepthState]: reverse z unless named
        u32 depth_compare = VK_COMPARE_OP_GREATER_OR_EQUAL;
        bool depth_clamp = false;
        // [DepthFormat]: VK_FORMAT_UNDEFINED, the device's
        u32 depth_format = VK_FORMAT_UNDEFINED;
    };

    struct entry_t
    {
        // the main session's
        Slang::ComPtr<slang::IEntryPoint> entry;
        // how a worker's session finds it: the module's defined entry point at this index, -1: tau_post's post_vertex
        i32 index = -1;
        std::string name;
        SlangStage stage = SLANG_STAGE_NONE;
        // generic over a material class: one kernel per class meeting its constraint
        bool generic = false;
        // the interface the class parameter must implement (IShadedClass: the shaded classes only), null: any class
        slang::TypeReflection* constraint = nullptr;
        // compile-time switches: the bool `let` parameters after the class, lowercase; a kernel per combination
        std::vector<std::string> switches;
        // generic, but no class of the run meets the constraint: no kernels
        bool skipped = false;
        raster_attr_t raster;
        // [VertexFallback] on a mesh entry: the vertex entry of its twins
        std::string fallback;
        const entry_t* fallback_entry = nullptr;
        // [SoftwareRaysOnly]: only devices without ray queries get its kernels
        bool software_rays_only = false;
    };

    // one kernel of an entry: its class (empty: none) and switches (bit i: the i-th switch on)
    struct variant_t
    {
        std::string cls;
        u32 switches = 0;
    };

    slang::TypeReflection* class_constraint(slang::FunctionReflection* fn)
    {
        slang::GenericReflection* generic = fn ? fn->getGenericContainer() : nullptr;
        if (!generic || generic->getTypeParameterCount() == 0) { return nullptr; }
        slang::VariableReflection* param = generic->getTypeParameter(0);
        if (generic->getTypeParameterConstraintCount(param) == 0) { return nullptr; }
        return generic->getTypeParameterConstraintType(param, 0);
    }

    // the class parameter first, then bool switches
    bool read_generic_parameters(slang::FunctionReflection* fn, const std::string& file_path, entry_t& e)
    {
        slang::GenericReflection* generic = fn ? fn->getGenericContainer() : nullptr;
        const u32 type_count = generic ? generic->getTypeParameterCount() : 0;
        const u32 value_count = generic ? generic->getValueParameterCount() : 0;
        if (type_count + value_count != static_cast<u32>(e.entry->getSpecializationParamCount()) || type_count > 1)
        {
            TAU_LOG_ERROR("SHADER_COOKER",
                          "'{}' entry '{}': an entry is generic over one material class and bool switches only",
                          file_path, e.name);
            return false;
        }
        e.generic = type_count == 1;
        e.constraint = e.generic ? class_constraint(fn) : nullptr;
        for (u32 i = 0; i < value_count; i++)
        {
            slang::VariableReflection* param = generic->getValueParameter(i);
            slang::TypeReflection* type = param ? param->getType() : nullptr;
            const std::string name = param && param->getName() ? param->getName() : "";
            if (!type || type->getKind() != slang::TypeReflection::Kind::Scalar ||
                type->getScalarType() != slang::TypeReflection::ScalarType::Bool)
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}' entry '{}': switch '{}' is not a bool", file_path, e.name, name);
                return false;
            }
            std::string label = name;
            std::transform(label.begin(), label.end(), label.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            e.switches.push_back(std::move(label));
        }
        if (e.switches.size() > SHADER_SWITCHES_MAX)
        {
            TAU_LOG_ERROR("SHADER_COOKER", "'{}' entry '{}': {} switches, at most {}", file_path, e.name,
                          e.switches.size(), SHADER_SWITCHES_MAX);
            return false;
        }

        // the longest name and the switch list fit the kernel header
        size_t longest = e.name.size();
        size_t names = 0;
        for (const std::string& label : e.switches)
        {
            longest += 1 + label.size();
            names += label.size() + 1;
        }
        if (longest >= SHADER_NAME_MAX || names >= SHADER_SWITCH_NAMES_MAX)
        {
            TAU_LOG_ERROR("SHADER_COOKER", "'{}' entry '{}': the name with every switch on passes {} characters",
                          file_path, e.name, SHADER_NAME_MAX - 1);
            return false;
        }
        return true;
    }

    bool parse_cull_mode(const std::string& name, cull_mode_e& out)
    {
        if (name == "None") { out = cull_mode_e::NONE; }
        else if (name == "Back") { out = cull_mode_e::BACK; }
        else if (name == "Front") { out = cull_mode_e::FRONT; }
        else if (name == "Dynamic") { out = cull_mode_e::DYNAMIC; }
        else
        {
            return false;
        }
        return true;
    }

    std::string attribute_string(slang::UserAttribute* attr, u32 index)
    {
        size_t len = 0;
        const char* s = attr->getArgumentValueString(index, &len);
        return s ? std::string(s, len) : std::string{};
    }

    bool read_raster_attribute(slang::FunctionReflection* fn, const std::string& file_path, entry_t& e)
    {
        for (u32 i = 0; i < fn->getUserAttributeCount(); i++)
        {
            slang::UserAttribute* attr = fn->getUserAttributeByIndex(i);
            if (attribute_name(attr) == "DepthState")
            {
                const std::string compare = attribute_string(attr, 0);
                i32 clamp = 0;
                attr->getArgumentValueInt(1, &clamp);
                e.raster.depth_clamp = clamp != 0;
                if (compare == "GreaterEqual") { e.raster.depth_compare = VK_COMPARE_OP_GREATER_OR_EQUAL; }
                else if (compare == "LessEqual") { e.raster.depth_compare = VK_COMPARE_OP_LESS_OR_EQUAL; }
                else if (compare == "Always") { e.raster.depth_compare = VK_COMPARE_OP_ALWAYS; }
                else
                {
                    TAU_LOG_ERROR("SHADER_COOKER",
                                  "'{}' entry '{}': unknown depth compare '{}', expected GreaterEqual, LessEqual or "
                                  "Always",
                                  file_path, e.name, compare);
                    return false;
                }
                continue;
            }
            if (attribute_name(attr) == "VertexFallback")
            {
                e.fallback = attribute_string(attr, 0);
                continue;
            }
            if (attribute_name(attr) == "SoftwareRaysOnly")
            {
                e.software_rays_only = true;
                continue;
            }
            if (attribute_name(attr) == "DepthFormat")
            {
                const std::string format = attribute_string(attr, 0);
                if (format == "D16") { e.raster.depth_format = VK_FORMAT_D16_UNORM; }
                else if (format == "D32") { e.raster.depth_format = VK_FORMAT_D32_SFLOAT; }
                else
                {
                    TAU_LOG_ERROR("SHADER_COOKER", "'{}' entry '{}': unknown depth format '{}', expected D16 or D32",
                                  file_path, e.name, format);
                    return false;
                }
                continue;
            }
            if (attribute_name(attr) != "Raster") { continue; }

            raster_attr_t& r = e.raster;
            r.present = true;
            r.vertex = attribute_string(attr, 0);
            const std::string blend = attribute_string(attr, 1);
            const std::string cull = attribute_string(attr, 4);
            i32 dt = 0, dw = 0;
            attr->getArgumentValueInt(2, &dt);
            attr->getArgumentValueInt(3, &dw);
            r.depth_test = dt != 0;
            r.depth_write = dw != 0;
            if (!parse_blend_mode(blend, r.blend))
            {
                TAU_LOG_ERROR("SHADER_COOKER",
                              "'{}' entry '{}': unknown blend '{}', expected Opaque, TransparentAlpha, "
                              "TransparentAdd, TransparentMult, TransparentDual, TransparentPremultiplied or "
                              "TransparentLayer",
                              file_path, e.name, blend);
                return false;
            }
            if (!parse_cull_mode(cull, r.cull))
            {
                TAU_LOG_ERROR("SHADER_COOKER",
                              "'{}' entry '{}': unknown cull '{}', expected None, Back, Front or "
                              "Dynamic",
                              file_path, e.name, cull);
                return false;
            }
        }
        return true;
    }

    // the OpEntryPoint's name: what a pipeline names the stage by
    std::string spirv_entry_name(const std::vector<u32>& words)
    {
        constexpr u32 OP_ENTRY_POINT = 15;
        for (size_t i = 5; i < words.size();)
        {
            const u32 count = words[i] >> 16;
            if (count == 0) { break; }
            if ((words[i] & 0xffffu) == OP_ENTRY_POINT && i + 3 < words.size())
            {
                const char* name = reinterpret_cast<const char*>(&words[i + 3]);
                const size_t max = (count - 3) * 4;
                return std::string(name, strnlen(name, max));
            }
            i += count;
        }
        return {};
    }

    // the OpCapability words leading a module
    std::vector<u32> spirv_capabilities(const std::vector<u32>& words)
    {
        constexpr u32 OP_CAPABILITY = 17;
        std::vector<u32> out;
        for (size_t i = 5; i + 1 < words.size();)
        {
            const u32 count = words[i] >> 16;
            if (count == 0 || (words[i] & 0xffffu) != OP_CAPABILITY) { break; }
            out.push_back(words[i + 1]);
            i += count;
        }
        return out;
    }

    constexpr u32 CAP_RAY_QUERY = 4472;

    // a fragment kernel behind a mesh entry reads SV_PrimitiveID through MeshShadingEXT (SPIR-V allows either),
    // Slang always declares Geometry for it: no geometryShader feature needed
    void primitive_id_through_mesh(std::vector<u32>& words)
    {
        constexpr u32 OP_CAPABILITY = 17;
        constexpr u32 OP_EXTENSION = 10;
        constexpr u32 CAP_GEOMETRY = 2;
        constexpr u32 CAP_MESH_SHADING_EXT = 5283;
        constexpr std::string_view EXTENSION = "SPV_EXT_mesh_shader";
        bool patched = false;
        bool has_extension = false;
        size_t after_capabilities = 5;
        for (size_t i = 5; i < words.size();)
        {
            const u32 count = words[i] >> 16;
            const u32 op = words[i] & 0xffffu;
            if (count == 0) { break; }
            if (op == OP_CAPABILITY && i + 1 < words.size())
            {
                if (words[i + 1] == CAP_GEOMETRY)
                {
                    words[i + 1] = CAP_MESH_SHADING_EXT;
                    patched = true;
                }
                after_capabilities = i + count;
            }
            else if (op == OP_EXTENSION)
            {
                const char* name = reinterpret_cast<const char*>(&words[i + 1]);
                has_extension |= std::string_view(name, strnlen(name, (count - 1) * 4)) == EXTENSION;
            }
            else if (op != OP_CAPABILITY && op != OP_EXTENSION && after_capabilities != 5) { break; }
            i += count;
        }
        if (!patched || has_extension) { return; }
        std::vector<u32> ext((EXTENSION.size() + 4) / 4 + 1, 0u);
        ext[0] = static_cast<u32>(ext.size()) << 16 | OP_EXTENSION;
        std::memcpy(&ext[1], EXTENSION.data(), EXTENSION.size());
        words.insert(words.begin() + static_cast<std::ptrdiff_t>(after_capabilities), ext.begin(), ext.end());
    }

    // a fragment behind a vertex entry whose PrimitiveId input its tier folded away keeps Slang's Geometry capability:
    // dropped when no builtin needing it is left
    void drop_unused_geometry(std::vector<u32>& words)
    {
        constexpr u32 OP_CAPABILITY = 17;
        constexpr u32 OP_DECORATE = 71;
        constexpr u32 OP_MEMBER_DECORATE = 72;
        constexpr u32 CAP_GEOMETRY = 2;
        constexpr u32 DECORATION_BUILT_IN = 11;
        constexpr u32 BUILT_INS[] = {7, 9, 10}; // PrimitiveId, Layer, ViewportIndex
        size_t capability = 0;
        for (size_t i = 5; i < words.size();)
        {
            const u32 count = words[i] >> 16;
            const u32 op = words[i] & 0xffffu;
            if (count == 0 || i + count > words.size()) { return; }
            if (op == OP_CAPABILITY && count == 2 && words[i + 1] == CAP_GEOMETRY) { capability = i; }
            const size_t at = op == OP_DECORATE ? 2 : op == OP_MEMBER_DECORATE ? 3 : 0;
            if (at != 0 && count > at + 1 && words[i + at] == DECORATION_BUILT_IN &&
                std::find(std::begin(BUILT_INS), std::end(BUILT_INS), words[i + at + 1]) != std::end(BUILT_INS))
            {
                return;
            }
            i += count;
        }
        if (capability != 0)
        {
            words.erase(words.begin() + static_cast<std::ptrdiff_t>(capability),
                        words.begin() + static_cast<std::ptrdiff_t>(capability) + 2);
        }
    }

    constexpr std::string_view DEBUG_SET = "NonSemantic.Shader.DebugInfo.100";

    // Slang leaves a dead opaque local as a DebugValue of an OpUndef image / sampler: Vulkan forbids an OpUndef of
    // those types (VUID-StandaloneSpirv-OpUndef-12464). Debug info only: the DebugValue goes, the OpUndef with it
    void drop_undef_opaque_debug_values(std::vector<u32>& words)
    {
        constexpr u32 OP_UNDEF = 1;
        constexpr u32 OP_EXT_INST_IMPORT = 11;
        constexpr u32 OP_EXT_INST = 12;
        constexpr u32 OPAQUE[] = {25, 26, 27, 5341}; // image, sampler, sampled image, acceleration structure
        constexpr u32 DEBUG_VALUE = 29;
        // no id operands: OpSourceContinued, OpSource, OpSourceExtension, OpString, OpExtension, OpExtInstImport,
        // OpMemoryModel, OpCapability, OpConstant, OpSpecConstant, OpModuleProcessed
        constexpr u32 LITERALS[] = {2, 3, 4, 7, 10, 11, 14, 17, 43, 50, 330};
        // one id, then literals: OpName, OpMemberName, OpLine, OpExecutionMode, OpDecorate, OpMemberDecorate
        constexpr u32 TARGET_ONLY[] = {5, 6, 8, 16, 71, 72};
        std::vector<u32> opaque_types;
        std::vector<u32> undefs;
        u32 debug_set = 0;
        for (size_t i = 5; i < words.size();)
        {
            const u32 count = words[i] >> 16;
            const u32 op = words[i] & 0xffffu;
            if (count == 0 || i + count > words.size()) { return; }
            if (std::find(std::begin(OPAQUE), std::end(OPAQUE), op) != std::end(OPAQUE) && count >= 2)
            {
                opaque_types.push_back(words[i + 1]);
            }
            else if (op == OP_UNDEF && count == 3 &&
                     std::find(opaque_types.begin(), opaque_types.end(), words[i + 1]) != opaque_types.end())
            {
                undefs.push_back(words[i + 2]);
            }
            else if (op == OP_EXT_INST_IMPORT && count >= 3)
            {
                const char* name = reinterpret_cast<const char*>(&words[i + 2]);
                if (std::string_view(name, strnlen(name, (count - 2) * 4)) == DEBUG_SET) { debug_set = words[i + 1]; }
            }
            i += count;
        }
        if (undefs.empty() || debug_set == 0) { return; }
        const auto is_undef = [&undefs](u32 id) { return std::find(undefs.begin(), undefs.end(), id) != undefs.end(); };
        // an undef any other instruction names (or a literal equal to its id) stays
        std::vector<u32> kept;
        std::vector<u32> out(words.begin(), words.begin() + 5);
        out.reserve(words.size());
        for (size_t i = 5; i < words.size();)
        {
            const u32 count = words[i] >> 16;
            const u32 op = words[i] & 0xffffu;
            const bool debug_value = op == OP_EXT_INST && count >= 7 && words[i + 3] == debug_set &&
                                     words[i + 4] == DEBUG_VALUE && is_undef(words[i + 6]);
            if (!debug_value)
            {
                // the words that can name an id: literals (constants, strings, decorations' values) aside
                size_t end = i + count;
                if (std::find(std::begin(LITERALS), std::end(LITERALS), op) != std::end(LITERALS)) { end = i + 1; }
                else if (std::find(std::begin(TARGET_ONLY), std::end(TARGET_ONLY), op) != std::end(TARGET_ONLY))
                {
                    end = std::min(end, i + 2);
                }
                for (size_t w = i + 1; w < end; w++)
                {
                    if (is_undef(words[w]) && !(op == OP_UNDEF && w == i + 2)) { kept.push_back(words[w]); }
                }
                out.insert(out.end(), words.begin() + static_cast<std::ptrdiff_t>(i),
                           words.begin() + static_cast<std::ptrdiff_t>(i + count));
            }
            i += count;
        }
        words.clear();
        words.reserve(out.size());
        words.insert(words.end(), out.begin(), out.begin() + 5);
        for (size_t i = 5; i < out.size();)
        {
            const u32 count = out[i] >> 16;
            const bool dead = (out[i] & 0xffffu) == OP_UNDEF && count == 3 && is_undef(out[i + 2]) &&
                              std::find(kept.begin(), kept.end(), out[i + 2]) == kept.end();
            if (!dead)
            {
                words.insert(words.end(), out.begin() + static_cast<std::ptrdiff_t>(i),
                             out.begin() + static_cast<std::ptrdiff_t>(i + count));
            }
            i += count;
        }
    }

    // names, lines, sources and DEBUG_SET's instructions: most of a kernel's bytes, none of its code
    void strip_debug_info(std::vector<u32>& words)
    {
        constexpr u32 OP_STRING = 7;
        constexpr u32 OP_EXTENSION = 10;
        constexpr u32 OP_EXT_INST_IMPORT = 11;
        constexpr u32 OP_EXT_INST = 12;
        // OpSourceContinued, OpSource, OpSourceExtension, OpName, OpMemberName, OpLine, OpNoLine, OpModuleProcessed
        constexpr u32 DEBUG_OPS[] = {2, 3, 4, 5, 6, 8, 317, 330};
        const auto literal = [&words](size_t at, size_t end)
        {
            const char* s = reinterpret_cast<const char*>(&words[at]);
            return std::string_view(s, strnlen(s, (end - at) * 4));
        };
        // another non-semantic set (DebugPrintf) keeps the strings it names and the extension
        u32 debug_set = 0;
        bool other_set = false;
        for (size_t i = 5; i < words.size();)
        {
            const u32 count = words[i] >> 16;
            if (count == 0 || i + count > words.size()) { return; }
            if ((words[i] & 0xffffu) == OP_EXT_INST_IMPORT && count >= 3)
            {
                const std::string_view name = literal(i + 2, i + count);
                if (name == DEBUG_SET) { debug_set = words[i + 1]; }
                else if (name.starts_with("NonSemantic.")) { other_set = true; }
            }
            i += count;
        }
        std::vector<u32> out(words.begin(), words.begin() + 5);
        out.reserve(words.size());
        for (size_t i = 5; i < words.size();)
        {
            const u32 count = words[i] >> 16;
            const u32 op = words[i] & 0xffffu;
            const bool drop = std::find(std::begin(DEBUG_OPS), std::end(DEBUG_OPS), op) != std::end(DEBUG_OPS) ||
                              (op == OP_STRING && !other_set) ||
                              (op == OP_EXTENSION && count >= 2 && !other_set &&
                               literal(i + 1, i + count) == "SPV_KHR_non_semantic_info") ||
                              (op == OP_EXT_INST_IMPORT && count >= 2 && words[i + 1] == debug_set) ||
                              (op == OP_EXT_INST && count >= 5 && words[i + 3] == debug_set);
            if (!drop)
            {
                out.insert(out.end(), words.begin() + static_cast<std::ptrdiff_t>(i),
                           words.begin() + static_cast<std::ptrdiff_t>(i + count));
            }
            i += count;
        }
        words = std::move(out);
    }

    void copy_name(char (&dst)[SHADER_NAME_MAX], const std::string& src)
    { std::snprintf(dst, sizeof(dst), "%s", src.c_str()); }

    // false: the name would not fit
    bool append_tag(char (&name)[SHADER_NAME_MAX], std::string_view tag)
    {
        const size_t length = strnlen(name, SHADER_NAME_MAX);
        if (length + tag.size() >= SHADER_NAME_MAX) { return false; }
        std::memcpy(name + length, tag.data(), tag.size());
        name[length + tag.size()] = '\0';
        return true;
    }

    // a kernel in last_ms / kernel_ms: name<class>
    std::string kernel_key(const shader_kernel_header_t& header)
    {
        const std::string name(header.name, strnlen(header.name, SHADER_NAME_MAX));
        const size_t class_length = strnlen(header.class_name, SHADER_NAME_MAX);
        return class_length == 0 ? name : name + "<" + std::string(header.class_name, class_length) + ">";
    }

    // into the log, a failure's into the job too: whoever made its file may know more of it. Any worker
    void keep_diagnostics(job_t& job, const std::string& text)
    {
        static std::mutex mutex;
        std::scoped_lock lock(mutex);
        job.diagnostics += text + "\n";
    }

    // a session and the file's module in it: the main session while planning, a worker's while building
    struct builder_t
    {
        slang::ISession* session;
        slang::IModule* module;
        job_t& job;
        const std::string& file_path;
        // the main session checks the shared struct layouts (once per run), workers go by its verdict
        bool check_layouts;

        void log_diagnostics(slang::IBlob* diag, bool failed)
        {
            if (!diag || diag->getBufferSize() == 0) { return; }
            if (failed)
            {
                TAU_LOG_ERROR("SHADER_COOKER", "{}: {}", file_path, (const char*)diag->getBufferPointer());
                keep_diagnostics(job, (const char*)diag->getBufferPointer());
            }
            else
            {
                TAU_LOG_WARN("SHADER_COOKER", "{}: {}", file_path, (const char*)diag->getBufferPointer());
            }
        }

        // the entry as it is, or specialised for the variant's class and switches (those it has)
        Slang::ComPtr<slang::IComponentType> specialise(slang::IEntryPoint* entry, const entry_t& e, const variant_t& v)
        {
            Slang::ComPtr<slang::IComponentType> out;
            if (!e.generic && e.switches.empty())
            {
                out = entry;
                return out;
            }
            std::vector<slang::SpecializationArg> args;
            if (e.generic)
            {
                slang::TypeReflection* type = module->getLayout()->findTypeByName(v.cls.c_str());
                if (!type)
                {
                    TAU_LOG_ERROR("SHADER_COOKER", "'{}': entry '{}' is generic, but class '{}' is not visible to it",
                                  file_path, e.name, v.cls);
                    return out;
                }
                args.push_back(slang::SpecializationArg::fromType(type));
            }
            for (size_t i = 0; i < e.switches.size(); i++)
            {
                slang::SpecializationArg arg = {};
                arg.kind = slang::SpecializationArg::Kind::Expr;
                arg.expr = (v.switches >> i) & 1u ? "true" : "false";
                args.push_back(arg);
            }
            Slang::ComPtr<slang::IBlob> diag;
            const SlangResult r =
                entry->specialize(args.data(), static_cast<SlangInt>(args.size()), out.writeRef(), diag.writeRef());
            log_diagnostics(diag, SLANG_FAILED(r));
            if (SLANG_FAILED(r)) { out = nullptr; }
            return out;
        }

        Slang::ComPtr<slang::IComponentType> link(const std::vector<slang::IComponentType*>& parts)
        {
            std::vector<slang::IComponentType*> components = {module};
            components.insert(components.end(), parts.begin(), parts.end());
            Slang::ComPtr<slang::IComponentType> composed, linked;
            Slang::ComPtr<slang::IBlob> diag;
            session->createCompositeComponentType(components.data(), static_cast<SlangInt>(components.size()),
                                                  composed.writeRef(), diag.writeRef());
            log_diagnostics(diag, !composed);
            if (!composed) { return linked; }
            const SlangResult r = composed->link(linked.writeRef(), diag.writeRef());
            log_diagnostics(diag, SLANG_FAILED(r));
            if (SLANG_FAILED(r)) { linked = nullptr; }
            if (!linked) { return linked; }
            // laid out before codegen, as every serial cook did: codegen would report the bindless arrays' aliasing
            slang::ProgramLayout* layout = linked->getLayout();
            if (check_layouts && !verify_core_layouts(layout)) { linked = nullptr; }
            return linked;
        }

        // codegen can fail after a clean link and its diagnostics are the only explanation
        bool emit(slang::IComponentType* linked, i32 index, std::vector<u32>& out)
        {
            Slang::ComPtr<slang::IBlob> code, diag;
            linked->getEntryPointCode(index, 0, code.writeRef(), diag.writeRef());
            log_diagnostics(diag, !code);
            if (!code) { return false; }
            // validated and optimised by Slang, see init()
            const u32* words = static_cast<const u32*>(code->getBufferPointer());
            out.assign(words, words + code->getBufferSize() / 4);
            drop_undef_opaque_debug_values(out);
            if (!KEEP_DEBUG_INFO) { strip_debug_info(out); }
            return true;
        }

        // [RenderTarget("...")] on the fragment result's fields
        bool read_target_formats(slang::EntryPointReflection* entry, shader_kernel_header_t& h)
        {
            slang::VariableLayoutReflection* result_var = entry->getResultVarLayout();
            if (!result_var) { return true; }
            slang::TypeReflection* result_type = result_var->getTypeLayout()->getType();
            for (u32 field_idx = 0; field_idx < result_type->getFieldCount(); field_idx++)
            {
                slang::VariableReflection* field = result_type->getFieldByIndex(field_idx);
                for (u32 attr_idx = 0; attr_idx < field->getUserAttributeCount(); attr_idx++)
                {
                    slang::UserAttribute* attr = field->getUserAttributeByIndex(attr_idx);
                    if (attribute_name(attr) != "RenderTarget") { continue; }
                    const std::string alias = attribute_string(attr, 0);
                    VkFormat format = VK_FORMAT_UNDEFINED;
                    if (!map_alias_to_format(alias, format))
                    {
                        TAU_LOG_ERROR("SHADER_COOKER",
                                      "'{}': {}.{} names render target format '{}', which is not one of "
                                      "TAU_RENDER_TARGET_FORMATS in shader_shared.h",
                                      file_path, result_type->getName(), field->getName(), alias);
                        return false;
                    }
                    if (h.color_count == PIPELINE_MAX_COLOR_TARGETS)
                    {
                        TAU_LOG_ERROR("SHADER_COOKER", "'{}': more than {} render targets", file_path,
                                      PIPELINE_MAX_COLOR_TARGETS);
                        return false;
                    }
                    h.color_formats[h.color_count++] = static_cast<u32>(format);
                }
            }
            return true;
        }
    };

    // an entry in a session: the main session's own, or found again in a worker's
    Slang::ComPtr<slang::IEntryPoint> fetch_entry(slang::ISession* session, slang::IModule* module, const entry_t& e)
    {
        Slang::ComPtr<slang::IEntryPoint> out;
        if (e.index >= 0)
        {
            module->getDefinedEntryPoint(e.index, out.writeRef());
            return out;
        }
        Slang::ComPtr<slang::IBlob> diag;
        if (slang::IModule* post = find_loaded_module_by_name(session, "tau_post"))
        {
            post->findAndCheckEntryPoint("post_vertex", SLANG_STAGE_VERTEX, out.writeRef(), diag.writeRef());
        }
        return out;
    }

    struct file_t;

    constexpr u32 NO_TWIN = UINT32_MAX;

    // one kernel to build: its slot in the file's kernels, the entries it links and its variant
    struct task_t
    {
        file_t* file = nullptr;
        u32 slot = 0;
        // the compute entry, or the vertex / mesh entry
        const entry_t* first = nullptr;
        // a raster kernel's fragment entry, null: depth only
        const entry_t* fragment = nullptr;
        variant_t variant;
        // the last cook's milliseconds, unknown first
        u32 estimate = UINT32_MAX;
        // SHADER_TIER_* bits
        u32 tier = 0;
        // the reserved slot of its software-rays twin, built when this kernel declares ray queries
        u32 twin = NO_TWIN;
    };

    // a file of the batch: planned on the main thread, its kernels built into their slots by the workers
    struct file_t
    {
        job_t* job = nullptr;
        // the path derived module name, for a name `import` cannot use (see collect_search_paths)
        std::string module_name;
        std::string source;
        std::vector<entry_t> entries;
        slang_compilation_res_t res;
        // each kernel's milliseconds
        std::vector<u32> ms;
        // each slot built: reserved twins stay 0 unless their kernel traces
        std::vector<u8> built;
        // imports tau_trace: each kernel reserves a software-rays twin
        bool traces = false;
        // imports tau_tier itself: each compute kernel gets a vertex-raster twin, kept where the tier changes its code
        bool tiered = false;
        std::atomic<bool> failed = false;
    };

    // under the name `import` uses so later importers reuse this copy, the path derived one on a clash
    // an earlier file may have imported it already
    slang::IModule* load_module(slang::ISession* session, const file_t& f, slang::IBlob** diag)
    {
        const std::string& path = f.job->input_path;
        if (slang::IModule* loaded = find_loaded_module(session, path)) { return loaded; }

        const std::string import_name = std::filesystem::path(path).stem().string();
        const bool name_taken = find_loaded_module_by_name(session, import_name) != nullptr;
        const std::string& load_name = name_taken ? f.module_name : import_name;
        return session->loadModuleFromSourceString(load_name.c_str(), path.c_str(), f.source.c_str(), diag);
    }

    // a file's kernels on the main session: each slot with what the plan knows of it, and its task
    struct planner_t
    {
        builder_t b;
        file_t& file;
        const std::vector<std::string>& classes;
        std::vector<task_t>& tasks;

        // the classes an entry is built for: none, or every class meeting its constraint
        std::vector<std::string> classes_of(const entry_t& e)
        {
            if (!e.generic) { return {std::string{}}; }
            if (!e.constraint) { return classes; }
            slang::ProgramLayout* layout = b.module->getLayout();
            std::vector<std::string> out;
            for (const std::string& cls : classes)
            {
                slang::TypeReflection* type = layout->findTypeByName(cls.c_str());
                if (type && layout->isSubType(type, e.constraint)) { out.push_back(cls); }
            }
            return out;
        }

        // the kernels of an entry (or a pair: `switched` names it, `classed` is the one generic over a class)
        std::vector<variant_t> variants(const entry_t& switched, const entry_t& classed)
        {
            std::vector<variant_t> out;
            const u32 combinations = 1u << switched.switches.size();
            for (u32 bits = 0; bits < combinations; bits++)
            {
                for (const std::string& cls : classes_of(classed)) { out.push_back({cls, bits}); }
            }
            return out;
        }

        bool find_stage(entry_t& e)
        {
            const std::vector<variant_t> v = variants(e, e);
            if (v.empty() && !classes.empty())
            {
                e.skipped = true;
                return true;
            }
            if (v.empty())
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': entry '{}' is generic, but the run has no material classes",
                              b.file_path, e.name);
                return false;
            }
            Slang::ComPtr<slang::IComponentType> c = b.specialise(e.entry, e, v[0]);
            if (!c) { return false; }
            Slang::ComPtr<slang::IComponentType> linked = b.link({c.get()});
            if (!linked) { return false; }
            e.stage = linked->getLayout()->getEntryPointByIndex(0)->getStage();
            return true;
        }

        // a slot named after the entry, its switches and tier, and its task; a software-rays twin's slot reserved after
        // it in a file importing tau_trace
        u32 add(const entry_t& named, const variant_t& v, kernel_kind_e kind, const entry_t& first,
                const entry_t* fragment, u32 tier)
        {
            kernel_t& k = file.res.kernels.emplace_back();
            std::memset(&k.header, 0, sizeof(k.header));
            std::string name = named.name;
            std::string switch_names;
            for (size_t i = 0; i < named.switches.size(); i++)
            {
                if ((v.switches >> i) & 1u) { name += "_" + named.switches[i]; }
                switch_names += (i == 0 ? "" : " ") + named.switches[i];
            }
            copy_name(k.header.entry, named.name);
            copy_name(k.header.name, name);
            std::snprintf(k.header.switch_names, sizeof(k.header.switch_names), "%s", switch_names.c_str());
            k.header.switches = v.switches;
            copy_name(k.header.class_name, v.cls);
            k.header.kind = kind;
            k.header.tier = tier;
            if ((tier & SHADER_TIER_VERTEX_RASTER) != 0 && !append_tag(k.header.name, "+vertex"))
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': the vertex twin of '{}' passes {} characters", b.file_path, name,
                              SHADER_NAME_MAX - 1);
                failed = true;
            }

            const u32 slot = static_cast<u32>(file.res.kernels.size() - 1);
            task_t& t = tasks.emplace_back();
            t.file = &file;
            t.slot = slot;
            t.first = &first;
            t.fragment = fragment;
            t.variant = v;
            t.tier = tier;
            if (const auto it = file.job->last_ms.find(kernel_key(k.header)); it != file.job->last_ms.end())
            {
                t.estimate = it->second;
            }
            if (file.traces)
            {
                t.twin = static_cast<u32>(file.res.kernels.size());
                file.res.kernels.emplace_back();
            }
            return slot;
        }

        void compute(const entry_t& e)
        {
            for (const variant_t& v : variants(e, e))
            {
                add(e, v, kernel_kind_e::COMPUTE, e, nullptr, 0);
                if (file.tiered) { add(e, v, kernel_kind_e::COMPUTE, e, nullptr, SHADER_TIER_VERTEX_RASTER); }
            }
        }

        void set_state(u32 slot, bool mesh, const raster_attr_t& state)
        {
            shader_kernel_header_t& h = file.res.kernels[slot].header;
            h.mesh = mesh ? 1u : 0u;
            h.blend = state.blend;
            h.depth_test = state.depth_test;
            h.depth_write = state.depth_write;
            h.depth_attachment = state.depth_test || state.depth_write;
            h.depth_compare = state.depth_compare;
            h.depth_clamp = state.depth_clamp ? 1u : 0u;
            h.depth_format = state.depth_format;
            h.cull = state.cull;
        }

        // reverse z; the state from the fragment entry's [Raster], else the vertex entry's (depth only)
        // switches: the named entry's; a vertex entry beside a fragment one has none
        bool raster(const entry_t* vertex, const entry_t* fragment)
        {
            const entry_t& named = fragment ? *fragment : *vertex;
            const raster_attr_t& state = named.raster;
            const entry_t& generic = fragment && fragment->generic ? *fragment : *vertex;
            if (fragment && !vertex->switches.empty())
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': vertex entry '{}' beside fragment entry '{}' has switches",
                              b.file_path, vertex->name, fragment->name);
                return false;
            }
            for (const variant_t& v : variants(named, generic))
            {
                set_state(add(named, v, kernel_kind_e::RASTER, *vertex, fragment, 0), vertex->stage == SLANG_STAGE_MESH,
                          state);
                if (!vertex->fallback_entry) { continue; }
                set_state(
                    add(named, v, kernel_kind_e::RASTER, *vertex->fallback_entry, fragment, SHADER_TIER_VERTEX_RASTER),
                    false, state);
            }
            return true;
        }

        // the reserved twins' headers: their kernel's as planned, tagged
        void plan_twins(size_t first_task)
        {
            for (size_t i = first_task; i < tasks.size(); i++)
            {
                const task_t& t = tasks[i];
                if (t.twin == NO_TWIN) { continue; }
                shader_kernel_header_t& h = file.res.kernels[t.twin].header;
                h = file.res.kernels[t.slot].header;
                h.tier |= SHADER_TIER_SOFTWARE_RAYS;
                if (!append_tag(h.name, "+swrays"))
                {
                    TAU_LOG_ERROR("SHADER_COOKER", "'{}': the software-rays twin of '{}' passes {} characters",
                                  b.file_path, file.res.kernels[t.slot].header.name, SHADER_NAME_MAX - 1);
                    failed = true;
                }
            }
        }

        // a name too long for its tags
        bool failed = false;
    };

    // the front end and every rule on the main session; false: failed, logged
    // then the file's kernel slots and tasks, or none: a class module, or skipped (res.no_entry_point)
    bool plan(file_t& f, slang::ISession* session, const std::vector<std::string>& classes, std::vector<task_t>& tasks)
    {
        slang_compilation_res_t& res = f.res;
        job_t& job = *f.job;
        const std::string& file_path = job.input_path;

        Slang::ComPtr<slang::IBlob> diag_blob;
        slang::IModule* module = load_module(session, f, diag_blob.writeRef());
        if (diag_blob && diag_blob->getBufferSize() > 0)
        {
            // loaded despite diagnostics, warnings only
            if (module) { TAU_LOG_WARN("SHADER_COOKER", "{}", (const char*)diag_blob->getBufferPointer()); }
            else
            {
                TAU_LOG_ERROR("SHADER_COOKER", "{}", (const char*)diag_blob->getBufferPointer());
                keep_diagnostics(job, (const char*)diag_blob->getBufferPointer());
            }
        }
        if (!module) { return false; }

        // files Slang read to build the module: the real import closure plus the file itself
        const SlangInt32 dep_count = module->getDependencyFileCount();
        for (SlangInt32 i = 0; i < dep_count; i++)
        {
            const char* dep = module->getDependencyFilePath(i);
            if (dep != nullptr) { job.dependencies.emplace_back(dep); }
        }
        f.traces = std::any_of(job.dependencies.begin(), job.dependencies.end(),
                               [](const std::filesystem::path& dep) { return dep.filename() == "tau_trace.slang"; });
        f.tiered = imports_tier(f.source);

        if (!job.require_import.empty() &&
            std::none_of(job.dependencies.begin(), job.dependencies.end(), [&](const std::filesystem::path& dep)
                         { return same_file(dep.generic_string().c_str(), job.require_import); }))
        {
            res.no_entry_point = true;
            return true;
        }

        bool valid = true;
        res.shader_types = reflect_slang_layout(module->getLayout(), module->getModuleReflection(), valid);
        if (!valid) { return false; }
        res.is_class = !res.shader_types.empty() && is_class_kind(res.shader_types[0].kind);
        if (res.is_class && res.shader_types[0].kind == shader_kind_e::MATERIAL_CLASS)
        {
            slang::ProgramLayout* layout = module->getLayout();
            slang::TypeReflection* shaded = layout->findTypeByName("IShadedClass");
            slang::TypeReflection* type = layout->findTypeByName(res.shader_types[0].name.c_str());
            res.class_shaded = shaded && type && layout->isSubType(type, shaded);
        }

        // every [shader(...)] function of the file itself
        std::vector<entry_t>& entries = f.entries;
        for (SlangInt32 i = 0; i < module->getDefinedEntryPointCount(); i++)
        {
            entry_t e;
            e.index = i;
            if (SLANG_FAILED(module->getDefinedEntryPoint(i, e.entry.writeRef())) || !e.entry) { continue; }
            slang::FunctionReflection* fn = e.entry->getFunctionReflection();
            e.name = fn && fn->getName() ? fn->getName() : "";
            if (!read_generic_parameters(fn, file_path, e)) { return false; }
            if (fn && !read_raster_attribute(fn, file_path, e)) { return false; }
            entries.push_back(std::move(e));
        }

        // an effect's vertex entry: tau_post's fullscreen triangle
        const bool effect = !res.shader_types.empty() && (res.shader_types[0].kind == shader_kind_e::HDR_EFFECT ||
                                                          res.shader_types[0].kind == shader_kind_e::DISPLAY_EFFECT);
        if (effect && !entries.empty())
        {
            entry_t e;
            e.name = "post_vertex";
            e.entry = fetch_entry(session, module, e);
            if (!e.entry)
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': an effect imports tau_post (its vertex entry)", file_path);
                return false;
            }
            entries.push_back(std::move(e));
        }

        if (res.is_class)
        {
            if (!entries.empty())
            {
                TAU_LOG_ERROR("SHADER_COOKER",
                              "'{}': a [MaterialClass] or [DecalClass] module has no entry points of its own",
                              file_path);
                return false;
            }
            res.success = true;
            return true;
        }
        if (entries.empty())
        {
            res.no_entry_point = res.shader_types.empty();
            if (!res.shader_types.empty())
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': an effect needs a fragment entry taking a PostVertex", file_path);
                return false;
            }
            return true;
        }

        // tasks point into the entries from here on
        const size_t first_task = tasks.size();
        planner_t p{
            {session, module, job, file_path, true},
            f, classes, tasks
        };
        for (entry_t& e : entries)
        {
            if (!p.find_stage(e)) { return false; }
        }

        // a [VertexFallback] names a vertex entry shaped like its mesh entry
        std::vector<const entry_t*> fallbacks;
        for (entry_t& e : entries)
        {
            if (e.fallback.empty()) { continue; }
            const auto v = std::find_if(entries.begin(), entries.end(), [&](const entry_t& c)
                                        { return c.name == e.fallback && c.stage == SLANG_STAGE_VERTEX; });
            if (e.stage != SLANG_STAGE_MESH || v == entries.end())
            {
                TAU_LOG_ERROR("SHADER_COOKER",
                              "'{}': [VertexFallback(\"{}\")] on '{}': put it on a mesh entry, naming a "
                              "vertex entry of the file",
                              file_path, e.fallback, e.name);
                return false;
            }
            if (v->generic != e.generic || v->switches != e.switches)
            {
                TAU_LOG_ERROR("SHADER_COOKER",
                              "'{}': '{}' and its vertex fallback '{}' differ in class parameter or "
                              "switches",
                              file_path, e.name, v->name);
                return false;
            }
            e.fallback_entry = &*v;
            fallbacks.push_back(&*v);
        }
        const auto is_fallback = [&](const entry_t& e)
        { return std::find(fallbacks.begin(), fallbacks.end(), &e) != fallbacks.end(); };

        const entry_t* only_vertex = nullptr;
        u32 vertex_count = 0;
        // the geometry stage of a raster pipeline: a vertex or a mesh entry
        const auto is_geometry = [](const entry_t& e)
        { return e.stage == SLANG_STAGE_VERTEX || e.stage == SLANG_STAGE_MESH; };
        for (const entry_t& e : entries)
        {
            if (!is_geometry(e) || is_fallback(e)) { continue; }
            only_vertex = &e;
            vertex_count++;
        }
        if (vertex_count != 1) { only_vertex = nullptr; }

        std::vector<const entry_t*> paired;
        for (const entry_t& e : entries)
        {
            if (e.skipped) { continue; }
            switch (e.stage)
            {
            case SLANG_STAGE_COMPUTE: p.compute(e); break;
            case SLANG_STAGE_FRAGMENT:
            {
                const entry_t* vertex = only_vertex;
                if (!e.raster.vertex.empty())
                {
                    vertex = nullptr;
                    for (const entry_t& v : entries)
                    {
                        if (is_geometry(v) && v.name == e.raster.vertex) { vertex = &v; }
                    }
                }
                if (!vertex)
                {
                    TAU_LOG_ERROR("SHADER_COOKER",
                                  "'{}': fragment entry '{}' needs a vertex or mesh entry: name it in [Raster(...)], "
                                  "or keep exactly one in the file",
                                  file_path, e.name, e.raster.vertex);
                    return false;
                }
                paired.push_back(vertex);
                if (!p.raster(vertex, &e)) { return false; }
                break;
            }
            case SLANG_STAGE_VERTEX:
            case SLANG_STAGE_MESH: break;
            default:
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': entry '{}' has a stage the engine does not build", file_path,
                              e.name);
                return false;
            }
        }
        // a vertex / mesh entry with its own [Raster] and no fragment entry naming it: depth only
        for (const entry_t& e : entries)
        {
            if (!is_geometry(e) || !e.raster.present || is_fallback(e)) { continue; }
            if (std::find(paired.begin(), paired.end(), &e) != paired.end()) { continue; }
            if (!p.raster(&e, nullptr)) { return false; }
        }
        p.plan_twins(first_task);
        return !p.failed;
    }

    // two kernels' code without the debug strings (two builds linking differently named modules of one shape)
    bool same_code(const std::vector<u32>& a, const std::vector<u32>& b)
    {
        constexpr u32 SKIP[] = {3, 7, 330}; // OpSource, OpString, OpModuleProcessed
        if (a.size() < 5 || b.size() < 5 || !std::equal(a.begin(), a.begin() + 5, b.begin())) { return false; }
        size_t i = 5;
        size_t j = 5;
        for (;;)
        {
            const auto next = [&](const std::vector<u32>& w, size_t& at)
            {
                while (at < w.size() && (w[at] >> 16) != 0 &&
                       std::find(std::begin(SKIP), std::end(SKIP), w[at] & 0xffffu) != std::end(SKIP))
                {
                    at += w[at] >> 16;
                }
            };
            next(a, i);
            next(b, j);
            if (i >= a.size() || j >= b.size()) { return i >= a.size() && j >= b.size(); }
            const u32 count = a[i] >> 16;
            if (count == 0 || a[i] != b[j] || i + count > a.size() || j + count > b.size() ||
                !std::equal(a.begin() + static_cast<std::ptrdiff_t>(i),
                            a.begin() + static_cast<std::ptrdiff_t>(i + count),
                            b.begin() + static_cast<std::ptrdiff_t>(j)))
            {
                return false;
            }
            i += count;
            j += count;
        }
    }

    // one kernel on a session: specialise, link, emit, and what only the linked program tells; unchanged: a compute
    // kernel's vertex-raster twin whose tier changes nothing (not built)
    bool build(builder_t& b, const task_t& t, bool& unchanged)
    {
        unchanged = false;
        kernel_t& k = t.file->res.kernels[t.slot];
        shader_kernel_header_t& h = k.header;

        const Slang::ComPtr<slang::IEntryPoint> first = fetch_entry(b.session, b.module, *t.first);
        Slang::ComPtr<slang::IEntryPoint> fragment;
        if (t.fragment) { fragment = fetch_entry(b.session, b.module, *t.fragment); }
        if (!first || (t.fragment && !fragment))
        {
            TAU_LOG_ERROR("SHADER_COOKER", "'{}': entry '{}' is missing from a worker's session", b.file_path,
                          t.fragment && !fragment ? t.fragment->name : t.first->name);
            return false;
        }

        const Slang::ComPtr<slang::IComponentType> c0 = b.specialise(first, *t.first, t.variant);
        Slang::ComPtr<slang::IComponentType> c1;
        if (t.fragment) { c1 = b.specialise(fragment, *t.fragment, t.variant); }
        if (!c0 || (t.fragment && !c1)) { return false; }
        std::vector<slang::IComponentType*> parts = {c0.get()};
        if (t.fragment) { parts.push_back(c1.get()); }
        for (const u32 bit : {SHADER_TIER_SOFTWARE_RAYS, SHADER_TIER_VERTEX_RASTER})
        {
            if ((t.tier & bit) == 0) { continue; }
            slang::IModule* tier = tier_module(b.session, bit);
            if (!tier) { return false; }
            parts.push_back(tier);
        }
        const Slang::ComPtr<slang::IComponentType> linked = b.link(parts);
        if (!linked) { return false; }

        if (h.kind == kernel_kind_e::COMPUTE)
        {
            if (!b.emit(linked, 0, k.comp)) { return false; }
            copy_name(h.comp_name, spirv_entry_name(k.comp));
            if ((t.tier & SHADER_TIER_VERTEX_RASTER) == 0) { return true; }
            // a compute kernel's vertex-raster twin (the module the last part): kept where the tier changes the code
            parts.back() = tier_module(b.session, SHADER_TIER_VERTEX_RASTER, false);
            const Slang::ComPtr<slang::IComponentType> off = parts.back() ? b.link(parts) : nullptr;
            std::vector<u32> full;
            if (!off || !b.emit(off, 0, full)) { return false; }
            unchanged = same_code(full, k.comp);
            return true;
        }
        if (!b.emit(linked, 0, k.vert)) { return false; }
        copy_name(h.vert_name, spirv_entry_name(k.vert));
        if (!t.fragment) { return true; }
        if (!b.emit(linked, 1, k.frag)) { return false; }
        if (h.mesh) { primitive_id_through_mesh(k.frag); }
        else
        {
            drop_unused_geometry(k.frag);
        }
        copy_name(h.frag_name, spirv_entry_name(k.frag));
        return b.read_target_formats(linked->getLayout()->getEntryPointByIndex(1), h);
    }

    // a kernel's code declares the capability
    bool declares(const kernel_t& k, u32 capability)
    {
        for (const std::vector<u32>* code : {&k.vert, &k.frag, &k.comp})
        {
            const std::vector<u32> caps = spirv_capabilities(*code);
            if (std::find(caps.begin(), caps.end(), capability) != caps.end()) { return true; }
        }
        return false;
    }

    // memory, measured on every kernel of two projects:
    // - a worker's session: 0.55 GB, under ASan 2.5 GB
    // - a kernel while it builds: up to 95 MB per second it takes (most under 0.2 GB, reflection traces 2.2 GB)
#if __has_feature(address_sanitizer)
    constexpr u64 SESSION_BYTES = 2560ull << 20;
#else
    constexpr u64 SESSION_BYTES = 640ull << 20;
#endif
    constexpr u64 KERNEL_BYTES_PER_MS = 128ull << 10;
    // never built before: the largest, twins aside (they go by their kernel's time)
    constexpr u64 UNKNOWN_KERNEL_BYTES = 1280ull << 20;

    u64 kernel_bytes(const task_t& t)
    { return t.estimate == UINT32_MAX ? UNKNOWN_KERNEL_BYTES : t.estimate * KERNEL_BYTES_PER_MS; }

    bool larger(const task_t& a, const task_t& b) { return a.estimate > b.estimate; }

    // a thread's Slang sessions, each made at its first file
    struct sessions_t
    {
        slang::IGlobalSession* global = nullptr;
        const std::vector<std::string>& search_paths;
        // [1]: of the quick jobs
        Slang::ComPtr<slang::ISession> of_kind[2];

        slang::ISession* get(const job_t& job)
        {
            Slang::ComPtr<slang::ISession>& s = of_kind[job.quick ? 1 : 0];
            if (!s) { s = create_session(global, search_paths, job.quick ? QUICK_DEBUG_INFO : DEBUG_INFO); }
            if (!s) { TAU_LOG_ERROR("SHADER_COOKER", "Could not create a Slang session"); }
            return s.get();
        }
    };

    // the queue (largest first) across the workers, each with its own Slang sessions (this thread works on the main
    // ones); a kernel starts once it fits into the room beside those building, or alone
    // a kernel declaring ray queries queues its software-rays twin
    void run_pool(sessions_t& main_sessions, std::vector<task_t> queue, u32 workers, u64 room)
    {
        std::mutex mutex;
        std::condition_variable wake;
        u32 busy = 0;
        u64 used = 0;

        const auto fitting = [&]
        {
            return std::ranges::find_if(queue,
                                        [&](const task_t& t) { return busy == 0 || used + kernel_bytes(t) <= room; });
        };

        // false: nothing left, and nothing building that could queue more
        const auto take = [&](task_t& out)
        {
            std::unique_lock lock(mutex);
            auto it = queue.end();
            wake.wait(lock,
                      [&]
                      {
                          it = fitting();
                          return it != queue.end() || busy == 0;
                      });
            if (it == queue.end()) { return false; }

            out = *it;
            queue.erase(it);
            used += kernel_bytes(out);
            busy++;
            return true;
        };
        const auto done = [&](const task_t& t, const std::optional<task_t>& twin)
        {
            std::scoped_lock lock(mutex);
            if (twin) { queue.insert(std::ranges::upper_bound(queue, *twin, larger), *twin); }
            used -= kernel_bytes(t);
            busy--;
            wake.notify_all();
        };

        const auto work = [&](sessions_t& sessions)
        {
            // each file's module in this session, loaded at its first kernel here
            std::unordered_map<const file_t*, slang::IModule*> modules;
            task_t t;
            while (take(t))
            {
                file_t& f = *t.file;
                std::optional<task_t> twin;
                bool unchanged = false;
                if (f.failed)
                {
                    done(t, twin);
                    continue;
                }

                const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
                bool ok = false;
                try
                {
                    slang::ISession* session = sessions.get(*f.job);
                    slang::IModule*& module = modules[&f];
                    if (session && !module)
                    {
                        // the main session logged its warnings
                        Slang::ComPtr<slang::IBlob> diag;
                        module = load_module(session, f, diag.writeRef());
                        if (!module && diag)
                        {
                            TAU_LOG_ERROR("SHADER_COOKER", "{}", (const char*)diag->getBufferPointer());
                            keep_diagnostics(*f.job, (const char*)diag->getBufferPointer());
                        }
                    }
                    builder_t b{session, module, *f.job, f.job->input_path, false};
                    ok = module && build(b, t, unchanged);
                }
                catch (const std::exception& e)
                {
                    TAU_LOG_ERROR("SHADER_COOKER", "'{}': {}", f.job->input_path, e.what());
                }
                catch (...)
                {
                    TAU_LOG_ERROR("SHADER_COOKER", "'{}': an unknown exception", f.job->input_path);
                }
                f.ms[t.slot] = static_cast<u32>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start)
                        .count());
                if (!ok) { f.failed = true; }
                else if (!unchanged)
                {
                    f.built[t.slot] = 1;
                    if (t.twin != NO_TWIN && declares(f.res.kernels[t.slot], CAP_RAY_QUERY))
                    {
                        twin = t;
                        twin->slot = t.twin;
                        twin->twin = NO_TWIN;
                        twin->tier |= SHADER_TIER_SOFTWARE_RAYS;
                        // unknown: up to twice the kernel's own time
                        const auto it = f.job->last_ms.find(kernel_key(f.res.kernels[t.twin].header));
                        twin->estimate = it != f.job->last_ms.end() ? it->second : f.ms[t.slot] * 2;
                    }
                }
                done(t, twin);
            }
        };

        std::vector<std::thread> threads;
        for (u32 i = 1; i < workers; i++)
        {
            threads.emplace_back(
                [&]
                {
                    try
                    {
                        Slang::ComPtr<slang::IGlobalSession> global;
                        const SlangGlobalSessionDesc desc = {};
                        if (SLANG_FAILED(slang::createGlobalSession(&desc, global.writeRef())))
                        {
                            TAU_LOG_ERROR("SHADER_COOKER", "A shader worker could not create its Slang session");
                            return;
                        }
                        sessions_t sessions = {global.get(), main_sessions.search_paths};
                        work(sessions);
                    }
                    catch (const std::exception& e)
                    {
                        TAU_LOG_ERROR("SHADER_COOKER", "A shader worker stopped: {}", e.what());
                    }
                });
        }
        work(main_sessions);
        for (std::thread& t : threads) { t.join(); }
    }

    bool write_taushader(const std::string& output_path, const slang_compilation_res_t& res)
    {
        byte_writer_t out;

        // headers go to disk byte for byte, padding included
        // zero each struct first so two cooks of one shader write identical files
        shader_header_t header;
        std::memset(&header, 0, sizeof(header));
        header.magic = TAU_SHADER_MAGIC;
        header.version = TAU_SHADER_VERSION;
        header.has_parameters = res.shader_types.empty() ? 0 : 1;
        header.kernel_count = static_cast<u32>(res.kernels.size());
        out.write(header);

        if (!res.shader_types.empty())
        {
            shader_module_info_t module = res.shader_types[0];

            shader_module_header_t mod_header;
            std::memset(&mod_header, 0, sizeof(mod_header));
            std::snprintf(mod_header.name, sizeof(mod_header.name), "%s", module.name.c_str());
            mod_header.kind = module.kind;
            mod_header.size = module.size;
            mod_header.member_count = static_cast<u32>(module.members.size());
            mod_header.ray_alpha_texture = module.ray_alpha_texture;
            mod_header.ray_alpha_sampler = module.ray_alpha_sampler;
            mod_header.ray_alpha_scale = module.ray_alpha_scale;
            out.write(mod_header);

            for (auto [name_hash, member] : module.members)
            {
                shader_member_header_t member_header;
                std::memset(&member_header, 0, sizeof(member_header));
                member_header.name_hash = name_hash;
                member_header.offset = member.offset;
                member_header.size = member.size;
                member_header.type = member.type;
                member_header.edit = member.edit;
                member_header.range_min = member.range_min;
                member_header.range_max = member.range_max;
                std::snprintf(member_header.name, sizeof(member_header.name), "%s", member.name.c_str());
                std::snprintf(member_header.enum_names, sizeof(member_header.enum_names), "%s",
                              member.enum_names.c_str());
                std::snprintf(member_header.tooltip, sizeof(member_header.tooltip), "%s", member.tooltip.c_str());

                out.write(member_header);
            }
            out.array(module.defaults);
        }

        for (const kernel_t& k : res.kernels)
        {
            shader_kernel_header_t h = k.header;
            h.vert_words = static_cast<u32>(k.vert.size());
            h.frag_words = static_cast<u32>(k.frag.size());
            h.comp_words = static_cast<u32>(k.comp.size());
            out.write(h);
            for (const std::vector<u32>* code : {&k.vert, &k.frag, &k.comp}) { out.array(*code); }
        }
        return os::write_file_atomic(output_path, out.data);
    }

    // the path derived module name: relative to the first input dir holding the file, dotted
    std::string path_module_name(const std::string& input_path, const std::vector<std::string>& dirs)
    {
        for (const std::string& dir : dirs)
        {
            std::error_code ec;
            std::filesystem::path rel_path = std::filesystem::relative(input_path, dir, ec);
            if (!ec && !rel_path.empty() && rel_path.string().find("..") == std::string::npos)
            {
                std::string name = rel_path.replace_extension("").generic_string();
                std::replace(name.begin(), name.end(), '/', '.');
                return name;
            }
        }
        return std::filesystem::path(input_path).stem().string();
    }

    // the reserved twins their kernel did not need dropped
    void keep_built(file_t& f)
    {
        size_t out = 0;
        for (size_t i = 0; i < f.res.kernels.size(); i++)
        {
            if (!f.built[i]) { continue; }
            if (out != i)
            {
                f.res.kernels[out] = std::move(f.res.kernels[i]);
                f.ms[out] = f.ms[i];
            }
            out++;
        }
        f.res.kernels.resize(out);
        f.ms.resize(out);
    }

    // each device tier's kernel of an entry, switch set and class: of those it can run, the one made for the most of
    // its fallbacks (a twin exists only where its tier changes the code), else the full one (the device skips it); a
    // [SoftwareRaysOnly] entry: none on tiers with ray queries
    void assign_tiers(std::vector<kernel_t>& kernels, const std::vector<entry_t>& entries)
    {
        const auto rays_only = [&](const shader_kernel_header_t& h)
        {
            const std::string_view entry(h.entry, strnlen(h.entry, SHADER_NAME_MAX));
            return std::ranges::any_of(entries,
                                       [&](const entry_t& e) { return e.software_rays_only && e.name == entry; });
        };
        std::unordered_map<std::string, std::vector<size_t>> bases;
        for (size_t i = 0; i < kernels.size(); i++)
        {
            const shader_kernel_header_t& h = kernels[i].header;
            std::string key(h.entry, strnlen(h.entry, SHADER_NAME_MAX));
            key += "|" + std::to_string(h.switches) + "|";
            key.append(h.class_name, strnlen(h.class_name, SHADER_NAME_MAX));
            bases[key].push_back(i);
        }
        for (const auto& [key, members] : bases)
        {
            for (u32 d = 0; d < SHADER_TIER_COUNT; d++)
            {
                if ((d & SHADER_TIER_SOFTWARE_RAYS) == 0 && rays_only(kernels[members[0]].header)) { continue; }
                size_t pick = members[0];
                bool runnable = false;
                for (const size_t i : members)
                {
                    const shader_kernel_header_t& h = kernels[i].header;
                    const bool rays = (d & SHADER_TIER_SOFTWARE_RAYS) != 0 && declares(kernels[i], CAP_RAY_QUERY);
                    const bool mesh = (d & SHADER_TIER_VERTEX_RASTER) != 0 && h.mesh != 0;
                    if (rays || mesh || (h.tier & ~d) != 0) { continue; }
                    if (!runnable || std::popcount(h.tier) > std::popcount(kernels[pick].header.tier)) { pick = i; }
                    runnable = true;
                }
                if (!runnable)
                {
                    for (const size_t i : members)
                    {
                        if (kernels[i].header.tier == 0) { pick = i; }
                    }
                }
                kernels[pick].header.tiers |= 1u << d;
            }
        }
    }

    // a kernel needing an optional device feature: devices without it skip it
    void warn_optional(const std::string& path, const std::vector<kernel_t>& kernels)
    {
        struct feature_t
        {
            u32 capability;
            const char* name;
        };
        constexpr feature_t FEATURES[] = {
            {9,    "shaderFloat16"                     },
            {22,   "shaderInt16"                       },
            {39,   "shaderInt8"                        },
            {4433, "storageBuffer16BitAccess"          },
            {4434, "uniformAndStorageBuffer16BitAccess"},
            {4435, "storagePushConstant16"             },
            {4436, "storageInputOutput16"              },
            {4448, "storageBuffer8BitAccess"           },
            {4449, "uniformAndStorageBuffer8BitAccess" },
            {4450, "storagePushConstant8"              },
        };
        for (const feature_t& feature : FEATURES)
        {
            u32 count = 0;
            std::string first;
            for (const kernel_t& k : kernels)
            {
                if (!declares(k, feature.capability)) { continue; }
                if (count++ == 0) { first = kernel_key(k.header); }
            }
            if (count == 0) { continue; }
            TAU_LOG_WARN("SHADER_COOKER", "'{}': {} kernel(s) need {} ({}{}), GPUs without it skip them", path, count,
                         feature.name, first, count > 1 ? ", ..." : "");
        }
    }

    // a planned file's result: the effect stage's format, then the file as a serial cook writes it
    void finish(file_t& f)
    {
        job_t& job = *f.job;
        slang_compilation_res_t& res = f.res;
        if (res.is_class && res.shader_types[0].kind == shader_kind_e::MATERIAL_CLASS)
        {
            job.class_name = res.shader_types[0].name;
            job.class_shaded = res.class_shaded;
        }
        if (!f.failed && res.no_entry_point)
        {
            job.status = cook_status_e::SKIPPED;
            return;
        }
        if (!f.failed)
        {
            // the dropped twins' times too: they build again next time
            for (size_t i = 0; i < res.kernels.size(); i++)
            {
                if (f.ms[i] > 0) { job.kernel_ms[kernel_key(res.kernels[i].header)] = f.ms[i]; }
            }
            keep_built(f);
            assign_tiers(res.kernels, f.entries);
            warn_optional(job.input_path, res.kernels);
        }

        // an effect's stage sets its target: the HDR chain's RGBA16F, the display chain's RGB10A2
        bool ok = !f.failed;
        if (ok && !res.shader_types.empty() &&
            (res.shader_types[0].kind == shader_kind_e::HDR_EFFECT ||
             res.shader_types[0].kind == shader_kind_e::DISPLAY_EFFECT))
        {
            const bool display = res.shader_types[0].kind == shader_kind_e::DISPLAY_EFFECT;
            const VkFormat format = display ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R16G16B16A16_SFLOAT;
            for (kernel_t& k : res.kernels)
            {
                shader_kernel_header_t& h = k.header;
                if (h.kind != kernel_kind_e::RASTER) { continue; }
                if (h.color_count == 0) { h.color_count = 1; }
                if (h.color_count != 1 || (h.color_formats[0] != static_cast<u32>(format) &&
                                           h.color_formats[0] != static_cast<u32>(VK_FORMAT_UNDEFINED)))
                {
                    TAU_LOG_ERROR("SHADER_COOKER",
                                  "'{}': a {} effect draws one target in its stage's format ({}); leave out "
                                  "[RenderTarget] or name that one",
                                  job.input_path, display ? "display" : "hdr",
                                  display ? "RGB10A2_UNORM" : "RGBA16_FLOAT");
                    ok = false;
                    break;
                }
                h.color_formats[0] = static_cast<u32>(format);
            }
        }
        if (ok && !res.is_class) { res.success = !res.kernels.empty(); }

        if (!ok || !res.success)
        {
            TAU_LOG_ERROR("SHADER_COOKER", "Failed to cook: {}", job.input_path);
            job.status = cook_status_e::FAILED;
            return;
        }
        job.status = write_taushader(job.output_path, res) ? cook_status_e::COOKED : cook_status_e::FAILED;
    }

    void cook(const batch_t& batch, std::vector<job_t>& jobs)
    {
        if (jobs.empty()) { return; }
        for (job_t& job : jobs) { job.status = cook_status_e::FAILED; }
        if (!init()) { return; }

        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        const auto seconds_since = [](std::chrono::steady_clock::time_point from)
        { return std::chrono::duration<f64>(std::chrono::steady_clock::now() - from).count(); };

        const std::vector<std::string> search_paths = collect_search_paths(batch.dirs);
        sessions_t sessions = {global_session.get(), search_paths};
        // what a worker is worth starting for: a kernel, all of a quick file's
        u64 pieces = 0;

        std::vector<std::unique_ptr<file_t>> files;
        std::vector<task_t> tasks;
        for (job_t& job : jobs)
        {
            TAU_LOG_INFO("SHADER_COOKER", "Cooking Shader: {} -> {}", job.input_path, job.output_path);
            file_t& f = *files.emplace_back(std::make_unique<file_t>());
            f.job = &job;
            f.module_name = path_module_name(job.input_path, batch.dirs);

            std::ifstream file(job.input_path, std::ios::binary);
            if (!file.is_open())
            {
                TAU_LOG_ERROR("SHADER_COOKER", "Failed to open shader file: {}", job.input_path);
                f.failed = true;
                continue;
            }
            f.source.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
            slang::ISession* session = sessions.get(job);
            const size_t before = tasks.size();
            if (!session || !plan(f, session, batch.classes, tasks)) { f.failed = true; }
            pieces += job.quick ? std::min<size_t>(tasks.size() - before, 1) : tasks.size() - before;
            f.ms.assign(f.res.kernels.size(), 0);
            f.built.assign(f.res.kernels.size(), 0);
        }
        const f64 plan_seconds = seconds_since(start);

        // largest first: one kernel takes seconds, a late one would hold up the end
        std::ranges::stable_sort(tasks, larger);

        // another cook's turn: a small batch goes on with one worker, a large one waits
        os::file_lock_t turn;
        bool side_by_side = tasks.size() > 1;
        if (side_by_side && !take_turn(turn, false))
        {
            constexpr u64 SMALL_MS = 10'000;
            u64 total_ms = 0;
            for (const task_t& t : tasks) { total_ms += t.estimate; }
            side_by_side = total_ms > SMALL_MS;
            if (side_by_side)
            {
                TAU_LOG_INFO("SHADER_COOKER", "Waiting for another cook on this machine to finish its shaders");
                take_turn(turn, true);
            }
        }

        // half the budget for the workers' sessions, the rest for the kernels they build
        const u64 budget = memory_budget();
        const u64 cores = std::max(1u, std::thread::hardware_concurrency());
        const u64 fit = side_by_side ? std::max<u64>(1, budget / 2 / SESSION_BYTES) : 1;
        const u64 cap = batch.max_workers > 0 ? batch.max_workers : UINT64_MAX;
        const u32 workers = static_cast<u32>(std::min({cores, fit, cap, pieces}));
        const u64 room = budget - std::min(budget, workers * SESSION_BYTES);
        const std::chrono::steady_clock::time_point built = std::chrono::steady_clock::now();
        if (!tasks.empty()) { run_pool(sessions, std::move(tasks), workers, room); }
        os::unlock_file(turn);

        u32 kernels = 0;
        u32 rays = 0;
        u32 vertex = 0;
        for (const std::unique_ptr<file_t>& f : files)
        {
            finish(*f);
            for (const kernel_t& k : f->res.kernels)
            {
                kernels++;
                rays += (k.header.tier & SHADER_TIER_SOFTWARE_RAYS) != 0 ? 1 : 0;
                vertex += (k.header.tier & SHADER_TIER_VERTEX_RASTER) != 0 ? 1 : 0;
            }
        }
        TAU_LOG_INFO("SHADER_COOKER",
                     "{} shaders, {} kernels ({} software-rays, {} vertex twins), {} workers in {} MB: front ends "
                     "{:.1f} s, kernels {:.1f} s",
                     files.size(), kernels, rays, vertex, workers, budget >> 20, plan_seconds, seconds_since(built));
    }

    namespace
    {
        std::string string_argument(slang::UserAttribute* attr)
        {
            size_t length = 0;
            const char* text = attr->getArgumentValueString(0, &length);
            return text ? std::string(text, length) : std::string{};
        }

        // an input's default, as many numbers as it has
        vec4 pin_default(slang::VariableReflection* var, shader_member_type_e type)
        {
            f32 out[4] = {};
            Slang::ComPtr<ISlangBlob> blob;
            if (SLANG_FAILED(var->getDefaultValueBlob(blob.writeRef())) || !blob) { return {}; }
            const u8* bytes = static_cast<const u8*>(blob->getBufferPointer());
            const size_t count = std::min<size_t>(blob->getBufferSize() / sizeof(u32), 4);
            for (size_t i = 0; i < count; i++)
            {
                u32 word = 0;
                std::memcpy(&word, bytes + i * sizeof(u32), sizeof(u32));
                switch (type)
                {
                case shader_member_type_e::INT: out[i] = static_cast<f32>(static_cast<i32>(word)); break;
                case shader_member_type_e::UINT:
                case shader_member_type_e::BOOL: out[i] = static_cast<f32>(word); break;
                default: std::memcpy(&out[i], &word, sizeof(f32)); break;
                }
            }
            return {out[0], out[1], out[2], out[3]};
        }

        // false: it cannot be a node, logged
        bool read_node(slang::FunctionReflection* fn, const std::string& module, const std::string& scope,
                       const std::string& path, nodes::def_t& out)
        {
            const std::string name = fn->getName() ? fn->getName() : "";
            const auto fail = [&](const std::string& what)
            {
                TAU_LOG_ERROR("SHADER_COOKER", "{}: the node {} {}", path, name, what);
                return false;
            };

            out.type = module + "." + name;
            out.module = module;
            out.call = scope + name;
            for (u32 i = 0; i < fn->getUserAttributeCount(); i++)
            {
                slang::UserAttribute* attr = fn->getUserAttributeByIndex(i);
                const std::string kind = attribute_name(attr);
                if (kind == "Tooltip") { out.tooltip = string_argument(attr); }
                if (kind != "ParticleNode") { continue; }
                const std::string menu = string_argument(attr);
                const size_t slash = menu.rfind('/');
                out.group = slash == std::string::npos ? "" : menu.substr(0, slash);
                out.label = slash == std::string::npos ? menu : menu.substr(slash + 1);
            }

            slang::TypeReflection* result = fn->getReturnType();
            if (result && result->getKind() != slang::TypeReflection::Kind::None &&
                result->getScalarType() != slang::TypeReflection::ScalarType::Void)
            {
                nodes::pin_t& pin = out.outputs.emplace_back();
                pin.member.name = nodes::RESULT;
                pin.member.type = classify_member(result);
                pin.type = nodes::type_of(pin.member);
                if (pin.member.type == shader_member_type_e::UNKNOWN) { return fail("returns no number or vector"); }
                out.returns = true;
            }

            bool changes = false;
            for (u32 i = 0; i < fn->getParameterCount(); i++)
            {
                slang::VariableReflection* var = fn->getParameterByIndex(i);
                slang::TypeReflection* type = var->getType();
                const bool inout = var->findModifier(slang::Modifier::InOut) != nullptr;
                const bool output = !inout && var->findModifier(slang::Modifier::Out) != nullptr;
                nodes::arg_t& arg = out.args.emplace_back();

                if (type->getKind() == slang::TypeReflection::Kind::Struct)
                {
                    arg.type = type->getName() ? type->getName() : "";
                    const bool curve = arg.type == nodes::name_of(nodes::type_e::CURVE);
                    if (curve || arg.type == nodes::name_of(nodes::type_e::GRADIENT))
                    {
                        if (inout || output)
                        {
                            return fail("gives a " + arg.type + ": only numbers and vectors go on");
                        }
                        nodes::pin_t& pin = out.inputs.emplace_back();
                        pin.type = curve ? nodes::type_e::CURVE : nodes::type_e::GRADIENT;
                        bool ray_alpha = false;
                        pin.member.name = var->getName() ? var->getName() : "";
                        read_member_attributes(var, pin.member, name + "." + pin.member.name, ray_alpha);
                        arg.pin = static_cast<u32>(out.inputs.size() - 1);
                        continue;
                    }
                    arg.kind = nodes::arg_e::CONTEXT;
                    arg.written = inout;
                    if (output) { return fail("gives a " + arg.type + ": only numbers and vectors go on"); }
                    changes = changes || (inout && arg.type != "ParticleRandom");
                    continue;
                }

                nodes::pin_t pin;
                pin.member.name = var->getName() ? var->getName() : "";
                pin.member.type = classify_member(type);
                if (pin.member.type == shader_member_type_e::UNKNOWN || inout)
                {
                    return fail("has the parameter " + pin.member.name +
                                ": an input is a float, float2 to float4, int, uint, bool, Curve or Gradient");
                }
                if (output)
                {
                    arg.kind = nodes::arg_e::OUTPUT;
                    pin.type = nodes::type_of(pin.member);
                    arg.pin = static_cast<u32>(out.outputs.size());
                    out.outputs.push_back(std::move(pin));
                    continue;
                }

                bool salt = false;
                for (u32 a = 0; a < var->getUserAttributeCount(); a++)
                {
                    salt = salt || attribute_name(var->getUserAttributeByIndex(a)) == "Salt";
                }
                if (salt)
                {
                    if (pin.member.type != shader_member_type_e::UINT) { return fail("has a [Salt] that is no uint"); }
                    arg.kind = nodes::arg_e::SALT;
                    continue;
                }
                bool ray_alpha = false;
                read_member_attributes(var, pin.member, name + "." + pin.member.name, ray_alpha);
                pin.type = nodes::type_of(pin.member);
                pin.initial = pin_default(var, pin.member.type);
                arg.pin = static_cast<u32>(out.inputs.size());
                out.inputs.push_back(std::move(pin));
            }
            if (changes && !out.outputs.empty())
            {
                return fail("changes what it is handed and gives a value: a step does the one, a value the other");
            }
            if (!changes && out.outputs.empty()) { return fail("changes nothing and gives nothing"); }
            return true;
        }

        bool collect_nodes(slang::DeclReflection* parent, const std::string& module, const std::string& scope,
                           const std::string& path, std::vector<nodes::def_t>& out)
        {
            bool ok = true;
            for (u32 i = 0; i < parent->getChildrenCount(); i++)
            {
                slang::DeclReflection* decl = parent->getChild(i);
                if (!decl) { continue; }
                if (decl->getKind() == slang::DeclReflection::Kind::Namespace)
                {
                    ok = collect_nodes(decl, module, scope + decl->getName() + "::", path, out) && ok;
                    continue;
                }
                if (decl->getKind() != slang::DeclReflection::Kind::Func) { continue; }
                slang::FunctionReflection* fn = decl->asFunction();
                bool node = false;
                for (u32 a = 0; fn && a < fn->getUserAttributeCount(); a++)
                {
                    node = node || attribute_name(fn->getUserAttributeByIndex(a)) == "ParticleNode";
                }
                if (!node) { continue; }
                nodes::def_t def;
                if (read_node(fn, module, scope, path, def)) { out.push_back(std::move(def)); }
                else
                {
                    ok = false;
                }
            }
            return ok;
        }
    } // namespace

    bool read_nodes(const std::vector<std::string>& dirs, const std::vector<std::string>& files,
                    std::vector<nodes::def_t>& out, std::vector<std::filesystem::path>& dependencies)
    {
        out.clear();
        if (files.empty()) { return true; }
        if (!init()) { return false; }
        const Slang::ComPtr<slang::ISession> session = create_session(global_session, collect_search_paths(dirs));
        if (!session) { return false; }

        bool ok = true;
        for (const std::string& path : files)
        {
            const std::string name = std::filesystem::path(path).stem().string();
            Slang::ComPtr<slang::IBlob> diagnostics;
            slang::IModule* module = session->loadModule(name.c_str(), diagnostics.writeRef());
            if (!module)
            {
                // cooking the file itself says why
                TAU_LOG_ERROR("SHADER_COOKER", "{} does not compile: the graphs keep the nodes they had", path);
                dependencies.emplace_back(path);
                ok = false;
                continue;
            }
            for (SlangInt32 i = 0; i < module->getDependencyFileCount(); i++)
            {
                const char* dep = module->getDependencyFilePath(i);
                if (dep && std::ranges::find(dependencies, std::filesystem::path(dep)) == dependencies.end())
                {
                    dependencies.emplace_back(dep);
                }
            }
            ok = collect_nodes(module->getModuleReflection(), name, {}, path, out) && ok;
        }
        for (size_t i = 0; i < out.size(); i++)
        {
            for (size_t j = i + 1; j < out.size(); j++)
            {
                if (out[i].call != out[j].call) { continue; }
                TAU_LOG_ERROR("SHADER_COOKER", "{} and {} are nodes of one name: rename one", out[i].type, out[j].type);
                ok = false;
            }
        }
        return ok;
    }
} // namespace tau::cooker::shader
