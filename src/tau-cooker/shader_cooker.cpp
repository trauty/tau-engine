#include "shader_cooker.h"

#include "tau-cooker/cache_manager.h"
#include "tau/assets/shader.h"
#include "tau/assets/shader_format.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/shader_shared.h"

#define XXH_INLINE_ALL
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <slang-com-ptr.h>
#include <slang.h>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>
#include <xxhash.h>

namespace tau::cooker::shader
{
    namespace
    {
        Slang::ComPtr<slang::IGlobalSession> global_session;

        // one compile session per run, so shared modules are parsed and checked once
        Slang::ComPtr<slang::ISession> run_session;
    } // namespace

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
        return false;
    }

    shader_member_type_e classify_member(slang::TypeReflection* type)
    {
        using Kind = slang::TypeReflection::Kind;
        using Scalar = slang::TypeReflection::ScalarType;

        const Kind kind = type->getKind();

        auto from_scalar = [](Scalar scalar, u32_t components) -> shader_member_type_e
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
            return from_scalar(type->getScalarType(), static_cast<u32_t>(type->getElementCount()));
        }

        return shader_member_type_e::UNKNOWN;
    }

    void read_member_attributes(slang::VariableReflection* var, shader_member_t& member, const std::string& full_name)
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

            std::string name = attr->getName();
            if (name.size() > 9 && name.compare(name.size() - 9, 9, "Attribute") == 0) { name.erase(name.size() - 9); }

            if (name == "Hidden") { member.edit = shader_member_edit_e::HIDDEN; }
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
    void read_default(slang::VariableReflection* var, const shader_member_t& member, std::vector<u8_t>& defaults)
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

    void flatten_members(slang::TypeLayoutReflection* type_layout, const std::string& prefix, u32_t base_offset,
                         tau::flat_map_t<shader_member_t>& members, std::vector<u8_t>& defaults)
    {
        u32_t field_count = type_layout->getFieldCount();
        for (u32_t i = 0; i < field_count; i++)
        {
            slang::VariableLayoutReflection* field = type_layout->getFieldByIndex(i);
            std::string field_name = field->getVariable()->getName();
            std::string full_name = prefix.empty() ? field_name : prefix + "_" + field_name;
            u32_t field_offset = base_offset + static_cast<u32_t>(field->getOffset());
            slang::TypeLayoutReflection* field_type_layout = field->getTypeLayout();

            if (field_type_layout->getType()->getKind() == slang::TypeReflection::Kind::Struct)
            {
                flatten_members(field_type_layout, full_name, field_offset, members, defaults);
            }
            else
            {
                shader_member_t member;
                member.name = full_name;
                member.offset = field_offset;
                member.size = static_cast<u32_t>(field_type_layout->getSize());
                member.type = classify_member(field_type_layout->getType());
                read_member_attributes(field->getVariable(), member, full_name);
                read_default(field->getVariable(), member, defaults);
                members[tau::hash_string(full_name)] = member;
            }
        }
    }

    // gpu_structs.h sizes: C++ static_asserts, Slang checked here
    namespace
    {
        struct gpu_size_t
        {
            const char* name;
            u32_t size;
        };

#define TAU_GPU_SIZE_ENTRY(T, n) gpu_size_t{#T, n},
        constexpr gpu_size_t GPU_SIZES[] = {TAU_GPU_STRUCT_SIZES(TAU_GPU_SIZE_ENTRY)};
#undef TAU_GPU_SIZE_ENTRY

        bool gpu_sizes_checked = false;
        bool gpu_sizes_ok = true;
    } // namespace

    u64_t core_layout_stamp()
    {
        std::string described;
        for (const gpu_size_t& entry : GPU_SIZES)
        {
            described += std::string(entry.name) + ":" + std::to_string(entry.size) + ";";
        }
        return XXH3_64bits(described.data(), described.size());
    }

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

            const u32_t size = static_cast<u32_t>(type_layout->getSize());
            const u32_t stride = static_cast<u32_t>(type_layout->getStride());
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

    std::string attribute_name(slang::UserAttribute* attr)
    {
        std::string name = attr && attr->getName() ? attr->getName() : "";
        if (name.size() > 9 && name.compare(name.size() - 9, 9, "Attribute") == 0) { name.erase(name.size() - 9); }
        return name;
    }

    // finds the struct carrying [MaterialClass], [DecalClass], [HdrEffect] or [DisplayEffect] by walking declarations
    // Slang lists only used parameters, and a parameter struct reached via getMaterial<T>() is not one
    std::vector<shader_module_info_t> reflect_slang_layout(slang::ProgramLayout* layout,
                                                           slang::DeclReflection* module_decl, bool& out_valid)
    {
        std::vector<shader_module_info_t> res;
        if (module_decl == nullptr) { return res; }

        const unsigned int child_count = module_decl->getChildrenCount();
        for (unsigned int i = 0; i < child_count; i++)
        {
            slang::DeclReflection* decl = module_decl->getChild(i);
            if (!decl || decl->getKind() != slang::DeclReflection::Kind::Struct) { continue; }

            slang::TypeReflection* target_type = decl->getType();
            if (!target_type) { continue; }

            bool found = false;
            shader_module_info_t info;
            info.name = target_type->getName() ? target_type->getName() : "Unknown";

            for (u32_t attr_idx = 0; attr_idx < target_type->getUserAttributeCount() && !found; attr_idx++)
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
            info.size = static_cast<u32_t>(struct_layout->getSize());
            info.defaults.assign(info.size, 0);
            flatten_members(struct_layout, "", 0, info.members, info.defaults);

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

    slang::ISession* shared_session(const std::vector<std::string>& input_dirs)
    {
        if (run_session) { return run_session.get(); }

        const std::vector<std::string> search_paths = collect_search_paths(input_dirs);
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

        // scalar, row-major (mul(M, v)), named entry points, SPIR-V 1.6
        // debug info in every cook (RenderDoc / Nsight source)
        add_int_option(slang::CompilerOptionName::EmitSpirvDirectly, 1);
        add_int_option(slang::CompilerOptionName::GLSLForceScalarLayout, 1);
        add_int_option(slang::CompilerOptionName::MatrixLayoutRow, 1);
        add_int_option(slang::CompilerOptionName::VulkanUseEntryPointName, 1);
        add_int_option(slang::CompilerOptionName::DebugInformation, SLANG_DEBUG_INFO_LEVEL_STANDARD);

        // debug cook unoptimised: ~1% more code, the driver optimises
        add_int_option(slang::CompilerOptionName::Optimization,
                       COOK_SHADER_DEBUG ? SLANG_OPTIMIZATION_LEVEL_NONE : SLANG_OPTIMIZATION_LEVEL_MAXIMAL);

        slang::TargetDesc target_desc = {};
        target_desc.format = SLANG_SPIRV;
        target_desc.profile = global_session->findProfile("spirv_1_6");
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

        global_session->createSession(session_desc, run_session.writeRef());
        return run_session.get();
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
        u32_t depth_compare = VK_COMPARE_OP_GREATER_OR_EQUAL;
        bool depth_clamp = false;
        // [DepthFormat]: VK_FORMAT_UNDEFINED, the device's
        u32_t depth_format = VK_FORMAT_UNDEFINED;
    };

    struct entry_t
    {
        Slang::ComPtr<slang::IEntryPoint> entry;
        std::string name;
        SlangStage stage = SLANG_STAGE_NONE;
        // generic over a material class: one kernel per class meeting its constraint
        bool generic = false;
        // the interface the class parameter must implement (IShadedClass: the shaded classes only), null: any class
        slang::TypeReflection* constraint = nullptr;
        // generic, but no class of the run meets the constraint: no kernels
        bool skipped = false;
        raster_attr_t raster;
    };

    slang::TypeReflection* class_constraint(slang::FunctionReflection* fn)
    {
        slang::GenericReflection* generic = fn ? fn->getGenericContainer() : nullptr;
        if (!generic || generic->getTypeParameterCount() == 0) { return nullptr; }
        slang::VariableReflection* param = generic->getTypeParameter(0);
        if (generic->getTypeParameterConstraintCount(param) == 0) { return nullptr; }
        return generic->getTypeParameterConstraintType(param, 0);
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

    std::string attribute_string(slang::UserAttribute* attr, u32_t index)
    {
        size_t len = 0;
        const char* s = attr->getArgumentValueString(index, &len);
        return s ? std::string(s, len) : std::string{};
    }

    bool read_raster_attribute(slang::FunctionReflection* fn, const std::string& file_path, entry_t& e)
    {
        for (u32_t i = 0; i < fn->getUserAttributeCount(); i++)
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
                              "TransparentAdd, TransparentMult or TransparentDual",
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
        for (std::size_t i = 5; i < words.size();)
        {
            const u32 count = words[i] >> 16;
            if (count == 0) { break; }
            if ((words[i] & 0xffffu) == OP_ENTRY_POINT && i + 3 < words.size())
            {
                const char* name = reinterpret_cast<const char*>(&words[i + 3]);
                const std::size_t max = (count - 3) * 4;
                return std::string(name, strnlen(name, max));
            }
            i += count;
        }
        return {};
    }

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
        std::size_t after_capabilities = 5;
        for (std::size_t i = 5; i < words.size();)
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

    void copy_name(char (&dst)[SHADER_NAME_MAX], const std::string& src)
    { std::snprintf(dst, sizeof(dst), "%s", src.c_str()); }

    // links entry points and emits their kernels, specialising generic ones per class
    struct kernel_builder_t
    {
        slang::ISession* session;
        slang::IModule* module;
        const std::string& file_path;
        const std::vector<std::string>& classes;
        slang_compilation_res_t& res;

        void log_diagnostics(slang::IBlob* diag, bool failed)
        {
            if (!diag || diag->getBufferSize() == 0) { return; }
            if (failed) { TAU_LOG_ERROR("SHADER_COOKER", "{}: {}", file_path, (const char*)diag->getBufferPointer()); }
            else
            {
                TAU_LOG_WARN("SHADER_COOKER", "{}: {}", file_path, (const char*)diag->getBufferPointer());
            }
        }

        // the entry as it is, or specialised for class `cls`
        Slang::ComPtr<slang::IComponentType> variant(const entry_t& e, const std::string& cls)
        {
            Slang::ComPtr<slang::IComponentType> out;
            if (!e.generic)
            {
                out = e.entry;
                return out;
            }
            slang::TypeReflection* type = module->getLayout()->findTypeByName(cls.c_str());
            if (!type)
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': entry '{}' is generic, but class '{}' is not visible to it",
                              file_path, e.name, cls);
                return out;
            }
            const slang::SpecializationArg arg = slang::SpecializationArg::fromType(type);
            Slang::ComPtr<slang::IBlob> diag;
            const SlangResult r = e.entry->specialize(&arg, 1, out.writeRef(), diag.writeRef());
            log_diagnostics(diag, SLANG_FAILED(r));
            if (SLANG_FAILED(r)) { out = nullptr; }
            return out;
        }

        Slang::ComPtr<slang::IComponentType> link(std::initializer_list<slang::IComponentType*> parts)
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
            if (linked && !verify_core_layouts(linked->getLayout())) { linked = nullptr; }
            return linked;
        }

        // codegen can fail after a clean link and its diagnostics are the only explanation
        bool emit(slang::IComponentType* linked, int index, std::vector<u32>& out)
        {
            Slang::ComPtr<slang::IBlob> code, diag;
            linked->getEntryPointCode(index, 0, code.writeRef(), diag.writeRef());
            log_diagnostics(diag, !code);
            if (!code) { return false; }
            // validated by Slang, optimised in a release cook, see init()
            const u32* words = static_cast<const u32*>(code->getBufferPointer());
            out.assign(words, words + code->getBufferSize() / 4);
            return true;
        }

        // the variants an entry (or a pair) is built for: one, or one per class meeting its constraint
        std::vector<std::string> variants(const entry_t& e)
        {
            if (!e.generic) { return {std::string{}}; }
            if (!e.constraint) { return classes; }
            slang::ProgramLayout* layout = module->getLayout();
            std::vector<std::string> out;
            for (const std::string& cls : classes)
            {
                slang::TypeReflection* type = layout->findTypeByName(cls.c_str());
                if (type && layout->isSubType(type, e.constraint)) { out.push_back(cls); }
            }
            return out;
        }

        bool find_stage(entry_t& e)
        {
            const std::vector<std::string> v = variants(e);
            if (v.empty() && !classes.empty())
            {
                e.skipped = true;
                return true;
            }
            if (v.empty())
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': entry '{}' is generic, but the run has no material classes",
                              file_path, e.name);
                return false;
            }
            Slang::ComPtr<slang::IComponentType> c = variant(e, v[0]);
            if (!c) { return false; }
            Slang::ComPtr<slang::IComponentType> linked = link({c.get()});
            if (!linked) { return false; }
            e.stage = linked->getLayout()->getEntryPointByIndex(0)->getStage();
            return true;
        }

        kernel_t& add(const entry_t& named, const std::string& cls, kernel_kind_e kind)
        {
            kernel_t& k = res.kernels.emplace_back();
            std::memset(&k.header, 0, sizeof(k.header));
            copy_name(k.header.entry, named.name);
            copy_name(k.header.class_name, cls);
            k.header.kind = kind;
            return k;
        }

        bool compute(const entry_t& e)
        {
            for (const std::string& cls : variants(e))
            {
                Slang::ComPtr<slang::IComponentType> c = variant(e, cls);
                if (!c) { return false; }
                Slang::ComPtr<slang::IComponentType> linked = link({c.get()});
                if (!linked) { return false; }
                kernel_t& k = add(e, cls, kernel_kind_e::COMPUTE);
                if (!emit(linked, 0, k.comp)) { return false; }
                copy_name(k.header.comp_name, spirv_entry_name(k.comp));
            }
            return true;
        }

        // reverse z; the state from the fragment entry's [Raster], else the vertex entry's (depth only)
        bool raster(const entry_t* vertex, const entry_t* fragment)
        {
            const entry_t& named = fragment ? *fragment : *vertex;
            const raster_attr_t& state = named.raster;
            const entry_t& generic = fragment && fragment->generic ? *fragment : *vertex;
            for (const std::string& cls : variants(generic))
            {
                Slang::ComPtr<slang::IComponentType> vs = variant(*vertex, cls);
                Slang::ComPtr<slang::IComponentType> fs;
                if (fragment) { fs = variant(*fragment, cls); }
                if (!vs || (fragment && !fs)) { return false; }
                Slang::ComPtr<slang::IComponentType> linked = fragment ? link({vs.get(), fs.get()}) : link({vs.get()});
                if (!linked) { return false; }

                kernel_t& k = add(named, cls, kernel_kind_e::RASTER);
                shader_kernel_header_t& h = k.header;
                h.mesh = vertex->stage == SLANG_STAGE_MESH ? 1u : 0u;
                h.blend = state.blend;
                h.depth_test = state.depth_test;
                h.depth_write = state.depth_write;
                h.depth_attachment = state.depth_test || state.depth_write;
                h.depth_compare = state.depth_compare;
                h.depth_clamp = state.depth_clamp ? 1u : 0u;
                h.depth_format = state.depth_format;
                h.cull = state.cull;
                if (!emit(linked, 0, k.vert)) { return false; }
                copy_name(h.vert_name, spirv_entry_name(k.vert));
                if (!fragment) { continue; }
                if (!emit(linked, 1, k.frag)) { return false; }
                if (h.mesh) { primitive_id_through_mesh(k.frag); }
                copy_name(h.frag_name, spirv_entry_name(k.frag));
                if (!read_target_formats(linked->getLayout()->getEntryPointByIndex(1), h)) { return false; }
            }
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
                    h.color_formats[h.color_count++] = static_cast<u32_t>(format);
                }
            }
            return true;
        }
    };

    slang_compilation_res_t compile_slang_to_spirv(const std::string& module_name, const std::string& file_path,
                                                   const std::string& source_code,
                                                   const std::vector<std::string>& input_dirs,
                                                   const std::string& require_import,
                                                   const std::vector<std::string>& classes)
    {
        slang_compilation_res_t res;

        slang::ISession* session = shared_session(input_dirs);
        if (session == nullptr)
        {
            TAU_LOG_ERROR("SHADER_COOKER", "Could not create a Slang session");
            return res;
        }

        Slang::ComPtr<slang::IBlob> diag_blob;

        // already compiled and checked if an earlier shader imported it
        slang::IModule* module = find_loaded_module(session, file_path);
        if (module == nullptr)
        {
            // load under the name `import` uses so later importers reuse this copy
            // on a name clash (see collect_search_paths) use the path derived name
            const std::string import_name = std::filesystem::path(file_path).stem().string();
            const bool name_taken = find_loaded_module_by_name(session, import_name) != nullptr;
            const std::string& load_name = name_taken ? module_name : import_name;

            module = session->loadModuleFromSourceString(load_name.c_str(), file_path.c_str(), source_code.c_str(),
                                                         diag_blob.writeRef());
        }

        if (diag_blob && diag_blob->getBufferSize() > 0)
        {
            // loaded despite diagnostics, warnings only
            if (module) { TAU_LOG_WARN("SHADER_COOKER", "{}", (const char*)diag_blob->getBufferPointer()); }
            else
            {
                TAU_LOG_ERROR("SHADER_COOKER", "{}", (const char*)diag_blob->getBufferPointer());
            }
        }
        if (!module) { return res; }

        // files Slang read to build the module: the real import closure plus the file itself
        const SlangInt32 dep_count = module->getDependencyFileCount();
        for (SlangInt32 i = 0; i < dep_count; i++)
        {
            const char* dep = module->getDependencyFilePath(i);
            if (dep != nullptr) { res.dependencies.emplace_back(dep); }
        }

        if (!require_import.empty() &&
            std::none_of(res.dependencies.begin(), res.dependencies.end(), [&](const std::filesystem::path& dep)
                         { return same_file(dep.generic_string().c_str(), require_import); }))
        {
            res.no_entry_point = true;
            return res;
        }

        bool valid = true;
        res.shader_types = reflect_slang_layout(module->getLayout(), module->getModuleReflection(), valid);
        if (!valid) { return res; }
        res.is_class = !res.shader_types.empty() && (res.shader_types[0].kind == shader_kind_e::MATERIAL_CLASS ||
                                                     res.shader_types[0].kind == shader_kind_e::DECAL_CLASS);
        if (res.is_class && res.shader_types[0].kind == shader_kind_e::MATERIAL_CLASS)
        {
            slang::ProgramLayout* layout = module->getLayout();
            slang::TypeReflection* shaded = layout->findTypeByName("IShadedClass");
            slang::TypeReflection* type = layout->findTypeByName(res.shader_types[0].name.c_str());
            res.class_shaded = shaded && type && layout->isSubType(type, shaded);
        }

        // every [shader(...)] function of the file itself
        std::vector<entry_t> entries;
        for (SlangInt32 i = 0; i < module->getDefinedEntryPointCount(); i++)
        {
            entry_t e;
            if (SLANG_FAILED(module->getDefinedEntryPoint(i, e.entry.writeRef())) || !e.entry) { continue; }
            slang::FunctionReflection* fn = e.entry->getFunctionReflection();
            e.name = fn && fn->getName() ? fn->getName() : "";
            e.generic = e.entry->getSpecializationParamCount() > 0;
            e.constraint = e.generic ? class_constraint(fn) : nullptr;
            if (fn && !read_raster_attribute(fn, file_path, e)) { return res; }
            entries.push_back(std::move(e));
        }

        // an effect's vertex entry: tau_post's fullscreen triangle
        const bool effect = !res.shader_types.empty() && (res.shader_types[0].kind == shader_kind_e::HDR_EFFECT ||
                                                          res.shader_types[0].kind == shader_kind_e::DISPLAY_EFFECT);
        if (effect && !entries.empty())
        {
            slang::IModule* post = find_loaded_module_by_name(session, "tau_post");
            entry_t e;
            e.name = "post_vertex";
            if (!post || SLANG_FAILED(post->findAndCheckEntryPoint("post_vertex", SLANG_STAGE_VERTEX,
                                                                   e.entry.writeRef(), diag_blob.writeRef())))
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': an effect imports tau_post (its vertex entry)", file_path);
                return res;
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
                return res;
            }
            res.success = true;
            return res;
        }
        if (entries.empty())
        {
            res.no_entry_point = res.shader_types.empty();
            if (!res.shader_types.empty())
            {
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': an effect needs a fragment entry taking a PostVertex", file_path);
            }
            return res;
        }

        kernel_builder_t b{session, module, file_path, classes, res};
        for (entry_t& e : entries)
        {
            if (!b.find_stage(e)) { return res; }
        }

        const entry_t* only_vertex = nullptr;
        u32_t vertex_count = 0;
        // the geometry stage of a raster pipeline: a vertex or a mesh entry
        const auto is_geometry = [](const entry_t& e)
        { return e.stage == SLANG_STAGE_VERTEX || e.stage == SLANG_STAGE_MESH; };
        for (const entry_t& e : entries)
        {
            if (!is_geometry(e)) { continue; }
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
            case SLANG_STAGE_COMPUTE:
                if (!b.compute(e)) { return res; }
                break;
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
                    return res;
                }
                paired.push_back(vertex);
                if (!b.raster(vertex, &e)) { return res; }
                break;
            }
            case SLANG_STAGE_VERTEX:
            case SLANG_STAGE_MESH: break;
            default:
                TAU_LOG_ERROR("SHADER_COOKER", "'{}': entry '{}' has a stage the engine does not build", file_path,
                              e.name);
                return res;
            }
        }
        // a vertex / mesh entry with its own [Raster] and no fragment entry naming it: depth only
        for (const entry_t& e : entries)
        {
            if (!is_geometry(e) || !e.raster.present) { continue; }
            if (std::find(paired.begin(), paired.end(), &e) != paired.end()) { continue; }
            if (!b.raster(&e, nullptr)) { return res; }
        }

        // an effect's stage sets its target: the HDR chain's RGBA16F, the display chain's RGB10A2
        if (!res.shader_types.empty() && (res.shader_types[0].kind == shader_kind_e::HDR_EFFECT ||
                                          res.shader_types[0].kind == shader_kind_e::DISPLAY_EFFECT))
        {
            const bool display = res.shader_types[0].kind == shader_kind_e::DISPLAY_EFFECT;
            const VkFormat format = display ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R16G16B16A16_SFLOAT;
            for (kernel_t& k : res.kernels)
            {
                shader_kernel_header_t& h = k.header;
                if (h.kind != kernel_kind_e::RASTER) { continue; }
                if (h.color_count == 0) { h.color_count = 1; }
                if (h.color_count != 1 || (h.color_formats[0] != static_cast<u32_t>(format) &&
                                           h.color_formats[0] != static_cast<u32_t>(VK_FORMAT_UNDEFINED)))
                {
                    TAU_LOG_ERROR("SHADER_COOKER",
                                  "'{}': a {} effect draws one target in its stage's format ({}); leave out "
                                  "[RenderTarget] or name that one",
                                  file_path, display ? "display" : "hdr", display ? "RGB10A2_UNORM" : "RGBA16_FLOAT");
                    return res;
                }
                h.color_formats[0] = static_cast<u32_t>(format);
            }
        }

        res.success = !res.kernels.empty();
        return res;
    }

    void write_taushader(const std::string& output_path, const slang_compilation_res_t& res)
    {
        std::filesystem::create_directories(std::filesystem::path(output_path).parent_path());

        std::ofstream out(output_path, std::ios::binary);
        if (!out.is_open())
        {
            TAU_LOG_ERROR("SHADER_COOKER", "Failed to open output file: {}", output_path);
            return;
        }

        // headers go to disk byte for byte, padding included
        // zero each struct first so two cooks of one shader write identical files
        shader_header_t header;
        std::memset(&header, 0, sizeof(header));
        header.magic = TAU_SHADER_MAGIC;
        header.version = TAU_SHADER_VERSION;
        header.has_parameters = res.shader_types.empty() ? 0 : 1;
        header.kernel_count = static_cast<u32_t>(res.kernels.size());
        out.write(reinterpret_cast<const char*>(&header), sizeof(shader_header_t));

        if (!res.shader_types.empty())
        {
            shader_module_info_t module = res.shader_types[0];

            shader_module_header_t mod_header;
            std::memset(&mod_header, 0, sizeof(mod_header));
            std::snprintf(mod_header.name, sizeof(mod_header.name), "%s", module.name.c_str());
            mod_header.kind = module.kind;
            mod_header.size = module.size;
            mod_header.member_count = static_cast<u32_t>(module.members.size());
            out.write(reinterpret_cast<const char*>(&mod_header), sizeof(shader_module_header_t));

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

                out.write(reinterpret_cast<const char*>(&member_header), sizeof(shader_member_header_t));
            }
            out.write(reinterpret_cast<const char*>(module.defaults.data()),
                      static_cast<std::streamsize>(module.defaults.size()));
        }

        for (const kernel_t& k : res.kernels)
        {
            shader_kernel_header_t h = k.header;
            h.vert_words = static_cast<u32_t>(k.vert.size());
            h.frag_words = static_cast<u32_t>(k.frag.size());
            h.comp_words = static_cast<u32_t>(k.comp.size());
            out.write(reinterpret_cast<const char*>(&h), sizeof(h));
            for (const std::vector<u32>* code : {&k.vert, &k.frag, &k.comp})
            {
                out.write(reinterpret_cast<const char*>(code->data()), static_cast<std::streamsize>(code->size() * 4));
            }
        }
    }

    cook_status_e cook_shader(const std::string& input_path, const std::string& output_path,
                              const std::vector<std::string>& input_dirs,
                              std::vector<std::filesystem::path>& out_dependencies, const cook_options_t& options)
    {
        TAU_LOG_INFO("SHADER_COOKER", "Cooking Shader: {} -> {}", input_path, output_path);
        if (!init()) { return cook_status_e::FAILED; }

        std::ifstream file(input_path, std::ios::binary);
        if (!file.is_open())
        {
            TAU_LOG_ERROR("SHADER_COOKER", "Failed to open shader file: {}", input_path);
            return cook_status_e::FAILED;
        }

        std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        std::string module_name = std::filesystem::path(input_path).stem().string();

        for (const std::string& dir : input_dirs)
        {
            std::error_code ec;
            std::filesystem::path rel_path = std::filesystem::relative(input_path, dir, ec);

            if (!ec && !rel_path.empty() && rel_path.string().find("..") == std::string::npos)
            {
                module_name = rel_path.replace_extension("").generic_string();
                std::replace(module_name.begin(), module_name.end(), '/', '.');
                break;
            }
        }

        slang_compilation_res_t res =
            compile_slang_to_spirv(module_name, input_path, source, input_dirs, options.require_import,
                                   options.classes ? *options.classes : std::vector<std::string>{});
        out_dependencies = res.dependencies;
        if (options.out_class && res.is_class && res.shader_types[0].kind == shader_kind_e::MATERIAL_CLASS)
        {
            *options.out_class = res.shader_types[0].name;
            if (options.out_shaded) { *options.out_shaded = res.class_shaded; }
        }

        if (res.no_entry_point) { return cook_status_e::SKIPPED; }

        if (!res.success)
        {
            TAU_LOG_ERROR("SHADER_COOKER", "Failed to cook: {}", input_path);
            return cook_status_e::FAILED;
        }

        write_taushader(output_path, res);
        return cook_status_e::COOKED;
    }
} // namespace tau::cooker::shader