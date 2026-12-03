#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/reflection.h"

#include "json/json.hpp"
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    enum class texture_kind_e : u8_t
    {
        COLOR,
        NORMAL,
        DATA,
        // an equirect HDR image cooked into an RGBA16F cube, a sky
        HDRI,
    };

    enum class texture_compression_e : u8_t
    {
        UASTC,
        ETC1S,
        // RGBA8 as decoded, for reference renders
        NONE,
    };

    struct texture_import_t
    {
        texture_kind_e kind = texture_kind_e::COLOR;
        bool srgb = true;
        u32_t max_size = 0;
        bool mips = true;
        texture_compression_e compression = texture_compression_e::UASTC;
        // hdri: the brightest luminance as a multiple of the cooked mean (a sun cut out for a directional light),
        // 0: off
        f32 clip = 0.0f;
    };

    struct material_t;

    struct material_remap_t
    {
        std::string name;
        asset_t<material_t> material;
    };

    struct model_import_t
    {
        f32 scale = 1.0f;
        // half a turn about Y on the root: glTF characters face +Z, the engine's forward is -Z
        bool face_forward = false;
        bool submeshes_as_entities = false;
        // where the source has none (meshoptimizer); off: zero, shaders derive a frame from the uv gradient
        bool generate_tangents = true;
        bool import_animations = true;
        // nits of emissive 1 x emission strength (glTF emission has no unit)
        f32 emission_scale = 1.0f;
        std::vector<std::string> skipped_clips;
        std::vector<material_remap_t> material_remaps;
    };
} // namespace tau

namespace tau::import_settings
{
    constexpr const char* META_KEY = "import";

    TAU_ENGINE_API reflection::type_t type_of(u64_t asset_type_id);
    TAU_ENGINE_API reflection::any_t base(u64_t asset_type_id, const nlohmann::json& project_defaults);

    TAU_ENGINE_API reflection::any_t resolve(u64_t asset_type_id, const nlohmann::json& project_defaults,
                                             const nlohmann::json& meta, std::string_view owner);

    template <typename Settings>
    Settings resolve_as(u64_t asset_type_id, const nlohmann::json& project_defaults, const nlohmann::json& meta,
                        std::string_view owner)
    {
        const reflection::any_t value = resolve(asset_type_id, project_defaults, meta, owner);
        const Settings* typed = value.try_cast<const Settings>();
        return typed ? *typed : Settings{};
    }

    TAU_ENGINE_API nlohmann::json meta_object(const reflection::any_t& value, const reflection::any_t& base);

    TAU_ENGINE_API std::string fingerprint(u64_t asset_type_id, const nlohmann::json& project_defaults,
                                           const nlohmann::json& meta, std::string_view owner);
} // namespace tau::import_settings

namespace tau::reflection { void reflect_import_settings(ctx_t& ctx); }
