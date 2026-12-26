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
    enum class texture_kind_e : u8
    {
        COLOR,
        NORMAL,
        DATA,
        HDRI,
    };

    enum class texture_compression_e : u8
    {
        UASTC,
        ETC1S,
        NONE,
    };

    struct texture_t;

    struct texture_import_t
    {
        texture_kind_e kind = texture_kind_e::COLOR;
        bool srgb = true;
        u32 max_size = 0;
        bool mips = true;
        texture_compression_e compression = texture_compression_e::UASTC;
        // hdri: x the cooked mean, 0: off
        f32 clip = 0.0f;
        // data: a roughness map's material's
        asset_t<texture_t> normal_map;
    };

    // what the import cooks per mesh for physics (a <mesh>.collision), the prefab's colliders with it
    enum class mesh_collision_e : u8
    {
        NONE,
        // static and kinematic bodies
        TRIANGLES,
        // any body; at most 256 points
        CONVEX,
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
        bool face_forward = false;
        bool submeshes_as_entities = false;
        bool generate_tangents = true;
        mesh_collision_e collision = mesh_collision_e::NONE;
        bool import_animations = true;
        // nits of emissive 1
        f32 emission_scale = 1.0f;
        std::vector<std::string> skipped_clips;
        std::vector<material_remap_t> material_remaps;
    };

    enum class sound_storage_e : u8
    {
        // decoded up to 10 s, the file as it is above
        AUTO,
        // samples: no work to play, 96 KB per second and channel
        DECODED,
        // the mp3 or ogg itself, decoded while it plays; a wav has no smaller form and is always DECODED
        COMPRESSED,
    };

    struct sound_import_t
    {
        sound_storage_e storage = sound_storage_e::AUTO;
        bool mono = false;
        // dB
        f32 gain = 0.0f;
    };

    struct font_import_t
    {
        // atlas pixels per em
        u32 glyph_size = 48;
        // atlas pixels around an edge the distance covers, half of it outside
        f32 range = 8.0f;
        // Western and Central European letters, punctuation, currencies, arrows
        bool latin = true;
        bool greek = false;
        bool cyrillic = false;
        // everything the font has (an icon font)
        bool all = false;
        // characters besides
        std::string extra;
    };
} // namespace tau

namespace tau::import_settings
{
    constexpr const char* META_KEY = "import";

    // null: the asset type has no import settings
    TAU_ENGINE_API const reflection::type_t* type_of(u64 asset_type_id);
    // the settings' defaults with the project's import_defaults for the asset type over them
    TAU_ENGINE_API reflection::value_t base(u64 asset_type_id, const nlohmann::json& project_defaults);

    TAU_ENGINE_API reflection::value_t resolve(u64 asset_type_id, const nlohmann::json& project_defaults,
                                               const nlohmann::json& meta, std::string_view owner);

    template <typename Settings>
    Settings resolve_as(u64 asset_type_id, const nlohmann::json& project_defaults, const nlohmann::json& meta,
                        std::string_view owner)
    {
        const reflection::value_t value = resolve(asset_type_id, project_defaults, meta, owner);
        const Settings* typed = value.as<Settings>();
        return typed ? *typed : Settings{};
    }

    TAU_ENGINE_API nlohmann::json meta_object(reflection::cref_t value, reflection::cref_t base);

    TAU_ENGINE_API std::string fingerprint(u64 asset_type_id, const nlohmann::json& project_defaults,
                                           const nlohmann::json& meta, std::string_view owner);
} // namespace tau::import_settings

namespace tau::reflection { void reflect_import_settings(types_t& types); }
