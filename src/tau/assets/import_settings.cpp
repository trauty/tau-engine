#include "tau/assets/import_settings.h"

#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/texture.h"
#include "tau/log.h"
#include "tau/reflection_json.h"

#include <string>
#include <vector>

namespace tau::import_settings
{
    namespace
    {
        void apply_layer(reflection::ref_t value, const nlohmann::json& layer, std::string_view owner)
        {
            if (layer.is_null()) { return; }

            std::vector<std::string> rejected;
            reflection_json::apply(value, layer, owner.empty() ? nullptr : &rejected);
            for (const std::string& key : rejected)
            {
                TAU_LOG_WARN("IMPORT", "{}: import setting '{}' is unknown or invalid, ignored", owner, key);
            }
        }
    } // namespace

    const reflection::type_t* type_of(u64 asset_type_id)
    {
        const asset_type_t* type = assets::type_by_id(asset_type_id);
        if (!type || type->import_type == 0) { return nullptr; }
        return reflection::find(type->import_type);
    }

    reflection::value_t base(u64 asset_type_id, const nlohmann::json& project_defaults)
    {
        const reflection::type_t* type = type_of(asset_type_id);
        if (!type) { return {}; }

        reflection::value_t value(type);
        const asset_type_t* asset_type = assets::type_by_id(asset_type_id);
        if (project_defaults.is_object())
        {
            const auto it = project_defaults.find(std::string(asset_type->key));
            if (it != project_defaults.end())
            {
                apply_layer(value.ref(), *it, "project import_defaults." + std::string(asset_type->key));
            }
        }
        return value;
    }

    reflection::value_t resolve(u64 asset_type_id, const nlohmann::json& project_defaults, const nlohmann::json& meta,
                                std::string_view owner)
    {
        reflection::value_t value = base(asset_type_id, project_defaults);
        if (!value || !meta.is_object()) { return value; }

        const auto it = meta.find(META_KEY);
        if (it != meta.end()) { apply_layer(value.ref(), *it, owner); }
        return value;
    }

    nlohmann::json meta_object(reflection::cref_t value, reflection::cref_t base)
    { return reflection_json::diff(value, base); }

    std::string fingerprint(u64 asset_type_id, const nlohmann::json& project_defaults, const nlohmann::json& meta,
                            std::string_view owner)
    {
        const reflection::value_t value = resolve(asset_type_id, project_defaults, meta, owner);
        return value ? reflection_json::to_json(value.cref()).dump() : std::string{};
    }
} // namespace tau::import_settings

namespace tau::reflection
{
    namespace
    {
        bool is_hdri(const texture_import_t& t) { return t.kind == texture_kind_e::HDRI; }
        bool not_hdri(const texture_import_t& t) { return t.kind != texture_kind_e::HDRI; }
        bool is_data(const texture_import_t& t) { return t.kind == texture_kind_e::DATA; }
    } // namespace

    void reflect_import_settings(types_t& types)
    {
        enumeration<texture_kind_e>(types).value<texture_kind_e::HDRI>(
            tooltip("An equirect HDR image cooked into an RGBA16F cube, a sky"));
        enumeration<texture_compression_e>(types).value<texture_compression_e::NONE>(tooltip("Uncompressed RGBA8"));
        enumeration<mesh_collision_e>(types);
        enumeration<sound_storage_e>(types)
            .value<sound_storage_e::AUTO>(tooltip("Decoded up to 10 seconds, longer ones as they are"))
            .value<sound_storage_e::DECODED>(tooltip("Samples: no work to play, 96 KB per second and channel"))
            .value<sound_storage_e::COMPRESSED>(
                tooltip("The mp3 or ogg itself, decoded while it plays (a wav is always decoded)"));

        structure<texture_import_t>(types)
            .field<&texture_import_t::kind>()
            .field<&texture_import_t::srgb>(label("sRGB"), visible_if<&not_hdri>)
            .field<&texture_import_t::max_size>(
                units::PIXELS, tooltip("The largest side kept, rounded down to a power of two. 0: the source's"))
            .field<&texture_import_t::mips>(visible_if<&not_hdri>)
            .field<&texture_import_t::compression>(visible_if<&not_hdri>)
            .field<&texture_import_t::clip>(
                min(0.0),
                tooltip("The brightest luminance as a multiple of the cooked mean (a sun cut out for a directional "
                        "light). 0: off"),
                visible_if<&is_hdri>)
            .field<&texture_import_t::normal_map>(
                tooltip("For a roughness map (green): the normal map of the same material. Bumps too small to see from "
                        "afar make the surface rougher there instead of sparkle. A model import fills it in"),
                visible_if<&is_data>);

        structure<material_remap_t>(types)
            .field<&material_remap_t::name>(label("Model Material"))
            .field<&material_remap_t::material>();

        structure<model_import_t>(types)
            .field<&model_import_t::scale>(min(0.0))
            .field<&model_import_t::face_forward>(
                tooltip("Half a turn about Y on the root: glTF characters face +Z, the engine's forward is -Z"))
            .field<&model_import_t::submeshes_as_entities>()
            .field<&model_import_t::generate_tangents>(
                tooltip("Where the source has none (meshoptimizer). Off: zero, shaders derive a frame from the uv "
                        "gradient"))
            .field<&model_import_t::collision>(
                tooltip("Per mesh a .collision for collider_t's Mesh shape; the prefab's mesh entities get the "
                        "collider (Triangles: and a static rigidbody). Triangles: static and kinematic bodies only. "
                        "Convex: the hull, any body"))
            .field<&model_import_t::import_animations>()
            .field<&model_import_t::emission_scale>(
                min(0.0), units::NITS, tooltip("Nits of emissive 1 x emission strength (glTF emission has no unit)"))
            .field<&model_import_t::skipped_clips>()
            .field<&model_import_t::material_remaps>();

        structure<sound_import_t>(types)
            .field<&sound_import_t::storage>()
            .field<&sound_import_t::mono>(tooltip(
                "Both channels as one: half the memory. A sound at a place in the world is heard as one anyway"))
            .field<&sound_import_t::gain>(units::DECIBELS, range(-60.0, 24.0),
                                          tooltip("How much louder it plays, kept beside the samples: nothing clips"));

        structure<font_import_t>(types)
            .field<&font_import_t::glyph_size>(
                units::PIXELS, range(16, 256),
                tooltip(
                    "Of the distance fields, not of the text: more keeps finer detail in large text, the atlas grows "
                    "with its square"))
            .field<&font_import_t::range>(
                units::PIXELS, range(2.0, 64.0),
                tooltip("How far around its edge a glyph's distance is known, at the glyph size: half of it is the "
                        "widest outline or shadow blur"))
            .field<&font_import_t::latin>(tooltip("Western and Central European letters, punctuation, currencies, "
                                                  "arrows"))
            .field<&font_import_t::greek>()
            .field<&font_import_t::cyrillic>()
            .field<&font_import_t::all>(label("Every Glyph"), tooltip("Everything the font has, for an icon font"))
            .field<&font_import_t::extra>(label("Extra Characters"));
    }
} // namespace tau::reflection
