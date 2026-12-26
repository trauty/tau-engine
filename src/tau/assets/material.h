#pragma once
#include "tau/asset.h"
#include "tau/assets/shader.h"
#include "tau/assets/texture.h"
#include "tau/containers/flat_map.h"
#include "tau/defines.h"
#include "tau/rhi/samplers.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    // the engine's default material, and what a material that failed to load is drawn with instead
    inline constexpr const char* DEFAULT_MATERIAL_PATH = "engine://assets/materials/default.mat";
    inline constexpr const char* FALLBACK_MATERIAL_PATH = "engine://assets/materials/fallback.mat";
    // drawn in place of materials whose class is not built yet (a class list or class change rebuilding)
    inline constexpr const char* PENDING_MATERIAL_PATH = "engine://assets/materials/pending.mat";

    // how the renderer schedules a material; "opaque" / "masked" / "transparent" / "decal" in .mat files
    enum class material_domain_e : u8
    {
        OPAQUE,
        // opaque with an alpha test against alpha_cutoff (the class's alpha(), its [RayAlpha] fields on rays)
        MASKED,
        TRANSPARENT,
        DECAL,
    };

    // "opaque" / "masked" / "transparent" / "decal"
    TAU_ENGINE_API const char* domain_key(material_domain_e domain);
    // unknown: opaque
    TAU_ENGINE_API material_domain_e domain_from_key(std::string_view key);

    // a material class (scene materials) or a post effect with its parameter values
    // changes reach the renderer's row at once; a post effect has no row, its pass uploads the values per frame
    struct TAU_ENGINE_API material_t
    {
        static constexpr std::string_view type_key = "material";

        // the [MaterialClass] or [PostEffect] module that lays out `data`
        asset_t<shader_t> shader;
        material_domain_e domain = material_domain_e::OPAQUE;
        // masked: below it is cut
        f32 alpha_cutoff = 0.5f;
        // both faces drawn (no back-face culling); write then changed()
        bool double_sided = false;

        // the parameter struct's bytes, laid out by the shader
        std::vector<u8> data;
        // a failed texture stays bound and draws the fallback
        flat_map_t<asset_t<texture_t>> textures;
        // what the file named, the rest keeps the class's defaults when saved
        std::vector<u32> authored_properties;

        // the renderer's material row, ~0u: none (post effects, copies)
        u32 row = ~0u;

        material_t() = default;
        explicit material_t(asset_t<shader_t> target_shader);

        template <typename T>
        void set(u32 name_hash, const T& value)
        { set_raw(name_hash, &value, sizeof(T)); }

        template <typename T>
        void set_if_present(u32 name_hash, const T& value)
        {
            if (has(name_hash)) { set(name_hash, value); }
        }

        void set_raw(u32 name_hash, const void* value, u32 size);
        bool has(u32 name_hash) const;

        template <typename T>
        bool get(u32 name_hash, T& out) const
        { return get_raw(name_hash, &out, sizeof(T)); }
        bool get_raw(u32 name_hash, void* out, u32 size) const;

        void set_texture(u32 name_hash, asset_t<texture_t> texture);
        void clear_texture(u32 name_hash);
        void set_sampler(u32 name_hash, sampler_type_e sampler) { set<u32>(name_hash, static_cast<u32>(sampler)); }
        // writes the texture's bindless id again (it changes on every load)
        void refresh_texture(u32 name_hash);

        // another class or effect: values of the same name and type carry over
        bool set_shader(asset_t<shader_t> new_shader);
        void set_domain(material_domain_e new_domain, f32 cutoff);

        // to the renderer's row; after writing data or domain directly (the inspector)
        void changed();

      private:
        void set_baked(u32 name_hash, bool baked);
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<material_t>
    {
        static std::optional<material_t> load(const std::string& path, std::span<const u8> bytes);
        static void unload(material_t& mat);
        static void deps(const material_t& mat, std::vector<asset_handle_t>& out);
        static asset_dep_e dep_changed(material_t& mat, asset_handle_t dep);
    };
} // namespace tau
