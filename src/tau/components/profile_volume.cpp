#include "tau/components/profile_volume.h"

#include "tau/assets/material.h"
#include "tau/assets/scene_format.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

#include "json/json.hpp"
#include <cmath>

namespace tau::reflection
{
    namespace
    {
        bool is_local(const profile_volume_t& v) { return !v.is_global; }

        // extents (half sizes along the world axes, removed 2026-12) became the transform's scale, the box now scaled
        // and rotated by it: the same region for an unrotated top-level volume
        bool migrate_extents(nlohmann::json& own, nlohmann::json& components)
        {
            const auto it = own.find("extents");
            if (it == own.end()) { return false; }
            const nlohmann::json value = it->is_object() ? it->value("v", nlohmann::json{}) : nlohmann::json{};
            own.erase(it);
            if (!value.is_array() || value.size() != 3 || !value[0].is_number() || !value[1].is_number() ||
                !value[2].is_number())
            {
                return true;
            }
            nlohmann::json scale = nlohmann::json::array();
            for (const nlohmann::json& half : value) { scale.push_back(2.0 * std::abs(half.get<f64>())); }
            components["transform_t"]["local_scale"] = {
                {"ty", static_cast<u8_t>(scene_value_type_e::VEC3)},
                {"v",  std::move(scale)                           }
            };
            return true;
        }
    } // namespace

    void reflect_profile_volume(ctx_t& ctx)
    {
        component<profile_volume_t>(ctx)
            .tooltip("Blends a profile asset (only the fields it sets) and effect overrides into the views inside its "
                     "transform's box")
            .migrate<&migrate_extents>()
            .field<&profile_volume_t::profile>()
            .field<&profile_volume_t::effect_overrides>()
            .tooltip("Matched to the camera's effects by shader")
            .field<&profile_volume_t::is_global>("Global")
            .field<&profile_volume_t::blend_distance>()
            .min(0.0)
            .unit(units::METRES)
            .visible_if<&is_local>()
            .field<&profile_volume_t::weight>()
            .range(0.0, 1.0)
            .field<&profile_volume_t::priority>();
    }
} // namespace tau::reflection
