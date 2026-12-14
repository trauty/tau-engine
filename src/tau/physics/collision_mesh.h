#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/render/overlay.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace JPH { class Shape; }

namespace tau
{
    // bump when the cooked layout changes; a Jolt update recooks too (physics::jolt_version)
    constexpr u32 TAU_COLLISION_VERSION = 1;

    enum class collision_kind_e : u8
    {
        // static and kinematic bodies only
        TRIANGLES,
        CONVEX,
    };

    // a mesh's collision shape, cooked with its model (model_import_t::collision), in mesh space
    struct TAU_ENGINE_API collision_mesh_t
    {
        static constexpr std::string_view type_key = "collision_mesh";

        collision_kind_e kind = collision_kind_e::TRIANGLES;
        // physics' own: Jolt's shape, one reference held
        const JPH::Shape* shape = nullptr;
        // the overlay's, made at its first draw: each edge once, in mesh space
        renderer::overlay_shape_h edges;

        collision_mesh_t() = default;
        ~collision_mesh_t();
        collision_mesh_t(collision_mesh_t&& other) noexcept;
        collision_mesh_t& operator=(collision_mesh_t&& other) noexcept;
        collision_mesh_t(const collision_mesh_t&) = delete;
        collision_mesh_t& operator=(const collision_mesh_t&) = delete;
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<collision_mesh_t>
    {
        static std::optional<collision_mesh_t> load(const std::string& path, std::span<const u8> bytes);
    };
} // namespace tau

namespace tau::physics
{
    // the cooker's: a cooked collision file from triangles (counter-clockwise front faces) or the hull of the
    // positions; empty on failure, error says why
    TAU_ENGINE_API std::vector<u8> cook_collision(std::span<const vec3> positions, std::span<const u32> indices,
                                                  collision_kind_e kind, std::string& error);
    // the Jolt build cooked files are tied to
    TAU_ENGINE_API u64 jolt_version();
} // namespace tau::physics
