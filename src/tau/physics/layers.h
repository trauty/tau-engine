#pragma once

#include "tau/defines.h"

#include <array>
#include <string>
#include <string_view>

// the project's collision layers: 32 fixed slots the project names, colliders keep the slot number
namespace tau::physics
{
    constexpr u32 MAX_LAYERS = 32;
    constexpr u32 ALL_LAYERS = 0xffffffffu;

    struct layers_t
    {
        // empty: unnamed (collides with every layer); slot 0 always has a name
        std::array<std::string, MAX_LAYERS> names;
        // bit b of collides[a]: layers a and b collide, kept symmetric
        std::array<u32, MAX_LAYERS> collides;

        // "Default", everything collides
        TAU_ENGINE_API layers_t();

        // the slot named so, MAX_LAYERS for none
        TAU_ENGINE_API u32 find(std::string_view name) const;
        bool collide(u32 a, u32 b) const { return ((collides[a] >> b) & 1u) != 0; }
        TAU_ENGINE_API void set_collide(u32 a, u32 b, bool collide);
    };

    TAU_ENGINE_API const layers_t& project_layers();
    // every world takes them at its next Play; set_layers_collide changes a world's until its Stop
    TAU_ENGINE_API void set_project_layers(const layers_t& layers);

    // the slot named so, MAX_LAYERS for none
    TAU_ENGINE_API u32 find_layer(std::string_view name);
    // "" for an unnamed slot or one out of range
    TAU_ENGINE_API const char* layer_name(u32 slot);
} // namespace tau::physics
