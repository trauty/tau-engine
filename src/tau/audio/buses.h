#pragma once

#include "tau/audio/audio.h"
#include "tau/defines.h"

#include <string>
#include <string_view>
#include <vector>

// the buses of the project's mixer: how its data asset says it, and as the engine reads it
namespace tau::audio
{
    struct bus_desc_t
    {
        std::string name;
        // the bus it goes into: that one's volume, pitch and pause count for it too. Empty: the master
        std::string parent;
        f32 volume = 1.0f;
        f32 pitch = 1.0f;
        // a time scale of 0 holds it, as one of those it goes into
        bool follows_game_time = true;
        // past MAX_MIXED sounds the quietest of these are not mixed
        bool gives_way = true;

        bool operator==(const bus_desc_t&) const = default;
    };

    // a data asset the project names (project_settings_t::audio_mixer); without one there is only the master
    struct audio_mixer_t
    {
        // the master's, over every bus
        f32 volume = 1.0f;
        std::vector<bus_desc_t> buses;
        // of sounds that name none, or one that is not here. Empty: the master
        std::string default_bus;
        // of the sounds of a UI's controls. Empty: the master
        std::string ui_bus;
    };

    struct bus_layout_t
    {
        static constexpr u32 NONE = ~0u;

        struct entry_t
        {
            std::string name;
            // before it in the list
            u32 into = 0;
            f32 volume = 1.0f;
            f32 pitch = 1.0f;
            bool follows_game_time = false;
            bool gives_way = false;
            // in the mixer's list
            u32 from = NONE;

            bool operator==(const entry_t&) const = default;
        };
        // 0 the master, each followed by those that go into it
        std::vector<entry_t> buses;
        u32 default_bus = 0;
        u32 ui_bus = 0;

        // NONE: no bus of this name
        TAU_ENGINE_API u32 find(std::string_view name) const;
        // the bus is the other one or ends up in it
        bool goes_into(u32 bus, u32 other) const
        {
            while (bus > other) { bus = buses[bus].into; }
            return bus == other;
        }
        bool operator==(const bus_layout_t&) const = default;
    };
    // problems: what is wrong with the mixer, one line each. A bus without a place of its own goes into the master, one
    // without a name of its own is left out
    TAU_ENGINE_API bus_layout_t make_layout(const audio_mixer_t& mixer, std::vector<std::string>& problems);
} // namespace tau::audio
