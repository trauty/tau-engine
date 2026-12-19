#pragma once

#include "tau/defines.h"

#include <string>
#include <vector>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

namespace tau::reflection { struct type_t; }

// the Watch window: fields of entities' components followed live (the value, its range and a plot over the last
// seconds), sampled while playing; added from the inspector's field menu, kept per project in the editor settings
namespace tau::editor::watch
{
    // a field of an entity's component, through nested structs
    struct target_t
    {
        u64 entity = 0;
        // the component type's key
        std::string component;
        // field names from the component down
        std::vector<std::string> path;

        bool operator==(const target_t&) const = default;
    };

    struct options_t
    {
        bool open = false;
        // the plots' span: 2, 5, 10 or 20 s
        u32 span_s = 10;
        // the plots hold while Play's game has no input focus (after Escape)
        bool hold_unfocused = true;
    };

    // its command and events
    void init();

    const options_t& options();
    // the saved ones (settings.cpp)
    void set_options(const options_t& options);

    // the open project's (settings.cpp)
    std::vector<target_t> targets();
    void set_targets(const std::vector<target_t>& targets);

    // numbers, bools, enums and vectors
    bool watchable(const reflection::type_t& type);
    bool watched(const target_t& target);
    // opens the window, saves the settings
    void add(const target_t& target);
    void remove(const target_t& target);

    // every frame: samples while playing, the window while open
    void draw(world_t& world, const editor_context_t& ctx);
} // namespace tau::editor::watch
