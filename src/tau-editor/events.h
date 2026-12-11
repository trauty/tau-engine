#pragma once

#include "tau/defines.h"

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// modules listen from their init instead of main resetting them by hand
namespace tau::editor::events
{
    enum class event_e : u8
    {
        PROJECT_OPENED,
        // a hot reload: the same scene in a fresh world, other entity ids
        WORLD_REPLACED,
        PLAY_STARTING,
        PLAY_STOPPED,
        // the reflected types are built again next (hot reload, project switch, exit), the game library may close:
        // values of them (value_t, a game type's object) and type pointers go first
        TYPES_UNLOADING,
        COUNT,
    };

    using listener_fn_t = void (*)(world_t& world, editor_context_t& ctx);

    void on(event_e event, listener_fn_t listener);
    void emit(event_e event, world_t& world, editor_context_t& ctx);
} // namespace tau::editor::events
