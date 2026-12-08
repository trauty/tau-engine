#include "events.h"

#include "tau/modules.h"
#include "tau/os.h"

#include <array>
#include <vector>

namespace tau::editor::events
{
    namespace {
        std::array<std::vector<listener_fn_t>, static_cast<std::size_t>(event_e::COUNT)> g_listeners; } // namespace

    void on(event_e event, listener_fn_t listener)
    {
        if (listener) { g_listeners[static_cast<std::size_t>(event)].push_back(listener); }
    }

    void emit(event_e event, world_t& world, editor_context_t& ctx)
    {
        const std::vector<listener_fn_t> listeners = g_listeners[static_cast<std::size_t>(event)];
        for (const listener_fn_t listener : listeners) { listener(world, ctx); }
    }

    namespace
    {
        u32_t remove_listeners_of(void* module_base)
        {
            u32_t removed = 0;
            for (std::vector<listener_fn_t>& listeners : g_listeners)
            {
                removed += static_cast<u32_t>(std::erase_if(
                    listeners, [module_base](listener_fn_t listener)
                    { return os::module_base_of(reinterpret_cast<const void*>(listener)) == module_base; }));
            }
            return removed;
        }

        const modules::unload_hook_registrar_t g_unload({"editor event listener(s)", &remove_listeners_of});
    } // namespace
} // namespace tau::editor::events
