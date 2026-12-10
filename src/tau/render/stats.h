#pragma once

#include "tau/defines.h"

#include <fmt/format.h>
#include <iterator>
#include <string>
#include <utility>

// the renderer's counters as text, one provider per module: the editor's stats overlay and the runner print the same
// lines. GPU counters (culling) count only while enabled
namespace tau::renderer::stats
{
    struct sink_t
    {
        // each line ends in '\n'
        std::string text;

        template <typename... A>
        void line(fmt::format_string<A...> format, A&&... args)
        {
            fmt::format_to(std::back_inserter(text), format, std::forward<A>(args)...);
            text += '\n';
        }
    };

    // the view's lines (world-wide ones whatever the view); nothing when it has none
    using provider_fn_t = void (*)(u32_t view_hash, sink_t& out);

    // after the engine's, in the order added; a name again replaces its provider. A game library's go at its unload
    TAU_ENGINE_API void add(const char* name, provider_fn_t fn);
    TAU_ENGINE_API void remove(const char* name);
    // every provider's lines for the view, from the newest completed frame
    TAU_ENGINE_API void write(u32_t view_hash, sink_t& out);

    // GPU counters from the next frame on (read back once that frame completed); off by default
    TAU_ENGINE_API void enable(bool on);
    TAU_ENGINE_API bool enabled();

    // the engine's providers
    void init();
    void shutdown();
} // namespace tau::renderer::stats
