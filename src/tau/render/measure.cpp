#include "measure.h"

#include "tau/render/gi.h"

#include <algorithm>

namespace tau::renderer::measure
{
    namespace { switches_t g_switches; } // namespace

    void set(const switches_t& switches)
    {
        // the GI's rotations take the seed once (mixed into its generator's state)
        if (switches.noise_seed != 0 && switches.noise_seed != g_switches.noise_seed) { gi::seed(switches.noise_seed); }
        g_switches = switches;
        g_switches.history_rate = std::max(switches.history_rate, 0.0f);
        if (!(switches.display_gain > 0.0f)) { g_switches.display_gain = 1.0f; }
    }

    const switches_t& get() { return g_switches; }
} // namespace tau::renderer::measure
