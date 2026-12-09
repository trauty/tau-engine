#include "measure.h"

#include "tau/render/dir_light_shadows.h"
#include "tau/render/frame.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/gi.h"
#include "tau/render/gi_screen.h"
#include "tau/render/history.h"
#include "tau/render/light_shadows.h"
#include "tau/render/path_trace.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/volumetrics.h"

#include <algorithm>

namespace tau::renderer::measure
{
    namespace { switches_t g_switches; } // namespace

    void set(const switches_t& switches)
    {
        g_switches = switches;
        g_switches.history_rate = std::max(switches.history_rate, 0.0f);
    }

    const switches_t& get() { return g_switches; }

    void start()
    {
        frame::restart_noise();
        path_trace::restart();
        history::cut_all();
        geometry_cull::restart();
        gi::restart();
        reflection_probes::restart();
        light_shadows::restart();
        dir_light_shadows::restart();
        volumetrics::restart();
    }

    u32_t frames_since_start() { return frame::noise_frame(); }

    f32 gi_history_frames() { return gi_screen::history_n_max(); }
} // namespace tau::renderer::measure
