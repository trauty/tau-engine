#include "stats.h"

#include "tau/modules.h"
#include "tau/os.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/frame.h"
#include "tau/render/geometry.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/gi.h"
#include "tau/render/light_shadows.h"
#include "tau/render/particles.h"
#include "tau/render/path_trace.h"
#include "tau/render/post/exposure.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/regions.h"
#include "tau/render/skinning.h"
#include "tau/render/sky.h"
#include "tau/render/sway.h"
#include "tau/render/tlas.h"
#include "tau/render/transparency.h"
#include "tau/render/volumetrics.h"
#include "tau/render/world_grid.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/material_heap.h"

#include <algorithm>
#include <string>
#include <vector>

namespace tau::renderer::stats
{
    namespace
    {
        struct provider_t
        {
            std::string name;
            provider_fn_t fn = nullptr;
        };
        std::vector<provider_t> g_providers;
        bool g_enabled = false;

        void write_material_heap(u32, sink_t& out)
        {
            const material_heap::stats_t s = material_heap::stats();
            out.line("material heap: {:.1f} of {:.1f} KB used, grown {}x", s.used / 1024.0, s.capacity / 1024.0,
                     s.grown);
        }

        void write_bindless(u32, sink_t& out)
        {
            const bindless::stats_t s = bindless::stats();
            constexpr u32 SAMPLED = static_cast<u32>(bindless::kind_e::SAMPLED);
            constexpr u32 STORAGE = static_cast<u32>(bindless::kind_e::STORAGE);
            out.line("bindless: {} of {} sampled, {} of {} storage", s.in_use[SAMPLED], s.capacity[SAMPLED],
                     s.in_use[STORAGE], s.capacity[STORAGE]);
        }

        u32 remove_providers_of(void* module_base)
        {
            return static_cast<u32>(
                std::erase_if(g_providers, [module_base](const provider_t& p)
                              { return os::module_base_of(reinterpret_cast<const void*>(p.fn)) == module_base; }));
        }

        const modules::unload_hook_registrar_t g_unload({"stats provider(s)", &remove_providers_of});
    } // namespace

    void add(const char* name, provider_fn_t fn)
    {
        for (provider_t& p : g_providers)
        {
            if (p.name == name)
            {
                p.fn = fn;
                return;
            }
        }
        g_providers.push_back({name, fn});
    }

    void remove(const char* name)
    {
        std::erase_if(g_providers, [name](const provider_t& p) { return p.name == name; });
    }

    void write(u32 view_hash, sink_t& out)
    {
        for (const provider_t& p : g_providers) { p.fn(view_hash, out); }
    }

    void enable(bool on) { g_enabled = on; }
    bool enabled() { return g_enabled; }

    void init()
    {
        // reading order: the view's geometry and lighting, then the world's data and memory
        add("culling", &geometry_cull::write_stats);
        add("world grids", &world_grid::write_stats);
        add("local shadows", &light_shadows::write_stats);
        add("view regions", &regions::write_stats);
        add("dir light cascades", &dir_light_shadows::write_stats);
        add("exposure", &exposure::write_stats);
        add("gi", &gi::write_stats);
        add("reflection probes", &reflection_probes::write_stats);
        add("fog", &volumetrics::write_stats);
        add("transparency", &transparency::write_stats);
        add("particles", &particles::write_stats);
        add("path tracer", &path_trace::write_stats);
        add("geometry", &geometry::write_stats);
        add("top level", &tlas::write_stats);
        add("skinning", &skinning::write_stats);
        add("sway", &sway::write_stats);
        add("sky", &sky::write_stats);
        add("graphs", &frame::write_stats);
        add("material heap", &write_material_heap);
        add("bindless", &write_bindless);
    }

    void shutdown()
    {
        g_providers.clear();
        g_enabled = false;
    }
} // namespace tau::renderer::stats
