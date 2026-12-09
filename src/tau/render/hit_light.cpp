#include "hit_light.h"

#include "tau/render/decals.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/gi.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/sky.h"
#include "tau/render/volumetrics.h"

namespace tau::renderer::hit_light
{
    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t& w, const frame::view_targets_t& v)
    {
        frame::use_tables(g, pass, w);
        if (w.gi.cache.valid()) { graph::use(g, pass, w.gi.cache, graph::access_e::STORAGE_READ); }
        gi::use(g, pass, w);
        sky::use(g, pass, w.sky);
        light_grid::use(g, pass, w.lights);
        dir_light_shadows::use(g, pass, v.dir_light);
        light_shadows::use(g, pass, w.local_shadows);
        volumetrics::use_media(g, pass);
        if (v.decals.count > 0) { decals::use(g, pass, v.decals); }
    }
} // namespace tau::renderer::hit_light
