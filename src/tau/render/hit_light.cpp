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
    void use(graph::graph_t& g, graph::pass_h pass, const frame::targets_t& t)
    {
        frame::use_tables(g, pass, t);
        if (t.gi.cache.valid()) { graph::use(g, pass, t.gi.cache, graph::access_e::STORAGE_READ); }
        gi::use(g, pass, t);
        sky::use(g, pass, t.sky);
        light_grid::use(g, pass, t.lights);
        dir_light_shadows::use(g, pass, t.dir_light);
        light_shadows::use(g, pass, t.local_shadows);
        volumetrics::use_media(g, pass);
        if (t.decals.count > 0) { decals::use(g, pass, t.decals); }
    }
} // namespace tau::renderer::hit_light
