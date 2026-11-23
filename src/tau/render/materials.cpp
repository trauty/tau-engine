#include "materials.h"

#include "tau/assets/material.h"
#include "tau/hash.h"
#include "tau/render/frame.h"
#include "tau/render/table.h"
#include "tau/rhi/shader_shared.h"

#include <limits>

namespace tau::renderer::materials
{
    namespace
    {
        constexpr u32_t INITIAL_ROWS = 256;
        table::table_t g_rows;

        void build(graph::graph_t& g, const frame::targets_t&, ecs::registry_t&) { table::build(g_rows, g); }
    } // namespace

    void init()
    {
        table::create(g_rows, "Material rows",
                      {
                          {"MaterialRows", sizeof(gpu::MaterialRow)}
        },
                      INITIAL_ROWS);
        frame::register_producer("MaterialRows"_h, std::numeric_limits<i32>::min() + 1, &build);
    }

    void shutdown() { table::destroy(g_rows); }

    gpu::MaterialRow row_of(const material_t& material)
    {
        gpu::MaterialRow row = {};
        row.flags = static_cast<u32_t>(material.alpha_mode) & TAU_MATERIAL_ALPHA_MASK;
        row.alpha_cutoff = material.alpha_cutoff;
        return row;
    }

    u32_t add(const material_t& material)
    {
        const u32_t row = table::alloc(g_rows, 1);
        const gpu::MaterialRow data = row_of(material);
        table::write(g_rows, 0, row, &data);
        return row;
    }

    void update(const material_t& material)
    {
        if (material.row == table::NO_SLOT) { return; }
        const gpu::MaterialRow data = row_of(material);
        table::write(g_rows, 0, material.row, &data);
    }

    void remove(u32_t row) { table::release(g_rows, row, 1); }

    graph::buffer_h rows(const graph::graph_t&) { return table::buffer(g_rows, 0); }
} // namespace tau::renderer::materials
