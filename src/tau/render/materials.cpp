#include "materials.h"

#include "tau/assets/material.h"
#include "tau/render/table.h"
#include "tau/rhi/shader_shared.h"

#include <atomic>

namespace tau::renderer::materials
{
    namespace
    {
        constexpr u32_t INITIAL_ROWS = 256;
        table::table_t g_rows;
        std::atomic<u64_t> g_changes = 0;
    } // namespace

    void init()
    {
        table::create(g_rows, "Material rows",
                      {
                          {"MaterialRows", sizeof(gpu::MaterialRow)}
        },
                      INITIAL_ROWS);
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
        g_changes.fetch_add(1, std::memory_order_relaxed);
        return row;
    }

    void update(const material_t& material)
    {
        if (material.row == table::NO_SLOT) { return; }
        const gpu::MaterialRow data = row_of(material);
        table::write(g_rows, 0, material.row, &data);
        g_changes.fetch_add(1, std::memory_order_relaxed);
    }

    void remove(u32_t row)
    {
        table::release(g_rows, row, 1);
        g_changes.fetch_add(1, std::memory_order_relaxed);
    }

    void build(graph::graph_t& g) { table::build(g_rows, g); }

    VkDeviceAddress rows_address() { return table::address(g_rows, 0); }

    gpu::MaterialRow read(u32_t row)
    {
        gpu::MaterialRow out = {};
        if (row != table::NO_SLOT) { table::read(g_rows, 0, row, &out); }
        return out;
    }

    u64_t changes() { return g_changes.load(std::memory_order_relaxed); }

    graph::buffer_h rows(const graph::graph_t&) { return table::buffer(g_rows, 0); }
} // namespace tau::renderer::materials
