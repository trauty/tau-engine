#include "materials.h"

#include "tau/assets/material.h"
#include "tau/render/change_log.h"
#include "tau/render/table.h"
#include "tau/rhi/shader_shared.h"

#include <mutex>

namespace tau::renderer::materials
{
    namespace
    {
        constexpr u32_t INITIAL_ROWS = 256;
        table::table_t g_rows;
        std::mutex g_log_mutex;
        change_log::change_log_t g_log;

        void changed(u32_t row)
        {
            std::scoped_lock lock(g_log_mutex);
            change_log::push(g_log, row);
        }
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
        changed(row);
        return row;
    }

    void update(const material_t& material)
    {
        if (material.row == table::NO_SLOT) { return; }
        const gpu::MaterialRow data = row_of(material);
        table::write(g_rows, 0, material.row, &data);
        changed(material.row);
    }

    void remove(u32_t row)
    {
        table::release(g_rows, row, 1);
        changed(row);
    }

    void build(graph::graph_t& g) { table::build(g_rows, g); }

    VkDeviceAddress rows_address() { return table::address(g_rows, 0); }

    gpu::MaterialRow read(u32_t row)
    {
        gpu::MaterialRow out = {};
        if (row != table::NO_SLOT) { table::read(g_rows, 0, row, &out); }
        return out;
    }

    u64_t changed_since(u64_t cursor, std::vector<u32_t>& out, bool& complete)
    {
        std::scoped_lock lock(g_log_mutex);
        return change_log::since(g_log, cursor, out, complete);
    }

    std::unique_lock<std::mutex> lock() { return table::lock(g_rows); }

    u32_t flags_locked(u32_t row)
    {
        if (row == table::NO_SLOT || row >= g_rows.slots) { return 0; }
        return static_cast<const gpu::MaterialRow*>(table::row(g_rows, 0, row))->flags;
    }

    graph::buffer_h rows(const graph::graph_t&) { return table::buffer(g_rows, 0); }
} // namespace tau::renderer::materials
