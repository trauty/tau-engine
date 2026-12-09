#include "materials.h"

#include "tau/assets/material.h"
#include "tau/log.h"
#include "tau/render/change_log.h"
#include "tau/render/classes.h"
#include "tau/render/table.h"
#include "tau/rhi/material_heap.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/shader_shared.h"

#include <mutex>
#include <unordered_set>
#include <vector>

namespace tau::renderer::materials
{
    namespace
    {
        constexpr u32_t INITIAL_ROWS = 256;

        // the CPU side of a row: the asset's last values, the block the GPU reads
        struct record_t
        {
            std::vector<u8> data;
            gpu::MaterialRow row = {};
            u32_t block = BINDLESS_NULL_HANDLE;
            u32_t block_size = 0;
            asset_guid_t shader = 0;
            bool dirty = false;
            bool live = false;
        };

        table::table_t g_rows;
        std::mutex g_mutex;
        std::vector<record_t> g_records;
        std::vector<u32_t> g_dirty;
        change_log::change_log_t g_log;
        u32_t g_class_mask = 0;

        // g_mutex held
        void mark_dirty(u32_t row)
        {
            record_t& r = g_records[row];
            if (r.dirty) { return; }
            r.dirty = true;
            g_dirty.push_back(row);
        }

        // g_mutex held
        u32_t class_of(asset_guid_t shader)
        {
            const u32_t index = classes::index_of(shader);
            static std::unordered_set<asset_guid_t> warned;
            if (index == TAU_MATERIAL_CLASS_NONE && warned.insert(shader).second)
            {
                TAU_LOG_WARN("MATERIALS",
                             "{} is no class of the cooked class list (recook the project): its materials "
                             "shade as a plain surface",
                             assets::path_of(asset_handle_t{shader}));
            }
            return index;
        }

        // g_mutex held
        void take(u32_t row, const material_t& material)
        {
            if (row >= g_records.size()) { g_records.resize(row + 1); }
            record_t& r = g_records[row];
            r.data = material.data;
            r.row.flags = (static_cast<u32_t>(material.domain) & TAU_MATERIAL_DOMAIN_MASK) |
                          (material.double_sided ? TAU_MATERIAL_DOUBLE_SIDED : 0u);
            r.row.alpha_cutoff = material.alpha_cutoff;
            r.shader = material.shader.guid();
            // decal classes are no surface classes
            r.row.material_class =
                material.domain == material_domain_e::DECAL ? TAU_MATERIAL_CLASS_NONE : class_of(r.shader);
            r.live = true;
            mark_dirty(row);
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

    void shutdown()
    {
        std::scoped_lock lock(g_mutex);
        for (record_t& r : g_records) { material_heap::free(r.block, r.block_size); }
        g_records.clear();
        g_dirty.clear();
        table::destroy(g_rows);
    }

    u32_t add(const material_t& material)
    {
        const u32_t row = table::alloc(g_rows, 1);
        std::scoped_lock lock(g_mutex);
        take(row, material);
        return row;
    }

    void update(u32_t row, const material_t& material)
    {
        if (row == table::NO_SLOT) { return; }
        std::scoped_lock lock(g_mutex);
        take(row, material);
    }

    void remove(u32_t row)
    {
        {
            std::scoped_lock lock(g_mutex);
            if (row < g_records.size())
            {
                record_t& r = g_records[row];
                material_heap::free(r.block, r.block_size);
                r = {};
            }
            change_log::push(g_log, row);
        }
        table::release(g_rows, row, 1);
    }

    void resolve_classes()
    {
        std::scoped_lock lock(g_mutex);
        for (u32_t row = 0; row < g_records.size(); row++)
        {
            record_t& r = g_records[row];
            if (!r.live || (r.row.flags & TAU_MATERIAL_DOMAIN_MASK) == TAU_MATERIAL_DOMAIN_DECAL) { continue; }

            const u32_t index = class_of(r.shader);
            if (index == r.row.material_class) { continue; }
            r.row.material_class = index;
            mark_dirty(row);
        }
    }

    u32_t class_mask()
    {
        std::scoped_lock lock(g_mutex);
        return g_class_mask;
    }

    void build(graph::graph_t& g)
    {
        {
            std::scoped_lock lock(g_mutex);
            g_class_mask = 0;
            for (const record_t& r : g_records)
            {
                if (r.live && r.row.material_class < TAU_MATERIAL_CLASS_MAX)
                {
                    g_class_mask |= 1u << r.row.material_class;
                }
            }
            for (const u32_t row : g_dirty)
            {
                // removed and added again in one frame: listed twice
                record_t& r = g_records[row];
                if (!r.dirty) { continue; }
                r.dirty = false;
                if (!r.live) { continue; }

                material_heap::free(r.block, r.block_size);
                r.block_size = static_cast<u32_t>(r.data.size());
                r.block = r.data.empty() ? BINDLESS_NULL_HANDLE : material_heap::allocate(r.block_size);
                material_heap::write(r.block, r.data.data(), r.block_size);
                r.row.data = r.block;

                table::write(g_rows, 0, row, &r.row);
                change_log::push(g_log, row);
            }
            g_dirty.clear();
        }
        table::build(g_rows, g);
    }

    void commit(const graph::graph_t& world) { table::commit(g_rows, world); }

    void import(graph::graph_t& view) { table::import(g_rows, view); }

    VkDeviceAddress rows_address() { return table::address(g_rows, 0); }

    gpu::MaterialRow read(u32_t row)
    {
        gpu::MaterialRow out = {};
        if (row != table::NO_SLOT) { table::read(g_rows, 0, row, &out); }
        return out;
    }

    u64_t changed_since(u64_t cursor, std::vector<u32_t>& out, bool& complete)
    {
        std::scoped_lock lock(g_mutex);
        return change_log::since(g_log, cursor, out, complete);
    }

    std::unique_lock<std::mutex> lock() { return table::lock(g_rows); }

    u32_t flags_locked(u32_t row)
    {
        if (row == table::NO_SLOT || row >= g_rows.slots) { return 0; }
        return static_cast<const gpu::MaterialRow*>(table::row(g_rows, 0, row))->flags;
    }

    gpu::MaterialRow row_locked(u32_t row)
    {
        if (row == table::NO_SLOT || row >= g_rows.slots) { return {}; }
        return *static_cast<const gpu::MaterialRow*>(table::row(g_rows, 0, row));
    }

    graph::buffer_h rows(const graph::graph_t&) { return table::buffer(g_rows, 0); }
} // namespace tau::renderer::materials
