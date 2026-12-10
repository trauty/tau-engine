#pragma once

#include "tau/defines.h"
#include "tau/render/table.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

#include <mutex>
#include <vector>

namespace tau { struct material_t; }

// a row per material asset (classes only): domain, cutoff, class and where its parameter block lives
// the asset pushes every change; the frame writes a fresh block for a changed row, the old one is freed after the
// frames in flight (data the GPU reads never changes under it)
namespace tau::renderer::materials
{
    void init();
    void shutdown();

    // any thread
    TAU_ENGINE_API u32_t add(const material_t& material);
    TAU_ENGINE_API void update(u32_t row, const material_t& material);
    // freed after the frames in flight
    TAU_ENGINE_API void remove(u32_t row);
    // every live row's class again (the class list changed)
    void resolve_classes();

    // blocks of the changed rows, then the table; in the world graph before the instance table's build
    void build(graph::graph_t& g);
    // after the world graph executed: the row table settles; then into the view graph
    void commit(const graph::graph_t& world);
    void import(graph::graph_t& view);
    // bit per class with a live material row, as of this frame's build
    u32_t class_mask();
    // this frame's table (MaterialRow per row)
    TAU_ENGINE_API graph::buffer_h rows(const graph::graph_t& g);
    TAU_ENGINE_API VkDeviceAddress rows_address();
    // the rows changed since `cursor` (a value it returned) into `out`, returns the new cursor;
    // complete false: the log no longer reaches back that far
    u64_t changed_since(u64_t cursor, std::vector<u32_t>& out, bool& complete);

    // the rows as written last, under the row table's lock (lock_rows(), any thread); taken after an instance table's
    // and the parts' locks
    struct rows_lock_t
    {
        table::locked_t<const table::table_t> rows;

        gpu::MaterialRow row(u32_t row) const
        { return row < rows.slots() ? *rows.row<gpu::MaterialRow>(0, row) : gpu::MaterialRow{}; }
        u32_t flags(u32_t row) const { return row < rows.slots() ? rows.row<gpu::MaterialRow>(0, row)->flags : 0u; }
    };
    rows_lock_t lock_rows();
} // namespace tau::renderer::materials
