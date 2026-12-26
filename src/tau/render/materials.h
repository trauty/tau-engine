#pragma once

#include "tau/defines.h"
#include "tau/math.h"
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
    TAU_ENGINE_API u32 add(const material_t& material);
    TAU_ENGINE_API void update(u32 row, const material_t& material);
    // freed after the frames in flight
    TAU_ENGINE_API void remove(u32 row);
    // every live row's class again (the class list changed)
    void resolve_classes();
    // the row of the material drawn in place of those whose class the applied list lacks or which is changing
    // (classes::prepare); table::NO_SLOT: none, they shade as a plain surface
    void set_placeholder(u32 row);

    // blocks of the changed rows, then the table; in the world graph before the instance table's build
    void build(graph::graph_t& g);
    // after the world graph executed: the row table settles; then into the view graph
    void commit(const graph::graph_t& world);
    void import(graph::graph_t& view);
    // bit per class with a live material row, as of this frame's build
    u32 class_mask();
    // this frame's table (MaterialRow per row)
    TAU_ENGINE_API graph::buffer_h rows(const graph::graph_t& g);
    TAU_ENGINE_API VkDeviceAddress rows_address();
    // the rows changed since `cursor` (a value it returned) into `out`, returns the new cursor;
    // complete false: the log no longer reaches back that far
    u64 changed_since(u64 cursor, std::vector<u32>& out, bool& complete);

    // the rows as written last, under the row table's lock (lock_rows(), any thread); taken after an instance table's
    // and the parts' locks
    struct rows_lock_t
    {
        table::locked_t<const table::table_t> rows;

        gpu::MaterialRow row(u32 row) const
        { return row < rows.slots() ? *rows.row<gpu::MaterialRow>(0, row) : gpu::MaterialRow{}; }
        u32 flags(u32 row) const { return row < rows.slots() ? rows.row<gpu::MaterialRow>(0, row)->flags : 0u; }
    };
    rows_lock_t lock_rows();

    // what a row's class emits by its fields' names (emission x emission_nits x emission_tex's mean), nits; 0 for a
    // class without them. Any thread; no other lock is taken under it
    struct emission_lock_t
    {
        std::unique_lock<std::mutex> lock;
        const std::vector<vec3>* rows = nullptr;

        vec3 of(u32 row) const { return row < rows->size() ? (*rows)[row] : vec3{}; }
    };
    emission_lock_t lock_emission();
} // namespace tau::renderer::materials
