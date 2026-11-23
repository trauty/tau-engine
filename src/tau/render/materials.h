#pragma once

#include "tau/defines.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

namespace tau { struct material_t; }

// a row per material asset, owned by the frame like the other tables; instances name their material by it
namespace tau::renderer::materials
{
    void init();
    void shutdown();

    // any thread
    TAU_ENGINE_API u32_t add(const material_t& material);
    TAU_ENGINE_API void update(const material_t& material);
    // freed after the frames in flight
    TAU_ENGINE_API void remove(u32_t row);

    TAU_ENGINE_API gpu::MaterialRow row_of(const material_t& material);
    // this frame's table (MaterialRow per row)
    TAU_ENGINE_API graph::buffer_h rows(const graph::graph_t& g);
} // namespace tau::renderer::materials
