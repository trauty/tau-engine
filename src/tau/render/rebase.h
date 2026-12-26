#pragma once

#include "tau/defines.h"
#include "tau/render/frame.h"
#include "tau/rhi/graph.h"

#include <span>

// a rebased view's last-frame images carried into this frame's world (history.h history_t::rebased): world-space
// directions turned by the carry, region ids renumbered. Each pass rewrites last frame's image in place, declared
// before the image's readers
namespace tau::renderer::rebase
{
    void init();
    void shutdown();

    // the carry turns directions (else the directions' passes add nothing)
    bool turns(const frame::view_targets_t& t);
    // last frame's G-buffer normal pair (oct n, oct ng)
    void add_normals(graph::graph_t& g, const frame::view_targets_t& t, graph::image_h image);
    // last frame's directional occlusion guide words (tau_gi_screen.slang guide_pack)
    void add_guides(graph::graph_t& g, const frame::view_targets_t& t, graph::image_h image);
    // last frame's denoised gather (tau_gi_screen.slang GatherTexel)
    void add_gather(graph::graph_t& g, const frame::view_targets_t& t, graph::image_h image);
    // last frame's region id image: id i becomes lut[i] (ids past the lut: 0)
    void add_ids(graph::graph_t& g, const frame::view_targets_t& t, graph::image_h image, std::span<const u8> lut);
} // namespace tau::renderer::rebase
