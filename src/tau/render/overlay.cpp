#include "overlay.h"

#include "tau/asset.h"
#include "tau/assets/mesh.h"
#include "tau/engine.h"
#include "tau/hash.h"
#include "tau/render/frame.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/material_heap.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/renderer_constants.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace tau::renderer
{
    namespace
    {
        constexpr const char* SCENE_SHADER_PATH = "engine://assets/shaders/overlay_scene.slang";
        constexpr const char* TOP_SHADER_PATH = "engine://assets/shaders/overlay_top.slang";

        enum class item_mode_e : u32_t
        {
            MESH,
            LINES,
        };

        struct pending_item_t
        {
            u32_t view_hash;
            overlay_depth_e depth;
            item_mode_e mode;
            asset_t<mesh_t> mesh;
            mat4 world;
            vec4 color;
            u32_t first_line;
            u32_t line_count;
            f32 line_width;
        };

        struct draw_t
        {
            u32_t view_hash;
            u32_t vertex_count;
            u32_t item_index;
        };

        std::vector<pending_item_t> pending;
        std::vector<gpu::OverlayLine> pending_lines;
        std::vector<gpu::OverlayItem> gpu_items;
        VkDeviceAddress items_address = 0;

        std::vector<draw_t> scene_draws;
        std::vector<draw_t> top_draws;

        pipelines::pipeline_h scene_pipeline;
        pipelines::pipeline_h top_pipeline;

        void draw(VkCommandBuffer cmd, pipelines::pipeline_h pipeline, const std::vector<draw_t>& draws)
        {
            bool first = true;
            u32_t bound_view = 0;
            bool view_found = false;

            for (const draw_t& d : draws)
            {
                if (first || d.view_hash != bound_view)
                {
                    first = false;
                    bound_view = d.view_hash;
                    u32_t offset = 0;
                    view_found =
                        frame::find_view_globals_offset(d.view_hash, offset) && pipelines::bind(cmd, pipeline, offset);
                    if (view_found) { pipelines::push(cmd, {items_address, material_heap::address(), 0, 0}); }
                }

                if (view_found && d.vertex_count > 0) { vkCmdDraw(cmd, d.vertex_count, 1, 0, d.item_index); }
            }
        }

        void record_scene(const graph::record_ctx_t& rc, const void*) { draw(rc.cmd, scene_pipeline, scene_draws); }
        void record_top(const graph::record_ctx_t& rc, const void*) { draw(rc.cmd, top_pipeline, top_draws); }

        void build(graph::graph_t& g, const frame::targets_t& t, ecs::registry_t&)
        {
            scene_draws.clear();
            top_draws.clear();
            if (pending.empty()) { return; }

            const VkDeviceAddress lines_address =
                upload_frame_data(pending_lines.data(), pending_lines.size() * sizeof(gpu::OverlayLine));

            std::stable_sort(pending.begin(), pending.end(), [](const pending_item_t& a, const pending_item_t& b)
                             { return a.view_hash < b.view_hash; });

            gpu_items.clear();

            for (const pending_item_t& item : pending)
            {
                gpu::OverlayItem gpu;
                gpu.model = item.world;
                gpu.color = item.color;
                gpu.mode = static_cast<u32_t>(item.mode);
                gpu.line_width = item.line_width;
                gpu.viewport_size = {static_cast<f32>(frame::render_extent().width),
                                     static_cast<f32>(frame::render_extent().height)};

                std::vector<draw_t>& target = item.depth == overlay_depth_e::SCENE ? scene_draws : top_draws;
                if (item.mode == item_mode_e::MESH)
                {
                    // a draw per part: positions and its level-0 indices, part-local
                    const mesh_t* mesh = assets::get(item.mesh);
                    if (!mesh) { continue; }
                    for (const mesh_part_t& part : mesh->parts)
                    {
                        gpu.vertices = mesh->positions + u64_t(part.first_vertex) * 12;
                        gpu.indices = mesh->indices + u64_t(part.lods[0].first_index) * 4;
                        target.push_back(
                            {item.view_hash, part.lods[0].index_count, static_cast<u32_t>(gpu_items.size())});
                        gpu_items.push_back(gpu);
                    }
                    continue;
                }

                gpu.vertices = lines_address + u64_t(item.first_line) * sizeof(gpu::OverlayLine);
                gpu.indices = 0;
                target.push_back({item.view_hash, item.line_count * 6, static_cast<u32_t>(gpu_items.size())});
                gpu_items.push_back(gpu);
            }

            items_address = upload_frame_data(gpu_items.data(), gpu_items.size() * sizeof(gpu::OverlayItem));
            pending.clear();
            pending_lines.clear();

            if (!t.final_output.valid()) { return; }

            if (!scene_draws.empty() && t.scene_depth.valid())
            {
                const graph::pass_h pass = graph::add_pass(g, "OverlayScene", &record_scene);
                graph::use(g, pass, t.final_output, graph::access_e::COLOR_READ_WRITE);
                graph::use(g, pass, t.scene_depth, graph::access_e::DEPTH_READ);
            }

            if (!top_draws.empty())
            {
                const graph::image_h depth = graph::create_image(g, "OverlayDepth",
                                                                 {.format = ctx.depth_format,
                                                                  .width = frame::render_extent().width,
                                                                  .height = frame::render_extent().height,
                                                                  .clear = {.depthStencil = {0.0f, 0}}});
                const graph::pass_h pass = graph::add_pass(g, "OverlayTop", &record_top);
                graph::use(g, pass, t.final_output, graph::access_e::COLOR_READ_WRITE);
                graph::use(g, pass, depth, graph::access_e::DEPTH_WRITE, graph::load_e::CLEAR);
            }
        }
    } // namespace

    void submit_overlay_mesh(u32_t view_hash, asset_t<mesh_t> mesh, const mat4& world, vec4 color,
                             overlay_depth_e depth)
    { pending.push_back({view_hash, depth, item_mode_e::MESH, mesh, world, color, 0, 0, 0.0f}); }

    void submit_overlay_lines(u32_t view_hash, std::span<const overlay_line_t> lines, f32 width_px,
                              overlay_depth_e depth)
    {
        if (lines.empty()) { return; }

        const u32_t first = static_cast<u32_t>(pending_lines.size());
        for (const overlay_line_t& line : lines)
        {
            pending_lines.push_back({
                {line.a.x,     line.a.y,     line.a.z,     1.0f        },
                {line.b.x,     line.b.y,     line.b.z,     1.0f        },
                {line.color.x, line.color.y, line.color.z, line.color.w},
            });
        }

        pending.push_back({view_hash,
                           depth,
                           item_mode_e::LINES,
                           {},
                           mat4{},
                           vec4(1.0f, 1.0f, 1.0f, 1.0f),
                           first,
                           static_cast<u32_t>(lines.size()),
                           width_px});
    }

    namespace overlay
    {
        void init()
        {
            scene_pipeline = pipelines::find(SCENE_SHADER_PATH, "fs_overlay_scene");
            top_pipeline = pipelines::find(TOP_SHADER_PATH, "fs_overlay_top");
            frame::register_producer("Overlay"_h, FEATURE_ORDER_OVERLAY, &build);
        }

        void shutdown()
        {
            scene_pipeline = {};
            top_pipeline = {};
            pending.clear();
            pending_lines.clear();
            scene_draws.clear();
            top_draws.clear();
        }
    } // namespace overlay
} // namespace tau::renderer
