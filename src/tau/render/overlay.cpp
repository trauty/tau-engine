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

        // lines: vertices; meshes: level-0 meshlets (a workgroup each)
        struct draw_t
        {
            u32_t view_hash;
            u32_t count;
            u32_t item_index;
            bool mesh;
        };

        // a line and a mesh pipeline per depth mode
        struct pipeline_pair_t
        {
            pipelines::pipeline_h lines;
            pipelines::pipeline_h mesh;
        };

        std::vector<pending_item_t> pending;
        std::vector<gpu::OverlayLine> pending_lines;
        std::vector<gpu::OverlayItem> gpu_items;
        VkDeviceAddress items_address = 0;

        std::vector<draw_t> scene_draws;
        std::vector<draw_t> top_draws;

        pipeline_pair_t scene_pipelines;
        pipeline_pair_t top_pipelines;

        void draw(VkCommandBuffer cmd, const pipeline_pair_t& pair, const std::vector<draw_t>& draws)
        {
            bool first = true;
            u32_t bound_view = 0;
            bool bound_mesh = false;
            bool bound = false;

            for (const draw_t& d : draws)
            {
                if (first || d.view_hash != bound_view || d.mesh != bound_mesh)
                {
                    first = false;
                    bound_view = d.view_hash;
                    bound_mesh = d.mesh;
                    u32_t offset = 0;
                    bound = frame::find_overlay_globals_offset(d.view_hash, offset) &&
                            pipelines::bind(cmd, d.mesh ? pair.mesh : pair.lines, offset);
                }
                if (!bound || d.count == 0) { continue; }

                pipelines::push(cmd, {items_address, material_heap::address(), d.mesh ? d.item_index : 0, 0});
                if (d.mesh) { vkCmdDrawMeshTasksEXT(cmd, d.count, 1, 1); }
                else
                {
                    vkCmdDraw(cmd, d.count, 1, 0, d.item_index);
                }
            }
        }

        void record_scene(const graph::record_ctx_t& rc, const void*) { draw(rc.cmd, scene_pipelines, scene_draws); }
        void record_top(const graph::record_ctx_t& rc, const void*) { draw(rc.cmd, top_pipelines, top_draws); }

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
                    // a draw per part: its level-0 meshlets from the part table
                    const mesh_t* mesh = assets::get(item.mesh);
                    if (!mesh || mesh->first_part_slot == ~0u) { continue; }
                    for (u32_t i = 0; i < mesh->parts.size(); i++)
                    {
                        gpu.vertices = 0;
                        gpu.part = mesh->first_part_slot + i;
                        target.push_back({item.view_hash, mesh->parts[i].lods[0].meshlet_count,
                                          static_cast<u32_t>(gpu_items.size()), true});
                        gpu_items.push_back(gpu);
                    }
                    continue;
                }

                gpu.vertices = lines_address + u64_t(item.first_line) * sizeof(gpu::OverlayLine);
                gpu.part = 0;
                target.push_back({item.view_hash, item.line_count * 6, static_cast<u32_t>(gpu_items.size()), false});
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
                // the mesh items' parts
                graph::use(g, pass, t.tables.parts, graph::access_e::STORAGE_READ);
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
                graph::use(g, pass, t.tables.parts, graph::access_e::STORAGE_READ);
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
            scene_pipelines = {pipelines::find(SCENE_SHADER_PATH, "fs_overlay_scene"),
                               pipelines::find(SCENE_SHADER_PATH, "fs_overlay_scene_mesh")};
            top_pipelines = {pipelines::find(TOP_SHADER_PATH, "fs_overlay_top"),
                             pipelines::find(TOP_SHADER_PATH, "fs_overlay_top_mesh")};
            frame::register_producer("Overlay"_h, FEATURE_ORDER_OVERLAY, &build);
        }

        void shutdown()
        {
            scene_pipelines = {};
            top_pipelines = {};
            pending.clear();
            pending_lines.clear();
            scene_draws.clear();
            top_draws.clear();
        }
    } // namespace overlay
} // namespace tau::renderer
