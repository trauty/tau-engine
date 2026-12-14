#include "outline.h"

#include "tau/hash.h"
#include "tau/render/frame.h"
#include "tau/render/geometry.h"
#include "tau/render/scene.h"
#include "tau/render/table.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/world.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace tau::renderer::outline
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/outline.slang";
        constexpr i32 FEATURE_ORDER_OUTLINE = FEATURE_ORDER_AFTER_POST + 5;
        // sRGB (255, 140, 25) and (90, 190, 255) as linear
        constexpr vec4 SELECTED_COLOR = {1.0f, 0.262f, 0.0097f, 1.0f};
        constexpr vec4 HIGHLIGHT_COLOR = {0.102f, 0.515f, 1.0f, 1.0f};
        constexpr f32 HIDDEN_ALPHA = 0.35f;

        pipelines::pipeline_h g_mask;
        pipelines::pipeline_h g_composite;
        u32 g_max_groups = 65535;

        // what submit() gathered for this frame
        render_scene_t* g_scene = nullptr;
        std::vector<u32> g_entries; // uint2 pairs

        struct pass_t
        {
            gpu::OutlineParams params;
            graph::buffer_h clusters;
            graph::image_h vis;
            graph::image_h mask;
            graph::image_h depth;
            u32 groups_y = 1;
            u32 view_hash = 0;
        };

        gpu::OutlineParams resolve(const graph::graph_t& g, const pass_t& p)
        {
            gpu::OutlineParams out = p.params;
            out.clusters = graph::address(g, p.clusters);
            out.vis = graph::storage_id(g, p.vis);
            out.mask = graph::storage_id(g, p.mask);
            out.depth = graph::sampled_id(g, p.depth);
            return out;
        }

        void record_mask(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const gpu::OutlineParams params = resolve(*rc.graph, p);
            // drawn after the anti-aliasing: without the jitter
            u32 globals = frame::view_globals_offset(p.view_hash);
            frame::find_overlay_globals_offset(p.view_hash, globals);
            if (!pipelines::bind(rc, g_mask, globals)) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDrawMeshTasksEXT(rc.cmd, params.groups_x, p.groups_y, 1);
        }

        void record_composite(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const gpu::OutlineParams params = resolve(*rc.graph, p);
            if (!pipelines::bind(rc, g_composite, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDraw(rc.cmd, 3, 1, 0, 0);
        }

        void clear_frame()
        {
            g_scene = nullptr;
            g_entries.clear();
        }

        // the main view's
        void build(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t, ecs::registry_t&)
        {
            if (!t.main) { return; }
            render_scene_t* scene = g_scene;
            if (!scene || g_entries.empty() || !t.vis.valid() || !t.vis_clusters.valid() || !t.final_output.valid() ||
                !t.scene_depth.valid())
            {
                clear_frame();
                return;
            }

            const VkExtent2D render = graph::extent(g, t.vis);
            const VkExtent2D output = graph::extent(g, t.final_output);
            const u32 entries = static_cast<u32>(g_entries.size() / 2);

            pass_t p;
            p.view_hash = t.view.name_hash;
            p.clusters = t.vis_clusters;
            p.vis = t.vis;
            p.depth = t.scene_depth;
            p.params.entries = upload_frame_data(g_entries.data(), g_entries.size() * sizeof(u32));
            p.params.selected_color = SELECTED_COLOR;
            p.params.highlight_color = HIGHLIGHT_COLOR;
            p.params.entry_count = entries;
            p.params.groups_x = std::min(entries, g_max_groups);
            p.params.hidden_alpha = HIDDEN_ALPHA;
            p.params.scale = vec2(static_cast<f32>(render.width) / static_cast<f32>(std::max(output.width, 1u)),
                                  static_cast<f32>(render.height) / static_cast<f32>(std::max(output.height, 1u)));
            p.params.render_size = vec2(static_cast<f32>(render.width), static_cast<f32>(render.height));
            p.groups_y = (entries + p.params.groups_x - 1) / p.params.groups_x;
            p.mask = graph::create_image(
                g, "OutlineMask", {.format = VK_FORMAT_R8G8B8A8_UNORM, .width = render.width, .height = render.height});

            graph::pass_h pass = graph::add_pass(g, "OutlineMask", &record_mask, p);
            graph::use(g, pass, p.mask, graph::access_e::COLOR_WRITE, graph::load_e::CLEAR);
            frame::use_tables(g, pass, w);
            graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
            graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.vis_clusters, graph::access_e::STORAGE_READ);

            pass = graph::add_pass(g, "Outline", &record_composite, p);
            graph::use(g, pass, t.final_output, graph::access_e::COLOR_READ_WRITE);
            graph::use(g, pass, p.mask, graph::access_e::STORAGE_READ);
            clear_frame();
        }

        void add(render_scene_t& scene, std::span<const u32> slots, u32 flag)
        {
            const auto instances = table::lock(std::as_const(scene.instances));
            const geometry::parts_lock_t parts = geometry::lock_parts();
            const u32 total = instances.slots();
            for (const u32 slot : slots)
            {
                if (slot >= total) { continue; }
                const gpu::Instance& inst = *instances.row<gpu::Instance>(0, slot);
                if ((inst.flags & TAU_INSTANCE_REMOVED) != 0) { continue; }
                const u32 meshlets = parts.cull(inst.part).level0_meshlets;
                for (u32 m = 0; m < meshlets; m++)
                {
                    g_entries.push_back(slot);
                    g_entries.push_back(m | flag << 31);
                }
            }
        }
    } // namespace

    void init()
    {
        g_mask = pipelines::find(SHADER_PATH, "fs_outline_mask");
        g_composite = pipelines::find(SHADER_PATH, "fs_outline");
        VkPhysicalDeviceMeshShaderPropertiesEXT mesh = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &mesh};
        vkGetPhysicalDeviceProperties2(ctx.physical_device, &props);
        g_max_groups = std::max(std::min(mesh.maxMeshWorkGroupCount[0], mesh.maxMeshWorkGroupTotalCount), 1u);
        frame::register_producer("Outline"_h, FEATURE_ORDER_OUTLINE, &build);
    }

    void shutdown()
    {
        clear_frame();
        g_mask = {};
        g_composite = {};
    }

    void submit(world_t& world, std::span<const u32> selected, std::span<const u32> highlighted)
    {
        clear_frame();
        render_scene_t* scene = scene::of(world);
        if (!scene || (selected.empty() && highlighted.empty())) { return; }
        g_scene = scene;
        add(*scene, selected, 0);
        add(*scene, highlighted, 1);
    }
} // namespace tau::renderer::outline
