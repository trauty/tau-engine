#include "outline.h"

#include "tau/hash.h"
#include "tau/render/frame.h"
#include "tau/render/geometry.h"
#include "tau/render/materials.h"
#include "tau/render/scene.h"
#include "tau/render/table.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/world.h"

#include <algorithm>
#include <vector>

namespace tau::renderer::outline
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/outline.slang";
        constexpr i32 FEATURE_ORDER_OUTLINE = FEATURE_ORDER_AFTER_POST + 5;
        constexpr VkPipelineStageFlags2 MESH_STAGES =
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        // sRGB (255, 140, 25) and (90, 190, 255) as linear
        constexpr vec4 SELECTED_COLOR = {1.0f, 0.262f, 0.0097f, 1.0f};
        constexpr vec4 HIGHLIGHT_COLOR = {0.102f, 0.515f, 1.0f, 1.0f};
        constexpr f32 HIDDEN_ALPHA = 0.35f;

        pipelines::pipeline_h g_mask;
        pipelines::pipeline_h g_composite;
        u32_t g_max_groups = 65535;

        // what submit() gathered for this frame
        render_scene_t* g_scene = nullptr;
        std::vector<u32_t> g_entries; // uint2 pairs
        std::vector<u32_t> g_selected_bits;
        std::vector<u32_t> g_highlight_bits;
        u32_t g_slot_count = 0;
        bool g_any_selected = false;
        bool g_any_highlight = false;

        struct pass_t
        {
            gpu::OutlineParams params;
            graph::buffer_h clusters;
            graph::image_h vis;
            graph::image_h mask;
            graph::image_h depth;
            u32_t groups_y = 1;
            u32_t view_hash = 0;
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
            if (!pipelines::bind(rc.cmd, g_mask, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDrawMeshTasksEXT(rc.cmd, params.groups_x, p.groups_y, 1);
        }

        void record_composite(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const gpu::OutlineParams params = resolve(*rc.graph, p);
            if (!pipelines::bind(rc.cmd, g_composite, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDraw(rc.cmd, 3, 1, 0, 0);
        }

        void clear_frame()
        {
            g_scene = nullptr;
            g_entries.clear();
            g_selected_bits.clear();
            g_highlight_bits.clear();
            g_slot_count = 0;
            g_any_selected = false;
            g_any_highlight = false;
        }

        void build(graph::graph_t& g, const frame::targets_t& t, ecs::registry_t&)
        {
            render_scene_t* scene = g_scene;
            if (!scene || g_entries.empty() || !t.vis.valid() || !t.vis_clusters.valid() || !t.final_output.valid() ||
                !t.scene_depth.valid())
            {
                clear_frame();
                return;
            }

            const VkExtent2D render = graph::extent(g, t.vis);
            const VkExtent2D output = graph::extent(g, t.final_output);
            const u32_t entries = static_cast<u32_t>(g_entries.size() / 2);

            pass_t p;
            p.view_hash = t.primary_view_hash;
            p.clusters = t.vis_clusters;
            p.vis = t.vis;
            p.depth = t.scene_depth;
            p.params.entries = upload_frame_data(g_entries.data(), g_entries.size() * sizeof(u32_t));
            p.params.selected_bits =
                g_any_selected ? upload_frame_data(g_selected_bits.data(), g_selected_bits.size() * sizeof(u32_t)) : 0;
            p.params.highlight_bits =
                g_any_highlight ? upload_frame_data(g_highlight_bits.data(), g_highlight_bits.size() * sizeof(u32_t))
                                : 0;
            p.params.selected_color = SELECTED_COLOR;
            p.params.highlight_color = HIGHLIGHT_COLOR;
            p.params.slot_count = g_slot_count;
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
            graph::use(g, pass, scene::instances(*scene), graph::access_e::STORAGE_READ, MESH_STAGES);
            graph::use(g, pass, geometry::parts(g), graph::access_e::STORAGE_READ, MESH_STAGES);
            graph::use(g, pass, materials::rows(g), graph::access_e::STORAGE_READ, MESH_STAGES);
            graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);

            pass = graph::add_pass(g, "Outline", &record_composite, p);
            graph::use(g, pass, t.final_output, graph::access_e::COLOR_READ_WRITE);
            graph::use(g, pass, p.mask, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.vis, graph::access_e::STORAGE_READ);
            graph::use(g, pass, t.vis_clusters, graph::access_e::STORAGE_READ);
            clear_frame();
        }

        void add(render_scene_t& scene, std::span<const u32_t> slots, std::vector<u32_t>& bits, u32_t flag)
        {
            const u32_t total = scene.instances.slots;
            for (const u32_t slot : slots)
            {
                if (slot >= total) { continue; }
                bits[slot >> 5] |= 1u << (slot & 31u);
                gpu::Instance inst;
                table::read(scene.instances, 0, slot, &inst);
                if ((inst.flags & (TAU_INSTANCE_REMOVED | TAU_INSTANCE_HIDDEN)) != 0) { continue; }
                const u32_t meshlets = geometry::part_cull(inst.part).level0_meshlets;
                for (u32_t m = 0; m < meshlets; m++)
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

    void submit(world_t& world, std::span<const u32_t> selected, std::span<const u32_t> highlighted)
    {
        clear_frame();
        render_scene_t* scene = world.render_scene;
        if (!scene || (selected.empty() && highlighted.empty())) { return; }
        g_scene = scene;
        g_slot_count = scene->instances.slots;
        const std::size_t words = (g_slot_count + 31) / 32;
        g_selected_bits.assign(words, 0u);
        g_highlight_bits.assign(words, 0u);
        add(*scene, selected, g_selected_bits, 0);
        add(*scene, highlighted, g_highlight_bits, 1);
        g_any_selected = !selected.empty();
        g_any_highlight = !highlighted.empty();
    }
} // namespace tau::renderer::outline
