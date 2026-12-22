#include "overlay.h"

#include "tau/asset.h"
#include "tau/assets/mesh.h"
#include "tau/engine.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/render/frame.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/transfer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>
#include <vector>

namespace tau::renderer
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/overlay.slang";
        constexpr u32 CIRCLE_SEGMENTS = 48;
        // pipelines::draw_groups's y: the guaranteed minimum of maxMeshWorkGroupCount
        constexpr u32 MAX_MESH_INSTANCES = 65535;
        // SEE_THROUGH behind the scene
        constexpr f32 HIDDEN_ALPHA = 0.3f;

        struct shape_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDeviceAddress address = 0;
            u32 lines = 0;
            u32 generation = 0;
            // destroyed, its slot free once the draws are done
            bool releasing = false;
        };

        // index 0: no shape
        std::vector<shape_t> g_shapes(1);
        std::vector<u32> g_free;
        overlay_shape_h g_builtin[static_cast<size_t>(overlay_shape_e::COUNT)] = {};

        enum class kind_e : u8
        {
            LINES,
            MESH,
            BALLS,
            COUNT,
        };

        // a submit's draw; lines: a shape's address, or ~0 with the frame's own lines from first_line
        struct pending_t
        {
            u32 view_hash;
            overlay_depth_e depth;
            kind_e kind;
            asset_t<mesh_t> mesh_asset;
            VkDeviceAddress lines;
            u32 first_line;
            u32 line_count;
            f32 width;
            u32 first_instance;
            u32 instance_count;
        };

        // lines and balls: count vertices, a: the lines' width's bits; mesh: count level-0 meshlets, a: the part slot
        struct draw_t
        {
            u32 view_hash;
            kind_e kind;
            VkDeviceAddress instances;
            VkDeviceAddress lines;
            u32 count;
            u32 a;
            u32 instance_count;
            // times each colour's
            f32 alpha;
        };

        // by kind_e, per depth mode
        using pipeline_set_t = std::array<pipelines::pipeline_h, static_cast<size_t>(kind_e::COUNT)>;

        std::vector<pending_t> g_pending;
        std::vector<gpu::OverlayLine> g_pending_lines;
        std::vector<gpu::OverlayInstance> g_pending_instances;

        // a view's draws this frame, made from every pending draw at the frame's first build
        struct view_draws_t
        {
            u32 view_hash = 0;
            std::vector<draw_t> scene;
            std::vector<draw_t> top;
        };
        std::vector<view_draws_t> g_draws;
        u32 g_draw_views = 0;
        u64 g_draws_frame = ~0ull;

        pipeline_set_t scene_pipelines;
        pipeline_set_t top_pipelines;

        gpu::OverlayLine gpu_line(const overlay_line_t& line)
        {
            return {
                {line.a.x,     line.a.y,     line.a.z,     1.0f        },
                {line.b.x,     line.b.y,     line.b.z,     1.0f        },
                {line.color.x, line.color.y, line.color.z, line.color.w},
            };
        }

        void draw(VkCommandBuffer cmd, const pipeline_set_t& set, const std::vector<draw_t>& draws)
        {
            bool first = true;
            u32 bound_view = 0;
            kind_e bound_kind = kind_e::LINES;
            bool bound = false;

            for (const draw_t& d : draws)
            {
                if (first || d.view_hash != bound_view || d.kind != bound_kind)
                {
                    first = false;
                    bound_view = d.view_hash;
                    bound_kind = d.kind;
                    u32 offset = 0;
                    bound = frame::find_overlay_globals_offset(d.view_hash, offset) &&
                            pipelines::bind(cmd, set[static_cast<size_t>(d.kind)], offset);
                }
                if (!bound || d.count == 0 || d.instance_count == 0) { continue; }

                pipelines::push(cmd, {d.instances, d.lines, d.a, std::bit_cast<u32>(d.alpha)});
                if (d.kind == kind_e::MESH) { pipelines::draw_groups(cmd, d.count, d.instance_count); }
                else
                {
                    vkCmdDraw(cmd, d.count, d.instance_count, 0, 0);
                }
            }
        }

        // pass data: the index in g_draws
        void record_scene(const graph::record_ctx_t& rc, const void* data)
        { draw(rc.cmd, scene_pipelines, g_draws[*static_cast<const u32*>(data)].scene); }
        void record_top(const graph::record_ctx_t& rc, const void* data)
        { draw(rc.cmd, top_pipelines, g_draws[*static_cast<const u32*>(data)].top); }

        u32 view_draws(u32 view_hash)
        {
            for (u32 i = 0; i < g_draw_views; i++)
            {
                if (g_draws[i].view_hash == view_hash) { return i; }
            }
            if (g_draw_views == g_draws.size()) { g_draws.emplace_back(); }
            view_draws_t& d = g_draws[g_draw_views];
            d.view_hash = view_hash;
            d.scene.clear();
            d.top.clear();
            return g_draw_views++;
        }

        // every pending draw into its view's draws; draws of a view not rendered are dropped
        void gather()
        {
            g_draw_views = 0;
            if (g_pending.empty()) { return; }

            const VkDeviceAddress lines_address =
                g_pending_lines.empty()
                    ? 0
                    : upload_frame_data(g_pending_lines.data(), g_pending_lines.size() * sizeof(gpu::OverlayLine));
            const VkDeviceAddress instances_address = upload_frame_data(
                g_pending_instances.data(), g_pending_instances.size() * sizeof(gpu::OverlayInstance));

            std::stable_sort(g_pending.begin(), g_pending.end(),
                             [](const pending_t& a, const pending_t& b) { return a.view_hash < b.view_hash; });

            for (const pending_t& p : g_pending)
            {
                if (!frame::find_view_globals(p.view_hash)) { continue; }
                view_draws_t& d = g_draws[view_draws(p.view_hash)];
                // SEE_THROUGH: faint everywhere, over it what the scene leaves visible
                const auto add = [&](draw_t draw)
                {
                    if (p.depth != overlay_depth_e::ON_TOP) { d.scene.push_back(draw); }
                    if (p.depth == overlay_depth_e::SEE_THROUGH) { draw.alpha = HIDDEN_ALPHA; }
                    if (p.depth != overlay_depth_e::SCENE) { d.top.push_back(draw); }
                };
                const VkDeviceAddress instances =
                    instances_address + u64(p.first_instance) * sizeof(gpu::OverlayInstance);
                if (p.kind == kind_e::MESH)
                {
                    // a draw per part: its level-0 meshlets from the part table
                    const mesh_t* mesh = assets::get(p.mesh_asset);
                    if (!mesh || mesh->first_part_slot == ~0u) { continue; }
                    for (u32 i = 0; i < mesh->parts.size(); i++)
                    {
                        add({p.view_hash, kind_e::MESH, instances, 0, mesh->parts[i].lods[0].meshlet_count,
                             mesh->first_part_slot + i, p.instance_count, 1.0f});
                    }
                    continue;
                }

                if (p.kind == kind_e::BALLS)
                {
                    add({p.view_hash, kind_e::BALLS, instances, 0, TAU_OVERLAY_BALL_VERTICES, 0, p.instance_count,
                         1.0f});
                    continue;
                }

                const VkDeviceAddress lines =
                    p.lines != ~0ull ? p.lines : lines_address + u64(p.first_line) * sizeof(gpu::OverlayLine);
                add({p.view_hash, kind_e::LINES, instances, lines, p.line_count * 6, std::bit_cast<u32>(p.width),
                     p.instance_count, 1.0f});
            }

            g_pending.clear();
            g_pending_lines.clear();
            g_pending_instances.clear();
        }

        void build(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t, ecs::registry_t&)
        {
            if (g_draws_frame != frame::frame_number())
            {
                g_draws_frame = frame::frame_number();
                gather();
            }
            if (!t.final_output.valid()) { return; }
            u32 index = 0;
            while (index < g_draw_views && g_draws[index].view_hash != t.view.name_hash) { index++; }
            if (index == g_draw_views) { return; }
            const view_draws_t& d = g_draws[index];

            if (!d.scene.empty() && t.scene_depth.valid())
            {
                // an upscaled view's depth at the output size
                const graph::image_h depth = frame::output_depth(g, t);
                const graph::pass_h pass = graph::add_pass(g, "OverlayScene", &record_scene, index);
                graph::use(g, pass, t.final_output, graph::access_e::COLOR_READ_WRITE);
                graph::use(g, pass, depth, graph::access_e::DEPTH_READ);
                // the mesh draws' parts
                graph::use(g, pass, w.tables.parts, graph::access_e::STORAGE_READ);
            }

            if (!d.top.empty())
            {
                const graph::image_h depth = graph::create_image(g, "OverlayDepth",
                                                                 {.format = ctx.depth_format,
                                                                  .width = t.view.output_extent.width,
                                                                  .height = t.view.output_extent.height,
                                                                  .clear = {.depthStencil = {0.0f, 0}}});
                const graph::pass_h pass = graph::add_pass(g, "OverlayTop", &record_top, index);
                graph::use(g, pass, t.final_output, graph::access_e::COLOR_READ_WRITE);
                graph::use(g, pass, depth, graph::access_e::DEPTH_WRITE, graph::load_e::CLEAR);
                graph::use(g, pass, w.tables.parts, graph::access_e::STORAGE_READ);
            }
        }

        // the instances, none: one untransformed and white
        u32 push_instances(std::span<const overlay_instance_t> instances, u32& count)
        {
            const u32 first = static_cast<u32>(g_pending_instances.size());
            if (instances.empty())
            {
                g_pending_instances.push_back({
                    mat4{},
                    {1.0f, 1.0f, 1.0f, 1.0f}
                });
                count = 1;
                return first;
            }
            for (const overlay_instance_t& i : instances) { g_pending_instances.push_back({i.world, i.color}); }
            count = static_cast<u32>(instances.size());
            return first;
        }

        const shape_t* find_shape(overlay_shape_h h)
        {
            return h.index != 0 && h.index < g_shapes.size() && g_shapes[h.index].generation == h.generation &&
                           g_shapes[h.index].buffer != VK_NULL_HANDLE
                       ? &g_shapes[h.index]
                       : nullptr;
        }

        // a batch's run per shape
        u64 run_key(overlay_shape_h shape) { return (u64(shape.index) << 32) | shape.generation; }

        // ---- the built-in unit shapes

        // in the plane of axes u and v, at z = w
        void arc(std::vector<overlay_line_t>& out, u32 u, u32 v, f32 from, f32 to, u32 segments, f32 w = 0.0f)
        {
            vec3 prev = {};
            for (u32 i = 0; i <= segments; i++)
            {
                const f32 t = from + (to - from) * static_cast<f32>(i) / static_cast<f32>(segments);
                vec3 p = {};
                (&p.x)[u] = std::cos(t);
                (&p.x)[v] = std::sin(t);
                p.z += w;
                if (i > 0) { out.push_back({prev, p}); }
                prev = p;
            }
        }

        std::vector<overlay_line_t> builtin_lines(overlay_shape_e shape)
        {
            constexpr f32 PI2 = 2.0f * std::numbers::pi_v<f32>;
            std::vector<overlay_line_t> out;
            switch (shape)
            {
            case overlay_shape_e::CIRCLE: arc(out, 0, 1, 0.0f, PI2, CIRCLE_SEGMENTS); break;
            case overlay_shape_e::HALF_CIRCLE: arc(out, 0, 1, 0.0f, PI2 * 0.5f, CIRCLE_SEGMENTS / 2); break;
            case overlay_shape_e::SQUARE:
            {
                const vec3 c[4] = {
                    {-1.0f, -1.0f, 0.0f},
                    {1.0f,  -1.0f, 0.0f},
                    {1.0f,  1.0f,  0.0f},
                    {-1.0f, 1.0f,  0.0f}
                };
                for (u32 i = 0; i < 4; i++) { out.push_back({c[i], c[(i + 1) % 4]}); }
                break;
            }
            case overlay_shape_e::BOX:
                for (u32 i = 0; i < 8; i++)
                {
                    const vec3 a = {i & 1 ? 1.0f : -1.0f, i & 2 ? 1.0f : -1.0f, i & 4 ? 1.0f : -1.0f};
                    for (u32 bit : {1u, 2u, 4u})
                    {
                        if (i & bit) { continue; }
                        const u32 j = i | bit;
                        out.push_back({
                            a, {j & 1 ? 1.0f : -1.0f, j & 2 ? 1.0f : -1.0f, j & 4 ? 1.0f : -1.0f}
                        });
                    }
                }
                break;
            case overlay_shape_e::SPHERE:
                arc(out, 0, 1, 0.0f, PI2, CIRCLE_SEGMENTS);
                arc(out, 0, 2, 0.0f, PI2, CIRCLE_SEGMENTS);
                arc(out, 1, 2, 0.0f, PI2, CIRCLE_SEGMENTS);
                break;
            case overlay_shape_e::CONE:
                arc(out, 0, 1, 0.0f, PI2, CIRCLE_SEGMENTS, -1.0f);
                for (const vec3 rim : {
                         vec3{1.0f,  0.0f,  -1.0f},
                         vec3{-1.0f, 0.0f,  -1.0f},
                         vec3{0.0f,  1.0f,  -1.0f},
                         vec3{0.0f,  -1.0f, -1.0f}
                })
                {
                    out.push_back({{}, rim});
                }
                break;
            case overlay_shape_e::COUNT: break;
            }
            return out;
        }

        void release(u32 a, u32)
        {
            shape_t& s = g_shapes[a];
            if (!s.releasing) { return; }
            s = {.generation = s.generation + 1};
            g_free.push_back(a);
        }
    } // namespace

    void submit_overlay(const overlay_lines_desc_t& desc)
    {
        VkDeviceAddress lines = ~0ull;
        u32 first_line = 0;
        u32 line_count = 0;
        if (const shape_t* shape = find_shape(desc.shape))
        {
            lines = shape->address;
            line_count = shape->lines;
        }
        else
        {
            if (desc.shape.valid()) { return; }
            first_line = static_cast<u32>(g_pending_lines.size());
            line_count = static_cast<u32>(desc.lines.size());
            for (const overlay_line_t& line : desc.lines) { g_pending_lines.push_back(gpu_line(line)); }
        }
        if (line_count == 0) { return; }

        u32 count = 0;
        const u32 first = push_instances(desc.instances, count);
        g_pending.push_back({desc.view_hash,
                             desc.depth,
                             kind_e::LINES,
                             {},
                             lines,
                             first_line,
                             line_count,
                             desc.width_px,
                             first,
                             count});
    }

    void submit_overlay(const overlay_mesh_desc_t& desc)
    {
        for (size_t at = 0; at < std::max<size_t>(desc.instances.size(), 1); at += MAX_MESH_INSTANCES)
        {
            const std::span<const overlay_instance_t> part =
                desc.instances.empty()
                    ? desc.instances
                    : desc.instances.subspan(at, std::min<size_t>(MAX_MESH_INSTANCES, desc.instances.size() - at));
            u32 count = 0;
            const u32 first = push_instances(part, count);
            g_pending.push_back({desc.view_hash, desc.depth, kind_e::MESH, desc.mesh, 0, 0, 0, 0.0f, first, count});
        }
    }

    void submit_overlay(const overlay_balls_desc_t& desc)
    {
        if (desc.instances.empty()) { return; }
        u32 count = 0;
        const u32 first = push_instances(desc.instances, count);
        g_pending.push_back({desc.view_hash, desc.depth, kind_e::BALLS, {}, 0, 0, 0, 0.0f, first, count});
    }

    overlay_shape_h overlay_shape(overlay_shape_e shape) { return g_builtin[static_cast<size_t>(shape)]; }

    overlay_shape_h create_overlay_shape(std::span<const overlay_line_t> lines, const char* name)
    {
        if (lines.empty()) { return {}; }

        const VkDeviceSize size = lines.size() * sizeof(gpu::OverlayLine);
        const VkBufferCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        };
        const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
        shape_t s;
        if (device::create_buffer(info, alloc, {device::memory_category::OVERLAYS, "overlay shapes"}, s.buffer,
                                  s.allocation) != VK_SUCCESS)
        {
            TAU_LOG_ERROR("OVERLAY", "Failed to allocate an overlay shape: {}", name);
            return {};
        }
        device::name(s.buffer, VK_OBJECT_TYPE_BUFFER, name);

        transfer::staging_t staging = transfer::stage(size);
        for (size_t i = 0; i < lines.size(); i++)
        {
            const gpu::OverlayLine line = gpu_line(lines[i]);
            std::memcpy(staging.data + i * sizeof(line), &line, sizeof(line));
        }
        // the next graphics submit waits for it
        (void)transfer::upload_buffer(std::move(staging), s.buffer, size);
        s.address = get_buffer_address(s.buffer);
        s.lines = static_cast<u32>(lines.size());

        u32 index = 0;
        if (!g_free.empty())
        {
            index = g_free.back();
            g_free.pop_back();
        }
        else
        {
            index = static_cast<u32>(g_shapes.size());
            g_shapes.emplace_back();
        }
        s.generation = g_shapes[index].generation;
        g_shapes[index] = s;
        return {index, s.generation};
    }

    void destroy_overlay_shape(overlay_shape_h shape)
    {
        if (!find_shape(shape)) { return; }
        shape_t& s = g_shapes[shape.index];
        deletion::retire(deletion::buffer(s.buffer, s.allocation));
        s.buffer = VK_NULL_HANDLE;
        s.allocation = VK_NULL_HANDLE;
        s.releasing = true;
        deletion::retire(deletion::callback(&release, shape.index, 0));
    }

    void overlay_batch_t::add(overlay_shape_h shape, const mat4& world, vec4 color)
    {
        const auto [it, added] = run_of.try_emplace(run_key(shape), static_cast<u32>(runs.size()));
        if (added) { runs.push_back({shape, {}}); }
        runs[it->second].instances.push_back({world, color});
    }

    void overlay_batch_t::ball(vec3 center, f32 radius, vec4 color)
    {
        mat4 m;
        for (u32 i = 0; i < 3; i++) { m[i][i] = radius; }
        m[3] = {center.x, center.y, center.z, 1.0f};
        balls.push_back({m, color});
    }

    void overlay_batch_t::submit(u32 view_hash, f32 width_px, overlay_depth_e depth)
    {
        // under the lines
        submit_overlay(overlay_balls_desc_t{.view_hash = view_hash, .instances = balls, .depth = depth});
        balls.clear();
        for (run_t& run : runs)
        {
            if (!run.instances.empty())
            {
                submit_overlay(overlay_lines_desc_t{.view_hash = view_hash,
                                                    .shape = run.shape,
                                                    .instances = run.instances,
                                                    .width_px = width_px,
                                                    .depth = depth});
            }
            run.instances.clear();
        }
        // runs of shapes gone since
        if (std::erase_if(runs, [](const run_t& r) { return !find_shape(r.shape); }) != 0)
        {
            run_of.clear();
            for (u32 i = 0; i < runs.size(); i++) { run_of.emplace(run_key(runs[i].shape), i); }
        }
        if (!lines.empty())
        {
            submit_overlay(
                overlay_lines_desc_t{.view_hash = view_hash, .lines = lines, .width_px = width_px, .depth = depth});
        }
        lines.clear();
    }

    namespace overlay
    {
        void init()
        {
            scene_pipelines = {pipelines::find(SHADER_PATH, "fs_overlay_scene"),
                               pipelines::find(SHADER_PATH, "fs_overlay_scene_mesh"),
                               pipelines::find(SHADER_PATH, "fs_overlay_scene_ball")};
            top_pipelines = {pipelines::find(SHADER_PATH, "fs_overlay_top"),
                             pipelines::find(SHADER_PATH, "fs_overlay_top_mesh"),
                             pipelines::find(SHADER_PATH, "fs_overlay_top_ball")};
            for (u32 i = 0; i < static_cast<u32>(overlay_shape_e::COUNT); i++)
            {
                g_builtin[i] =
                    create_overlay_shape(builtin_lines(static_cast<overlay_shape_e>(i)), "overlay unit shape");
            }
            frame::register_producer("Overlay", FEATURE_ORDER_OVERLAY, &build);
        }

        void shutdown()
        {
            scene_pipelines = {};
            top_pipelines = {};
            // generations go on: a handle kept past shutdown stays stale; a releasing slot frees itself
            for (u32 i = 1; i < g_shapes.size(); i++)
            {
                shape_t& s = g_shapes[i];
                if (s.buffer == VK_NULL_HANDLE) { continue; }
                deletion::retire(deletion::buffer(s.buffer, s.allocation));
                s = {.generation = s.generation + 1};
                g_free.push_back(i);
            }
            std::fill(std::begin(g_builtin), std::end(g_builtin), overlay_shape_h{});
            g_pending.clear();
            g_pending_lines.clear();
            g_pending_instances.clear();
            g_draws.clear();
            g_draw_views = 0;
        }
    } // namespace overlay
} // namespace tau::renderer
