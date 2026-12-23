#include "post.h"

#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/shader.h"
#include "tau/ecs.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/render/post/bloom.h"
#include "tau/render/post/exposure.h"
#include "tau/render/post/final_pass.h"
#include "tau/render/post/fsr3.h"
#include "tau/render/post/profile_blend.h"
#include "tau/render/post/smaa.h"
#include "tau/render/post/taa.h"
#include "tau/render/scene.h"
#include "tau/render/view_profile.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/renderer_constants.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace tau::renderer::post
{
    namespace
    {
        struct volume_sample_t
        {
            const material_t* overrides;
            asset_t<shader_t> shader;
            f32 weight;
            i32 priority;
        };

        // per view and slot, a base material with the volumes' overrides
        std::unordered_map<u64, std::unique_ptr<material_t>> g_resolved;

        // scratch kept for its capacity
        std::vector<volume_sample_t> post_volumes;
        std::vector<const material_t*> bound_materials;
        std::vector<const volume_sample_t*> influences;

        void blend_property(u8* dst, const u8* src, const shader_member_t& member, f32 w)
        {
            auto lerp_floats = [&](u32 count)
            {
                for (u32 i = 0; i < count; i++)
                {
                    f32 a, b;
                    std::memcpy(&a, dst + member.offset + i * sizeof(f32), sizeof(f32));
                    std::memcpy(&b, src + member.offset + i * sizeof(f32), sizeof(f32));
                    const f32 blended = a + (b - a) * w;
                    std::memcpy(dst + member.offset + i * sizeof(f32), &blended, sizeof(f32));
                }
            };

            switch (member.type)
            {
            case shader_member_type_e::FLOAT: lerp_floats(1); break;
            case shader_member_type_e::FLOAT2: lerp_floats(2); break;
            case shader_member_type_e::FLOAT3: lerp_floats(3); break;
            case shader_member_type_e::FLOAT4: lerp_floats(4); break;
            default:
                if (w >= 0.5f) { std::memcpy(dst + member.offset, src + member.offset, member.size); }
                break;
            }
        }

        void gather_post_volumes(const render_scene_t& scene, const vec3& view_pos,
                                 std::vector<volume_sample_t>& samples)
        {
            samples.clear();

            for (const scene_profile_volume_t& volume : scene.profile_volumes)
            {
                const f32 w = profile_blend::influence(volume, view_pos) * volume.weight;
                if (w <= 0.0f) { continue; }

                for (const asset_t<material_t> handle : volume.effect_overrides)
                {
                    material_t* over = assets::get(handle);
                    if (!over || !over->shader.is_valid() || over->authored_properties.empty()) { continue; }
                    samples.push_back({over, over->shader, std::min(w, 1.0f), volume.priority});
                }
            }

            std::stable_sort(samples.begin(), samples.end(), [](const volume_sample_t& a, const volume_sample_t& b)
                             { return a.priority < b.priority; });
        }

        material_t* resolve_post_effect(asset_t<material_t> effect_handle, const std::vector<volume_sample_t>& volumes,
                                        u32 view_name_hash, u32 slot, bool force_instance)
        {
            material_t* base = assets::get(effect_handle);
            if (!base || !base->shader.is_valid()) { return nullptr; }

            influences.clear();
            for (const volume_sample_t& sample : volumes)
            {
                if (sample.shader == base->shader) { influences.push_back(&sample); }
            }

            if (influences.empty() && !force_instance) { return base; }

            const u64 key = (static_cast<u64>(view_name_hash) << 32) | slot;
            auto it = g_resolved.find(key);
            if (it == g_resolved.end() || it->second->shader != base->shader)
            {
                auto instance = std::make_unique<material_t>(base->shader);
                it = g_resolved.insert_or_assign(key, std::move(instance)).first;
            }

            material_t& resolved = *it->second;
            resolved.data = base->data;

            const shader_t* shader = assets::get(base->shader);
            if (shader)
            {
                for (const volume_sample_t* inf : influences)
                {
                    for (u32 name_hash : inf->overrides->authored_properties)
                    {
                        const shader_member_t* member = shader->module.members.find(name_hash);
                        if (member == nullptr) { continue; }
                        blend_property(resolved.data.data(), inf->overrides->data.data(), *member, inf->weight);
                    }
                }
            }

            return &resolved;
        }

        // a pass label per effect shader (its stage and module): the graph and the GPU timers keep the pointer past the
        // shader's own lifetime (hot reload), so the labels live as long as the program
        std::unordered_map<u64, std::string> g_labels;

        const char* effect_label(shader_kind_e stage, const shader_t& shader)
        {
            const char* prefix = stage == shader_kind_e::DISPLAY_EFFECT ? "DisplayEffect " : "HdrEffect ";
            const u64 key = (static_cast<u64>(hash_string(shader.module.name)) << 1) |
                            (stage == shader_kind_e::DISPLAY_EFFECT ? 1u : 0u);
            auto it = g_labels.find(key);
            if (it == g_labels.end())
            {
                it = g_labels.emplace(key, prefix + (shader.module.name.empty() ? "effect" : shader.module.name)).first;
            }
            return it->second.c_str();
        }

        struct fullscreen_t
        {
            material_t* material;
            graph::image_h input;
            graph::image_h depth;
            graph::image_h motion;
            u32 view_hash;
            // the input is the anti-aliasing's resolve: the jitter-free globals
            bool resolved;
        };

        void record_fullscreen(const graph::record_ctx_t& rc, const void* data)
        {
            const fullscreen_t& f = *static_cast<const fullscreen_t*>(data);
            material_t* material = f.material;

            gpu::PostEffectInput input = {};
            input.input = graph::sampled_id(*rc.graph, f.input);
            input.depth = graph::sampled_id(*rc.graph, f.depth);
            input.motion = graph::sampled_id(*rc.graph, f.motion);
            const VkExtent2D size = graph::extent(*rc.graph, f.input);
            input.size = {size.width, size.height};
            const VkExtent2D scene = f.depth.valid() ? graph::extent(*rc.graph, f.depth) : size;
            input.scene_size = {scene.width, scene.height};

            const shader_t* shader = assets::get(material->shader);
            // no such view this frame (no camera): the frame's first globals
            u32 globals = frame::view_globals_offset(f.view_hash);
            if (f.resolved) { frame::find_overlay_globals_offset(f.view_hash, globals); }
            if (!shader || !pipelines::bind(rc, shader->pipeline, globals)) { return; }

            // this frame's values: the inputs and the profile change every frame
            pipelines::push(
                rc.cmd,
                {upload_frame_data(&input, sizeof(input)),
                 material->data.empty() ? 0 : upload_frame_data(material->data.data(), material->data.size()), 0, 0});
            vkCmdDraw(rc.cmd, 3, 1, 0, 0);
        }

        void add_fullscreen(graph::graph_t& g, const char* name, material_t* material, graph::image_h input,
                            graph::image_h depth, graph::image_h motion, graph::image_h output, u32 view_hash,
                            bool resolved)
        {
            const graph::pass_h p = graph::add_pass(g, name, &record_fullscreen,
                                                    fullscreen_t{material, input, depth, motion, view_hash, resolved});
            graph::use(g, p, input, graph::access_e::SAMPLED);
            if (depth.valid() && depth.index != input.index) { graph::use(g, p, depth, graph::access_e::SAMPLED); }
            if (motion.valid()) { graph::use(g, p, motion, graph::access_e::SAMPLED); }
            graph::use(g, p, output, graph::access_e::COLOR_WRITE, graph::load_e::CLEAR);
        }
    } // namespace

    void init()
    {
        bloom::init();
        final_pass::init();
        smaa::init();
        taa::init();
        fsr3::init();
    }

    void shutdown()
    {
        bloom::shutdown();
        final_pass::shutdown();
        smaa::shutdown();
        taa::shutdown();
        fsr3::shutdown();
        g_resolved.clear();
        g_labels.clear();
    }

    const view_profile_t& base_profile(const render_scene_t* scene, bool enabled)
    {
        static const view_profile_t editor_profile;
        return enabled && scene && scene->camera.valid ? scene->camera.profile : editor_profile;
    }

    void build(graph::graph_t& g, const frame::view_targets_t& t, const view_t& view)
    {
        const render_scene_t* scene = view.scene;
        const u32 view_hash = t.view.name_hash;
        const scene_camera_t* camera = view.effects && scene && scene->camera.valid ? &scene->camera : nullptr;

        post_volumes.clear();
        if (view.effects && scene) { gather_post_volumes(*scene, t.view.position, post_volumes); }

        // a handful of pointers: a flat scan
        bound_materials.clear();
        auto resolve_unique = [&](asset_t<material_t> handle, u32 slot) -> material_t*
        {
            material_t* mat = resolve_post_effect(handle, post_volumes, view_hash, slot, false);
            if (!mat) { return nullptr; }
            if (std::find(bound_materials.begin(), bound_materials.end(), mat) == bound_materials.end())
            {
                bound_materials.push_back(mat);
                return mat;
            }
            mat = resolve_post_effect(handle, post_volumes, view_hash, slot, true);
            if (mat) { bound_materials.push_back(mat); }
            return mat;
        };

        if (!t.scene_color.valid() || !t.final_output.valid() || !view.profile) { return; }
        const view_profile_t& profile = *view.profile;

        // one chain per stage: the HDR before the final pass, the encoded display image after it; each effect in the
        // camera's order within its stage, a ping-pong pair only where a stage has effects; jitter-free after TAA, the
        // display stage after T2x too; at the output size after an upscaling resolve (the depth and motion at the
        // render size)
        auto run_stage = [&](shader_kind_e stage, graph::image_h src, VkFormat format)
        {
            if (!camera) { return src; }
            const bool resolved = stage == shader_kind_e::DISPLAY_EFFECT || view.aa.mode == aa_mode_e::TAA ||
                                  view.aa.mode == aa_mode_e::FSR3;
            graph::image_h ping, pong;
            const VkExtent2D extent = graph::extent(g, src);
            const graph::image_desc_t desc = {.format = format, .width = extent.width, .height = extent.height};
            for (u32 slot = 0; slot < static_cast<u32>(camera->effects.size()); slot++)
            {
                const material_t* base = assets::get(camera->effects[slot]);
                const shader_t* shader = base ? assets::get(base->shader) : nullptr;
                if (!shader || shader->kind() != stage) { continue; }
                material_t* effect = resolve_unique(camera->effects[slot], slot);
                if (!effect || !effect->shader.is_valid()) { continue; }
                if (!ping.valid())
                {
                    ping = graph::create_image(g, stage == shader_kind_e::DISPLAY_EFFECT ? "DisplayPing" : "PostPing",
                                               desc);
                    pong = graph::create_image(g, stage == shader_kind_e::DISPLAY_EFFECT ? "DisplayPong" : "PostPong",
                                               desc);
                }
                const graph::image_h dst = src.index == ping.index ? pong : ping;
                add_fullscreen(g, effect_label(stage, *shader), effect, src, t.scene_depth, view.aa.motion, dst,
                               view_hash, resolved);
                src = dst;
            }
            return src;
        };

        graph::image_h aa = view.aa.mode == aa_mode_e::FSR3 ? fsr3::build(g, t.scene_color, view.aa)
                                                            : taa::build(g, t.scene_color, view.aa);
        // a restart's exposure snap: every history before it (the anti-aliasing's too) keeps this frame's exposure
        if (!view.raw) { aa = exposure::rescale(g, view_hash, aa); }
        const graph::image_h hdr = run_stage(shader_kind_e::HDR_EFFECT, aa, VK_FORMAT_R16G16B16A16_SFLOAT);
        const bloom::result_t glow =
            view.bloom && !view.raw ? bloom::build(g, hdr, profile.bloom, view_hash) : bloom::result_t{};
        graph::image_h display = final_pass::build_final(g, hdr, glow, profile, view_hash, view.raw);
        display = smaa::build(g, display, view.aa);
        display = run_stage(shader_kind_e::DISPLAY_EFFECT, display, VK_FORMAT_A2B10G10R10_UNORM_PACK32);
        final_pass::build_output(g, display, t.final_output, profile, view_hash, view.raw);
    }
} // namespace tau::renderer::post
