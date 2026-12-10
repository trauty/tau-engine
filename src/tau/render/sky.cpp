#include "sky.h"

#include "tau/asset.h"
#include "tau/assets/texture.h"
#include "tau/log.h"
#include "tau/render/scene.h"
#include "tau/render/stats.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace tau::renderer::sky
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/sky.slang";
        constexpr const char* SPECULAR_NAME = "SkySpecular";
        constexpr const char* SH_NAME = "SkySH";

        struct derive_pass_t
        {
            graph::image_h specular;
            graph::buffer_h sh;
            u32_t source = 0;
            u32_t source_size = 0;
            u32_t source_mips = 0;
            u32_t view_hash = 0;
        };

        // this frame's
        struct frame_sky_t
        {
            bool valid = false;
            u32_t cube_id = 0;
            u32_t size = 0;
            vec2 rotation = {1.0f, 0.0f};
        };

        struct background_pass_t
        {
            graph::image_h target;
            u32_t view_hash = 0;
        };

        pipelines::pipeline_h g_prefilter;
        pipelines::pipeline_h g_sh;
        pipelines::pipeline_h g_background;
        // the source image each persistent pair (by key) was derived from
        std::unordered_map<u32_t, VkImage> g_derived;
        // this frame's derive: its key and passes
        u32_t g_derive_key = 0;
        graph::pass_h g_derive_passes[2];
        frame_sky_t g_frame;
        stats_t g_stats;

        // the frame's HDRI as resolve picked it (texture null: the constant sky)
        struct source_t
        {
            const texture_t* texture = nullptr;
            u64_t guid = 0;
            VkImage image = VK_NULL_HANDLE;
        };
        source_t g_source;
        // a new source, or data its readers saw unwritten
        u64_t g_version = 1;

        u32_t key_of(u64_t guid) { return static_cast<u32_t>(guid ^ (guid >> 32)) | 1u; }

        void record_prefilter(const graph::record_ctx_t& rc, const void* data)
        {
            const derive_pass_t& d = *static_cast<const derive_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            if (!pipelines::bind(rc, g_prefilter, frame::view_globals_offset(d.view_hash))) { return; }
            for (u32_t mip = 0; mip < TAU_SKY_SPECULAR_MIPS; mip++)
            {
                const gpu::SkyParams p = {.source = d.source,
                                          .source_size = d.source_size,
                                          .source_mips = d.source_mips,
                                          .target = graph::storage_id(g, d.specular, mip),
                                          .mip = mip,
                                          .samples = TAU_SKY_SAMPLES,
                                          .lod_bias = TAU_SKY_LOD_BIAS};
                pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
                const u32_t groups = ((TAU_SKY_SPECULAR_SIZE >> mip) + 7) / 8;
                vkCmdDispatch(rc.cmd, groups, groups, 6);
            }
        }

        void record_sh(const graph::record_ctx_t& rc, const void* data)
        {
            const derive_pass_t& d = *static_cast<const derive_pass_t*>(data);
            if (!pipelines::bind(rc, g_sh, frame::view_globals_offset(d.view_hash))) { return; }
            const gpu::SkyParams p = {.sh = graph::address(*rc.graph, d.sh),
                                      .source = d.source,
                                      .source_size = d.source_size,
                                      .source_mips = d.source_mips};
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, 1, 1, 1);
        }
        void record_background(const graph::record_ctx_t& rc, const void* data)
        {
            const background_pass_t& b = *static_cast<const background_pass_t*>(data);
            if (!pipelines::bind(rc, g_background, frame::view_globals_offset(b.view_hash))) { return; }
            const gpu::SkyParams p = {.target = graph::storage_id(*rc.graph, b.target)};
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D e = graph::extent(*rc.graph, b.target);
            vkCmdDispatch(rc.cmd, (e.width + 7) / 8, (e.height + 7) / 8, 1);
        }
    } // namespace

    void init()
    {
        g_prefilter = pipelines::find(SHADER_PATH, "cs_sky_prefilter");
        g_sh = pipelines::find(SHADER_PATH, "cs_sky_sh");
        g_background = pipelines::find(SHADER_PATH, "cs_sky_background");
    }

    void shutdown()
    {
        g_prefilter = {};
        g_sh = {};
        g_background = {};
        g_derived.clear();
        g_derive_key = 0;
        g_frame = {};
        g_stats = {};
        g_source = {};
        g_version++;
    }

    void resolve(const render_scene_t* rs)
    {
        const source_t last = g_source;
        g_source = {};
        const texture_t* tex = rs && rs->environment.sky_texture ? assets::get(rs->environment.sky_texture) : nullptr;
        // loading, or failed: the constant sky
        if (tex && tex->image != VK_NULL_HANDLE)
        {
            const u64_t guid = rs->environment.sky_texture.guid();
            const auto derived = g_derived.find(key_of(guid));
            if (!tex->cube)
            {
                static std::unordered_set<u64_t> warned;
                if (warned.insert(guid).second)
                {
                    TAU_LOG_WARN("RENDERER", "Sky texture {} is not an HDRI cube (import kind hdri): the constant sky",
                                 assets::path_of(rs->environment.sky_texture.handle));
                }
            }
            // derived already, or derivable now (still building: the constant sky until both run)
            else if ((derived != g_derived.end() && derived->second == tex->image) ||
                     (pipelines::get(g_prefilter) != VK_NULL_HANDLE && pipelines::get(g_sh) != VK_NULL_HANDLE))
            {
                g_source = {tex, guid, tex->image};
            }
        }
        if (g_source.guid != last.guid || g_source.image != last.image) { g_version++; }
    }

    void build(graph::graph_t& g, frame::world_targets_t& w, const render_scene_t* rs)
    {
        g_frame = {};
        g_derive_key = 0;
        w.sky = {};
        g_stats.hdri = false;
        if (!rs || !g_source.texture) { return; }
        const texture_t* tex = g_source.texture;
        const u32_t key = key_of(g_source.guid);
        const bool alive = graph::persistent_alive(g, SPECULAR_NAME, key) && graph::persistent_alive(g, SH_NAME, key);
        VkImage& derived = g_derived[key];
        const bool derive = !alive || derived != tex->image;
        // lost while the kernels rebuild: the constant sky, next frame's resolve too (a new version)
        if (derive && (pipelines::get(g_prefilter) == VK_NULL_HANDLE || pipelines::get(g_sh) == VK_NULL_HANDLE))
        {
            derived = VK_NULL_HANDLE;
            return;
        }
        // every usage up front (a new one recreates the image empty): storage on frames that only sample it, transfer
        // for captures and readbacks
        w.sky.specular = graph::persistent_image(
            g, SPECULAR_NAME,
            {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
             .width = TAU_SKY_SPECULAR_SIZE,
             .height = TAU_SKY_SPECULAR_SIZE,
             .mips = TAU_SKY_SPECULAR_MIPS,
             .layers = 6,
             .cube = true,
             .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT},
            key);
        w.sky.sh = graph::persistent_buffer(g, SH_NAME, {sizeof(gpu::SkySH)}, key);

        if (derive)
        {
            derived = tex->image;
            g_stats.derives++;
            const derive_pass_t d = {w.sky.specular, w.sky.sh,   tex->cube_id, static_cast<u32_t>(tex->width),
                                     tex->mips,      w.main_view};
            // nothing may read them this frame (a debug view): never culled
            g_derive_key = key;
            g_derive_passes[0] = graph::add_pass(g, "SkyPrefilter", &record_prefilter, d, graph::PASS_SIDE_EFFECT);
            graph::use(g, g_derive_passes[0], w.sky.specular, graph::access_e::STORAGE_WRITE, graph::load_e::DONT_CARE);
            g_derive_passes[1] = graph::add_pass(g, "SkySH", &record_sh, d, graph::PASS_SIDE_EFFECT);
            graph::use(g, g_derive_passes[1], w.sky.sh, graph::access_e::STORAGE_WRITE);
        }

        g_frame = {
            .valid = true,
            .cube_id = tex->cube_id,
            .size = static_cast<u32_t>(tex->width),
            .rotation = {std::cos(rs->environment.sky_rotation), std::sin(rs->environment.sky_rotation)}
        };
        g_stats.hdri = true;
        g_stats.source_size = g_frame.size;
    }

    void commit(const graph::graph_t& g)
    {
        if (g_derive_key == 0) { return; }
        // derived again next frame; its readers saw it unwritten
        if (graph::failed(g, g_derive_passes[0]) || graph::failed(g, g_derive_passes[1]))
        {
            g_derived.erase(g_derive_key);
            g_version++;
        }
        g_derive_key = 0;
    }

    void use(graph::graph_t& g, graph::pass_h pass, const frame::world_targets_t::sky_t& sky)
    {
        if (!sky.specular.valid()) { return; }
        graph::use(g, pass, sky.specular, graph::access_e::SAMPLED);
        graph::use(g, pass, sky.sh, graph::access_e::STORAGE_READ);
    }

    void background(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& v)
    {
        const graph::pass_h pass =
            graph::add_pass(g, "SkyBackground", &record_background, background_pass_t{v.scene_color, v.view.name_hash});
        graph::use(g, pass, v.scene_color, graph::access_e::STORAGE_WRITE, graph::load_e::DONT_CARE);
        use(g, pass, w.sky);
    }

    void fill_globals(const graph::graph_t& g, const frame::world_targets_t& w, gpu::GlobalData& globals)
    {
        globals.sky_cube = 0;
        globals.sky_specular = 0;
        globals.sky_sh = 0;
        globals.sky_rotation = {1.0f, 0.0f};
        globals.sky_texel_angle = 1.0f;
        if (!g_frame.valid || !w.sky.specular.valid()) { return; }
        globals.sky_cube = g_frame.cube_id;
        globals.sky_specular = graph::sampled_id(g, w.sky.specular);
        globals.sky_sh = graph::address(g, w.sky.sh);
        globals.sky_rotation = g_frame.rotation;
        // a face spans 2 at distance 1
        globals.sky_texel_angle = 2.0f / static_cast<f32>(g_frame.size);
    }

    u64_t version() { return g_version; }

    stats_t stats() { return g_stats; }

    void write_stats(u32_t, stats::sink_t& out)
    {
        const stats_t& s = g_stats;
        if (s.hdri) { out.line("sky: HDRI {} px, {} derives since start", s.source_size, s.derives); }
        else
        {
            out.line("sky: constant, {} derives since start", s.derives);
        }
    }
} // namespace tau::renderer::sky
