#include "rebase.h"

#include "tau/rhi/frame_upload.h"
#include "tau/rhi/pipelines.h"

#include <algorithm>
#include <cmath>

namespace tau::renderer::rebase
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/rebase.slang";
        // a rotation this close to identity turns nothing
        constexpr f32 TURN_EPSILON = 1e-6f;

        pipelines::pipeline_h g_normals;
        pipelines::pipeline_h g_guides;
        pipelines::pipeline_h g_sh;
        pipelines::pipeline_h g_ids;

        struct pass_t
        {
            gpu::RebaseParams params{};
            graph::image_h image;
            graph::image_h image2;
            pipelines::pipeline_h pipeline;
            u32 view_hash = 0;
        };

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            gpu::RebaseParams params = p.params;
            params.image = graph::storage_id(*rc.graph, p.image);
            params.image2 = p.image2.valid() ? graph::storage_id(*rc.graph, p.image2) : 0u;
            if (!pipelines::bind(rc, p.pipeline, frame::view_globals_offset(p.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (params.width + 7) / 8, (params.height + 7) / 8, 1);
        }

        pass_t make(graph::graph_t& g, const frame::view_targets_t& t, graph::image_h image,
                    pipelines::pipeline_h pipeline)
        {
            pass_t p;
            const mat4& c = t.history.carry;
            for (i32 r = 0; r < 3; r++) { p.params.turn[r] = vec4(c[0][r], c[1][r], c[2][r], 0.0f); }
            const VkExtent2D extent = graph::extent(g, image);
            p.params.width = extent.width;
            p.params.height = extent.height;
            p.image = image;
            p.pipeline = pipeline;
            p.view_hash = t.view.name_hash;
            return p;
        }

        void add(graph::graph_t& g, const char* name, const pass_t& p)
        {
            const graph::pass_h pass = graph::add_pass(g, name, &record, p);
            graph::use(g, pass, p.image, graph::access_e::STORAGE_READ_WRITE);
            if (p.image2.valid()) { graph::use(g, pass, p.image2, graph::access_e::STORAGE_READ_WRITE); }
        }
    } // namespace

    void init()
    {
        g_normals = pipelines::find(SHADER_PATH, "cs_rebase_normals");
        g_guides = pipelines::find(SHADER_PATH, "cs_rebase_guides");
        g_sh = pipelines::find(SHADER_PATH, "cs_rebase_sh");
        g_ids = pipelines::find(SHADER_PATH, "cs_rebase_ids");
    }

    void shutdown() { g_normals = g_guides = g_sh = g_ids = {}; }

    bool turns(const frame::view_targets_t& t)
    {
        if (!t.history.rebased) { return false; }
        const mat4& c = t.history.carry;
        for (i32 col = 0; col < 3; col++)
        {
            for (i32 r = 0; r < 3; r++)
            {
                if (std::fabs(c[col][r] - (col == r ? 1.0f : 0.0f)) > TURN_EPSILON) { return true; }
            }
        }
        return false;
    }

    void add_normals(graph::graph_t& g, const frame::view_targets_t& t, graph::image_h image)
    {
        if (!turns(t) || !image.valid()) { return; }
        add(g, "RebaseNormals", make(g, t, image, g_normals));
    }

    void add_guides(graph::graph_t& g, const frame::view_targets_t& t, graph::image_h image)
    {
        if (!turns(t) || !image.valid()) { return; }
        add(g, "RebaseGuides", make(g, t, image, g_guides));
    }

    void add_sh(graph::graph_t& g, const frame::view_targets_t& t, graph::image_h sh, graph::image_h l1)
    {
        if (!turns(t) || !sh.valid() || !l1.valid()) { return; }
        pass_t p = make(g, t, sh, g_sh);
        p.image2 = l1;
        add(g, "RebaseSH", p);
    }

    void add_ids(graph::graph_t& g, const frame::view_targets_t& t, graph::image_h image, std::span<const u8> lut)
    {
        if (!image.valid()) { return; }
        pass_t p = make(g, t, image, g_ids);
        const size_t n = std::min(lut.size(), sizeof(p.params.lut));
        for (size_t i = 0; i < n; i++) { p.params.lut[i / 4] |= u32(lut[i]) << ((i % 4) * 8); }
        add(g, "RebaseRegionIds", p);
    }
} // namespace tau::renderer::rebase
