#include "final_pass.h"

#include "tau/asset.h"
#include "tau/assets/lut.h"
#include "tau/render/frame.h"
#include "tau/render/post/profile_blend.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>

namespace tau::renderer::final_pass
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/final_pass.slang";
        constexpr VkFormat DISPLAY_FORMAT = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        constexpr f64 NEUTRAL_KELVIN = 6500.0;
        // tint 1: this far off the locus in CIE 1960 uv (a colour temperature means something within +-0.05)
        constexpr f64 TINT_UV = 0.05;

        static_assert(static_cast<u32>(tonemap_e::OFF) == TAU_TONEMAP_OFF);
        static_assert(static_cast<u32>(tonemap_e::ACES) == TAU_TONEMAP_ACES);
        static_assert(static_cast<u32>(tonemap_e::REINHARD) == TAU_TONEMAP_REINHARD);
        static_assert(static_cast<u32>(tonemap_e::AGX) == TAU_TONEMAP_AGX);
        static_assert(static_cast<u32>(tonemap_e::PBR_NEUTRAL) == TAU_TONEMAP_PBR_NEUTRAL);

        struct final_t
        {
            graph::image_h hdr;
            graph::image_h bloom;
            graph::image_h display;
            gpu::FinalPassParams params;
            u32 view_hash;
        };

        struct output_t
        {
            graph::image_h display;
            gpu::OutputPassParams params;
            u32 view_hash;
        };

        // switches: the LUTs, the bloom
        pipelines::family_h g_final;
        pipelines::pipeline_h g_output;

        using m3 = f64[3][3];

        void mul(const m3& a, const m3& b, m3& out)
        {
            for (i32 r = 0; r < 3; r++)
            {
                for (i32 c = 0; c < 3; c++) { out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]; }
            }
        }

        void mul(const m3& a, const f64 v[3], f64 out[3])
        {
            for (i32 r = 0; r < 3; r++) { out[r] = a[r][0] * v[0] + a[r][1] * v[1] + a[r][2] * v[2]; }
        }

        // the Planckian locus in CIE 1960 uv (Krystek 1985, 1000-15000 K)
        void planck_uv(f64 t, f64& u, f64& v)
        {
            u = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t) /
                (1.0 + 8.42420235e-4 * t + 7.08145163e-7 * t * t);
            v = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t) /
                (1.0 - 2.89741816e-5 * t + 1.61456053e-7 * t * t);
        }

        // the white at t with the tint across the locus (+: green, which the adaptation takes out), XYZ at Y = 1
        void white_xyz(f64 t, f64 tint, f64 out[3])
        {
            f64 u, v, u1, v1;
            planck_uv(t, u, v);
            planck_uv(t + 1.0, u1, v1);
            const f64 du = u1 - u;
            const f64 dv = v1 - v;
            const f64 len = std::sqrt(du * du + dv * dv);
            u += dv / len * tint * TINT_UV;
            v += -du / len * tint * TINT_UV;
            const f64 d = 2.0 * u - 8.0 * v + 4.0;
            const f64 x = 3.0 * u / d;
            const f64 y = 2.0 * v / d;
            out[0] = x / y;
            out[1] = 1.0;
            out[2] = (1.0 - x - y) / y;
        }

        // linear sRGB: the white at (kelvin, tint) adapted (CAT02, von Kries in its LMS) to 6500 K's
        mat3x4 white_balance(f32 kelvin, f32 tint)
        {
            static constexpr m3 XYZ_FROM_SRGB = {
                {0.4124564, 0.3575761, 0.1804375},
                {0.2126729, 0.7151522, 0.0721750},
                {0.0193339, 0.1191920, 0.9503041}
            };
            static constexpr m3 SRGB_FROM_XYZ = {
                {3.2404542,  -1.5371385, -0.4985314},
                {-0.9692660, 1.8760108,  0.0415560 },
                {0.0556434,  -0.2040259, 1.0572252 }
            };
            static constexpr m3 CAT02 = {
                {0.7328,  0.4296, -0.1624},
                {-0.7036, 1.6975, 0.0061 },
                {0.0030,  0.0136, 0.9834 }
            };
            static constexpr m3 CAT02_INV = {
                {1.0961238208355142,    -0.27886900021828726, 0.18274517938277304},
                {0.45436904197535916,   0.4735331543074117,   0.07209780371722913},
                {-0.009627608738429355, -0.00569803121611342, 1.0153256399545427 }
            };

            f64 src[3], dst[3], src_lms[3], dst_lms[3];
            white_xyz(std::clamp(static_cast<f64>(kelvin), 1000.0, 15000.0), static_cast<f64>(tint), src);
            white_xyz(NEUTRAL_KELVIN, 0.0, dst);
            mul(CAT02, src, src_lms);
            mul(CAT02, dst, dst_lms);

            m3 scale = {};
            for (i32 i = 0; i < 3; i++) { scale[i][i] = dst_lms[i] / src_lms[i]; }
            m3 a, b, c;
            mul(scale, CAT02, a);
            mul(a, XYZ_FROM_SRGB, b);
            mul(CAT02_INV, b, c);
            mul(SRGB_FROM_XYZ, c, a);

            mat3x4 out;
            for (i32 r = 0; r < 3; r++)
            {
                out.rows[r] = {static_cast<f32>(a[r][0]), static_cast<f32>(a[r][1]), static_cast<f32>(a[r][2]), 0.0f};
            }
            return out;
        }

        void set_luts(gpu::FinalPassParams& out, u32 view_hash)
        {
            const profile_blend::lut_mix_t& mix = profile_blend::lut_mix(view_hash);
            for (u32 i = 0; i < 2; i++)
            {
                const lut_t* lut = mix.amount[i] > 0.0f ? assets::get(mix.lut[i]) : nullptr;
                // still loading: that share ungraded
                if (!lut || !lut->image.valid()) { continue; }
                out.lut[i] = lut->image.id();
                out.lut_amount[i] = mix.amount[i];
                out.lut_size[i] = static_cast<f32>(lut->size);
                out.flags |= TAU_FINAL_LUT;
            }
        }

        gpu::FinalPassParams params_of(const view_profile_t& p, u32 view_hash, bool raw)
        {
            gpu::FinalPassParams out = {};
            out.tonemap = static_cast<u32>(p.tonemap);
            if (raw)
            {
                out.flags = TAU_FINAL_RAW;
                return out;
            }
            const view_grade_t& g = p.grade;
            const bool neutral_balance = g.white_balance == static_cast<f32>(NEUTRAL_KELVIN) && g.tint == 0.0f;
            const bool neutral_lgg =
                g.lift == vec3() && g.gamma == vec3(1.0f, 1.0f, 1.0f) && g.gain == vec3(1.0f, 1.0f, 1.0f);
            out.flags = (neutral_balance ? 0u : TAU_FINAL_WHITE_BALANCE) |
                        (g.contrast == 1.0f ? 0u : TAU_FINAL_CONTRAST) |
                        (g.saturation == 1.0f ? 0u : TAU_FINAL_SATURATION) | (neutral_lgg ? 0u : TAU_FINAL_LGG) |
                        (p.vignette.strength > 0.0f ? TAU_FINAL_VIGNETTE : 0u);
            if (!neutral_balance) { out.white_balance = white_balance(g.white_balance, g.tint); }
            out.contrast = std::max(g.contrast, 1e-3f);
            out.saturation = std::max(g.saturation, 0.0f);
            out.lift = vec4(g.lift, 0.0f);
            out.inv_gamma = vec4(1.0f / std::max(g.gamma.x, 1e-3f), 1.0f / std::max(g.gamma.y, 1e-3f),
                                 1.0f / std::max(g.gamma.z, 1e-3f), 0.0f);
            out.gain = vec4(g.gain, 0.0f);
            out.vignette = p.vignette.strength;
            out.vignette_radius = p.vignette.radius;
            set_luts(out, view_hash);
            return out;
        }

        void record_final(const graph::record_ctx_t& rc, const void* data)
        {
            const final_t& f = *static_cast<const final_t*>(data);
            gpu::FinalPassParams p = f.params;
            p.hdr = graph::sampled_id(*rc.graph, f.hdr);
            p.display = graph::storage_id(*rc.graph, f.display);
            const bool bloom = f.bloom.valid();
            if (bloom) { p.bloom = graph::sampled_id(*rc.graph, f.bloom); }
            const pipelines::pipeline_h pipeline =
                pipelines::kernel(g_final, ((p.flags & TAU_FINAL_LUT) != 0u ? 1u : 0u) | (bloom ? 2u : 0u));
            if (!pipelines::bind(rc, pipeline, frame::view_globals_offset(f.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(*rc.graph, f.display);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        void record_output(const graph::record_ctx_t& rc, const void* data)
        {
            const output_t& o = *static_cast<const output_t*>(data);
            gpu::OutputPassParams p = o.params;
            p.display = graph::sampled_id(*rc.graph, o.display);
            if (!pipelines::bind(rc, g_output, frame::view_globals_offset(o.view_hash))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDraw(rc.cmd, 3, 1, 0, 0);
        }
    } // namespace

    void init()
    {
        g_final = pipelines::find_family(SHADER_PATH, "cs_final_pass", {"lut", "bloom"});
        g_output = pipelines::find(SHADER_PATH, "fs_output");
    }

    void shutdown()
    {
        g_final = {};
        g_output = {};
    }

    graph::image_h build_final(graph::graph_t& g, graph::image_h hdr, const bloom::result_t& bloom,
                               const view_profile_t& profile, u32 view_hash, bool raw)
    {
        if (!hdr.valid()) { return {}; }
        const VkExtent2D extent = graph::extent(g, hdr);
        const graph::image_h display = graph::create_image(
            g, "DisplayImage", {.format = DISPLAY_FORMAT, .width = extent.width, .height = extent.height});

        gpu::FinalPassParams params = params_of(profile, view_hash, raw);
        if (bloom.image.valid())
        {
            const VkExtent2D image = graph::extent(g, bloom.image);
            params.bloom_strength = std::clamp(profile.bloom.strength, 0.0f, 1.0f);
            params.bloom_scale = {1.0f / static_cast<f32>(image.width * bloom::TEXEL),
                                  1.0f / static_cast<f32>(image.height * bloom::TEXEL)};
            params.bloom_max = {(static_cast<f32>(bloom.size.width) - 0.5f) / static_cast<f32>(image.width),
                                (static_cast<f32>(bloom.size.height) - 0.5f) / static_cast<f32>(image.height)};
        }
        const graph::pass_h pass =
            graph::add_pass(g, "FinalPass", &record_final, final_t{hdr, bloom.image, display, params, view_hash});
        graph::use(g, pass, hdr, graph::access_e::SAMPLED);
        if (bloom.image.valid()) { graph::use(g, pass, bloom.image, graph::access_e::SAMPLED); }
        graph::use(g, pass, display, graph::access_e::STORAGE_WRITE);
        return display;
    }

    void build_output(graph::graph_t& g, graph::image_h display, graph::image_h output, const view_profile_t& profile,
                      u32 view_hash, bool raw)
    {
        if (!display.valid() || !output.valid()) { return; }
        gpu::OutputPassParams op = {};
        op.flags = raw ? 0u : TAU_OUTPUT_DITHER | (profile.grain > 0.0f ? TAU_OUTPUT_GRAIN : 0u);
        op.grain = profile.grain;
        const graph::pass_h pass = graph::add_pass(g, "Output", &record_output, output_t{display, op, view_hash});
        graph::use(g, pass, display, graph::access_e::SAMPLED);
        graph::use(g, pass, output, graph::access_e::COLOR_WRITE, graph::load_e::DONT_CARE);
    }
} // namespace tau::renderer::final_pass
