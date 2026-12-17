#include "noise.h"

#include "tau/log.h"
#include "tau/render/frame.h"
#include "tau/render/measure.h"
#include "tau/rhi/readback.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <deque>
#include <vector>

namespace tau::runner::noise
{
    namespace
    {
        // the display transform's exposure: 2^-1
        constexpr f32 DISPLAY_EXPOSURE = 0.5f;
        constexpr u32 BANDS = 8;

        struct pending_t
        {
            u32 frame = 0;
            renderer::readback_ticket_t color = renderer::READBACK_NONE;
            renderer::readback_ticket_t gi = renderer::READBACK_NONE;
            f32 n_max = 0.0f;
            std::vector<u8> color_texels;
        };

        struct read_pass_t
        {
            renderer::graph::image_h color;
            renderer::graph::image_h gi;
        };

        config_t cfg;
        std::vector<f32> half_table;

        bool read_this_frame = false;
        u32 this_frame = 0;
        renderer::readback_ticket_t color_ticket = renderer::READBACK_NONE;
        renderer::readback_ticket_t gi_ticket = renderer::READBACK_NONE;
        VkExtent2D extent = {};
        std::deque<pending_t> pending;
        bool done = false;
        bool failed = false;

        // per pixel: sum l, sum l^2, sum of the second temporal difference squared
        std::vector<f64> sums;
        std::vector<f32> prev1, prev2, luma;
        f64 hist_n = 0.0, hist_short = 0.0, hist_px = 0.0, hist_bad = 0.0;
        f64 band_hist_n[BANDS] = {}, band_hist_px[BANDS] = {};
        f32 n_max_last = 0.0f;

        f32 from_half(u16 h) { return half_table[h]; }

        f32 half_bits_to_float(u32 h)
        {
            const u32 sign = (h & 0x8000u) << 16;
            const u32 exp = (h >> 10) & 0x1Fu;
            const u32 mant = h & 0x3FFu;
            if (exp == 0)
            {
                const f32 v = std::ldexp(static_cast<f32>(mant), -24);
                return sign ? -v : v;
            }
            if (exp == 31) { return std::bit_cast<f32>(sign | 0x7F800000u | (mant << 13)); }
            return std::bit_cast<f32>(sign | ((exp + 112u) << 23) | (mant << 13));
        }

        f32 aces(f32 x)
        { return std::clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f); }

        // 0..1
        f32 display_luma(const u16* rgba)
        {
            f32 c[3];
            for (u32 k = 0; k < 3; k++)
            {
                const f32 x = aces(from_half(rgba[k]) * DISPLAY_EXPOSURE);
                c[k] = x <= 0.0031308f ? x * 12.92f : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
            }
            return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
        }

        u32 band_of(u32 x, u32 w) { return x * BANDS / w; }

        void record_read(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const read_pass_t& p = *static_cast<const read_pass_t*>(data);
            const VkRect2D rect = {
                {0, 0},
                extent
            };
            color_ticket = renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, p.color),
                                                     VK_IMAGE_ASPECT_COLOR_BIT, 8, rect);
            if (p.gi.valid())
            {
                gi_ticket = renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, p.gi),
                                                      VK_IMAGE_ASPECT_COLOR_BIT, 8, rect);
            }
        }

        // the HDR before post (SceneColor, RGBA16F) and the GI history (count in alpha) on a measured frame
        // the main view's
        void build_read_pass(renderer::graph::graph_t& g, const renderer::frame::world_targets_t&,
                             const renderer::frame::view_targets_t& t, ecs::registry_t&)
        {
            if (!t.main || !read_this_frame || !t.scene_color.valid()) { return; }
            extent = t.view.extent;
            const bool measured = this_frame < cfg.warmup + cfg.frames;
            read_pass_t p = {t.scene_color, {}};
            if (measured && t.gi_screen.gi.valid())
            {
                const VkExtent2D e = renderer::graph::extent(g, t.gi_screen.gi);
                if (e.width == extent.width && e.height == extent.height) { p.gi = t.gi_screen.gi; }
            }
            renderer::reserve_readback(u64(extent.width) * extent.height * 8 * 2 + 64);
            const renderer::graph::pass_h pass =
                renderer::graph::add_pass(g, "RunnerNoiseRead", &record_read, p, renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, p.color, renderer::graph::access_e::TRANSFER_SRC);
            if (p.gi.valid()) { renderer::graph::use(g, pass, p.gi, renderer::graph::access_e::TRANSFER_SRC); }
        }

        void allocate(size_t px)
        {
            sums.assign(px * 3, 0.0);
            prev1.assign(px, 0.0f);
            prev2.assign(px, 0.0f);
        }

        void print_results()
        {
            const u32 w = extent.width, h = extent.height;
            const size_t px = size_t(w) * h;
            const f64 n = cfg.frames, nc = std::max(1.0, n - 2.0);
            std::vector<f32> sd(px), crawl(px);
            f64 mean_sd = 0.0, mean_cr = 0.0, mean_l = 0.0;
            size_t above2 = 0;
            for (size_t i = 0; i < px; i++)
            {
                const f64 m = sums[i * 3] / n;
                const f64 v = sums[i * 3 + 1] / n - m * m;
                sd[i] = static_cast<f32>(std::sqrt(v > 0.0 ? v : 0.0));
                // var(f1 - (f0 + f2) / 2) = 1.5 var(f)
                crawl[i] = static_cast<f32>(std::sqrt(sums[i * 3 + 2] / nc / 1.5));
                mean_sd += sd[i];
                mean_cr += crawl[i];
                mean_l += m;
                above2 += sd[i] > 2.0f ? 1 : 0;
            }
            std::sort(sd.begin(), sd.end());
            std::sort(crawl.begin(), crawl.end());
            const f64 fpx = static_cast<f64>(px);
            std::printf("stability: %ux%u, %u frames after %u warm-up, mean luma %.2f/255\n", w, h, cfg.frames,
                        cfg.warmup, mean_l / fpx);
            std::printf("stability: temporal sd (display, /255) mean %.3f  p50 %.3f  p95 %.3f  p99 %.3f  >2: %.2f%%\n",
                        mean_sd / fpx, sd[px / 2], sd[px * 95 / 100], sd[px * 99 / 100],
                        100.0 * static_cast<f64>(above2) / fpx);
            std::printf("stability: crawl (2nd temporal diff, /255) mean %.3f  p50 %.3f  p95 %.3f  p99 %.3f\n",
                        mean_cr / fpx, crawl[px / 2], crawl[px * 95 / 100], crawl[px * 99 / 100]);
            if (hist_px > 0.0)
            {
                std::printf("stability: GI history n mean %.1f (n_max %.0f), %.1f%% of pixels below n_max/2\n",
                            hist_n / hist_px, n_max_last, 100.0 * hist_short / hist_px);
                std::printf("stability: GI history n by screen eighth (left -> right):");
                for (u32 b = 0; b < BANDS; b++)
                {
                    std::printf(" %.1f", band_hist_n[b] / std::max(band_hist_px[b], 1.0));
                }
                std::printf("\n");
            }
            std::printf("stability: GI history NaN/inf/negative pixel-frames: %.0f\n", hist_bad);
            std::fflush(stdout);
        }

        void measure(u32 k, const pending_t& p, const std::vector<u8>& gi)
        {
            const u32 w = extent.width, h = extent.height;
            const size_t px = size_t(w) * h;
            if (k == 0) { allocate(px); }

            if (gi.size() == px * 8)
            {
                const u16* g16 = reinterpret_cast<const u16*>(gi.data());
                n_max_last = p.n_max;
                for (size_t i = 0; i < px; i++)
                {
                    const f32 n = from_half(g16[i * 4 + 3]);
                    const f32 g = from_half(g16[i * 4]) + from_half(g16[i * 4 + 1]) + from_half(g16[i * 4 + 2]);
                    hist_bad += !(g == g) || g > 1e30f || g < 0.0f ? 1.0 : 0.0;
                    // 0: the sky
                    if (n > 0.0f)
                    {
                        hist_n += n;
                        hist_short += n < 0.5f * p.n_max ? 1.0 : 0.0;
                        hist_px += 1.0;
                        const u32 b = band_of(static_cast<u32>(i % w), w);
                        band_hist_n[b] += n;
                        band_hist_px[b] += 1.0;
                    }
                }
            }

            for (size_t i = 0; i < px; i++)
            {
                const f32 l = luma[i];
                sums[i * 3] += l;
                sums[i * 3 + 1] += static_cast<f64>(l) * l;
                if (k >= 2)
                {
                    const f64 d = static_cast<f64>(prev1[i]) - 0.5 * (static_cast<f64>(l) + prev2[i]);
                    sums[i * 3 + 2] += d * d;
                }
                prev2[i] = prev1[i];
                prev1[i] = l;
            }
            if (k + 1 < cfg.frames) { return; }
            print_results();
            done = true;
        }

        void process(const pending_t& p, const std::vector<u8>& gi)
        {
            const size_t px = size_t(extent.width) * extent.height;
            if (p.color_texels.size() != px * 8)
            {
                TAU_LOG_ERROR("RUNNER", "--stability: the readback is not the render size");
                failed = true;
                return;
            }
            const u16* c16 = reinterpret_cast<const u16*>(p.color_texels.data());
            luma.resize(px);
            for (size_t i = 0; i < px; i++) { luma[i] = display_luma(c16 + i * 4) * 255.0f; }
            measure(p.frame - cfg.warmup, p, gi);
        }
    } // namespace

    bool start(const config_t& config)
    {
        cfg = config;
        half_table.resize(65536);
        for (u32 h = 0; h < 65536; h++) { half_table[h] = half_bits_to_float(h); }
        renderer::frame::register_producer("RunnerNoiseRead", renderer::FEATURE_ORDER_AFTER_POST - 3, &build_read_pass);
        return true;
    }

    u32 length() { return cfg.warmup + cfg.frames; }

    void before_frame(u32 frame)
    {
        this_frame = frame;
        read_this_frame = frame >= cfg.warmup && frame < cfg.warmup + cfg.frames;
        color_ticket = renderer::READBACK_NONE;
        gi_ticket = renderer::READBACK_NONE;
    }

    bool after_frame(bool& ok)
    {
        if (read_this_frame)
        {
            read_this_frame = false;
            if (color_ticket == renderer::READBACK_NONE)
            {
                TAU_LOG_ERROR("RUNNER", "--stability: no SceneColor readback on frame {}", this_frame);
                failed = true;
            }
            else
            {
                pending.push_back({this_frame, color_ticket, gi_ticket, renderer::measure::gi_history_frames(), {}});
            }
        }
        std::vector<u8> gi;
        while (!failed && !pending.empty())
        {
            pending_t& p = pending.front();
            if (p.color_texels.empty() && !renderer::fetch_readback(p.color, p.color_texels)) { break; }
            gi.clear();
            if (p.gi != renderer::READBACK_NONE && !renderer::fetch_readback(p.gi, gi)) { break; }
            process(p, gi);
            pending.pop_front();
        }
        if (failed)
        {
            ok = false;
            done = true;
        }
        return done;
    }
} // namespace tau::runner::noise
