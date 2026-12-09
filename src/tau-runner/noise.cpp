#include "noise.h"

#include "tau/hash.h"
#include "tau/log.h"
#include "tau/render/frame.h"
#include "tau/render/measure.h"
#include "tau/rhi/readback.h"
#include "tau/rhi/renderer_constants.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <vector>

namespace tau::runner::noise
{
    namespace
    {
        // the display transform's exposure: 2^-1
        constexpr f32 DISPLAY_EXPOSURE = 0.5f;
        // the high-pass: d minus its 49 px box mean
        constexpr i32 HIGHPASS_RADIUS = 24;
        constexpr u32_t BANDS = 8;

        struct pending_t
        {
            u32_t frame = 0;
            renderer::readback_ticket_t color = renderer::READBACK_NONE;
            renderer::readback_ticket_t gi = renderer::READBACK_NONE;
            f32 n_max = 0.0f;
            std::vector<u8_t> color_texels;
        };

        struct read_pass_t
        {
            renderer::graph::image_h color;
            renderer::graph::image_h gi;
        };

        config_t cfg;
        std::ofstream dump_file;
        std::ifstream ref_file;
        std::vector<f32> half_table;

        bool read_this_frame = false;
        u32_t this_frame = 0;
        renderer::readback_ticket_t color_ticket = renderer::READBACK_NONE;
        renderer::readback_ticket_t gi_ticket = renderer::READBACK_NONE;
        VkExtent2D extent = {};
        std::deque<pending_t> pending;
        bool done = false;
        bool failed = false;

        // per pixel: sum l, sum l^2, sum of the second temporal difference squared
        std::vector<f64> sums;
        std::vector<f32> prev1, prev2, luma, moving;
        std::vector<u16_t> row, ref_row;
        // per pixel: sum d, sum high-passed d; d of this frame; the summed-area table
        std::vector<f64> noise_mean, noise_local_mean, diff, sat;
        f64 noise_sq = 0.0, noise_local_sq = 0.0, noise_n = 0.0;
        f64 band_noise_sq[BANDS] = {}, band_px[BANDS] = {};
        f64 hist_n = 0.0, hist_short = 0.0, hist_px = 0.0, hist_bad = 0.0;
        f64 band_hist_n[BANDS] = {}, band_hist_px[BANDS] = {};
        f32 n_max_last = 0.0f;

        u32_t hold() { return std::max(cfg.warmup, 1u); }
        u32_t still_frame() { return cfg.warmup + cfg.frames + hold() - 1; }

        f32 from_half(u16_t h) { return half_table[h]; }

        f32 half_bits_to_float(u32_t h)
        {
            const u32_t sign = (h & 0x8000u) << 16;
            const u32_t exp = (h >> 10) & 0x1Fu;
            const u32_t mant = h & 0x3FFu;
            if (exp == 0)
            {
                const f32 v = std::ldexp(static_cast<f32>(mant), -24);
                return sign ? -v : v;
            }
            if (exp == 31) { return std::bit_cast<f32>(sign | 0x7F800000u | (mant << 13)); }
            return std::bit_cast<f32>(sign | ((exp + 112u) << 23) | (mant << 13));
        }

        // round to nearest even
        u16_t to_half(f32 f)
        {
            const u32_t x = std::bit_cast<u32_t>(f);
            const u32_t sign = (x >> 16) & 0x8000u;
            const u32_t a = x & 0x7FFFFFFFu;
            if (a >= 0x47800000u) { return static_cast<u16_t>(sign | (a > 0x7F800000u ? 0x7E00u : 0x7C00u)); }
            // below the smallest normal: a subnormal (exact in f32 times 2^24)
            if (a < 0x38800000u)
            {
                return static_cast<u16_t>(sign |
                                          static_cast<u32_t>(std::nearbyint(std::bit_cast<f32>(a) * 16777216.0f)));
            }
            u32_t h = (a >> 13) - (112u << 10);
            const u32_t rest = a & 0x1FFFu;
            if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) { h++; }
            return static_cast<u16_t>(sign | h);
        }

        f32 aces(f32 x)
        { return std::clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f); }

        // 0..1
        f32 display_luma(const u16_t* rgba)
        {
            f32 c[3];
            for (u32_t k = 0; k < 3; k++)
            {
                const f32 x = aces(from_half(rgba[k]) * DISPLAY_EXPOSURE);
                c[k] = x <= 0.0031308f ? x * 12.92f : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
            }
            return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
        }

        u32_t band_of(u32_t x, u32_t w) { return x * BANDS / w; }

        // d minus its box mean (a summed-area table, the box clipped at the borders): into acc (optional), its squares
        // into sq and per vertical eighth into band_sq (optional)
        void box_highpass(const std::vector<f64>& d, u32_t w, u32_t h, f64* acc, f64& sq, f64* band_sq)
        {
            const std::size_t stride = std::size_t(w) + 1;
            sat.assign(stride * (h + 1), 0.0);
            for (u32_t y = 0; y < h; y++)
            {
                f64 row_sum = 0.0;
                for (u32_t x = 0; x < w; x++)
                {
                    row_sum += d[std::size_t(y) * w + x];
                    sat[(y + 1) * stride + x + 1] = sat[y * stride + x + 1] + row_sum;
                }
            }
            const i32 iw = static_cast<i32>(w), ih = static_cast<i32>(h);
            for (i32 y = 0; y < ih; y++)
            {
                const i32 y0 = std::max(y - HIGHPASS_RADIUS, 0), y1 = std::min(y + HIGHPASS_RADIUS + 1, ih);
                for (i32 x = 0; x < iw; x++)
                {
                    const i32 x0 = std::max(x - HIGHPASS_RADIUS, 0), x1 = std::min(x + HIGHPASS_RADIUS + 1, iw);
                    const f64 s =
                        sat[y1 * stride + x1] - sat[y0 * stride + x1] - sat[y1 * stride + x0] + sat[y0 * stride + x0];
                    const std::size_t i = std::size_t(y) * w + x;
                    const f64 v = d[i] - s / static_cast<f64>((x1 - x0) * (y1 - y0));
                    if (acc) { acc[i] += v; }
                    sq += v * v;
                    if (band_sq) { band_sq[band_of(static_cast<u32_t>(x), w)] += v * v; }
                }
            }
        }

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
            renderer::reserve_readback(u64_t(extent.width) * extent.height * 8 * 2 + 64);
            const renderer::graph::pass_h pass =
                renderer::graph::add_pass(g, "RunnerNoiseRead", &record_read, p, renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, p.color, renderer::graph::access_e::TRANSFER_SRC);
            if (p.gi.valid()) { renderer::graph::use(g, pass, p.gi, renderer::graph::access_e::TRANSFER_SRC); }
        }

        void allocate(std::size_t px)
        {
            sums.assign(px * 3, 0.0);
            prev1.assign(px, 0.0f);
            prev2.assign(px, 0.0f);
            row.assign(px, 0);
            if (ref_file.is_open())
            {
                ref_row.assign(px, 0);
                noise_mean.assign(px, 0.0);
                noise_local_mean.assign(px, 0.0);
                diff.assign(px, 0.0);
            }
        }

        void print_results()
        {
            const u32_t w = extent.width, h = extent.height;
            const std::size_t px = std::size_t(w) * h;
            const f64 n = cfg.frames, nc = std::max(1.0, n - 2.0);
            std::vector<f32> sd(px), crawl(px);
            f64 mean_sd = 0.0, mean_cr = 0.0, mean_l = 0.0;
            std::size_t above2 = 0;
            for (std::size_t i = 0; i < px; i++)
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
            if (noise_n > 0.0)
            {
                // the part that persists over the capture (the per-pixel mean difference) and the rest
                const f64 frames = noise_n / fpx;
                f64 persist = 0.0, local_p = 0.0;
                for (std::size_t i = 0; i < px; i++)
                {
                    const f32 m = static_cast<f32>(noise_mean[i] / frames);
                    persist += static_cast<f64>(m) * m;
                    const f64 ml = noise_local_mean[i] / frames;
                    local_p += ml * ml;
                }
                persist /= fpx;
                local_p /= fpx;
                const f64 total = noise_sq / noise_n;
                const f64 local = noise_local_sq / noise_n;
                std::printf("stability: noise vs --noise-ref run (rms diff / sqrt 2, /255) %.3f  = persistent %.3f + "
                            "varying %.3f\n",
                            std::sqrt(total / 2.0), std::sqrt(persist / 2.0),
                            std::sqrt(std::max(total - persist, 0.0) / 2.0));
                std::printf("stability: local noise (49px high-pass) %.3f  = persistent %.3f + varying %.3f\n",
                            std::sqrt(local / 2.0), std::sqrt(local_p / 2.0),
                            std::sqrt(std::max(local - local_p, 0.0) / 2.0));
                std::printf("stability: local noise by screen eighth (left -> right):");
                for (u32_t b = 0; b < BANDS; b++)
                {
                    std::printf(" %.3f", std::sqrt(band_noise_sq[b] / std::max(band_px[b], 1.0) / 2.0));
                }
                std::printf("\n");
            }
            if (hist_px > 0.0)
            {
                std::printf("stability: GI history n mean %.1f (n_max %.0f), %.1f%% of pixels below n_max/2\n",
                            hist_n / hist_px, n_max_last, 100.0 * hist_short / hist_px);
                std::printf("stability: GI history n by screen eighth (left -> right):");
                for (u32_t b = 0; b < BANDS; b++)
                {
                    std::printf(" %.1f", band_hist_n[b] / std::max(band_hist_px[b], 1.0));
                }
                std::printf("\n");
            }
            std::printf("stability: GI history NaN/inf/negative pixel-frames: %.0f\n", hist_bad);
            std::fflush(stdout);
        }

        void measure(u32_t k, const pending_t& p, const std::vector<u8_t>& gi)
        {
            const u32_t w = extent.width, h = extent.height;
            const std::size_t px = std::size_t(w) * h;
            if (k == 0) { allocate(px); }

            if (gi.size() == px * 8)
            {
                const u16_t* g16 = reinterpret_cast<const u16_t*>(gi.data());
                n_max_last = p.n_max;
                for (std::size_t i = 0; i < px; i++)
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
                        const u32_t b = band_of(static_cast<u32_t>(i % w), w);
                        band_hist_n[b] += n;
                        band_hist_px[b] += 1.0;
                    }
                }
            }

            for (std::size_t i = 0; i < px; i++)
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
                row[i] = to_half(l);
            }
            // same camera path, another seed: the difference is noise only, motion and texture cancel
            if (dump_file.is_open() &&
                !dump_file.write(reinterpret_cast<const char*>(row.data()), std::streamsize(px * sizeof(u16_t))))
            {
                TAU_LOG_ERROR("RUNNER", "--noise-dump: write failed");
                failed = true;
            }
            if (ref_file.is_open() &&
                ref_file.read(reinterpret_cast<char*>(ref_row.data()), std::streamsize(px * sizeof(u16_t))))
            {
                for (std::size_t i = 0; i < px; i++)
                {
                    const f64 d = static_cast<f64>(from_half(row[i])) - from_half(ref_row[i]);
                    noise_sq += d * d;
                    noise_mean[i] += d;
                    diff[i] = d;
                }
                // the local part: the slow global drift of the GI level removed, crawl-sized structure kept
                box_highpass(diff, w, h, noise_local_mean.data(), noise_local_sq, band_noise_sq);
                noise_n += static_cast<f64>(px);
                for (u32_t b = 0; b < BANDS; b++)
                {
                    // the eighth's columns x the rows
                    const u32_t x0 = (b * w + BANDS - 1) / BANDS, x1 = ((b + 1) * w + BANDS - 1) / BANDS;
                    band_px[b] += static_cast<f64>(x1 - x0) * h;
                }
            }

            if (k + 1 < cfg.frames) { return; }
            print_results();
            if (cfg.turn_ref) { moving = luma; }
            else
            {
                done = true;
            }
        }

        // the last moving frame against the still pose, high-passed like the local noise
        void turn_ref_finish()
        {
            const u32_t w = extent.width, h = extent.height;
            const std::size_t px = std::size_t(w) * h;
            if (moving.size() != px)
            {
                TAU_LOG_ERROR("RUNNER", "--turn-ref: no moving frame of this size");
                failed = true;
                return;
            }
            diff.assign(px, 0.0);
            for (std::size_t i = 0; i < px; i++) { diff[i] = static_cast<f64>(moving[i]) - luma[i]; }
            f64 sq = 0.0, band[BANDS] = {};
            box_highpass(diff, w, h, nullptr, sq, band);
            std::printf("turn-ref: moving vs still after %u frames, high-passed rms (/255) %.3f\n", hold(),
                        std::sqrt(sq / static_cast<f64>(px)));
            std::printf("turn-ref: by screen eighth (left -> right):");
            for (u32_t b = 0; b < BANDS; b++)
            {
                const u32_t x0 = (b * w + BANDS - 1) / BANDS, x1 = ((b + 1) * w + BANDS - 1) / BANDS;
                std::printf(" %.3f", std::sqrt(band[b] / std::max(static_cast<f64>(x1 - x0) * h, 1.0)));
            }
            std::printf("\n");
            std::fflush(stdout);
            done = true;
        }

        void process(const pending_t& p, const std::vector<u8_t>& gi)
        {
            const std::size_t px = std::size_t(extent.width) * extent.height;
            if (p.color_texels.size() != px * 8)
            {
                TAU_LOG_ERROR("RUNNER", "--stability: the readback is not the render size");
                failed = true;
                return;
            }
            const u16_t* c16 = reinterpret_cast<const u16_t*>(p.color_texels.data());
            luma.resize(px);
            for (std::size_t i = 0; i < px; i++) { luma[i] = display_luma(c16 + i * 4) * 255.0f; }
            if (p.frame < cfg.warmup + cfg.frames) { measure(p.frame - cfg.warmup, p, gi); }
            else
            {
                turn_ref_finish();
            }
        }
    } // namespace

    bool start(const config_t& config)
    {
        cfg = config;
        half_table.resize(65536);
        for (u32_t h = 0; h < 65536; h++) { half_table[h] = half_bits_to_float(h); }
        if (!cfg.dump.empty())
        {
            dump_file.open(cfg.dump, std::ios::binary | std::ios::trunc);
            if (!dump_file)
            {
                TAU_LOG_ERROR("RUNNER", "--noise-dump: cannot open {}", cfg.dump);
                return false;
            }
        }
        if (!cfg.ref.empty())
        {
            ref_file.open(cfg.ref, std::ios::binary);
            if (!ref_file)
            {
                TAU_LOG_ERROR("RUNNER", "--noise-ref: cannot open {}", cfg.ref);
                return false;
            }
        }
        renderer::frame::register_producer("RunnerNoiseRead"_h, renderer::FEATURE_ORDER_AFTER_POST - 3,
                                           &build_read_pass);
        return true;
    }

    u32_t length() { return cfg.turn_ref ? still_frame() + 1 : cfg.warmup + cfg.frames; }

    bool camera_moves(u32_t frame) { return !cfg.turn_ref || frame < cfg.warmup + cfg.frames; }

    void before_frame(u32_t frame)
    {
        this_frame = frame;
        read_this_frame =
            (frame >= cfg.warmup && frame < cfg.warmup + cfg.frames) || (cfg.turn_ref && frame == still_frame());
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
        std::vector<u8_t> gi;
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
        if (done)
        {
            if (dump_file.is_open()) { dump_file.close(); }
            if (ref_file.is_open()) { ref_file.close(); }
        }
        return done;
    }
} // namespace tau::runner::noise
