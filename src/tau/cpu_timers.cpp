#include "cpu_timers.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iterator>

namespace tau::cpu_timers
{
    namespace
    {
        constexpr std::size_t STAGES = static_cast<std::size_t>(stage_e::NONE);
        // the stages, then frame and untimed
        constexpr std::size_t ROWS = STAGES + 2;
        constexpr std::size_t FRAME_ROW = STAGES;
        constexpr std::size_t UNTIMED_ROW = STAGES + 1;

        constexpr const char* NAMES[] = {
            "wait",       "events",      "assets",      "fixed",         "ui",           "systems", "transforms",
            "scene_sync", "render_prep", "graph_build", "graph_compile", "graph_record", "submit",  "post_render",
            "frame",      "untimed",
        };
        static_assert(std::size(NAMES) == ROWS);

        std::array<u64_t, STAGES> g_frame_ns = {};
        std::array<u64_t, ROWS> g_sum_ns = {};
        std::array<u64_t, ROWS> g_max_ns = {};
        u32_t g_frames = 0;
        bool g_accumulating = false;

        stage_e g_stage = stage_e::NONE;
        u64_t g_stage_start = 0;
        u64_t g_frame_start = 0;

        u64_t now_ns()
        {
            return static_cast<u64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
        }

        void add(std::size_t row, u64_t ns)
        {
            g_sum_ns[row] += ns;
            g_max_ns[row] = std::max(g_max_ns[row], ns);
        }

        stage_e switch_to(stage_e stage, u64_t now)
        {
            if (g_stage != stage_e::NONE) { g_frame_ns[static_cast<std::size_t>(g_stage)] += now - g_stage_start; }
            const stage_e prev = g_stage;
            g_stage = stage;
            g_stage_start = now;
            return prev;
        }
    } // namespace

    scope_t::scope_t(stage_e stage) : prev(set(stage)) {}
    scope_t::~scope_t() { set(prev); }

    stage_e set(stage_e stage) { return switch_to(stage, now_ns()); }

    void begin_frame()
    {
        const u64_t now = now_ns();
        switch_to(stage_e::NONE, now);
        if (g_frame_start != 0 && g_accumulating)
        {
            const u64_t frame = now - g_frame_start;
            u64_t staged = 0;
            for (std::size_t i = 0; i < STAGES; i++)
            {
                add(i, g_frame_ns[i]);
                staged += g_frame_ns[i];
            }
            add(FRAME_ROW, frame);
            add(UNTIMED_ROW, frame > staged ? frame - staged : 0);
            g_frames++;
        }
        g_frame_ns = {};
        g_frame_start = now;
    }

    void accumulate(bool on)
    {
        if (on && !g_accumulating)
        {
            g_sum_ns = {};
            g_max_ns = {};
            g_frames = 0;
        }
        g_accumulating = on;
    }

    u32_t frames() { return g_frames; }

    std::vector<result_t> results()
    {
        std::vector<result_t> out;
        if (g_frames == 0) { return out; }

        const auto row = [](std::size_t i)
        {
            return result_t{
                .name = NAMES[i],
                .mean_ms = static_cast<f64>(g_sum_ns[i]) * 1e-6 / g_frames,
                .max_ms = static_cast<f64>(g_max_ns[i]) * 1e-6,
            };
        };
        out.push_back(row(FRAME_ROW));
        for (std::size_t i = 0; i < STAGES; i++) { out.push_back(row(i)); }
        out.push_back(row(UNTIMED_ROW));
        return out;
    }
} // namespace tau::cpu_timers
