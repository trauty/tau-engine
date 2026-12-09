#include "cpu_timers.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iterator>

#ifdef TAU_ENABLE_PROFILING
    #include <tracy/TracyC.h>
#endif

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

#ifdef TAU_ENABLE_PROFILING
        // one zone per nesting level: set() replaces the innermost, a scope opens one inside it; a closed level holds
        // an inactive context (its end is a no-op)
        constexpr std::size_t MAX_DEPTH = 8;
        constexpr auto ZONES = []
        {
            std::array<___tracy_source_location_data, STAGES> zones = {};
            for (std::size_t i = 0; i < STAGES; i++) { zones[i] = {NAMES[i], "cpu_timers", __FILE__, __LINE__, 0}; }
            return zones;
        }();
        std::array<TracyCZoneCtx, MAX_DEPTH> g_zones = {};
        std::size_t g_depth = 0;

        void zone_begin(stage_e stage)
        {
            if (stage == stage_e::NONE || g_depth >= MAX_DEPTH) { return; }
            g_zones[g_depth] = ___tracy_emit_zone_begin(&ZONES[static_cast<std::size_t>(stage)], 1);
        }

        void zone_end()
        {
            if (g_depth >= MAX_DEPTH) { return; }
            ___tracy_emit_zone_end(g_zones[g_depth]);
            g_zones[g_depth] = {};
        }

        void zone_switch(stage_e stage)
        {
            zone_end();
            zone_begin(stage);
        }

        void zone_push(stage_e stage)
        {
            g_depth++;
            zone_begin(stage);
        }

        void zone_pop()
        {
            zone_end();
            g_depth--;
        }
#else
        void zone_switch(stage_e) {}
        void zone_push(stage_e) {}
        void zone_pop() {}
#endif
    } // namespace

    scope_t::scope_t(stage_e stage) : prev(switch_to(stage, now_ns())) { zone_push(stage); }

    scope_t::~scope_t()
    {
        zone_pop();
        switch_to(prev, now_ns());
    }

    void set(stage_e stage)
    {
        switch_to(stage, now_ns());
        zone_switch(stage);
    }

    void begin_frame()
    {
        const u64_t now = now_ns();
        switch_to(stage_e::NONE, now);
        // the loop top runs outside every scope
        zone_switch(stage_e::NONE);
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
