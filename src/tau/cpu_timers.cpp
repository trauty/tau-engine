#include "cpu_timers.h"

#include "tau/containers/name_table.h"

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
        constexpr size_t STAGES = static_cast<size_t>(stage_e::NONE);
        // the stages, then frame and untimed
        constexpr size_t ROWS = STAGES + 2;
        constexpr size_t FRAME_ROW = STAGES;
        constexpr size_t UNTIMED_ROW = STAGES + 1;

        constexpr const char* NAMES[] = {
            "wait",       "events",      "assets",      "fixed",         "ui",           "systems", "transforms",
            "scene_sync", "render_prep", "graph_build", "graph_compile", "graph_record", "submit",  "post_render",
            "frame",      "untimed",
        };
        static_assert(std::size(NAMES) == ROWS);

        std::array<u64, STAGES> g_frame_ns = {};
        std::array<u64, ROWS> g_sum_ns = {};
        std::array<u64, ROWS> g_max_ns = {};
        u32 g_frames = 0;
        bool g_accumulating = false;

        stage_e g_stage = stage_e::NONE;
        u64 g_stage_start = 0;
        u64 g_frame_start = 0;
        u64 g_frame_index = 0;

        struct history_t
        {
            frame_t frame;
            std::vector<system_time_t> systems;
        };
        std::array<history_t, HISTORY> g_ring;
        u32 g_ring_next = 0;
        u32 g_ring_size = 0;

        name_table_t g_names;
        // this frame's systems so far
        std::vector<system_time_t> g_systems;
        std::vector<u64> g_system_ns;

        f32 to_ms(u64 ns) { return static_cast<f32>(static_cast<f64>(ns) * 1e-6); }

        void record_frame(u64 frame_ns, u64 untimed_ns)
        {
            history_t& h = g_ring[g_ring_next];
            g_ring_next = (g_ring_next + 1) % HISTORY;
            g_ring_size = std::min(g_ring_size + 1, HISTORY);
            h.frame.index = g_frame_index;
            h.frame.ms = to_ms(frame_ns);
            for (size_t i = 0; i < STAGES; i++) { h.frame.stages[i] = to_ms(g_frame_ns[i]); }
            h.frame.untimed_ms = to_ms(untimed_ns);
            for (size_t i = 0; i < g_systems.size(); i++) { g_systems[i].ms = to_ms(g_system_ns[i]); }
            h.systems.assign(g_systems.begin(), g_systems.end());
            g_systems.clear();
            g_system_ns.clear();
        }

        void add(size_t row, u64 ns)
        {
            g_sum_ns[row] += ns;
            g_max_ns[row] = std::max(g_max_ns[row], ns);
        }

        stage_e switch_to(stage_e stage, u64 now)
        {
            if (g_stage != stage_e::NONE) { g_frame_ns[static_cast<size_t>(g_stage)] += now - g_stage_start; }
            const stage_e prev = g_stage;
            g_stage = stage;
            g_stage_start = now;
            return prev;
        }

#ifdef TAU_ENABLE_PROFILING
        // one zone per nesting level: set() replaces the innermost, a scope opens one inside it; a closed level holds
        // an inactive context (its end is a no-op)
        constexpr size_t MAX_DEPTH = 8;
        constexpr auto ZONES = []
        {
            std::array<___tracy_source_location_data, STAGES> zones = {};
            for (size_t i = 0; i < STAGES; i++) { zones[i] = {NAMES[i], "cpu_timers", __FILE__, __LINE__, 0}; }
            return zones;
        }();
        std::array<TracyCZoneCtx, MAX_DEPTH> g_zones = {};
        size_t g_depth = 0;

        void zone_begin(stage_e stage)
        {
            if (stage == stage_e::NONE || g_depth >= MAX_DEPTH) { return; }
            g_zones[g_depth] = ___tracy_emit_zone_begin(&ZONES[static_cast<size_t>(stage)], 1);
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
        const u64 now = now_ns();
        switch_to(stage_e::NONE, now);
        // the loop top runs outside every scope
        zone_switch(stage_e::NONE);
        if (g_frame_start != 0)
        {
            const u64 frame = now - g_frame_start;
            u64 staged = 0;
            for (size_t i = 0; i < STAGES; i++) { staged += g_frame_ns[i]; }
            const u64 untimed = frame > staged ? frame - staged : 0;
            record_frame(frame, untimed);
            if (g_accumulating)
            {
                for (size_t i = 0; i < STAGES; i++) { add(i, g_frame_ns[i]); }
                add(FRAME_ROW, frame);
                add(UNTIMED_ROW, untimed);
                g_frames++;
            }
        }
        g_frame_ns = {};
        g_frame_start = now;
        g_frame_index++;
    }

    u64 now_ns()
    {
        return static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count());
    }

    void add_system(const char* system, u8 stage, u64 ns)
    {
        const u32 id = g_names.intern(system ? system : "");
        for (size_t i = 0; i < g_systems.size(); i++)
        {
            system_time_t& s = g_systems[i];
            if (s.name != id || s.stage != stage) { continue; }
            s.runs++;
            g_system_ns[i] += ns;
            return;
        }
        g_systems.push_back({.name = id, .stage = stage, .runs = 1});
        g_system_ns.push_back(ns);
    }

    const char* stage_name(stage_e stage) { return stage < stage_e::NONE ? NAMES[static_cast<size_t>(stage)] : ""; }

    u64 frame_index() { return g_frame_index; }

    u32 history_size() { return g_ring_size; }

    frame_t history(u32 back)
    {
        if (back >= g_ring_size) { return {}; }
        const history_t& h = g_ring[(g_ring_next + HISTORY - 1 - back) % HISTORY];
        frame_t f = h.frame;
        f.systems = h.systems;
        return f;
    }

    const char* name(u32 id) { return g_names.get(id); }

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

    u32 frames() { return g_frames; }

    std::vector<result_t> results()
    {
        std::vector<result_t> out;
        if (g_frames == 0) { return out; }

        const auto row = [](size_t i)
        {
            return result_t{
                .name = NAMES[i],
                .mean_ms = static_cast<f64>(g_sum_ns[i]) * 1e-6 / g_frames,
                .max_ms = static_cast<f64>(g_max_ns[i]) * 1e-6,
            };
        };
        out.push_back(row(FRAME_ROW));
        for (size_t i = 0; i < STAGES; i++) { out.push_back(row(i)); }
        out.push_back(row(UNTIMED_ROW));
        return out;
    }
} // namespace tau::cpu_timers
