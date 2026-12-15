#include "profiler.h"

#include "imgui.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/scene_view.h"
#include "tau-editor/settings.h"
#include "tau/cpu_timers.h"
#include "tau/game.h"
#include "tau/render/settings.h"
#include "tau/rhi/device.h"
#include "tau/rhi/gpu_timers.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tau::editor::profiler
{
    namespace
    {
        using cpu_timers::stage_e;
        namespace gpu_timers = renderer::gpu_timers;

        constexpr u32 STAGES = cpu_timers::STAGE_COUNT;
        constexpr const char* STAGE_LABELS[] = {
            "Wait",       "Events",      "Assets",      "Fixed",         "UI",           "Systems", "Transforms",
            "Scene sync", "Render prep", "Graph build", "Graph compile", "Graph record", "Submit",  "Post render",
        };
        static_assert(std::size(STAGE_LABELS) == STAGES);

        constexpr u32 SPANS_S[] = {2, 5, 10};
        constexpr f64 MAX_SPAN_MS = 10000.0;
        // 10 s at 1600 fps
        constexpr size_t MAX_SUMMARIES = 16384;
        // the live numbers: means and maxima over the last second, 4x a second
        constexpr f64 LIVE_MS = 1000.0;
        constexpr f64 REFRESH_S = 0.25;
        constexpr f64 MB = 1024.0 * 1024.0;

        // the dataviz reference palette's dark steps: busy / GPU series, categories in a fixed order
        constexpr ImU32 BUSY_COLOR = IM_COL32(0x33, 0x8c, 0xed, 255);
        constexpr ImU32 WAIT_COLOR = IM_COL32(0x33, 0x8c, 0xed, 90);
        constexpr ImU32 GPU_COLOR = IM_COL32(0xe7, 0x66, 0x24, 255);
        constexpr ImU32 CATEGORY_COLORS[] = {
            IM_COL32(0x33, 0x8c, 0xed, 255), IM_COL32(0xe7, 0x66, 0x24, 255), IM_COL32(0x00, 0xa8, 0x88, 255),
            IM_COL32(0xd2, 0x8e, 0x05, 255), IM_COL32(0xe2, 0x4d, 0x8b, 255), IM_COL32(0x0a, 0xac, 0x23, 255),
            IM_COL32(0x98, 0x87, 0xef, 255), IM_COL32(0xeb, 0x62, 0x63, 255),
        };
        constexpr ImU32 SMALL_COLOR = IM_COL32(0x9c, 0x9c, 0x9c, 255);
        constexpr ImU32 WARNING_COLOR = IM_COL32(0xfb, 0xb3, 0x15, 255);
        constexpr ImU32 SERIOUS_COLOR = IM_COL32(0xf1, 0x8a, 0x59, 255);

        // a completed frame in the graph
        struct summary_t
        {
            u64 index = 0;
            f32 frame_ms = 0.0f;
            f32 wait_ms = 0.0f;
            // < 0: none (not read back yet, or the timers were off)
            f32 gpu_ms = -1.0f;
        };

        struct stat_t
        {
            f64 sum = 0.0;
            f32 max = 0.0f;

            void add(f32 ms)
            {
                sum += ms;
                max = std::max(max, ms);
            }
            f32 mean(u32 n) const { return n > 0 ? static_cast<f32>(sum / n) : 0.0f; }
        };

        struct system_stat_t
        {
            u32 name = 0;
            // game::stage_e
            u8 game_stage = 0;
            u32 runs = 0;
            stat_t time;
        };

        struct pass_stat_t
        {
            u32 name = 0;
            u32 scope = gpu_timers::NO_SCOPE;
            stat_t time;
            // this frame's: a name twice in a scope sums
            f32 frame_ms = 0.0f;
            bool touched = false;
        };

        struct scope_stat_t
        {
            stat_t time;
            f32 frame_ms = 0.0f;
            bool touched = false;
        };

        // the frames from first to last: the live second, or one frame
        struct stats_t
        {
            u32 frames = 0;
            u32 gpu_frames = 0;
            u64 first = 0;
            u64 last = 0;
            stat_t frame;
            stat_t wait;
            stat_t busy;
            stat_t untimed;
            stat_t gpu;
            std::array<stat_t, STAGES> stages = {};
            // in first-run order
            std::vector<system_stat_t> systems;
            // in recording order of the newest frame first
            std::vector<pass_stat_t> passes;
            // by scope id
            std::vector<scope_stat_t> scopes;
        };

        // the GPU tree: scope or pass nodes in recording order
        struct node_t
        {
            // a scope's id or an index into stats_t::passes
            u32 id = 0;
            bool scope = true;
            // the filter keeps it: its name or one below matches
            bool shown = true;
            std::vector<u32> children;
            bool root = false;
        };

        struct category_t
        {
            std::string_view name;
            u64 bytes = 0;
            u32 count = 0;
            // a hue for the largest ones, grey for the rest (one segment on the bar)
            ImU32 color = 0;
            bool colored = false;
            // memory_row_t indices, largest first
            std::vector<u32> rows;
        };

        // what Pause holds: the engine's rings roll on
        struct snapshot_t
        {
            std::deque<summary_t> summaries;
            // newest first, their spans into the vectors below
            std::vector<cpu_timers::frame_t> cpu;
            std::vector<cpu_timers::system_time_t> systems;
            std::vector<gpu_timers::frame_t> gpu;
            std::vector<gpu_timers::pass_time_t> passes;
            stats_t live;
        };

        options_t g_options;
        bool g_focus = false;
        // the filter's text changed: saved once it is left
        bool g_filter_dirty = false;
        ImGuiTextFilter g_filter;

        std::deque<summary_t> g_summaries;
        f64 g_summaries_ms = 0.0;
        u64 g_last_cpu = 0;
        u64 g_last_gpu = 0;
        // neither the window nor the overlay read last frame: the ring starts again
        bool g_reading = false;

        f64 g_next_refresh = 0.0;
        stats_t g_live;
        std::string g_overlay;

        bool g_paused = false;
        snapshot_t g_snapshot;
        // paused: a frame clicked in the graph
        bool g_has_selected = false;
        u64 g_selected = 0;
        stats_t g_selected_stats;
        // the selected frame's details are gone (older than the engine's rings)
        bool g_selected_details = false;

        // g_live's refreshes
        u64 g_live_generation = 0;

        // what the window shows, and its views (built when it or its numbers change)
        const stats_t* g_shown = &g_live;
        u64 g_views_generation = ~0ull;
        std::vector<node_t> g_nodes;
        std::vector<u32> g_roots;
        std::vector<u32> g_scope_nodes;
        std::vector<u32> g_by_cost;
        std::vector<std::string> g_paths;

        std::unordered_map<u64, u32> g_pass_lookup;
        std::vector<u32> g_touched_passes;
        std::vector<u32> g_touched_scopes;

        std::vector<renderer::device::memory_row_t> g_rows;
        renderer::device::memory_totals_t g_totals;
        // device-local (VRAM): the bar and the target; system memory apart
        std::vector<category_t> g_categories;
        std::vector<category_t> g_host_categories;

        f32 g_scale_ms = 0.0f;

        u64 hash_text(std::string_view text)
        {
            u64 h = 1469598103934665603ull;
            for (const char c : text) { h = (h ^ static_cast<u8>(c)) * 1099511628211ull; }
            return h;
        }

        // the largest categories, one hue each: a category keeps its hue while it stays among them (by its name's
        // hash, the next free slot on a clash); the rest grey
        void assign_colors(std::vector<category_t>& categories)
        {
            constexpr size_t SLOTS = std::size(CATEGORY_COLORS);
            std::vector<category_t*> largest;
            for (category_t& c : categories)
            {
                c.color = SMALL_COLOR;
                c.colored = false;
                if (largest.size() < SLOTS - 1) { largest.push_back(&c); }
            }
            std::ranges::sort(largest, [](const category_t* a, const category_t* b) { return a->name < b->name; });
            std::array<bool, SLOTS> used = {};
            for (category_t* c : largest)
            {
                size_t slot = hash_text(c->name) % SLOTS;
                while (used[slot]) { slot = (slot + 1) % SLOTS; }
                used[slot] = true;
                c->color = CATEGORY_COLORS[slot];
                c->colored = true;
            }
        }

        void format_bytes(char* out, size_t size, f64 bytes)
        {
            if (bytes >= 1024.0 * MB) { std::snprintf(out, size, "%.2f GB", bytes / (1024.0 * MB)); }
            else if (bytes >= MB) { std::snprintf(out, size, "%.1f MB", bytes / MB); }
            else
            {
                std::snprintf(out, size, "%.1f KB", bytes / 1024.0);
            }
        }

        u64 target_bytes() { return static_cast<u64>(renderer::settings::get().memory.budget_mb) * (1u << 20); }

        // a system's row: FIXED's own, the others run inside SYSTEMS (update and late)
        stage_e system_stage(u8 game_stage)
        { return game_stage == static_cast<u8>(game::stage_e::FIXED) ? stage_e::FIXED : stage_e::SYSTEMS; }

        // the engine's rings (null), or Pause's copies
        u32 cpu_count(const snapshot_t* from)
        { return from ? static_cast<u32>(from->cpu.size()) : cpu_timers::history_size(); }
        cpu_timers::frame_t cpu_frame(const snapshot_t* from, u32 back)
        { return from ? from->cpu[back] : cpu_timers::history(back); }
        u32 gpu_count(const snapshot_t* from)
        { return from ? static_cast<u32>(from->gpu.size()) : gpu_timers::history_size(); }
        gpu_timers::frame_t gpu_frame(const snapshot_t* from, u32 back)
        { return from ? from->gpu[back] : gpu_timers::history(back); }
        // the graph's frames
        const std::deque<summary_t>& summaries() { return g_paused ? g_snapshot.summaries : g_summaries; }

        void reset_ring()
        {
            g_summaries.clear();
            g_summaries_ms = 0.0;
            g_last_cpu = 0;
            g_last_gpu = 0;
        }

        // the frames completed since the last call, GPU times as they are read back
        void pull()
        {
            u32 fresh = 0;
            while (fresh < cpu_timers::history_size() && cpu_timers::history(fresh).index > g_last_cpu) { fresh++; }
            for (u32 back = fresh; back-- > 0;)
            {
                const cpu_timers::frame_t f = cpu_timers::history(back);
                const f32 wait = f.stages[static_cast<size_t>(stage_e::WAIT)];
                g_summaries.push_back({.index = f.index, .frame_ms = f.ms, .wait_ms = wait});
                g_summaries_ms += f.ms;
                g_last_cpu = f.index;
            }
            while (g_summaries.size() > 1 &&
                   (g_summaries.size() > MAX_SUMMARIES || g_summaries_ms - g_summaries.front().frame_ms > MAX_SPAN_MS))
            {
                g_summaries_ms -= g_summaries.front().frame_ms;
                g_summaries.pop_front();
            }

            for (u32 back = 0; back < gpu_timers::history_size(); back++)
            {
                const gpu_timers::frame_t f = gpu_timers::history(back);
                if (f.frame <= g_last_gpu) { break; }
                const auto at = std::lower_bound(g_summaries.begin(), g_summaries.end(), f.frame,
                                                 [](const summary_t& s, u64 index) { return s.index < index; });
                if (at != g_summaries.end() && at->index == f.frame) { at->gpu_ms = f.ms; }
            }
            if (gpu_timers::history_size() > 0) { g_last_gpu = std::max(g_last_gpu, gpu_timers::history(0).frame); }
        }

        void add_cpu(stats_t& out, const cpu_timers::frame_t& f)
        {
            const f32 wait = f.stages[static_cast<size_t>(stage_e::WAIT)];
            out.frames++;
            out.frame.add(f.ms);
            out.wait.add(wait);
            out.busy.add(std::max(f.ms - wait, 0.0f));
            out.untimed.add(f.untimed_ms);
            for (u32 i = 0; i < STAGES; i++) { out.stages[i].add(f.stages[i]); }
            for (const cpu_timers::system_time_t& s : f.systems)
            {
                auto it = std::ranges::find_if(out.systems, [&](const system_stat_t& o)
                                               { return o.name == s.name && o.game_stage == s.stage; });
                if (it == out.systems.end())
                {
                    out.systems.push_back({.name = s.name, .game_stage = s.stage});
                    it = out.systems.end() - 1;
                }
                it->runs += s.runs;
                it->time.add(s.ms);
            }
        }

        void add_gpu(stats_t& out, const gpu_timers::frame_t& f)
        {
            out.gpu_frames++;
            out.gpu.add(f.ms);
            for (const gpu_timers::pass_time_t& p : f.passes)
            {
                const u64 key = (static_cast<u64>(p.name) << 32) | p.scope;
                auto [it, added] = g_pass_lookup.try_emplace(key, static_cast<u32>(out.passes.size()));
                if (added) { out.passes.push_back({.name = p.name, .scope = p.scope}); }
                pass_stat_t& pass = out.passes[it->second];
                if (!pass.touched)
                {
                    pass.touched = true;
                    g_touched_passes.push_back(it->second);
                }
                pass.frame_ms += p.ms;

                for (u32 s = p.scope; s != gpu_timers::NO_SCOPE; s = gpu_timers::scope_node(s).parent)
                {
                    if (s >= out.scopes.size()) { out.scopes.resize(s + 1); }
                    scope_stat_t& scope = out.scopes[s];
                    if (!scope.touched)
                    {
                        scope.touched = true;
                        g_touched_scopes.push_back(s);
                    }
                    scope.frame_ms += p.ms;
                }
            }
            for (const u32 i : g_touched_passes)
            {
                out.passes[i].time.add(out.passes[i].frame_ms);
                out.passes[i].frame_ms = 0.0f;
                out.passes[i].touched = false;
            }
            for (const u32 s : g_touched_scopes)
            {
                out.scopes[s].time.add(out.scopes[s].frame_ms);
                out.scopes[s].frame_ms = 0.0f;
                out.scopes[s].touched = false;
            }
            g_touched_passes.clear();
            g_touched_scopes.clear();
        }

        // the frames first..last; false: none of them has its stages
        bool aggregate(stats_t& out, const snapshot_t* from, u64 first, u64 last)
        {
            out.frames = 0;
            out.gpu_frames = 0;
            out.first = first;
            out.last = last;
            out.frame = out.wait = out.busy = out.untimed = out.gpu = {};
            out.stages = {};
            out.systems.clear();
            out.passes.clear();
            out.scopes.clear();
            g_pass_lookup.clear();

            for (u32 back = 0; back < cpu_count(from); back++)
            {
                const cpu_timers::frame_t f = cpu_frame(from, back);
                if (f.index > last) { continue; }
                if (f.index < first) { break; }
                add_cpu(out, f);
            }
            for (u32 back = 0; back < gpu_count(from); back++)
            {
                const gpu_timers::frame_t f = gpu_frame(from, back);
                if (f.frame > last) { continue; }
                if (f.frame < first) { break; }
                add_gpu(out, f);
            }
            return out.frames > 0;
        }

        // the last second of completed frames
        void refresh_live()
        {
            g_live_generation++;
            if (g_summaries.empty())
            {
                aggregate(g_live, nullptr, 1, 0);
                return;
            }
            f64 ms = 0.0;
            u64 first = g_summaries.back().index;
            for (auto it = g_summaries.rbegin(); it != g_summaries.rend() && ms < LIVE_MS; ++it)
            {
                ms += it->frame_ms;
                first = it->index;
            }
            aggregate(g_live, nullptr, first, g_summaries.back().index);
        }

        void refresh_memory()
        {
            renderer::device::memory_rows(g_rows);
            g_totals = renderer::device::memory_totals();
            g_categories.clear();
            g_host_categories.clear();
            for (u32 i = 0; i < g_rows.size(); i++)
            {
                const renderer::device::memory_row_t& row = g_rows[i];
                std::vector<category_t>& list = row.device_local ? g_categories : g_host_categories;
                auto it = std::ranges::find_if(list, [&](const category_t& c) { return c.name == row.category; });
                if (it == list.end())
                {
                    list.push_back({.name = row.category});
                    it = list.end() - 1;
                }
                it->bytes += row.bytes;
                it->count += row.count;
                it->rows.push_back(i);
            }
            for (std::vector<category_t>* list : {&g_categories, &g_host_categories})
            {
                std::ranges::stable_sort(*list,
                                         [](const category_t& a, const category_t& b) { return a.bytes > b.bytes; });
                assign_colors(*list);
            }
        }

        void refresh_overlay()
        {
            const u32 n = g_live.frames;
            if (n == 0)
            {
                g_overlay.clear();
                return;
            }
            char gpu[32] = "-";
            if (g_live.gpu_frames > 0) { std::snprintf(gpu, sizeof(gpu), "%.2f", g_live.gpu.mean(g_live.gpu_frames)); }
            char used[32];
            format_bytes(used, sizeof(used), static_cast<f64>(g_totals.device_local_bytes));
            char memory[80];
            if (const u64 target = target_bytes(); target > 0)
            {
                char of[32];
                format_bytes(of, sizeof(of), static_cast<f64>(target));
                std::snprintf(memory, sizeof(memory), "%s / %s", used, of);
            }
            else
            {
                std::snprintf(memory, sizeof(memory), "%s", used);
            }

            const f32 frame = g_live.frame.mean(n);
            char line[192];
            std::snprintf(line, sizeof(line), "CPU %.2f  GPU %s  frame %.2f ms (%.0f fps)  VRAM %s",
                          g_live.busy.mean(n), gpu, frame, frame > 0.0f ? 1000.0f / frame : 0.0f, memory);
            g_overlay = line;
        }

        u32 node_of_scope(u32 scope)
        {
            if (scope < g_scope_nodes.size() && g_scope_nodes[scope] != ~0u) { return g_scope_nodes[scope]; }
            const u32 parent = gpu_timers::scope_node(scope).parent;
            const u32 parent_node = parent != gpu_timers::NO_SCOPE ? node_of_scope(parent) : ~0u;
            const u32 node = static_cast<u32>(g_nodes.size());
            g_nodes.push_back({.id = scope, .scope = true});
            if (scope >= g_scope_nodes.size()) { g_scope_nodes.resize(scope + 1, ~0u); }
            g_scope_nodes[scope] = node;
            (parent_node != ~0u ? g_nodes[parent_node].children : g_roots).push_back(node);
            return node;
        }

        const char* node_name(const stats_t& stats, const node_t& node)
        { return gpu_timers::name(node.scope ? gpu_timers::scope_node(node.id).name : stats.passes[node.id].name); }

        bool mark_shown(const stats_t& stats, u32 index)
        {
            node_t& node = g_nodes[index];
            bool shown = g_filter.PassFilter(node_name(stats, node));
            for (const u32 child : node.children) { shown = mark_shown(stats, child) || shown; }
            node.shown = shown;
            return shown;
        }

        void apply_filter()
        {
            const stats_t& stats = *g_shown;
            for (const u32 root : g_roots) { mark_shown(stats, root); }
        }

        // the tree, the passes by cost and their scope paths of what the window shows
        void build_views()
        {
            const stats_t& stats = *g_shown;
            g_nodes.clear();
            g_roots.clear();
            g_scope_nodes.clear();
            g_paths.resize(stats.passes.size());
            for (u32 i = 0; i < stats.passes.size(); i++)
            {
                const pass_stat_t& pass = stats.passes[i];
                // its scopes first: they come before it in recording order
                const u32 parent = pass.scope != gpu_timers::NO_SCOPE ? node_of_scope(pass.scope) : ~0u;
                const u32 node = static_cast<u32>(g_nodes.size());
                g_nodes.push_back({.id = i, .scope = false});
                (parent != ~0u ? g_nodes[parent].children : g_roots).push_back(node);

                std::string& path = g_paths[i];
                path.clear();
                for (u32 s = pass.scope; s != gpu_timers::NO_SCOPE; s = gpu_timers::scope_node(s).parent)
                {
                    path.insert(0, path.empty() ? "" : " / ");
                    path.insert(0, gpu_timers::name(gpu_timers::scope_node(s).name));
                }
            }

            for (const u32 root : g_roots) { g_nodes[root].root = true; }
            g_by_cost.resize(stats.passes.size());
            for (u32 i = 0; i < g_by_cost.size(); i++) { g_by_cost[i] = i; }
            std::ranges::stable_sort(g_by_cost,
                                     [&](u32 a, u32 b) { return stats.passes[a].time.sum > stats.passes[b].time.sum; });
            apply_filter();
        }

        void show(const stats_t& stats)
        {
            g_shown = &stats;
            build_views();
            g_views_generation = &stats == &g_live ? g_live_generation : ~0ull;
        }

        void pause()
        {
            if (g_paused) { return; }
            snapshot_t& s = g_snapshot;
            s.summaries = g_summaries;
            s.live = g_live;

            const u32 cpu = cpu_timers::history_size();
            size_t systems = 0;
            for (u32 back = 0; back < cpu; back++) { systems += cpu_timers::history(back).systems.size(); }
            s.cpu.clear();
            s.systems.clear();
            s.cpu.reserve(cpu);
            // no reallocation below: the spans stay put
            s.systems.reserve(systems);
            for (u32 back = 0; back < cpu; back++)
            {
                cpu_timers::frame_t f = cpu_timers::history(back);
                const size_t at = s.systems.size();
                s.systems.insert(s.systems.end(), f.systems.begin(), f.systems.end());
                f.systems = {s.systems.data() + at, f.systems.size()};
                s.cpu.push_back(f);
            }

            const u32 gpu = gpu_timers::history_size();
            size_t passes = 0;
            for (u32 back = 0; back < gpu; back++) { passes += gpu_timers::history(back).passes.size(); }
            s.gpu.clear();
            s.passes.clear();
            s.gpu.reserve(gpu);
            s.passes.reserve(passes);
            for (u32 back = 0; back < gpu; back++)
            {
                gpu_timers::frame_t f = gpu_timers::history(back);
                const size_t at = s.passes.size();
                s.passes.insert(s.passes.end(), f.passes.begin(), f.passes.end());
                f.passes = {s.passes.data() + at, f.passes.size()};
                s.gpu.push_back(f);
            }

            g_paused = true;
            g_has_selected = false;
            show(s.live);
        }

        void resume()
        {
            if (!g_paused) { return; }
            g_paused = false;
            g_has_selected = false;
            // the copies' memory goes (several MB with many views)
            g_snapshot = {};
            show(g_live);
        }

        void select(u64 index)
        {
            pause();
            g_has_selected = true;
            g_selected = index;
            g_selected_details = aggregate(g_selected_stats, &g_snapshot, index, index);
            show(g_selected_stats);
        }

        const summary_t* find_summary(u64 index)
        {
            const std::deque<summary_t>& ring = summaries();
            const auto at = std::lower_bound(ring.begin(), ring.end(), index,
                                             [](const summary_t& s, u64 i) { return s.index < i; });
            return at != ring.end() && at->index == index ? &*at : nullptr;
        }

        // the smallest 1 / 2 / 5 step at or above ms
        f32 nice_ceiling(f32 ms)
        {
            const f32 decade = std::pow(10.0f, std::floor(std::log10(std::max(ms, 0.1f))));
            for (const f32 step : {1.0f, 2.0f, 5.0f, 10.0f})
            {
                if (step * decade >= ms) { return step * decade; }
            }
            return 10.0f * decade;
        }

        // a small square as an item, the next one on its line
        void swatch(ImU32 color)
        {
            const f32 size = ImGui::GetTextLineHeight() * 0.7f;
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const f32 pad = (ImGui::GetTextLineHeight() - size) * 0.5f;
            ImGui::GetWindowDrawList()->AddRectFilled({at.x, at.y + pad}, {at.x + size, at.y + pad + size}, color,
                                                      2.0f);
            ImGui::Dummy({size, ImGui::GetTextLineHeight()});
            ImGui::SameLine(0.0f, 4.0f);
        }

        void legend(ImU32 color, const char* label)
        {
            swatch(color);
            ImGui::TextUnformatted(label);
        }

        const char* bound_hint(const stats_t& s)
        {
            if (s.frames == 0) { return ""; }
            const f32 frame = s.frame.mean(s.frames);
            if (frame <= 0.0f) { return ""; }
            if (s.busy.mean(s.frames) >= 0.9f * frame) { return "CPU bound"; }
            if (s.gpu_frames > 0 && s.gpu.mean(s.gpu_frames) >= 0.85f * frame) { return "GPU bound"; }
            return renderer::settings::get().renderer.vsync ? "waiting on present (VSync)"
                                                            : "waiting on the GPU / present";
        }

        void draw_header()
        {
            const stats_t& s = *g_shown;
            const u32 n = s.frames;

            if (ImGui::Button(g_paused ? "Live" : "Pause"))
            {
                if (g_paused) { resume(); }
                else
                {
                    pause();
                }
            }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip(g_paused ? "Back to the live numbers (Escape)" : "Hold the graph and the tables");
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(ImGui::CalcTextSize("10 s").x + ImGui::GetFrameHeight() * 2.0f);
            char span[16];
            std::snprintf(span, sizeof(span), "%u s", g_options.span_s);
            if (ImGui::BeginCombo("##span", span))
            {
                for (const u32 option : SPANS_S)
                {
                    std::snprintf(span, sizeof(span), "%u s", option);
                    if (ImGui::Selectable(span, option == g_options.span_s))
                    {
                        g_options.span_s = option;
                        settings::save();
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            legend(BUSY_COLOR, "CPU busy");
            ImGui::SameLine();
            legend(WAIT_COLOR, "wait");
            ImGui::SameLine();
            legend(GPU_COLOR, "GPU");

            if (g_paused && g_has_selected)
            {
                const summary_t* f = find_summary(g_selected);
                if (f)
                {
                    const f32 busy = std::max(f->frame_ms - f->wait_ms, 0.0f);
                    if (f->gpu_ms >= 0.0f)
                    {
                        ImGui::Text("Frame %llu: CPU busy %.2f ms, frame %.2f ms (%.0f fps), wait %.2f ms, GPU %.2f ms",
                                    static_cast<unsigned long long>(f->index), busy, f->frame_ms,
                                    f->frame_ms > 0.0f ? 1000.0f / f->frame_ms : 0.0f, f->wait_ms, f->gpu_ms);
                    }
                    else
                    {
                        ImGui::Text("Frame %llu: CPU busy %.2f ms, frame %.2f ms (%.0f fps), wait %.2f ms, GPU -",
                                    static_cast<unsigned long long>(f->index), busy, f->frame_ms,
                                    f->frame_ms > 0.0f ? 1000.0f / f->frame_ms : 0.0f, f->wait_ms);
                    }
                }
                if (!g_selected_details)
                {
                    ImGui::TextDisabled("Stages and passes are kept for the last %u frames only.", cpu_timers::HISTORY);
                }
                return;
            }

            if (n == 0)
            {
                ImGui::TextDisabled("No frames yet.");
                return;
            }
            const f32 frame = s.frame.mean(n);
            char gpu[32] = "-";
            if (s.gpu_frames > 0) { std::snprintf(gpu, sizeof(gpu), "%.2f ms", s.gpu.mean(s.gpu_frames)); }
            ImGui::Text("CPU busy %.2f ms, frame %.2f ms (%.0f fps), GPU %s: %s%s", s.busy.mean(n), frame,
                        frame > 0.0f ? 1000.0f / frame : 0.0f, gpu, bound_hint(s), g_paused ? " (paused)" : "");
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Means over the last second, %u frames. CPU busy: the frame without its wait for "
                                  "the GPU and the swapchain.",
                                  n);
            }
        }

        struct column_t
        {
            u64 index = 0;
            f32 frame_ms = -1.0f;
            f32 wait_ms = 0.0f;
            f32 gpu_ms = -1.0f;
        };

        void draw_graph()
        {
            const f32 width = std::floor(ImGui::GetContentRegionAvail().x);
            const f32 height = std::floor(ImGui::GetTextLineHeight() * 7.0f);
            if (width < 8.0f) { return; }
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            ImGui::InvisibleButton("##graph", {width, height});
            const bool hovered = ImGui::IsItemHovered();
            const bool clicked = ImGui::IsItemClicked(ImGuiMouseButton_Left);

            ImDrawList* draw = ImGui::GetWindowDrawList();
            draw->AddRectFilled(origin, {origin.x + width, origin.y + height}, ImGui::GetColorU32(ImGuiCol_FrameBg));

            // a pixel column holds the longest frame inside it, the time axis runs right to left from the newest
            static std::vector<column_t> columns;
            static std::vector<f32> heights;
            heights.clear();
            const u32 count = static_cast<u32>(width);
            columns.assign(count, {});
            const std::deque<summary_t>& ring = summaries();
            const f64 px_per_ms = width / (static_cast<f64>(g_options.span_s) * 1000.0);
            f64 t = 0.0;
            for (auto it = ring.rbegin(); it != ring.rend(); ++it)
            {
                const f64 x1 = width - t * px_per_ms;
                t += it->frame_ms;
                const f64 x0 = width - t * px_per_ms;
                if (x1 <= 0.0) { break; }
                heights.push_back(std::max(it->frame_ms, it->gpu_ms));
                const i32 c0 = std::max(0, static_cast<i32>(std::floor(x0)));
                const i32 c1 = std::min(static_cast<i32>(count) - 1, std::max(c0, static_cast<i32>(std::ceil(x1)) - 1));
                for (i32 c = c0; c <= c1; c++)
                {
                    column_t& col = columns[c];
                    if (it->frame_ms > col.frame_ms) { col = {it->index, it->frame_ms, it->wait_ms, it->gpu_ms}; }
                }
            }

            // the frames' 98th percentile: a load's hitches do not flatten the rest (they clip, marked). By frame, not
            // column: a hitch is as wide as it is long
            f32 typical = 0.0f;
            if (!heights.empty())
            {
                const auto at = heights.begin() + static_cast<std::ptrdiff_t>((heights.size() - 1) * 98 / 100);
                std::nth_element(heights.begin(), at, heights.end());
                typical = *at * 1.25f;
            }
            // up at once, down slowly: a hitch leaving the span does not jolt the scale
            if (!g_paused)
            {
                g_scale_ms = typical > g_scale_ms ? typical : g_scale_ms + (typical - g_scale_ms) * 0.05f;
            }
            const f32 top_ms = nice_ceiling(std::max(g_scale_ms, 1.0f));
            const f32 base_y = origin.y + height;
            const auto y_of = [&](f32 ms) { return base_y - std::min(ms / top_ms, 1.0f) * (height - 2.0f); };

            // runs of one frame: a bar each, a pixel gap between bars wide enough to show one
            for (u32 c = 0; c < count;)
            {
                const column_t& col = columns[c];
                u32 end = c + 1;
                while (end < count && columns[end].index == col.index && col.frame_ms >= 0.0f) { end++; }
                if (col.frame_ms >= 0.0f)
                {
                    const f32 x0 = origin.x + static_cast<f32>(c);
                    const f32 x1 = origin.x + static_cast<f32>(end) - (end - c >= 4 ? 1.0f : 0.0f);
                    const f32 busy = std::max(col.frame_ms - col.wait_ms, 0.0f);
                    draw->AddRectFilled({x0, y_of(col.frame_ms)}, {x1, y_of(busy)}, WAIT_COLOR);
                    draw->AddRectFilled({x0, y_of(busy)}, {x1, base_y}, BUSY_COLOR);
                    if (col.frame_ms > top_ms)
                    {
                        draw->AddRectFilled({x0, origin.y}, {std::max(x1, x0 + 2.0f), origin.y + 3.0f},
                                            ImGui::GetColorU32(ImGuiCol_Text));
                    }
                    if (g_paused && g_has_selected && col.index == g_selected)
                    {
                        draw->AddRect({x0 - 1.0f, origin.y}, {x1 + 1.0f, base_y}, IM_COL32(255, 255, 255, 220));
                    }
                }
                c = end;
            }

            // a label only where it has room above the last one
            const f32 line_h = ImGui::GetTextLineHeight();
            f32 last_label = base_y + line_h;
            for (const f32 fps : {60.0f, 30.0f})
            {
                const f32 ms = 1000.0f / fps;
                if (ms >= top_ms) { continue; }
                const f32 y = std::floor(y_of(ms)) + 0.5f;
                draw->AddLine({origin.x, y}, {origin.x + width, y}, ImGui::GetColorU32(ImGuiCol_TextDisabled, 0.6f));
                if (last_label - y < line_h || y - line_h < origin.y) { continue; }
                last_label = y;
                char label[16];
                std::snprintf(label, sizeof(label), "%.0f fps", fps);
                draw->AddText({origin.x + 4.0f, y - line_h}, ImGui::GetColorU32(ImGuiCol_TextDisabled), label);
            }

            // the GPU frame as a line, broken where it is unknown
            static std::vector<ImVec2> points;
            const auto flush = [&]()
            {
                if (points.size() >= 2)
                {
                    draw->AddPolyline(points.data(), static_cast<i32>(points.size()), GPU_COLOR, 0, 2.0f);
                }
                else if (points.size() == 1) { draw->AddCircleFilled(points[0], 1.5f, GPU_COLOR); }
                points.clear();
            };
            for (u32 c = 0; c < count; c++)
            {
                if (columns[c].gpu_ms < 0.0f)
                {
                    flush();
                    continue;
                }
                points.push_back({origin.x + static_cast<f32>(c) + 0.5f, y_of(columns[c].gpu_ms)});
            }
            flush();

            char top[32];
            std::snprintf(top, sizeof(top), "%g ms", top_ms);
            draw->AddText({origin.x + width - ImGui::CalcTextSize(top).x - 4.0f, origin.y + 2.0f},
                          ImGui::GetColorU32(ImGuiCol_TextDisabled), top);

            if (!hovered) { return; }
            const i32 c = static_cast<i32>(ImGui::GetMousePos().x - origin.x);
            if (c < 0 || c >= static_cast<i32>(count) || columns[c].frame_ms < 0.0f) { return; }
            const column_t& col = columns[c];
            draw->AddLine({origin.x + static_cast<f32>(c) + 0.5f, origin.y},
                          {origin.x + static_cast<f32>(c) + 0.5f, base_y}, IM_COL32(255, 255, 255, 120));
            ImGui::BeginTooltip();
            ImGui::Text("Frame %llu", static_cast<unsigned long long>(col.index));
            ImGui::Text("frame %.2f ms (%.0f fps)", col.frame_ms, col.frame_ms > 0.0f ? 1000.0f / col.frame_ms : 0.0f);
            ImGui::Text("CPU busy %.2f ms, wait %.2f ms", std::max(col.frame_ms - col.wait_ms, 0.0f), col.wait_ms);
            if (col.gpu_ms >= 0.0f) { ImGui::Text("GPU %.2f ms", col.gpu_ms); }
            else
            {
                ImGui::TextDisabled("GPU -");
            }
            ImGui::TextDisabled("Click: this frame's stages and passes");
            ImGui::EndTooltip();
            if (clicked) { select(col.index); }
        }

        void time_cells(const stat_t& time, u32 n, f32 whole)
        {
            const f32 mean = time.mean(n);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", mean);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", time.max);
            ImGui::TableNextColumn();
            if (whole > 0.0f) { ImGui::Text("%.1f %%", mean / whole * 100.0f); }
        }

        bool begin_time_table(const char* id, const char* first)
        {
            constexpr ImGuiTableFlags flags =
                ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchProp;
            if (!ImGui::BeginTable(id, 4, flags)) { return false; }
            const f32 number = ImGui::CalcTextSize("000.000").x;
            ImGui::TableSetupColumn(first, ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("avg ms", ImGuiTableColumnFlags_WidthFixed, number);
            ImGui::TableSetupColumn("max ms", ImGuiTableColumnFlags_WidthFixed, number);
            ImGui::TableSetupColumn("%", ImGuiTableColumnFlags_WidthFixed, number);
            ImGui::TableHeadersRow();
            return true;
        }

        void draw_cpu()
        {
            const stats_t& s = *g_shown;
            const u32 n = s.frames;
            if (n == 0)
            {
                ImGui::TextDisabled(g_paused && g_has_selected ? "No stages kept for this frame." : "No frames yet.");
                return;
            }
            if (!begin_time_table("cpu", "Stage")) { return; }
            const f32 whole = s.frame.mean(n);
            for (u32 i = 0; i < STAGES; i++)
            {
                const stage_e stage = static_cast<stage_e>(i);
                bool any = false;
                for (const system_stat_t& system : s.systems) { any = any || system_stage(system.game_stage) == stage; }

                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAllColumns;
                if (!any) { flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen; }
                const bool open = ImGui::TreeNodeEx(STAGE_LABELS[i], flags);
                time_cells(s.stages[i], n, whole);
                if (!any || !open) { continue; }
                for (const system_stat_t& system : s.systems)
                {
                    if (system_stage(system.game_stage) != stage) { continue; }
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TreeNodeEx(cpu_timers::name(system.name), ImGuiTreeNodeFlags_Leaf |
                                                                         ImGuiTreeNodeFlags_NoTreePushOnOpen |
                                                                         ImGuiTreeNodeFlags_SpanAllColumns);
                    if (system.runs > n)
                    {
                        ImGui::SameLine();
                        ImGui::TextDisabled("x%.1f", static_cast<f32>(system.runs) / static_cast<f32>(n));
                    }
                    time_cells(system.time, n, whole);
                }
                ImGui::TreePop();
            }
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TreeNodeEx("Untimed", ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen);
            time_cells(s.untimed, n, whole);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TreeNodeEx("Frame", ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen);
            time_cells(s.frame, n, whole);
            ImGui::EndTable();
        }

        void draw_node(const stats_t& s, u32 index, f32 whole, bool filtering)
        {
            const node_t& node = g_nodes[index];
            if (!node.shown) { return; }
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            const char* name = node_name(s, node);
            if (!node.scope)
            {
                ImGui::PushID(static_cast<i32>(node.id));
                ImGui::TreeNodeEx("##pass",
                                  ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen |
                                      ImGuiTreeNodeFlags_SpanAllColumns,
                                  "%s", name);
                ImGui::PopID();
                time_cells(s.passes[node.id].time, s.gpu_frames, whole);
                return;
            }

            ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAllColumns;
            if (node.root) { flags |= ImGuiTreeNodeFlags_DefaultOpen; }
            if (filtering) { ImGui::SetNextItemOpen(true); }
            const bool open = ImGui::TreeNodeEx(name, flags);
            const stat_t& time = node.id < s.scopes.size() ? s.scopes[node.id].time : stat_t{};
            time_cells(time, s.gpu_frames, whole);
            if (!open) { return; }
            for (const u32 child : node.children) { draw_node(s, child, whole, filtering); }
            ImGui::TreePop();
        }

        void draw_gpu()
        {
            const stats_t& s = *g_shown;
            bool flat = g_options.gpu_mode == gpu_mode_e::FLAT;
            if (ImGui::RadioButton("Tree", !flat) && flat)
            {
                g_options.gpu_mode = gpu_mode_e::TREE;
                settings::save();
            }
            ImGui::SameLine();
            if (ImGui::RadioButton("By cost", flat) && !flat)
            {
                g_options.gpu_mode = gpu_mode_e::FLAT;
                settings::save();
            }
            flat = g_options.gpu_mode == gpu_mode_e::FLAT;
            ImGui::SameLine();
            if (g_filter.Draw("##filter", -FLT_MIN))
            {
                g_filter_dirty = true;
                apply_filter();
            }
            if (g_filter_dirty && !ImGui::IsItemActive())
            {
                g_filter_dirty = false;
                g_options.filter = g_filter.InputBuf;
                settings::save();
            }
            if (!ImGui::IsItemActive() && !g_filter.IsActive())
            {
                const ImVec2 min = ImGui::GetItemRectMin();
                ImGui::GetWindowDrawList()->AddText(
                    {min.x + ImGui::GetStyle().FramePadding.x, min.y + ImGui::GetStyle().FramePadding.y},
                    ImGui::GetColorU32(ImGuiCol_TextDisabled), "Filter passes");
            }

            if (s.gpu_frames == 0)
            {
                ImGui::TextDisabled(g_paused && g_has_selected ? "No GPU times kept for this frame."
                                                               : "No GPU times yet.");
                return;
            }
            const f32 whole = s.gpu.mean(s.gpu_frames);

            if (!flat)
            {
                if (!begin_time_table("gpu_tree", "Pass")) { return; }
                for (const u32 root : g_roots) { draw_node(s, root, whole, g_filter.IsActive()); }
                ImGui::EndTable();
                return;
            }

            constexpr ImGuiTableFlags flags =
                ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchProp;
            if (!ImGui::BeginTable("gpu_flat", 5, flags)) { return; }
            const f32 number = ImGui::CalcTextSize("000.000").x;
            ImGui::TableSetupColumn("Pass", ImGuiTableColumnFlags_WidthStretch, 1.0f);
            ImGui::TableSetupColumn("Scope", ImGuiTableColumnFlags_WidthStretch, 1.0f);
            ImGui::TableSetupColumn("avg ms", ImGuiTableColumnFlags_WidthFixed, number);
            ImGui::TableSetupColumn("max ms", ImGuiTableColumnFlags_WidthFixed, number);
            ImGui::TableSetupColumn("%", ImGuiTableColumnFlags_WidthFixed, number);
            ImGui::TableHeadersRow();

            static std::vector<u32> rows;
            rows.clear();
            for (const u32 i : g_by_cost)
            {
                if (!g_filter.IsActive() || g_filter.PassFilter(gpu_timers::name(s.passes[i].name)) ||
                    g_filter.PassFilter(g_paths[i].c_str()))
                {
                    rows.push_back(i);
                }
            }
            ImGuiListClipper clipper;
            clipper.Begin(static_cast<i32>(rows.size()));
            while (clipper.Step())
            {
                for (i32 r = clipper.DisplayStart; r < clipper.DisplayEnd; r++)
                {
                    const pass_stat_t& pass = s.passes[rows[r]];
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(gpu_timers::name(pass.name));
                    ImGui::TableNextColumn();
                    ImGui::TextDisabled("%s", g_paths[rows[r]].c_str());
                    time_cells(pass.time, s.gpu_frames, whole);
                }
            }
            ImGui::EndTable();
        }

        // the bar's full width in bytes
        f64 bar_scale(u64 target)
        {
            return std::max({static_cast<f64>(target), static_cast<f64>(g_totals.device_local_held),
                             static_cast<f64>(g_totals.device_local_bytes), 1.0}) *
                   1.05;
        }

        void draw_memory_bar(u64 target)
        {
            const f32 width = std::floor(ImGui::GetContentRegionAvail().x);
            const f32 line = ImGui::GetTextLineHeight();
            const f32 bar = std::floor(line * 1.4f);
            if (width < 8.0f) { return; }
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            ImGui::InvisibleButton("##memory", {width, bar + line + 4.0f});
            ImDrawList* draw = ImGui::GetWindowDrawList();
            const f32 top = origin.y + line + 2.0f;

            const f64 scale = bar_scale(target);
            const auto x_of = [&](f64 bytes) { return origin.x + static_cast<f32>(bytes / scale * width); };

            // VMA's blocks: the live allocations and the free space between them
            draw->AddRectFilled({origin.x, top}, {x_of(static_cast<f64>(g_totals.device_local_held)), top + bar},
                                ImGui::GetColorU32(ImGuiCol_FrameBg), 3.0f);

            const category_t* hovered = nullptr;
            const ImVec2 mouse = ImGui::GetMousePos();
            const bool over = ImGui::IsItemHovered();
            // the coloured ones largest first (a 2 px gap between), then the rest as one grey segment
            f64 at = 0.0;
            f64 rest = 0.0;
            u32 rest_count = 0;
            for (const category_t& c : g_categories)
            {
                if (!c.colored)
                {
                    rest += static_cast<f64>(c.bytes);
                    rest_count += c.count;
                    continue;
                }
                const f32 x0 = x_of(at);
                const f32 x1 = x_of(at + static_cast<f64>(c.bytes));
                at += static_cast<f64>(c.bytes);
                draw->AddRectFilled({x0, top}, {std::max(x1 - 2.0f, x0 + 1.0f), top + bar}, c.color);
                if (over && mouse.x >= x0 && mouse.x < x1) { hovered = &c; }
            }
            static category_t others;
            if (rest > 0.0)
            {
                const f32 x0 = x_of(at);
                const f32 x1 = x_of(at + rest);
                draw->AddRectFilled({x0, top}, {std::max(x1 - 2.0f, x0 + 1.0f), top + bar}, SMALL_COLOR);
                others = {.name = "The others", .bytes = static_cast<u64>(rest), .count = rest_count};
                if (over && mouse.x >= x0 && mouse.x < x1) { hovered = &others; }
            }

            char label[64];
            char size[32];
            if (target > 0)
            {
                const f32 x = std::floor(x_of(static_cast<f64>(target))) + 0.5f;
                const bool over_target = g_totals.device_local_bytes > target;
                const ImU32 color = over_target ? WARNING_COLOR : ImGui::GetColorU32(ImGuiCol_Text);
                draw->AddLine({x, origin.y + line}, {x, top + bar + 2.0f}, color, 2.0f);
                format_bytes(size, sizeof(size), static_cast<f64>(target));
                std::snprintf(label, sizeof(label), over_target ? "target %s (over)" : "target %s", size);
                const f32 w = ImGui::CalcTextSize(label).x;
                draw->AddText({std::clamp(x - w * 0.5f, origin.x, origin.x + width - w), origin.y}, color, label);
            }

            format_bytes(size, sizeof(size), static_cast<f64>(g_totals.device_budget));
            if (static_cast<f64>(g_totals.device_budget) <= scale)
            {
                const f32 x = std::floor(x_of(static_cast<f64>(g_totals.device_budget))) + 0.5f;
                draw->AddLine({x, top - 2.0f}, {x, top + bar + 2.0f}, SERIOUS_COLOR, 2.0f);
            }

            if (hovered)
            {
                format_bytes(size, sizeof(size), static_cast<f64>(hovered->bytes));
                ImGui::SetTooltip("%.*s: %s in %u allocations", static_cast<i32>(hovered->name.size()),
                                  hovered->name.data(), size, hovered->count);
            }
        }

        // categories expanding to their groups; whole: what % counts against
        void draw_categories(const char* id, const std::vector<category_t>& categories, f64 whole, const char* percent)
        {
            constexpr ImGuiTableFlags flags =
                ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchProp;
            if (!ImGui::BeginTable(id, 4, flags)) { return; }
            const f32 number = ImGui::CalcTextSize("0000.0 MB").x;
            ImGui::TableSetupColumn("Category", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, number);
            ImGui::TableSetupColumn("Count", ImGuiTableColumnFlags_WidthFixed, number);
            ImGui::TableSetupColumn(percent, ImGuiTableColumnFlags_WidthFixed, number);
            ImGui::TableHeadersRow();
            char size[32];
            for (const category_t& c : categories)
            {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                swatch(c.color);
                ImGui::PushID(c.name.data(), c.name.data() + c.name.size());
                const bool open = ImGui::TreeNodeEx("##category", ImGuiTreeNodeFlags_SpanAllColumns, "%.*s",
                                                    static_cast<i32>(c.name.size()), c.name.data());
                ImGui::PopID();
                ImGui::TableNextColumn();
                format_bytes(size, sizeof(size), static_cast<f64>(c.bytes));
                ImGui::TextUnformatted(size);
                ImGui::TableNextColumn();
                ImGui::Text("%u", c.count);
                ImGui::TableNextColumn();
                ImGui::Text("%.1f %%", static_cast<f64>(c.bytes) / whole * 100.0);
                if (!open) { continue; }
                for (const u32 i : c.rows)
                {
                    const renderer::device::memory_row_t& row = g_rows[i];
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TreeNodeEx(&row, ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen, "%s",
                                      row.group[0] ? row.group : "(unnamed)");
                    ImGui::TableNextColumn();
                    format_bytes(size, sizeof(size), static_cast<f64>(row.bytes));
                    ImGui::TextUnformatted(size);
                    ImGui::TableNextColumn();
                    ImGui::Text("%u x %s", row.count, row.kind);
                    ImGui::TableNextColumn();
                    ImGui::Text("%.1f %%", static_cast<f64>(row.bytes) / whole * 100.0);
                }
                ImGui::TreePop();
            }
            ImGui::EndTable();
        }

        void draw_memory()
        {
            const u64 target = target_bytes();
            draw_memory_bar(target);

            u32 count = 0;
            for (const category_t& c : g_categories) { count += c.count; }
            char vram[32];
            char held[32];
            char usage[32];
            char budget[32];
            format_bytes(vram, sizeof(vram), static_cast<f64>(g_totals.device_local_bytes));
            format_bytes(held, sizeof(held), static_cast<f64>(g_totals.device_local_held));
            format_bytes(usage, sizeof(usage), static_cast<f64>(g_totals.device_usage));
            format_bytes(budget, sizeof(budget), static_cast<f64>(g_totals.device_budget));
            ImGui::Text("VRAM %s in %u allocations, %s held", vram, count, held);
            ImGui::SameLine();
            ImGui::TextDisabled("(?)");
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Allocations in device-local memory (mapped BAR buffers too): what the target "
                                  "counts. Held: VMA's blocks on the device-local heaps, the free space between "
                                  "allocations included (the bar's grey track).");
            }
            // the marker's key while it is on the bar
            if (static_cast<f64>(g_totals.device_budget) <= bar_scale(target)) { swatch(SERIOUS_COLOR); }
            ImGui::Text("device %s of %s (%s)%s", usage, budget,
                        g_totals.driver_budget ? "the driver's budget" : "estimated: 80 % of the heaps",
                        target == 0 ? ", no target at this level" : "");

            const f64 whole =
                target > 0 ? static_cast<f64>(target) : static_cast<f64>(std::max<u64>(g_totals.device_local_bytes, 1));
            draw_categories("memory", g_categories, whole, target > 0 ? "% target" : "% VRAM");

            if (g_host_categories.empty()) { return; }
            const u64 host = g_totals.bytes - g_totals.device_local_bytes;
            char size[32];
            format_bytes(size, sizeof(size), static_cast<f64>(host));
            char label[96];
            std::snprintf(label, sizeof(label), "System memory: %s (staging, readback; not in the target)###host",
                          size);
            if (ImGui::TreeNode(label))
            {
                draw_categories("host", g_host_categories, static_cast<f64>(std::max<u64>(host, 1)), "%");
                ImGui::TreePop();
            }
        }

        void draw_window()
        {
            if (std::exchange(g_focus, false)) { ImGui::SetNextWindowFocus(); }
            // first use: inside the main window (a window past its edge becomes a window of its own)
            const ImGuiViewport* main = ImGui::GetMainViewport();
            ImGui::SetNextWindowPos(main->GetCenter(), ImGuiCond_FirstUseEver, {0.5f, 0.5f});
            ImGui::SetNextWindowSize({std::min(640.0f, main->Size.x * 0.6f), std::min(720.0f, main->Size.y * 0.85f)},
                                     ImGuiCond_FirstUseEver);
            const bool was_open = g_options.open;
            if (ImGui::Begin("Profiler", &g_options.open))
            {
                if (g_paused && ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
                    ImGui::IsKeyPressed(ImGuiKey_Escape, false))
                {
                    resume();
                }
                if (g_shown == &g_live && g_views_generation != g_live_generation) { show(g_live); }
                draw_header();
                draw_graph();
                if (ImGui::CollapsingHeader("CPU", ImGuiTreeNodeFlags_DefaultOpen)) { draw_cpu(); }
                if (ImGui::CollapsingHeader("GPU", ImGuiTreeNodeFlags_DefaultOpen)) { draw_gpu(); }
                if (ImGui::CollapsingHeader("Memory", ImGuiTreeNodeFlags_DefaultOpen)) { draw_memory(); }
            }
            ImGui::End();
            if (was_open && !g_options.open) { settings::save(); }
        }
    } // namespace

    void init()
    {
        using commands::command_e;
        commands::set(command_e::PROFILER, {.id = "profiler",
                                            .label = "Profiler",
                                            .checked = [](const editor_context_t&, u32) { return g_options.open; },
                                            .run =
                                                [](world_t&, editor_context_t&, const commands::request_t&)
                                            {
                                                g_options.open = !g_options.open;
                                                g_focus = g_options.open;
                                                settings::save();
                                            }});
    }

    const options_t& options() { return g_options; }

    void set_options(const options_t& options)
    {
        g_options = options;
        if (std::ranges::find(SPANS_S, g_options.span_s) == std::end(SPANS_S)) { g_options.span_s = 5; }
        if (g_options.gpu_mode != gpu_mode_e::FLAT) { g_options.gpu_mode = gpu_mode_e::TREE; }
        std::snprintf(g_filter.InputBuf, sizeof(g_filter.InputBuf), "%s", g_options.filter.c_str());
        g_filter.Build();
    }

    void draw()
    {
        const bool reading = g_options.open || scene_view::options().stats;
        // queries only while something reads them; turning them on starts their history empty
        gpu_timers::enable(reading);
        if (!reading)
        {
            if (g_reading)
            {
                reset_ring();
                resume();
                g_overlay.clear();
            }
            g_reading = false;
            return;
        }
        g_reading = true;

        pull();
        const f64 now = ImGui::GetTime();
        if (now >= g_next_refresh)
        {
            g_next_refresh = now + REFRESH_S;
            refresh_live();
            // paused: the window's memory holds too
            if (!g_paused) { refresh_memory(); }
            refresh_overlay();
        }

        if (g_options.open) { draw_window(); }
        else if (g_paused) { resume(); }
    }

    const std::string& overlay_line() { return g_overlay; }
} // namespace tau::editor::profiler
