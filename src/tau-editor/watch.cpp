#include "watch.h"

#include "imgui.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/scene_edit.h"
#include "tau-editor/settings.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/entity.h"
#include "tau/hash.h"
#include "tau/input.h"
#include "tau/reflection.h"
#include "tau/world.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <deque>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tau::editor::watch
{
    namespace
    {
        using reflection::kind_e;

        constexpr u32 SPANS[] = {2, 5, 10, 20};
        // the longest span: older samples go
        constexpr f64 KEEP_S = 20.0;

        struct sample_t
        {
            f64 t = 0.0;
            f32 v = 0.0f;
        };

        struct reading_t
        {
            bool found = false;
            // plotted: a vector's length, an enum's value, a bool's 0 / 1
            f32 value = 0.0f;
            std::string text;
            std::string label;
            // bools, integers and enums: drawn as steps
            bool steps = false;
        };

        struct row_t
        {
            target_t target;
            std::deque<sample_t> samples;
            reading_t last;
        };

        options_t g_options;
        std::vector<row_t> g_rows;
        bool g_focus = false;
        bool g_paused = false;
        // seconds sampled since Play started
        f64 g_clock = 0.0;
        // the time under the mouse in a plot, last frame's and this one's; < 0: none
        f64 g_hover_t = -1.0;
        f64 g_hover_next = -1.0;

        const reflection::field_t* field_named(const reflection::type_t& type, std::string_view name)
        {
            for (const reflection::field_t& f : type.fields)
            {
                if (f.name == name) { return &f; }
            }
            return nullptr;
        }

        std::string number(f64 v)
        {
            char buf[48];
            std::snprintf(buf, sizeof(buf), "%.3f", v);
            return buf;
        }

        std::string with_unit(std::string text, const unit_t& unit)
        {
            if (unit.symbol && unit.symbol[0] != '\0')
            {
                text += ' ';
                text += unit.symbol;
            }
            return text;
        }

        template <typename T>
        void integer(const void* data, const unit_t& unit, reading_t& r)
        {
            const T v = *static_cast<const T*>(data);
            r.value = static_cast<f32>(v);
            r.text = with_unit(std::to_string(v), unit);
            r.steps = true;
        }

        // false: not a kind it plots
        bool format(const reflection::type_t& type, const void* data, const unit_t& unit, reading_t& r)
        {
            const f32 scale = unit.display_scale;
            switch (type.kind)
            {
            case kind_e::BOOL:
            {
                const bool on = *static_cast<const bool*>(data);
                r.value = on ? 1.0f : 0.0f;
                r.text = on ? "on" : "off";
                r.steps = true;
                return true;
            }
            case kind_e::I8: integer<i8>(data, unit, r); return true;
            case kind_e::U8: integer<u8>(data, unit, r); return true;
            case kind_e::I16: integer<i16>(data, unit, r); return true;
            case kind_e::U16: integer<u16>(data, unit, r); return true;
            case kind_e::I32: integer<i32>(data, unit, r); return true;
            case kind_e::U32: integer<u32>(data, unit, r); return true;
            case kind_e::I64: integer<i64>(data, unit, r); return true;
            case kind_e::U64: integer<u64>(data, unit, r); return true;
            case kind_e::F32:
                r.value = *static_cast<const f32*>(data) * scale;
                r.text = with_unit(number(r.value), unit);
                return true;
            case kind_e::F64:
                r.value = static_cast<f32>(*static_cast<const f64*>(data) * scale);
                r.text = with_unit(number(*static_cast<const f64*>(data) * scale), unit);
                return true;
            case kind_e::VEC2:
            case kind_e::VEC3:
            case kind_e::VEC4:
            {
                const u32 lanes = reflection::layout_of(type.kind).count;
                const f32* v = static_cast<const f32*>(data);
                f32 sum = 0.0f;
                std::string text = "(";
                for (u32 i = 0; i < lanes; i++)
                {
                    const f32 x = v[i] * scale;
                    sum += x * x;
                    text += (i > 0 ? ", " : "") + number(x);
                }
                r.value = std::sqrt(sum);
                r.text = with_unit(text + ")  length " + number(r.value), unit);
                return true;
            }
            case kind_e::ENUM:
            {
                const i64 value = reflection::enum_value(type, data);
                const reflection::enumerator_t* e = type.enumerator_by_value(value);
                r.value = static_cast<f32>(value);
                r.text = e ? e->label : std::to_string(value);
                r.steps = true;
                return true;
            }
            default: return false;
            }
        }

        std::string missing_label(const target_t& target)
        {
            std::string label = target.component;
            for (const std::string& name : target.path) { label += " · " + name; }
            return label + "  (missing)";
        }

        // resolved every frame by name: no type or field pointer outlives a types build
        reading_t read(world_t& world, const target_t& target)
        {
            reading_t r;
            r.label = missing_label(target);
            const entity_ref_t entity = entity::find(world, target.entity);
            const reflection::type_t* type = reflection::find(hash_string(target.component));
            if (!entity.valid() || !type || !type->component || target.path.empty()) { return r; }
            void* object = type->component->get(world.registry, entity.id);
            if (!object) { return r; }

            std::string label = scene_edit::display_name(world, entity.id) + " · " + type->label;
            const reflection::field_t* field = nullptr;
            for (const std::string& name : target.path)
            {
                if (field)
                {
                    if (field->type->kind != kind_e::STRUCT || field->accessor()) { return r; }
                    object = static_cast<u8*>(object) + field->offset;
                }
                field = field_named(field ? *field->type : *type, name);
                if (!field) { return r; }
                label += " · ";
                label += field->label;
            }

            reflection::value_t copy;
            const void* data = static_cast<const u8*>(object) + field->offset;
            if (field->accessor())
            {
                copy = reflection::value_t(field->type);
                field->get(object, copy.data());
                data = copy.data();
            }
            reading_t found;
            found.label = std::move(label);
            found.found = format(*field->type, data, reflection::unit_of_field(*field, object), found);
            return found.found ? found : r;
        }

        void clear()
        {
            for (row_t& row : g_rows) { row.samples.clear(); }
            g_clock = 0.0;
            g_hover_t = -1.0;
        }

        void sample(world_t& world, bool recording)
        {
            for (row_t& row : g_rows)
            {
                row.last = read(world, row.target);
                if (!recording || !row.last.found) { continue; }
                row.samples.push_back({g_clock, row.last.value});
                while (!row.samples.empty() && row.samples.front().t < g_clock - KEEP_S) { row.samples.pop_front(); }
            }
        }

        // the sample nearest t, null: none
        const sample_t* nearest(const std::deque<sample_t>& samples, f64 t)
        {
            if (samples.empty()) { return nullptr; }
            const auto after =
                std::lower_bound(samples.begin(), samples.end(), t, [](const sample_t& s, f64 x) { return s.t < x; });
            if (after == samples.end()) { return &samples.back(); }
            if (after == samples.begin()) { return &*after; }
            const auto before = std::prev(after);
            return t - before->t <= after->t - t ? &*before : &*after;
        }

        void draw_plot(const row_t& row, f64 now, f64 span)
        {
            const f32 width = std::floor(ImGui::GetContentRegionAvail().x);
            const f32 height = std::floor(ImGui::GetTextLineHeight() * 4.0f);
            if (width < 8.0f) { return; }
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const ImVec2 end = {origin.x + width, origin.y + height};
            ImGui::InvisibleButton("##plot", {width, height});
            const bool hovered = ImGui::IsItemHovered();

            ImDrawList* draw = ImGui::GetWindowDrawList();
            draw->AddRectFilled(origin, end, ImGui::GetColorU32(ImGuiCol_FrameBg), ImGui::GetStyle().FrameRounding);

            const f64 start = now - span;
            if (hovered)
            {
                g_hover_next = start + static_cast<f64>(ImGui::GetIO().MousePos.x - origin.x) / width * span;
            }

            f32 lo = FLT_MAX;
            f32 hi = -FLT_MAX;
            for (const sample_t& s : row.samples)
            {
                if (s.t < start) { continue; }
                lo = std::min(lo, s.v);
                hi = std::max(hi, s.v);
            }
            if (lo > hi) { return; }
            // zero in view unless the values cross it
            if (lo >= 0.0f) { lo = 0.0f; }
            else if (hi <= 0.0f) { hi = 0.0f; }
            if (hi - lo < 1e-6f) { hi = lo + 1.0f; }

            const f32 pad = 3.0f;
            const auto x_of = [&](f64 t) { return origin.x + static_cast<f32>((t - start) / span) * width; };
            const auto y_of = [&](f32 v) { return end.y - pad - (v - lo) / (hi - lo) * (height - 2.0f * pad); };

            draw->PushClipRect(origin, end, true);
            if (lo < 0.0f && hi > 0.0f)
            {
                draw->AddLine({origin.x, y_of(0.0f)}, {end.x, y_of(0.0f)},
                              theme::color(theme::color_e::BORDER_ELEVATED));
            }

            static std::vector<ImVec2> points;
            points.clear();
            for (const sample_t& s : row.samples)
            {
                if (s.t < start) { continue; }
                const ImVec2 p = {x_of(s.t), y_of(s.v)};
                if (row.last.steps && !points.empty()) { points.push_back({p.x, points.back().y}); }
                points.push_back(p);
            }
            draw->AddPolyline(points.data(), static_cast<i32>(points.size()), theme::color(theme::color_e::ACCENT),
                              ImDrawFlags_None, 1.5f);

            char text[48];
            const ImU32 ink = theme::color(theme::color_e::TEXT_MUTED);
            const f32 line = ImGui::GetTextLineHeight();
            std::snprintf(text, sizeof(text), "%.2f", hi);
            draw->AddText({origin.x + 4.0f, origin.y + 1.0f}, ink, text);
            std::snprintf(text, sizeof(text), "%.2f", lo);
            draw->AddText({origin.x + 4.0f, end.y - line - 1.0f}, ink, text);

            // the time under the mouse, in every plot
            if (g_hover_t >= start && g_hover_t <= now)
            {
                const f32 x = x_of(g_hover_t);
                draw->AddLine({x, origin.y}, {x, end.y}, theme::color(theme::color_e::TEXT, 0.5f));
                if (const sample_t* s = nearest(row.samples, g_hover_t))
                {
                    std::snprintf(text, sizeof(text), "%.3f", s->v);
                    const f32 w = ImGui::CalcTextSize(text).x;
                    const f32 tx = x + 4.0f + w > end.x ? x - 4.0f - w : x + 4.0f;
                    draw->AddText({tx, origin.y + 1.0f}, theme::color(theme::color_e::TEXT), text);
                }
            }
            draw->PopClipRect();
            if (hovered && g_hover_t >= start) { ImGui::SetTooltip("%.2f s ago", now - g_hover_t); }
        }

        void draw_toolbar()
        {
            if (widgets::icon_button("##pause", g_paused ? "play" : "pause", g_paused ? "Resume" : "Pause the plots",
                                     g_paused ? widgets::button_e::TOGGLED : widgets::button_e::NORMAL, g_paused))
            {
                g_paused = !g_paused;
            }
            ImGui::SameLine();
            if (widgets::icon_button("##clear", "eraser", "Clear the plots")) { clear(); }
            ImGui::SameLine();

            char span[16];
            std::snprintf(span, sizeof(span), "%u s", g_options.span_s);
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 4.5f);
            if (ImGui::BeginCombo("##span", span))
            {
                for (const u32 s : SPANS)
                {
                    std::snprintf(span, sizeof(span), "%u s", s);
                    if (ImGui::Selectable(span, s == g_options.span_s))
                    {
                        g_options.span_s = s;
                        settings::save();
                    }
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered()) { ImGui::SetTooltip("The plots' span"); }
            ImGui::SameLine();
            if (widgets::checkbox("Hold on Escape", &g_options.hold_unfocused)) { settings::save(); }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("While playing, the plots hold while the game has no input (after Escape); a click "
                                  "in the view goes on");
            }
        }

        void draw_window(const editor_context_t& ctx, bool recording)
        {
            ImGui::SetNextWindowSize(ImVec2(ImGui::GetFontSize() * 30.0f, ImGui::GetFontSize() * 24.0f),
                                     ImGuiCond_FirstUseEver);
            if (std::exchange(g_focus, false)) { ImGui::SetNextWindowFocus(); }
            bool open = true;
            if (ImGui::Begin("Watch", &open))
            {
                draw_toolbar();
                ImGui::SameLine();
                const char* state = ctx.mode != editor_mode_e::PLAY ? "the last Play"
                                    : g_paused                      ? "paused"
                                    : recording                     ? "recording"
                                                                    : "held";
                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled("%s", state);
                ImGui::Separator();

                if (g_rows.empty()) { ImGui::TextDisabled("Right-click a field in the Inspector and pick Watch."); }

                const f64 span = static_cast<f64>(g_options.span_s);
                const f64 now = std::max(g_clock, span);
                std::optional<size_t> removed;
                for (size_t i = 0; i < g_rows.size(); i++)
                {
                    const row_t& row = g_rows[i];
                    ImGui::PushID(static_cast<i32>(i));

                    const f32 right = ImGui::GetContentRegionAvail().x;
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::color_vec(theme::color_e::TEXT_SECONDARY), "%s", row.last.label.c_str());
                    ImGui::SameLine(right - ImGui::GetFrameHeight() + ImGui::GetStyle().WindowPadding.x);
                    if (widgets::icon_button("##remove", "remove", "Stop watching")) { removed = i; }

                    f32 lo = FLT_MAX;
                    f32 hi = -FLT_MAX;
                    for (const sample_t& s : row.samples)
                    {
                        if (s.t < now - span) { continue; }
                        lo = std::min(lo, s.v);
                        hi = std::max(hi, s.v);
                    }
                    ImGui::TextUnformatted(row.last.found ? row.last.text.c_str() : "-");
                    if (lo <= hi)
                    {
                        ImGui::SameLine();
                        ImGui::TextDisabled("  min %.3f  max %.3f", lo, hi);
                    }
                    draw_plot(row, now, span);
                    ImGui::Spacing();
                    ImGui::PopID();
                }
                if (removed) { remove(g_rows[*removed].target); }
            }
            ImGui::End();
            if (!open)
            {
                g_options.open = false;
                settings::save();
            }
        }
    } // namespace

    void init()
    {
        using commands::command_e;
        commands::set(command_e::WATCH, {.id = "watch",
                                         .label = "Watch",
                                         .checked = [](const editor_context_t&, u32) { return g_options.open; },
                                         .run =
                                             [](world_t&, editor_context_t&, const commands::request_t&)
                                         {
                                             g_options.open = !g_options.open;
                                             g_focus = g_options.open;
                                             settings::save();
                                         }});
        // each Play's plots from its start
        events::on(events::event_e::PLAY_STARTING,
                   [](world_t&, editor_context_t&)
                   {
                       clear();
                       g_paused = false;
                   });
    }

    const options_t& options() { return g_options; }

    void set_options(const options_t& options)
    {
        g_options = options;
        if (std::ranges::find(SPANS, g_options.span_s) == std::end(SPANS)) { g_options.span_s = 10; }
    }

    std::vector<target_t> targets()
    {
        std::vector<target_t> out;
        for (const row_t& row : g_rows) { out.push_back(row.target); }
        return out;
    }

    void set_targets(const std::vector<target_t>& targets)
    {
        g_rows.clear();
        for (const target_t& target : targets) { g_rows.push_back({.target = target}); }
    }

    bool watchable(const reflection::type_t& type)
    {
        switch (type.kind)
        {
        case kind_e::BOOL:
        case kind_e::I8:
        case kind_e::U8:
        case kind_e::I16:
        case kind_e::U16:
        case kind_e::I32:
        case kind_e::U32:
        case kind_e::I64:
        case kind_e::U64:
        case kind_e::F32:
        case kind_e::F64:
        case kind_e::VEC2:
        case kind_e::VEC3:
        case kind_e::VEC4:
        case kind_e::ENUM: return true;
        default: return false;
        }
    }

    bool watched(const target_t& target)
    {
        return std::ranges::any_of(g_rows, [&](const row_t& row) { return row.target == target; });
    }

    void add(const target_t& target)
    {
        if (!watched(target)) { g_rows.push_back({.target = target}); }
        g_options.open = true;
        g_focus = true;
        settings::save();
    }

    void remove(const target_t& target)
    {
        std::erase_if(g_rows, [&](const row_t& row) { return row.target == target; });
        settings::save();
    }

    void draw(world_t& world, const editor_context_t& ctx)
    {
        if (!g_options.open) { return; }
        const bool playing = ctx.mode == editor_mode_e::PLAY;
        const bool held = g_options.hold_unfocused && !input::has_focus();
        const bool recording = playing && !g_paused && !held;
        if (recording) { g_clock += ImGui::GetIO().DeltaTime; }
        sample(world, recording);

        g_hover_t = g_hover_next;
        g_hover_next = -1.0;
        draw_window(ctx, recording);
    }
} // namespace tau::editor::watch
