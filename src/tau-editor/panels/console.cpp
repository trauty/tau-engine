#include "console.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/commands.h"
#include "tau-editor/game_code.h"
#include "tau-editor/icons.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace tau::editor::panels
{
    namespace
    {
        // tau::log keeps everything, so the panel pulls rather than being pushed to
        // nothing is lost between frames, and lines from before the first draw are already there
        struct console_state_t
        {
            u64 cursor = 0;
            std::vector<tau::log::entry_t> lines;

            std::vector<u32> visible; // indices into `lines` that pass the filters
            bool visible_dirty = true;

            // shown, and the lines held, by group_e
            bool shown[4] = {true, true, true, false};
            u32 counts[4] = {};
            char search[128] = {};
            bool autoscroll = true;
        };

        // the filter's groups: debug and trace are verbose, fatal goes with errors
        enum class group_e : u8
        {
            ERRORS,
            WARNINGS,
            INFO,
            VERBOSE,
        };

        console_state_t g_console;

        group_e group_of(tau::log::level_e level)
        {
            switch (level)
            {
            case tau::log::level_e::LOG_TRACE:
            case tau::log::level_e::LOG_DEBUG: return group_e::VERBOSE;
            case tau::log::level_e::LOG_WARN: return group_e::WARNINGS;
            case tau::log::level_e::LOG_ERROR:
            case tau::log::level_e::LOG_FATAL: return group_e::ERRORS;
            default: return group_e::INFO;
            }
        }

        constexpr const char* GROUP_ICONS[] = {"console.error", "console.warning", "console.info", "console.verbose"};

        size_t at(group_e group) { return static_cast<size_t>(group); }

        ImVec4 level_color(tau::log::level_e level)
        {
            using theme::color_e;
            switch (level)
            {
            case tau::log::level_e::LOG_TRACE: return theme::color_vec(color_e::TEXT_MUTED);
            case tau::log::level_e::LOG_DEBUG: return theme::color_vec(color_e::TEXT_SECONDARY);
            case tau::log::level_e::LOG_WARN: return theme::color_vec(color_e::WARNING_TEXT);
            case tau::log::level_e::LOG_ERROR:
            case tau::log::level_e::LOG_FATAL: return theme::color_vec(color_e::ERROR_TEXT);
            default: return theme::color_vec(color_e::TEXT);
            }
        }

        bool passes_filters(const tau::log::entry_t& entry)
        {
            if (!g_console.shown[at(group_of(entry.level))]) { return false; }
            if (g_console.search[0] == '\0') { return true; }

            return entry.message.find(g_console.search) != std::string::npos ||
                   entry.category.find(g_console.search) != std::string::npos;
        }

        void rebuild_visible()
        {
            g_console.visible.clear();
            for (u32 i = 0; i < static_cast<u32>(g_console.lines.size()); i++)
            {
                if (passes_filters(g_console.lines[i])) { g_console.visible.push_back(i); }
            }

            g_console.visible_dirty = false;
        }

        void pull_new_lines()
        {
            const size_t before = g_console.lines.size();
            tau::log::read_history(g_console.cursor, g_console.lines);

            if (g_console.lines.size() == before) { return; }
            for (size_t i = before; i < g_console.lines.size(); i++)
            {
                g_console.counts[at(group_of(g_console.lines[i].level))]++;
            }

            // only the new tail needs testing unless a filter changed
            if (g_console.visible_dirty)
            {
                rebuild_visible();
                return;
            }

            for (u32 i = static_cast<u32>(before); i < static_cast<u32>(g_console.lines.size()); i++)
            {
                if (passes_filters(g_console.lines[i])) { g_console.visible.push_back(i); }
            }
        }
        // a level group's switch: its icon and how many lines it holds, the icon in accent while there are some
        void level_toggle(group_e group, theme::color_e accent, const char* name)
        {
            using theme::color_e;
            bool& on = g_console.shown[at(group)];
            const u32 count = g_console.counts[at(group)];
            char text[16];
            std::snprintf(text, sizeof(text), "%u", count);
            const f32 icon = icons::size();
            const f32 pad = theme::space(theme::space_e::S);
            const f32 gap = theme::space(theme::space_e::XS);
            const ImVec2 text_size = ImGui::CalcTextSize(text);
            const ImVec2 size(pad + icon + gap + text_size.x + pad, ImGui::GetFrameHeight());
            const ImVec2 pos = ImGui::GetCursorScreenPos();
            const ImVec2 max(pos.x + size.x, pos.y + size.y);

            ImGui::PushID(static_cast<i32>(group));
            if (ImGui::InvisibleButton("##level", size))
            {
                on = !on;
                g_console.visible_dirty = true;
            }
            ImGui::PopID();

            ImDrawList* draw = ImGui::GetWindowDrawList();
            const f32 rounding = theme::radius(theme::radius_e::SMALL);
            if (on)
            {
                draw->AddRectFilled(pos, max, theme::color(color_e::SURFACE_ELEVATED), rounding);
                draw->AddRect(pos, max, theme::color(color_e::BORDER_ELEVATED), rounding);
            }
            if (ImGui::IsItemHovered()) { draw->AddRectFilled(pos, max, theme::color(color_e::HOVER), rounding); }
            const color_e glyph = !on ? color_e::TEXT_DISABLED : count > 0 ? accent : color_e::TEXT_MUTED;
            icons::draw(draw, GROUP_ICONS[at(group)], ImVec2(pos.x + pad + icon * 0.5f, pos.y + size.y * 0.5f), icon,
                        theme::color(glyph));
            draw->AddText(ImVec2(pos.x + pad + icon + gap, pos.y + std::round((size.y - text_size.y) * 0.5f)),
                          theme::color(on ? color_e::TEXT : color_e::TEXT_DISABLED), text);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
            {
                ImGui::SetTooltip("%s: %s", name, on ? "shown (click to hide)" : "hidden (click to show)");
            }
        }

        void draw_lines()
        {
            if (ImGui::BeginChild("##log", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None,
                                  ImGuiWindowFlags_HorizontalScrollbar))
            {
                ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 1.0f));

                // clipped: only rows on screen are laid out, so a full history draws as cheaply as an empty one
                ImGuiListClipper clipper;
                clipper.Begin(static_cast<int>(g_console.visible.size()));

                // the level's icon, the category, the message
                const f32 font = ImGui::GetFontSize();
                const f32 category_x = font + ImGui::GetStyle().ItemInnerSpacing.x;
                const f32 message_x = category_x + std::round(font * 7.0f);
                while (clipper.Step())
                {
                    for (i32 row = clipper.DisplayStart; row < clipper.DisplayEnd; row++)
                    {
                        const tau::log::entry_t& entry = g_console.lines[g_console.visible[row]];

                        const ImVec4 color = level_color(entry.level);
                        const f32 start = ImGui::GetCursorPosX();
                        const ImVec2 pos = ImGui::GetCursorScreenPos();
                        icons::draw(ImGui::GetWindowDrawList(), GROUP_ICONS[at(group_of(entry.level))],
                                    ImVec2(pos.x + font * 0.5f, pos.y + ImGui::GetTextLineHeight() * 0.5f), font,
                                    ImGui::GetColorU32(color));
                        ImGui::SetCursorPosX(start + category_x);
                        ImGui::PushStyleColor(ImGuiCol_Text, color);
                        ImGui::TextUnformatted(entry.category.c_str());
                        ImGui::SameLine(start + message_x);
                        ImGui::TextUnformatted(entry.message.c_str());
                        ImGui::PopStyleColor();
                    }
                }

                ImGui::PopStyleVar();

                if (g_console.autoscroll && ImGui::GetScrollY() >= ImGui::GetScrollMaxY())
                {
                    ImGui::SetScrollHereY(1.0f);
                }
            }
            ImGui::EndChild();
        }
    } // namespace

    void draw_log_view()
    {
        pull_new_lines();
        if (g_console.visible_dirty) { rebuild_visible(); }
        draw_lines();
    }

    void draw_console(world_t& world, editor_context_t& ctx)
    {
        (void)world;

        pull_new_lines();
        if (g_console.visible_dirty) { rebuild_visible(); }

        ImGui::Begin("Console");

        commands::icon_button(ctx, commands::command_e::RECOMPILE);

        if (game_code::building())
        {
            ImGui::SameLine();
            ImGui::ProgressBar(-1.0f * (float)ImGui::GetTime(), ImVec2(ImGui::GetFontSize() * 10.0f, 0.0f),
                               game_code::cancelling() ? "cancelling..." : "building...");

            ImGui::SameLine();
            commands::icon_button(ctx, commands::command_e::CANCEL_BUILD);
        }

        const f32 tight = theme::space(theme::space_e::XXS);
        ImGui::SameLine(0.0f, theme::space(theme::space_e::L));
        level_toggle(group_e::ERRORS, theme::color_e::ERROR_BASE, "Errors");
        ImGui::SameLine(0.0f, tight);
        level_toggle(group_e::WARNINGS, theme::color_e::WARNING_BASE, "Warnings");
        ImGui::SameLine(0.0f, tight);
        level_toggle(group_e::INFO, theme::color_e::TEXT_SECONDARY, "Info");
        ImGui::SameLine(0.0f, tight);
        {
            bool& verbose = g_console.shown[at(group_e::VERBOSE)];
            char tip[64];
            std::snprintf(tip, sizeof(tip), "Debug and trace lines (%u): %s", g_console.counts[at(group_e::VERBOSE)],
                          verbose ? "shown" : "hidden");
            if (widgets::icon_button("##verbose", GROUP_ICONS[at(group_e::VERBOSE)], tip, widgets::button_e::NORMAL,
                                     verbose))
            {
                verbose = !verbose;
                g_console.visible_dirty = true;
            }
        }

        ImGui::SameLine(0.0f, theme::space(theme::space_e::L));
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 14.0f);
        if (ImGui::InputTextWithHint("##search", "filter", g_console.search, IM_ARRAYSIZE(g_console.search)))
        {
            g_console.visible_dirty = true;
        }

        ImGui::SameLine(0.0f, tight);
        if (widgets::icon_button("##clear", "console.clear", "Clear"))
        {
            // only what is shown, the log file and the engine's history are the record
            g_console.lines.clear();
            g_console.visible.clear();
            std::fill(std::begin(g_console.counts), std::end(g_console.counts), 0u);
        }

        ImGui::SameLine(0.0f, tight);
        if (widgets::icon_button("##follow", "console.follow", "Follow: keep the newest line in view",
                                 widgets::button_e::NORMAL, g_console.autoscroll))
        {
            g_console.autoscroll = !g_console.autoscroll;
        }

        ImGui::SameLine();
        ImGui::TextDisabled("%zu / %zu", g_console.visible.size(), g_console.lines.size());

        if (g_console.visible_dirty) { rebuild_visible(); }

        ImGui::Separator();

        draw_lines();

        ImGui::End();
    }
} // namespace tau::editor::panels
