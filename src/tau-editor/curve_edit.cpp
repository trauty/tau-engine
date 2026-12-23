#include "curve_edit.h"

#include "imgui.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/curve.h"
#include "tau/reflection.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace tau::editor::curve_edit
{
    namespace
    {
        // what a plot shows, kept while a key is dragged
        struct view_t
        {
            f32 x0 = 0.0f;
            f32 x1 = 1.0f;
            f32 y0 = 0.0f;
            f32 y1 = 1.0f;
        };

        // the plot being used: its key, -1 none
        struct drag_t
        {
            ImGuiID plot = 0;
            i32 key = -1;
            view_t view;
        };
        drag_t g_drag;

        struct area_t
        {
            ImVec2 min;
            ImVec2 max;
            view_t view;

            ImVec2 at(f32 x, f32 y) const
            {
                return {min.x + (x - view.x0) / (view.x1 - view.x0) * (max.x - min.x),
                        max.y - (y - view.y0) / (view.y1 - view.y0) * (max.y - min.y)};
            }
            f32 x(f32 screen) const { return view.x0 + (screen - min.x) / (max.x - min.x) * (view.x1 - view.x0); }
            f32 y(f32 screen) const { return view.y0 + (max.y - screen) / (max.y - min.y) * (view.y1 - view.y0); }
        };

        view_t view_of(const curve_t& c)
        {
            view_t v = {.y1 = 0.0f};
            if (!c.keys.empty())
            {
                v.x0 = std::min(0.0f, c.keys.front().at);
                v.x1 = std::max(1.0f, c.keys.back().at);
            }
            for (i32 i = 0; i <= 64; i++)
            {
                const f32 y = c.at(v.x0 + (v.x1 - v.x0) * static_cast<f32>(i) / 64.0f);
                v.y0 = std::min(v.y0, y);
                v.y1 = std::max(v.y1, y);
            }
            const f32 margin = v.y1 > v.y0 ? 0.08f * (v.y1 - v.y0) : 0.5f;
            v.y0 -= margin;
            v.y1 += margin;
            return v;
        }

        view_t view_of(const gradient_t& g)
        {
            if (g.keys.empty()) { return {}; }
            return {.x0 = std::min(0.0f, g.keys.front().at), .x1 = std::max(1.0f, g.keys.back().at)};
        }

        // the row's plot as an item, lines frame heights high
        area_t plot(const char* label, f32 lines, view_t view)
        {
            const std::string id = widgets::label_column(label);
            const ImVec2 size = {std::max(ImGui::GetContentRegionAvail().x, 1.0f), lines * ImGui::GetFrameHeight()};
            ImGui::InvisibleButton(id.c_str(), size,
                                   ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
            area_t area = {ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), view};
            if (g_drag.plot == ImGui::GetItemID() && ImGui::IsItemActive()) { area.view = g_drag.view; }
            ImDrawList* draw = ImGui::GetWindowDrawList();
            draw->AddRectFilled(area.min, area.max, theme::color(theme::color_e::CANVAS),
                                ImGui::GetStyle().FrameRounding);
            return area;
        }

        // the key of the plot (the last item) under the mouse, -1: none
        template <typename K, typename F>
        i32 key_under_mouse(const std::vector<K>& keys, const F& place)
        {
            if (!ImGui::IsItemHovered()) { return -1; }
            const f32 reach = 0.4f * ImGui::GetFrameHeight();
            const ImVec2 mouse = ImGui::GetIO().MousePos;
            i32 found = -1;
            f32 best = reach * reach;
            for (i32 i = 0; i < static_cast<i32>(keys.size()); i++)
            {
                const ImVec2 p = place(keys[static_cast<size_t>(i)]);
                const f32 d = (p.x - mouse.x) * (p.x - mouse.x) + (p.y - mouse.y) * (p.y - mouse.y);
                if (d <= best)
                {
                    best = d;
                    found = i;
                }
            }
            return found;
        }

        // which key the mouse has: taken with either button, held until the left one goes
        i32 dragged(i32 hovered, const area_t& area)
        {
            const ImGuiID id = ImGui::GetItemID();
            if (ImGui::IsItemClicked(ImGuiMouseButton_Left) || ImGui::IsItemClicked(ImGuiMouseButton_Right))
            {
                g_drag = {id, hovered, area.view};
            }
            const bool held =
                g_drag.plot == id && ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left);
            return held ? g_drag.key : -1;
        }

        // between its neighbours, so no key passes another
        template <typename K>
        void move(std::vector<K>& keys, size_t i, f32 at)
        {
            if (i > 0) { at = std::max(at, keys[i - 1].at); }
            if (i + 1 < keys.size()) { at = std::min(at, keys[i + 1].at); }
            keys[i].at = at;
        }

        template <typename K>
        void insert(std::vector<K>& keys, const K& key)
        { keys.insert(std::ranges::upper_bound(keys, key.at, {}, &K::at), key); }

        // the keys' own fields, put in order once nothing is held
        template <typename T>
        bool draw_keys(world_t& world, T& value)
        {
            // the plot does for most
            ImGui::SetNextItemOpen(false, ImGuiCond_Once);
            bool changed = panels::draw_fields(world, reflection::ref_of(value));
            using key_t = std::remove_reference_t<decltype(value.keys[0])>;
            if (!ImGui::IsAnyItemActive() && !std::ranges::is_sorted(value.keys, {}, &key_t::at))
            {
                curves::sort(value);
                changed = true;
            }
            return changed;
        }

        ImU32 shown(vec4 c)
        {
            const auto srgb = [](f32 v)
            {
                v = std::clamp(v, 0.0f, 1.0f);
                return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
            };
            return ImGui::ColorConvertFloat4ToU32({srgb(c.x), srgb(c.y), srgb(c.z), std::clamp(c.w, 0.0f, 1.0f)});
        }

        void draw_dot(ImVec2 at, bool lit)
        {
            const f32 r = 0.2f * ImGui::GetFrameHeight();
            ImDrawList* draw = ImGui::GetWindowDrawList();
            draw->AddCircleFilled(at, lit ? 1.3f * r : r,
                                  theme::color(lit ? theme::color_e::ACCENT_HOVER : theme::color_e::ACCENT));
            draw->AddCircle(at, lit ? 1.3f * r : r, theme::color(theme::color_e::CANVAS));
        }
    } // namespace

    void init()
    {
        panels::add_type_drawer(reflection::type_hash<curve_t>(), [](world_t& world, const char* label, void* value)
                                { return draw(world, label, *static_cast<curve_t*>(value)); });
        panels::add_type_drawer(reflection::type_hash<gradient_t>(), [](world_t& world, const char* label, void* value)
                                { return draw(world, label, *static_cast<gradient_t*>(value)); });
    }

    bool draw(world_t& world, const char* label, curve_t& curve, bool numbers)
    {
        ImGui::PushID(label);
        bool changed = false;
        const area_t area = plot(label, CURVE_LINES, view_of(curve));
        const auto place = [&](const curve_key_t& k) { return area.at(k.at, k.value); };
        const i32 hovered = key_under_mouse(curve.keys, place);
        const ImVec2 mouse = ImGui::GetIO().MousePos;

        if (const i32 held = dragged(hovered, area); held >= 0 && held < static_cast<i32>(curve.keys.size()))
        {
            const size_t i = static_cast<size_t>(held);
            move(curve.keys, i, area.x(mouse.x));
            curve.keys[i].value = area.y(mouse.y);
            changed = true;
        }
        if (hovered < 0 && ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))
        {
            insert(curve.keys, {.at = area.x(mouse.x), .value = area.y(mouse.y)});
            changed = true;
        }
        if (hovered >= 0 && ImGui::IsItemClicked(ImGuiMouseButton_Right)) { ImGui::OpenPopup("##key"); }
        if (ImGui::IsItemHovered() && ImGui::GetDragDropPayload() == nullptr && !ImGui::IsItemActive())
        {
            if (hovered >= 0)
            {
                const curve_key_t& k = curve.keys[static_cast<size_t>(hovered)];
                char text[64];
                std::snprintf(text, sizeof(text), "%.3g at %.3g", static_cast<f64>(k.value), static_cast<f64>(k.at));
                widgets::tooltip(text);
            }
            else
            {
                widgets::tooltip(
                    (std::string(label) + "\nDouble-click: a new key. Drag one, right-click it for its shape").c_str());
            }
        }

        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->PushClipRect(area.min, area.max, true);
        const ImVec2 zero = area.at(area.view.x0, 0.0f);
        draw->AddLine(zero, {area.max.x, zero.y}, theme::color(theme::color_e::BORDER));
        std::vector<ImVec2> line;
        for (f32 x = area.min.x; x <= area.max.x; x += 2.0f)
        {
            const f32 at = area.x(x);
            line.push_back({x, area.at(at, curve.at(at)).y});
        }
        draw->AddPolyline(line.data(), static_cast<i32>(line.size()), theme::color(theme::color_e::TEXT_SECONDARY), 0,
                          1.5f);
        for (i32 i = 0; i < static_cast<i32>(curve.keys.size()); i++)
        {
            draw_dot(place(curve.keys[static_cast<size_t>(i)]), i == hovered);
        }
        draw->PopClipRect();

        theme::push_zoom(1.0f);
        if (ImGui::BeginPopup("##key"))
        {
            const size_t i = static_cast<size_t>(std::max(g_drag.key, 0));
            if (i >= curve.keys.size()) { ImGui::CloseCurrentPopup(); }
            else
            {
                const reflection::type_t* shapes = reflection::type_of<curve_key_e>();
                for (const reflection::enumerator_t& e : shapes->enumerators)
                {
                    const curve_key_e shape = static_cast<curve_key_e>(e.value);
                    if (!ImGui::MenuItem(e.label, nullptr, curve.keys[i].shape == shape)) { continue; }
                    curve.keys[i].shape = shape;
                    changed = true;
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Remove"))
                {
                    curve.keys.erase(curve.keys.begin() + static_cast<std::ptrdiff_t>(i));
                    changed = true;
                }
            }
            ImGui::EndPopup();
        }
        theme::pop_zoom();
        changed = (numbers && draw_keys(world, curve)) || changed;
        ImGui::PopID();
        return changed;
    }

    bool draw(world_t& world, const char* label, gradient_t& gradient, bool numbers)
    {
        ImGui::PushID(label);
        bool changed = false;
        const area_t area = plot(label, GRADIENT_LINES, view_of(gradient));
        const f32 bar = area.max.y - 0.6f * ImGui::GetFrameHeight();
        const auto place = [&](const gradient_key_t& k)
        { return ImVec2{area.at(k.at, 0.0f).x, 0.5f * (bar + area.max.y)}; };
        const i32 hovered = key_under_mouse(gradient.keys, place);
        const ImVec2 mouse = ImGui::GetIO().MousePos;

        if (const i32 held = dragged(hovered, area); held >= 0 && held < static_cast<i32>(gradient.keys.size()))
        {
            move(gradient.keys, static_cast<size_t>(held), area.x(mouse.x));
            changed = true;
        }
        if (hovered < 0 && ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))
        {
            const f32 at = area.x(mouse.x);
            insert(gradient.keys, {.at = at, .color = gradient.at(at)});
            changed = true;
        }
        if (hovered >= 0 && ImGui::IsItemClicked(ImGuiMouseButton_Right)) { ImGui::OpenPopup("##key"); }
        if (hovered < 0 && ImGui::IsItemHovered() && !ImGui::IsItemActive())
        {
            widgets::tooltip(
                (std::string(label) + "\nDouble-click: a new key. Drag one, right-click it for its colour").c_str());
        }

        ImDrawList* draw = ImGui::GetWindowDrawList();
        for (f32 x = area.min.x; x < area.max.x; x += 2.0f)
        {
            draw->AddRectFilled({x, area.min.y}, {std::min(x + 2.0f, area.max.x), bar},
                                shown(gradient.at(area.x(x + 1.0f))));
        }
        for (i32 i = 0; i < static_cast<i32>(gradient.keys.size()); i++)
        {
            draw_dot(place(gradient.keys[static_cast<size_t>(i)]), i == hovered);
        }

        theme::push_zoom(1.0f);
        if (ImGui::BeginPopup("##key"))
        {
            const size_t i = static_cast<size_t>(std::max(g_drag.key, 0));
            if (i >= gradient.keys.size()) { ImGui::CloseCurrentPopup(); }
            else
            {
                ImGui::SetNextItemWidth(12.0f * ImGui::GetFrameHeight());
                changed = widgets::color_edit("Color", &gradient.keys[i].color.x, 4) || changed;
                if (ImGui::MenuItem("Remove"))
                {
                    gradient.keys.erase(gradient.keys.begin() + static_cast<std::ptrdiff_t>(i));
                    changed = true;
                }
            }
            ImGui::EndPopup();
        }
        theme::pop_zoom();
        changed = (numbers && draw_keys(world, gradient)) || changed;
        ImGui::PopID();
        return changed;
    }
} // namespace tau::editor::curve_edit
