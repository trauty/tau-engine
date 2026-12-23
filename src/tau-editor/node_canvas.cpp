#include "node_canvas.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/icons.h"
#include "tau-editor/theme.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <utility>

namespace tau::editor::node_canvas
{
    namespace
    {
        using drag_e = canvas_t::drag_e;
        using rect_e = canvas_t::rect_e;
        using theme::color_e;

        // 0.25 .. 2
        constexpr i32 MIN_STEP = -8;
        constexpr i32 MAX_STEP = 4;
        // of the graph: what a dragged node keeps to, Alt: anywhere
        constexpr f32 GRID = 8.0f;
        constexpr f32 DOTS = 24.0f;
        // fonts smaller than this are not drawn as rows, and not what a graph opens with
        constexpr f32 READABLE = 7.0f;
        constexpr f32 COMFORTABLE = 9.0f;
        constexpr f32 DRAG_START = 4.0f;
        // of a group's frame around its nodes, in the graph
        constexpr f32 GROUP_SIDE = 16.0f;
        constexpr f32 GROUP_GAP = 8.0f;

        // seconds the mouse rests on a title before its tooltip
        constexpr f32 HINT_AFTER = 0.5f;

        // a node's draw channels
        enum channel_e : i32
        {
            BODY,
            // the titles' lines, a selected part
            LINES,
            CONTENT,
            CHANNELS,
        };

        // the canvas between begin and end
        struct frame_t
        {
            canvas_t* canvas = nullptr;
            events_t events;
            ImDrawList* draw = nullptr;
            ImGuiWindow* hovered_window = nullptr;
            ImVec2 origin;
            ImVec2 max;
            f32 scale = 1.0f;
            f32 em = 0.0f;
            bool readable = true;
            bool hovered = false;
            bool on_background = false;
            // the topmost node under the mouse
            u32 top = 0;
            u32 drawn = 0;

            // the node being drawn
            u32 node = 0;
            u32 part = 0;
            u32 list = 0;
            u32 index = 0;
            bool seen = false;
            bool wrong = false;
            ImVec2 min;
            f32 width = 0.0f;
            f32 y = 0.0f;
            f32 part_y = 0.0f;
            // the last title or row
            ImVec2 line_min;
            ImVec2 line_max;
            f32 line_middle = 0.0f;
            f32 work_min = 0.0f;
            f32 work_max = 0.0f;
            f32 content_max = 0.0f;
            // a frame waits for the sizes of its nodes
            bool unsized = false;
        };

        frame_t f;
        // groups under links under nodes; a node's own channels
        enum layer_e : i32
        {
            GROUPS,
            LINKS,
            NODES,
            LAYERS,
        };
        ImDrawListSplitter g_layers;
        ImDrawListSplitter g_channels;

        vec2 plus(vec2 a, vec2 b) { return {a.x + b.x, a.y + b.y}; }
        vec2 minus(vec2 a, vec2 b) { return {a.x - b.x, a.y - b.y}; }

        ImVec2 to_screen(vec2 p)
        {
            const vec2 c = f.canvas->corner;
            return {f.origin.x + (p.x - c.x) * f.scale, f.origin.y + (p.y - c.y) * f.scale};
        }

        bool overlaps(ImVec2 min, ImVec2 max)
        { return max.x >= f.origin.x && max.y >= f.origin.y && min.x <= f.max.x && min.y <= f.max.y; }

        bool contains(const canvas_t::rect_t& r, vec2 p)
        { return p.x >= r.min.x && p.y >= r.min.y && p.x < r.max.x && p.y < r.max.y; }

        // a link between the two, whichever way it was drawn
        std::optional<link_t> between(const pin_t& a, const pin_t& b)
        {
            if (a.output == b.output || a.node == b.node) { return std::nullopt; }
            const link_t link = a.output ? link_t{a, b} : link_t{b, a};
            const canvas_t& c = *f.canvas;
            return !c.fits || c.fits(link) ? std::optional(link) : std::nullopt;
        }

        bool adding()
        {
            const ImGuiIO& io = ImGui::GetIO();
            return io.KeyCtrl || io.KeyShift;
        }

        void press(u32 id, rect_e of, std::string_view label)
        {
            canvas_t& c = *f.canvas;
            const bool was = c.is_selected(id);
            c.drag = {.kind = drag_e::PRESSED, .id = id, .of = of, .from = to_graph(ImGui::GetMousePos())};
            if (id == 0) { return; }
            f.events.picked = true;
            c.drag.label = label;
            c.drag.at = c.rects[id].min;
            if (f.node != 0) { c.raise(f.node); }
            if (adding() && was) { std::erase(c.selected, id); }
            else if (adding()) { c.selected.push_back(id); }
            else if (!was) { c.select(id); }
            c.drag.again = was && !adding();
        }

        void select_group(u32 id, std::span<const u32> nodes)
        {
            canvas_t& c = *f.canvas;
            if (!adding()) { c.clear_selection(); }
            for (const u32 node : nodes)
            {
                if (!c.is_selected(node)) { c.selected.push_back(node); }
            }
            std::erase(c.selected, id);
            c.selected.push_back(id);
        }

        // at: the left top corner of its nodes
        void press_group(u32 id, std::string_view label, std::span<const u32> nodes, vec2 at)
        {
            canvas_t& c = *f.canvas;
            const bool was = c.is_selected(id);
            press(id, rect_e::GROUP, label);
            // as far as a node of it is moved, so they stay on the grid
            c.drag.at = at;
            if (!was || !adding())
            {
                select_group(id, nodes);
                return;
            }
            std::erase_if(c.selected, [nodes](u32 s) { return std::ranges::find(nodes, s) != nodes.end(); });
        }

        // --- the view

        void move_view(canvas_t& c)
        {
            const ImGuiIO& io = ImGui::GetIO();
            if (f.hovered && io.MouseWheel != 0.0f)
            {
                c.wheel += io.MouseWheel;
                const i32 steps = static_cast<i32>(c.wheel);
                c.wheel -= static_cast<f32>(steps);
                const i32 to = std::clamp(c.zoom_step + steps, MIN_STEP, MAX_STEP);
                if (to != c.zoom_step)
                {
                    const vec2 under = to_graph(io.MousePos);
                    f.scale *= zoom_of(to) / zoom_of(c.zoom_step);
                    c.zoom_step = to;
                    c.corner = {under.x - (io.MousePos.x - f.origin.x) / f.scale,
                                under.y - (io.MousePos.y - f.origin.y) / f.scale};
                }
            }

            for (const i32 button : {ImGuiMouseButton_Middle, ImGuiMouseButton_Right})
            {
                if (f.hovered && ImGui::IsMouseClicked(button)) { c.pan = button; }
            }
            if (c.pan < 0) { return; }
            if (ImGui::IsMouseDragging(c.pan, DRAG_START))
            {
                const ImVec2 by = ImGui::GetMouseDragDelta(c.pan, DRAG_START);
                ImGui::ResetMouseDragDelta(c.pan);
                c.corner = {c.corner.x - by.x / f.scale, c.corner.y - by.y / f.scale};
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
            }
        }

        // while something is dragged past the edge
        void follow_drag(canvas_t& c)
        {
            if (c.drag.kind == drag_e::NONE || c.drag.kind == drag_e::PRESSED) { return; }
            const ImVec2 mouse = ImGui::GetMousePos();
            const auto past = [](f32 at, f32 low, f32 high)
            {
                return at < low ? std::max(at - low, -40.0f) : at > high ? std::min(at - high, 40.0f) : 0.0f;
            };
            const f32 inset = f.em * 1.5f;
            const f32 rate = 15.0f * std::min(ImGui::GetIO().DeltaTime, 0.05f) / f.scale;
            c.corner.x += past(mouse.x, f.origin.x + inset, f.max.x - inset) * rate;
            c.corner.y += past(mouse.y, f.origin.y + inset, f.max.y - inset) * rate;
        }

        void show(canvas_t& c)
        {
            using show_e = canvas_t::show_e;
            if (c.show == show_e::AS_IS || !c.measured) { return; }
            const show_e what = std::exchange(c.show, show_e::AS_IS);
            const f32 at_one = f.scale / zoom_of(c.zoom_step);
            const auto readable = [](i32 step) { return ImGui::GetFontSize() * zoom_of(step) >= COMFORTABLE; };
            if (what == show_e::TITLE)
            {
                const auto r = c.rects.find(c.renaming);
                if (r == c.rects.end()) { return; }
                while (c.zoom_step < 0 && !readable(c.zoom_step)) { c.zoom_step++; }
                f.scale = at_one * zoom_of(c.zoom_step);
                c.corner = {r->second.min.x - 0.25f * (f.max.x - f.origin.x) / f.scale,
                            r->second.min.y - 0.25f * (f.max.y - f.origin.y) / f.scale};
                return;
            }
            const bool all = what != show_e::SELECTED || c.selected.empty();
            vec2 min = {1e9f, 1e9f};
            vec2 max = {-1e9f, -1e9f};
            for (const auto& [id, r] : c.rects)
            {
                if (all ? r.kind == rect_e::PART : !c.is_selected(id)) { continue; }
                min = {std::min(min.x, r.min.x), std::min(min.y, r.min.y)};
                max = {std::max(max.x, r.max.x), std::max(max.y, r.max.y)};
            }
            if (min.x > max.x) { return; }

            const f32 margin = theme::space(theme::space_e::XXL);
            const auto step_in = [&](vec2 size)
            {
                const auto fits = [&](i32 step)
                {
                    const f32 scale = at_one * zoom_of(step);
                    return (max.x - min.x) * scale <= std::max(size.x - 2.0f * margin, 16.0f) &&
                           (max.y - min.y) * scale <= std::max(size.y - 2.0f * margin, 16.0f);
                };
                i32 step = 0;
                while (step > MIN_STEP && !fits(step) && (what != show_e::START || readable(step - 1))) { step--; }
                return step;
            };
            // left of what covers the corner or above it, where they are larger
            vec2 room = {f.max.x - f.origin.x, f.max.y - f.origin.y};
            if (c.covered.x > 0.0f && c.covered.y > 0.0f)
            {
                const vec2 left = {room.x - c.covered.x, room.y};
                const vec2 above = {room.x, room.y - c.covered.y};
                room = step_in(above) > step_in(left) ? above : left;
            }
            c.zoom_step = step_in(room);
            f.scale = at_one * zoom_of(c.zoom_step);
            // its middle, or from its left top corner what is larger than the view
            const vec2 view = {room.x / f.scale, room.y / f.scale};
            const auto from = [&](f32 low, f32 high, f32 size)
            { return high - low <= size ? (low + high - size) * 0.5f : low - margin / f.scale; };
            c.corner = {from(min.x, max.x, view.x), from(min.y, max.y, view.y)};
        }

        void draw_dots()
        {
            f32 step = DOTS * f.scale;
            while (step < DOTS) { step *= 2.0f; }
            const vec2 c = f.canvas->corner;
            const auto first = [step](f32 at) { return std::ceil(at / step) * step - at; };
            const f32 x0 = f.origin.x + first(c.x * f.scale);
            const f32 y0 = f.origin.y + first(c.y * f.scale);
            const f32 size = std::max(1.0f, std::round(theme::space(theme::space_e::XXS)));
            const ImU32 color = theme::color(color_e::BORDER);
            for (f32 y = y0; y < f.max.y; y += step)
            {
                for (f32 x = x0; x < f.max.x; x += step) { f.draw->AddRectFilled({x, y}, {x + size, y + size}, color); }
            }
        }

        // --- a node's lines

        void set_line(f32 height)
        {
            f.line_min = {f.min.x, f.y};
            f.line_max = {f.min.x + f.width, f.y + height};
            f.line_middle = f.y + ImGui::GetFrameHeight() * 0.5f;
            f.y += height;
        }

        bool line_seen() { return f.seen && overlaps(f.line_min, f.line_max); }

        void rename_field(u32 id, f32 x, f32 right)
        {
            canvas_t& c = *f.canvas;
            ImGui::SetCursorScreenPos({x, f.line_min.y});
            ImGui::SetNextItemWidth(std::max(right - x, 1.0f));
            if (std::exchange(c.rename_focus, false)) { ImGui::SetKeyboardFocusHere(); }
            const bool entered =
                ImGui::InputText("##rename", c.rename_text, sizeof(c.rename_text),
                                 ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
            const bool left = ImGui::IsItemDeactivated();
            if (!entered && !left) { return; }
            c.renaming = 0;
            if (!entered && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) { return; }
            f.events.renamed = c.rename_text;
            f.events.node = id;
        }

        void title_line(u32 id, const title_t& title, bool part)
        {
            canvas_t& c = *f.canvas;
            const f32 height = ImGui::GetFrameHeight();
            set_line(height);
            f.wrong = f.wrong || (!part && !title.wrong.empty());
            if (!line_seen()) { return; }

            g_channels.SetCurrentChannel(f.draw, LINES);
            const ImU32 fill = title.color != 0 ? title.color : theme::color(color_e::SURFACE_ELEVATED);
            if (part)
            {
                const f32 inset = theme::space(theme::space_e::XS);
                f.draw->AddRectFilled({f.line_min.x + inset, f.line_min.y}, {f.line_max.x - inset, f.line_max.y}, fill,
                                      theme::radius(theme::radius_e::SMALL));
            }
            else
            {
                f.draw->AddRectFilled(f.line_min, f.line_max, fill, theme::radius(theme::radius_e::MEDIUM),
                                      title.folded ? 0 : ImDrawFlags_RoundCornersTop);
            }
            g_channels.SetCurrentChannel(f.draw, CONTENT);

            const bool on = ImGui::IsItemHovered() || f.top == f.node;
            const bool over = on && ImGui::IsMouseHoveringRect(f.line_min, f.line_max) && f.hovered;
            const f32 pad = theme::space(theme::space_e::M);
            f32 x = f.line_min.x + pad + (part ? theme::space(theme::space_e::XS) : 0.0f);
            f32 right = f.line_max.x - pad;
            const f32 size = icons::size();
            if (title.can_fold && f.readable)
            {
                ImGui::SetCursorScreenPos({x - pad * 0.5f, f.line_min.y});
                if (ImGui::InvisibleButton("##fold", {size + pad * 0.5f, height}))
                {
                    f.events.folded = !title.folded;
                    f.events.node = id;
                }
                const bool lit = ImGui::IsItemHovered();
                icons::draw(f.draw, title.folded ? "caret-right" : "caret-down", {x + size * 0.4f, f.line_middle},
                            size * 0.8f, theme::color(lit ? color_e::TEXT : color_e::TEXT_MUTED));
            }
            // the parts' labels in line
            if (part || title.can_fold) { x += size; }
            if (!title.wrong.empty())
            {
                right -= size;
                icons::draw(f.draw, "console.warning", {right + size * 0.5f, f.line_middle}, size,
                            theme::color(color_e::WARNING_TEXT));
            }
            if (!title.icon.empty())
            {
                icons::draw(f.draw, title.icon, {x + size * 0.5f, f.line_middle}, size,
                            theme::color(color_e::TEXT_SECONDARY));
                x += size + ImGui::GetStyle().ItemInnerSpacing.x;
            }
            if (c.renaming == id && f.readable)
            {
                rename_field(id, x, right);
                return;
            }

            ImFont* heading = part ? nullptr : theme::heading_font();
            if (heading) { ImGui::PushFont(heading, 0.0f); }
            const char* begin = title.label.data();
            const char* end = begin + title.label.size();
            const ImVec2 text = ImGui::CalcTextSize(begin, end);
            if (!title.label.empty())
            {
                ImGui::RenderTextEllipsis(f.draw, {x, std::round(f.line_middle - text.y * 0.5f)}, {right, f.line_max.y},
                                          right, begin, end, &text);
            }
            if (heading) { ImGui::PopFont(); }

            if (!over || c.drag.kind > drag_e::PRESSED || ImGui::IsAnyItemActive()) { return; }
            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && ImGui::GetMousePos().x >= x)
            {
                if (title.name) { c.rename(id, *title.name); }
                else if (title.can_fold)
                {
                    f.events.folded = !title.folded;
                    f.events.node = id;
                }
            }
            if (title.tooltip.empty() && title.wrong.empty() && text.x <= right - x) { return; }
            const ImGuiIO& io = ImGui::GetIO();
            if (c.hinted != id || (c.hint_after > 0.0f && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)))
            {
                c.hint_after = HINT_AFTER;
            }
            c.hinted = id;
            c.hint_frame = c.frame;
            c.hint_after -= io.DeltaTime;
            if (c.hint_after > 0.0f) { return; }
            theme::push_zoom(1.0f);
            if (ImGui::BeginTooltip())
            {
                ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.0f);
                ImGui::TextUnformatted(begin, end);
                if (!title.tooltip.empty())
                {
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(color_e::TEXT_SECONDARY));
                    ImGui::TextUnformatted(title.tooltip.data(), title.tooltip.data() + title.tooltip.size());
                    ImGui::PopStyleColor();
                }
                if (!title.wrong.empty())
                {
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(color_e::WARNING_TEXT));
                    ImGui::TextUnformatted(title.wrong.data(), title.wrong.data() + title.wrong.size());
                    ImGui::PopStyleColor();
                }
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
            theme::pop_zoom();
        }

        // what it covers, for the next frame
        void keep_rect(u32 id, f32 top, rect_e kind)
        {
            canvas_t::rect_t& r = f.canvas->rects[id];
            r.min = to_graph({f.min.x, top});
            r.max = to_graph({f.min.x + f.width, f.y});
            r.kind = kind;
            r.frame = f.canvas->frame;
            r.drawn = f.drawn;
        }

        void add_slot()
        {
            f.canvas->slots.push_back({
                {f.node, f.list, f.index},
                {f.min.x, f.y},
                f.min.x + f.width
            });
        }

        // --- links

        struct curve_line_t
        { ImVec2 p[4]; };

        curve_line_t curve_of(ImVec2 from, ImVec2 to)
        {
            const f32 across = std::abs(to.x - from.x);
            const f32 down = std::abs(to.y - from.y);
            const f32 reach =
                std::clamp(across * 0.5f, f.em * 1.5f, f.em * 12.0f) + (to.x < from.x ? down * 0.1f : 0.0f);
            return {
                {from, {from.x + reach, from.y}, {to.x - reach, to.y}, to}
            };
        }

        void draw_curve(const curve_line_t& l, ImU32 color, f32 width)
        { f.draw->AddBezierCubic(l.p[0], l.p[1], l.p[2], l.p[3], color, width); }

        f32 distance_to(const curve_line_t& l, ImVec2 p)
        {
            ImRect box(l.p[0], l.p[0]);
            for (const ImVec2 q : l.p) { box.Add(q); }
            box.Expand(f.em);
            if (!box.Contains(p)) { return 1e9f; }
            const ImVec2 near = ImBezierCubicClosestPointCasteljau(l.p[0], l.p[1], l.p[2], l.p[3], p,
                                                                   ImGui::GetStyle().CurveTessellationTol);
            return std::hypot(near.x - p.x, near.y - p.y);
        }

        u64 key_of(const pin_t& pin) { return (u64(pin.node) << 32 | pin.name) ^ (pin.output ? u64(1) << 63 : 0); }

        const canvas_t::drawn_pin_t* drawn_pin(const pin_t& pin)
        {
            const std::vector<canvas_t::drawn_pin_t>& pins = f.canvas->pins;
            const auto key = [](const canvas_t::drawn_pin_t& p) { return key_of(p.pin); };
            const auto it = std::ranges::lower_bound(pins, key_of(pin), {}, key);
            return it != pins.end() && it->pin == pin ? &*it : nullptr;
        }

        // the one under the mouse, where nothing lies over it
        const canvas_t::drawn_link_t* draw_links()
        {
            canvas_t& c = *f.canvas;
            const ImVec2 mouse = ImGui::GetMousePos();
            const canvas_t::drawn_link_t* under = nullptr;
            f32 best = f.em * 0.5f;
            const f32 width = std::max(1.5f, 2.0f * f.scale);
            const bool idle = c.drag.kind == drag_e::NONE || c.drag.kind == drag_e::PRESSED;
            for (const canvas_t::drawn_link_t& l : c.links)
            {
                const canvas_t::drawn_pin_t* from = drawn_pin(l.link.from);
                const canvas_t::drawn_pin_t* to = drawn_pin(l.link.to);
                if (!from || !to || !f.on_background || !idle) { continue; }
                if (const f32 d = distance_to(curve_of(from->at, to->at), mouse); d < best)
                {
                    best = d;
                    under = &l;
                }
            }
            for (const canvas_t::drawn_link_t& l : c.links)
            {
                // it follows the mouse
                if (c.drag.kind == drag_e::LINK && c.drag.taken == l.link) { continue; }
                const canvas_t::drawn_pin_t* from = drawn_pin(l.link.from);
                const canvas_t::drawn_pin_t* to = drawn_pin(l.link.to);
                if (!from && !to) { continue; }
                if (!from || !to)
                {
                    // its other end is gone
                    const ImVec2 at = from ? from->at : to->at;
                    const f32 out = from ? f.em * 2.0f : -f.em * 2.0f;
                    f.draw->AddLine(at, {at.x + out, at.y}, theme::color(color_e::ERROR_TEXT), width);
                    f.draw->AddCircleFilled({at.x + out, at.y}, width * 1.5f, theme::color(color_e::ERROR_TEXT));
                    continue;
                }
                const curve_line_t line = curve_of(from->at, to->at);
                ImRect box(line.p[0], line.p[0]);
                for (const ImVec2 q : line.p) { box.Add(q); }
                if (!overlaps(box.Min, box.Max)) { continue; }
                const bool selected = std::ranges::find(c.selected_links, l.link.to) != c.selected_links.end();
                if (selected || &l == under)
                {
                    draw_curve(line, theme::color(selected ? color_e::ACCENT_HOVER : color_e::TEXT, 0.7f),
                               width + 4.0f);
                }
                const bool faded = from->faded && to->faded;
                draw_curve(line, faded ? ImGui::GetColorU32(l.color, 0.35f) : l.color, width);
            }
            return under;
        }

        // the pin a dragged link would take: one close by, else one whose line the mouse is on
        const canvas_t::drawn_pin_t* pin_for(const canvas_t::drag_t& drag)
        {
            const ImVec2 mouse = ImGui::GetMousePos();
            const canvas_t::drawn_pin_t* found = nullptr;
            f32 best = f.em * 1.2f;
            for (const canvas_t::drawn_pin_t& p : f.canvas->pins)
            {
                const f32 d = std::hypot(p.at.x - mouse.x, p.at.y - mouse.y);
                if (d >= best || !between(drag.pin, p.pin)) { continue; }
                best = d;
                found = &p;
            }
            if (found) { return found; }
            for (const canvas_t::drawn_pin_t& p : f.canvas->pins)
            {
                const bool on =
                    mouse.x >= p.row_min.x && mouse.x < p.row_max.x && mouse.y >= p.row_min.y && mouse.y < p.row_max.y;
                if (on && p.pin.node != drag.pin.node && between(drag.pin, p.pin)) { return &p; }
            }
            return nullptr;
        }

        void say(const std::string& text, color_e color)
        {
            theme::push_zoom(1.0f);
            if (ImGui::BeginTooltip())
            {
                ImGui::PushTextWrapPos(ImGui::GetFontSize() * 24.0f);
                ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(color));
                ImGui::TextUnformatted(text.c_str());
                ImGui::PopStyleColor();
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
            theme::pop_zoom();
        }

        void drag_link(canvas_t& c, bool done)
        {
            const canvas_t::drag_t& d = c.drag;
            const ImVec2 mouse = ImGui::GetMousePos();
            const canvas_t::drawn_pin_t* own = drawn_pin(d.pin);
            const canvas_t::drawn_pin_t* to = pin_for(d);
            const std::optional<link_t> link = to ? between(d.pin, to->pin) : std::nullopt;
            const bool same = link && d.taken == link;
            if (link && !same && c.asked != link)
            {
                c.asked = link;
                c.answer = c.refuses ? c.refuses(*link) : std::string();
            }
            const bool refused = link && !same && !c.answer.empty();
            if (own)
            {
                const ImVec2 end = to ? to->at : mouse;
                const curve_line_t line = d.pin.output ? curve_of(own->at, end) : curve_of(end, own->at);
                draw_curve(line, refused ? theme::color(color_e::ERROR_TEXT) : own->color,
                           std::max(2.0f, 2.5f * f.scale));
                if (to)
                {
                    f.draw->AddCircle(to->at, f.em * 0.55f,
                                      theme::color(refused ? color_e::ERROR_TEXT : color_e::ACCENT_HOVER), 0, 2.0f);
                }
            }
            if (refused) { say(c.answer, color_e::ERROR_TEXT); }
            if (!done) { return; }

            c.asked.reset();
            if (same || refused) { return; }
            if (link) { f.events.linked = link; }
            if (d.taken) { f.events.unlinked = d.taken; }
            else if (!link && f.on_background)
            {
                f.events.loose = d.pin;
                f.events.at = to_graph(mouse);
            }
        }

        void drag_part(canvas_t& c, bool done)
        {
            const ImVec2 mouse = ImGui::GetMousePos();
            const canvas_t::drawn_slot_t* to = nullptr;
            f32 best = 1e9f;
            for (const canvas_t::drawn_slot_t& s : c.slots)
            {
                if (mouse.x < s.from.x || mouse.x > s.right) { continue; }
                const f32 d = std::abs(mouse.y - s.from.y);
                if (d >= best || (c.takes && !c.takes(c.drag.id, s.place))) { continue; }
                best = d;
                to = &s;
            }
            if (to && best > f.em * 6.0f) { to = nullptr; }
            if (to)
            {
                f.draw->AddLine(to->from, {to->right, to->from.y}, ImGui::GetColorU32(ImGuiCol_DragDropTarget),
                                std::max(2.0f, 3.0f * f.scale));
            }
            say(c.drag.label, to ? color_e::TEXT : color_e::TEXT_DISABLED);
            if (done && to)
            {
                f.events.placed = to->place;
                f.events.part = c.drag.id;
            }
        }

        void drag_box(canvas_t& c)
        {
            const vec2 now = to_graph(ImGui::GetMousePos());
            const vec2 min = {std::min(now.x, c.drag.from.x), std::min(now.y, c.drag.from.y)};
            const vec2 max = {std::max(now.x, c.drag.from.x), std::max(now.y, c.drag.from.y)};
            c.selected = c.drag.before;
            for (const auto& [id, r] : c.rects)
            {
                const bool in = r.kind == rect_e::NODE && r.max.x >= min.x && r.max.y >= min.y && r.min.x <= max.x &&
                                r.min.y <= max.y;
                if (in && !c.is_selected(id)) { c.selected.push_back(id); }
            }
            f.draw->AddRectFilled(to_screen(min), to_screen(max), theme::color(color_e::INFO_SUBTLE));
            f.draw->AddRect(to_screen(min), to_screen(max), theme::color(color_e::INFO_BASE));
        }

        void start_drag(canvas_t& c)
        {
            canvas_t::drag_t& d = c.drag;
            if (d.id == 0)
            {
                d.kind = drag_e::BOX;
                if (!adding()) { c.clear_selection(); }
                d.before = c.selected;
                return;
            }
            if (!c.is_selected(d.id)) { c.select(d.id); }
            d.kind = d.of == rect_e::PART ? drag_e::PART : drag_e::MOVE;
        }

        // a press that was no drag
        void click(canvas_t& c, const canvas_t::drawn_link_t* link)
        {
            if (c.drag.id != 0)
            {
                if (c.drag.again && c.drag.of != rect_e::GROUP) { c.select(c.drag.id); }
                return;
            }
            if (!link)
            {
                if (!adding()) { c.clear_selection(); }
                return;
            }
            const pin_t to = link->link.to;
            const bool was = std::ranges::find(c.selected_links, to) != c.selected_links.end();
            if (!adding()) { c.clear_selection(); }
            if (was && adding()) { std::erase(c.selected_links, to); }
            else
            {
                c.selected_links.push_back(to);
            }
        }

        void open_menu(canvas_t& c)
        {
            constexpr i32 RIGHT = ImGuiMouseButton_Right;
            if (c.pan != RIGHT || !ImGui::IsMouseReleased(RIGHT)) { return; }
            const f32 moved = ImGui::GetIO().MouseDragMaxDistanceSqr[RIGHT];
            // a widget's own came up
            constexpr ImGuiPopupFlags ANY = ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel;
            if (!f.hovered || moved >= DRAG_START * DRAG_START || ImGui::IsPopupOpen("", ANY)) { return; }

            const ImVec2 mouse = ImGui::GetMousePos();
            f.events.menu = true;
            f.events.at = to_graph(mouse);
            f.events.menu_node = f.top != 0 ? f.top : c.on_group;
            u32 part = 0;
            for (const auto& [id, r] : c.rects)
            {
                const bool in = f.top != 0 && r.kind == rect_e::PART && r.drawn == c.rects[f.top].drawn;
                if (in && contains(r, f.events.at)) { part = id; }
            }
            if (part != 0) { f.events.menu_node = part; }
            f32 best = f.em * 0.8f;
            for (const canvas_t::drawn_pin_t& p : c.pins)
            {
                const f32 d = std::hypot(p.at.x - mouse.x, p.at.y - mouse.y);
                if (d >= best) { continue; }
                best = d;
                f.events.menu_pin = p.pin;
                f.events.menu_node = p.pin.node;
            }
            // of a line without its pin being hit
            if (!f.events.menu_pin && f.events.menu_node != 0)
            {
                for (const canvas_t::drawn_pin_t& p : c.pins)
                {
                    const bool on = p.pin.node == f.events.menu_node && mouse.y >= p.row_min.y && mouse.y < p.row_max.y;
                    if (on && mouse.x >= p.row_min.x && mouse.x < p.row_max.x) { f.events.menu_pin = p.pin; }
                }
            }
            const u32 node = f.events.menu_node;
            // a group's nodes were selected with it as it was drawn
            if (node != 0 && node != c.on_group && !c.is_selected(node)) { c.select(node); }
        }
    } // namespace

    // --- canvas_t

    bool canvas_t::is_selected(u32 id) const { return std::ranges::find(selected, id) != selected.end(); }

    void canvas_t::select(u32 id)
    {
        clear_selection();
        if (id != 0) { selected.push_back(id); }
    }

    void canvas_t::clear_selection()
    {
        selected.clear();
        selected_links.clear();
    }

    void canvas_t::raise(u32 id) { rects[id].order = ++last_order; }

    void canvas_t::rename(u32 id, std::string_view name)
    {
        renaming = id;
        rename_focus = true;
        std::snprintf(rename_text, sizeof(rename_text), "%.*s", static_cast<i32>(name.size()), name.data());
    }

    void canvas_t::show_all() { show = show_e::ALL; }
    void canvas_t::show_selected() { show = show_e::SELECTED; }

    bool canvas_t::cancel_drag()
    {
        const bool dragged = drag.kind > drag_e::PRESSED;
        if (drag.kind == drag_e::BOX) { selected = drag.before; }
        drag = {};
        return dragged;
    }

    void canvas_t::reset()
    {
        const i32 zoom = zoom_step;
        auto keep_fits = std::move(fits);
        auto keep_refuses = std::move(refuses);
        auto keep_takes = std::move(takes);
        *this = {};
        zoom_step = zoom;
        show = show_e::START;
        fits = std::move(keep_fits);
        refuses = std::move(keep_refuses);
        takes = std::move(keep_takes);
    }

    std::optional<vec2> canvas_t::size_of(u32 id) const
    {
        const auto it = rects.find(id);
        if (it == rects.end() || it->second.frame == 0) { return std::nullopt; }
        return minus(it->second.max, it->second.min);
    }

    f32 zoom_of(i32 step) { return std::exp2(static_cast<f32>(step) * 0.25f); }

    vec2 to_graph(ImVec2 screen)
    {
        const vec2 c = f.canvas->corner;
        return {c.x + (screen.x - f.origin.x) / f.scale, c.y + (screen.y - f.origin.y) / f.scale};
    }

    u64 order_of(const canvas_t& canvas, u32 id)
    {
        const auto it = canvas.rects.find(id);
        return it != canvas.rects.end() ? it->second.order : 0;
    }

    // --- the frame

    void begin(canvas_t& canvas, const char* id)
    {
        constexpr ImGuiWindowFlags FLAGS =
            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoNavInputs;
        ImGui::BeginChild(id, {}, 0, FLAGS);
        f = {.canvas = &canvas, .draw = ImGui::GetWindowDrawList()};
        canvas.frame++;
        canvas.pins.clear();
        canvas.slots.clear();
        std::swap(canvas.links, canvas.links_before);
        canvas.links.clear();

        const ImVec2 cursor = ImGui::GetCursorScreenPos();
        const ImVec2 room = ImGui::GetContentRegionAvail();
        const ImVec2 size = {std::max(std::floor(room.x), 1.0f), std::max(std::floor(room.y), 1.0f)};
        f.origin = {std::round(cursor.x), std::round(cursor.y)};
        f.max = {f.origin.x + size.x, f.origin.y + size.y};
        f.scale = ImGui::GetStyle().FontScaleMain * zoom_of(canvas.zoom_step);
        f.hovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) &&
                    ImGui::IsMouseHoveringRect(f.origin, f.max);

        ImGui::SetNextItemAllowOverlap();
        ImGui::InvisibleButton("##canvas", size);
        // nodes over it: by f.top below
        f.on_background = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem |
                                               ImGuiHoveredFlags_AllowWhenOverlappedByItem);
        if (f.hovered) { ImGui::SetKeyOwner(ImGuiKey_MouseWheelY, ImGui::GetItemID()); }
        const bool pressed = ImGui::IsItemActivated();

        show(canvas);
        move_view(canvas);
        follow_drag(canvas);
        if (pressed) { press(0, rect_e::NODE, {}); }

        const ImVec2 mouse = ImGui::GetMousePos();
        canvas_t::drag_t& d = canvas.drag;
        if (d.kind == drag_e::PRESSED && ImGui::IsMouseDragging(ImGuiMouseButton_Left, DRAG_START))
        {
            start_drag(canvas);
        }
        if (d.kind == drag_e::MOVE)
        {
            vec2 to = plus(d.at, minus(to_graph(mouse), d.from));
            if (!ImGui::GetIO().KeyAlt) { to = {std::round(to.x / GRID) * GRID, std::round(to.y / GRID) * GRID}; }
            d.by = minus(to, d.at);
        }

        // as they lay a frame ago
        if (f.hovered)
        {
            u32 last = 0;
            const vec2 at = to_graph(mouse);
            for (const auto& [node, r] : canvas.rects)
            {
                if (r.kind != rect_e::NODE || r.drawn < last || !contains(r, at)) { continue; }
                last = r.drawn;
                f.top = node;
            }
        }
        canvas.on_group = 0;
        canvas.into = 0;
        f.on_background = f.on_background && f.top == 0;

        f.draw->PushClipRect(f.origin, f.max, true);
        f.draw->AddRectFilled(f.origin, f.max, theme::color(color_e::CANVAS));
        draw_dots();
        g_layers.Split(f.draw, LAYERS);
        g_layers.SetCurrentChannel(f.draw, NODES);
        theme::push_zoom(zoom_of(canvas.zoom_step));
        f.em = ImGui::GetFontSize();
        f.readable = f.em >= READABLE;
    }

    events_t end()
    {
        canvas_t& c = *f.canvas;
        std::ranges::sort(c.pins, {}, [](const canvas_t::drawn_pin_t& p) { return key_of(p.pin); });
        g_layers.SetCurrentChannel(f.draw, LINKS);
        const canvas_t::drawn_link_t* under = c.measured ? draw_links() : nullptr;
        g_layers.Merge(f.draw);

        const bool done = !ImGui::IsMouseDown(ImGuiMouseButton_Left);
        const drag_e kind = c.drag.kind;
        if (kind == drag_e::PRESSED && done) { click(c, under); }
        if (kind == drag_e::LINK) { drag_link(c, done); }
        if (kind == drag_e::PART) { drag_part(c, done); }
        if (kind == drag_e::BOX)
        {
            drag_box(c);
            f.events.picked = done && !c.selected.empty();
        }
        if (kind == drag_e::MOVE && done && (c.drag.by.x != 0.0f || c.drag.by.y != 0.0f))
        {
            f.events.moved = c.drag.by;
            f.events.into = c.into;
        }
        if (done) { c.drag = {}; }

        open_menu(c);
        if (c.pan >= 0 && !ImGui::IsMouseDown(c.pan)) { c.pan = -1; }

        // gone from the graph
        std::erase_if(c.rects, [&c](const auto& r) { return r.second.frame != c.frame; });
        c.measured = c.measured || c.frame > 1 || !f.unsized;
        // its title was out of view or too small
        if (c.renaming != 0 && c.rename_focus) { c.show = canvas_t::show_e::TITLE; }
        if (c.hint_frame != c.frame) { c.hinted = 0; }

        theme::pop_zoom();
        f.draw->PopClipRect();
        // the rows moved the cursor
        ImGui::SetCursorScreenPos(f.origin);
        ImGui::Dummy({0.0f, 0.0f});
        ImGui::EndChild();
        events_t events = std::move(f.events);
        f = {};
        return events;
    }

    void group(u32 id, const group_t& group)
    {
        canvas_t& c = *f.canvas;
        vec2 min = {1e9f, 1e9f};
        vec2 max = {-1e9f, -1e9f};
        for (const u32 node : group.nodes)
        {
            const auto r = c.rects.find(node);
            // new: its size is known in the next frame
            if (r == c.rects.end() || r->second.frame == 0)
            {
                f.unsized = true;
                continue;
            }
            min = {std::min(min.x, r->second.min.x), std::min(min.y, r->second.min.y)};
            max = {std::max(max.x, r->second.max.x), std::max(max.y, r->second.max.y)};
        }
        canvas_t::rect_t& rect = c.rects[id];
        rect.kind = rect_e::GROUP;
        rect.frame = c.frame;
        if (min.x > max.x) { return; }

        const f32 pad = theme::space(theme::space_e::L);
        const f32 left = std::round(to_screen({min.x - GROUP_SIDE, 0.0f}).x);
        const f32 right = std::round(to_screen({max.x + GROUP_SIDE, 0.0f}).x);
        const f32 bottom = std::round(to_screen({0.0f, max.y + GROUP_SIDE}).y);
        const char* text = group.comment.data();
        const char* text_end = text + group.comment.size();
        const f32 wrap = std::max(right - left - 2.0f * pad, f.em);
        const f32 line = ImGui::GetFrameHeight();
        f32 head = line;
        if (!group.comment.empty())
        {
            head += ImGui::CalcTextSize(text, text_end, false, wrap).y + theme::space(theme::space_e::XS);
        }
        const f32 top = std::round(to_screen({0.0f, min.y - GROUP_GAP}).y - head);
        rect.min = to_graph({left, top});
        rect.max = to_graph({right, bottom});

        const ImVec2 mouse = ImGui::GetMousePos();
        const bool in = f.hovered && mouse.x >= left && mouse.x < right && mouse.y >= top && mouse.y < bottom;
        if (in && c.drag.kind == drag_e::MOVE && c.drag.of != rect_e::GROUP)
        {
            const auto joins = [&](u32 s)
            {
                const auto r = c.rects.find(s);
                return r != c.rects.end() && r->second.kind == rect_e::NODE &&
                       std::ranges::find(group.nodes, s) == group.nodes.end();
            };
            // a group dragged along takes nobody in
            if (!c.is_selected(id) && std::ranges::any_of(c.selected, joins)) { c.into = id; }
        }
        if (!c.measured || !overlaps({left, top}, {right, bottom})) { return; }

        ImGui::PushID(static_cast<i32>(id));
        const ImVec2 head_max = {right, top + head};
        ImGui::SetCursorScreenPos({left, top});
        ImGui::SetNextItemAllowOverlap();
        ImGui::InvisibleButton("##group", {right - left, head});
        const bool on = in && f.top == 0 && mouse.y < head_max.y && ImGui::IsItemHovered();
        const bool was = c.is_selected(id);
        if (ImGui::IsItemActivated()) { press_group(id, group.label, group.nodes, min); }
        if (on)
        {
            c.on_group = id;
            f.on_background = false;
            const bool menu = ImGui::IsMouseReleased(ImGuiMouseButton_Right) &&
                              ImGui::GetIO().MouseDragMaxDistanceSqr[ImGuiMouseButton_Right] < DRAG_START * DRAG_START;
            if (menu && !was) { select_group(id, group.nodes); }
            if (group.name && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { c.rename(id, *group.name); }
        }

        g_layers.SetCurrentChannel(f.draw, GROUPS);
        const f32 rounding = theme::radius(theme::radius_e::MEDIUM);
        const bool selected = c.is_selected(id);
        const ImU32 color = group.color != 0 ? group.color : theme::color(color_e::TEXT_MUTED);
        f.draw->AddRectFilled({left, top}, {right, bottom}, ImGui::GetColorU32(color, 0.10f), rounding);
        f.draw->AddRectFilled({left, top}, {right, top + line}, ImGui::GetColorU32(color, on ? 0.40f : 0.28f), rounding,
                              ImDrawFlags_RoundCornersTop);
        const bool takes = c.into == id;
        f.draw->AddRect({left, top}, {right, bottom},
                        selected || takes ? theme::color(color_e::ACCENT_HOVER) : ImGui::GetColorU32(color, 0.55f),
                        rounding, 0, selected || takes ? 2.0f : 1.0f);
        if (c.renaming == id && f.readable)
        {
            g_layers.SetCurrentChannel(f.draw, NODES);
            f.line_min = {left, top};
            rename_field(id, left + pad * 0.5f, right - pad * 0.5f);
        }
        else
        {
            ImFont* heading = theme::heading_font();
            if (heading) { ImGui::PushFont(heading, 0.0f); }
            const char* label = group.label.data();
            const ImVec2 size = ImGui::CalcTextSize(label, label + group.label.size());
            ImGui::RenderTextEllipsis(f.draw, {left + pad, std::round(top + (line - size.y) * 0.5f)},
                                      {right - pad, top + line}, right - pad, label, label + group.label.size(), &size);
            if (heading) { ImGui::PopFont(); }
        }
        if (!group.comment.empty())
        {
            f.draw->AddText(ImGui::GetFont(), ImGui::GetFontSize(), {left + pad, top + line},
                            theme::color(color_e::TEXT_SECONDARY), text, text_end, wrap);
        }
        g_layers.SetCurrentChannel(f.draw, NODES);
        ImGui::PopID();
    }

    inset_t group_inset(const canvas_t& canvas, u32 id, std::span<const u32> nodes)
    {
        inset_t out = {GROUP_SIDE, GROUP_GAP + 28.0f, GROUP_SIDE};
        const auto frame = canvas.rects.find(id);
        if (frame == canvas.rects.end() || frame->second.max.x <= frame->second.min.x) { return out; }
        f32 top = 1e9f;
        for (const u32 node : nodes)
        {
            const auto r = canvas.rects.find(node);
            if (r != canvas.rects.end()) { top = std::min(top, r->second.min.y); }
        }
        if (top < 1e9f) { out.top = std::max(out.top, top - frame->second.min.y); }
        return out;
    }

    void begin_node(u32 id, vec2 at, f32 width, const title_t& title)
    {
        canvas_t& c = *f.canvas;
        f.node = id;
        f.part = 0;
        f.drawn++;
        f.wrong = false;
        if (c.drag.kind == drag_e::MOVE && c.is_selected(id)) { at = plus(at, c.drag.by); }
        const ImVec2 min = to_screen(at);
        f.min = {std::round(min.x), std::round(min.y)};
        f.width = std::round(width * f.em);
        f.y = f.min.y;

        const auto known = c.rects.find(id);
        const f32 height = known != c.rects.end()
                               ? std::max((known->second.max.y - known->second.min.y) * f.scale, 1.0f)
                               : ImGui::GetFrameHeight();
        f.seen = c.measured && overlaps({f.min.x - f.em, f.min.y}, {f.min.x + f.width + f.em, f.min.y + height});

        ImGui::PushID(static_cast<i32>(id));
        ImGuiContext& g = *ImGui::GetCurrentContext();
        ImGuiWindow* window = g.CurrentWindow;
        f.hovered_window = g.HoveredWindow;
        f.work_min = window->WorkRect.Min.x;
        f.work_max = window->WorkRect.Max.x;
        f.content_max = window->ContentRegionRect.Max.x;
        // under another one: the mouse is that one's
        if (f.top != 0 && f.top != id && g.HoveredWindow == window) { g.HoveredWindow = nullptr; }
        if (f.seen)
        {
            g_channels.Split(f.draw, CHANNELS);
            g_channels.SetCurrentChannel(f.draw, CONTENT);
            ImGui::SetCursorScreenPos(f.min);
            ImGui::SetNextItemAllowOverlap();
            ImGui::InvisibleButton("##node", {f.width, height});
            if (ImGui::IsItemActivated()) { press(id, rect_e::NODE, title.label); }
        }
        title_line(id, title, false);
    }

    void end_node()
    {
        canvas_t& c = *f.canvas;
        f.y += f.y > f.min.y + ImGui::GetFrameHeight() ? theme::space(theme::space_e::XS) : 0.0f;
        if (f.seen)
        {
            const ImVec2 max = {f.min.x + f.width, f.y};
            const f32 rounding = theme::radius(theme::radius_e::MEDIUM);
            g_channels.SetCurrentChannel(f.draw, BODY);
            f.draw->AddRectFilled(f.min, max, theme::color(color_e::SURFACE), rounding);
            g_channels.SetCurrentChannel(f.draw, LINES);
            const bool selected = c.is_selected(f.node);
            const color_e edge = selected  ? color_e::ACCENT_HOVER
                                 : f.wrong ? color_e::WARNING_BASE
                                           : color_e::BORDER_ELEVATED;
            f.draw->AddRect(f.min, max, theme::color(edge), rounding, 0, selected ? 2.0f : 1.0f);
            g_channels.Merge(f.draw);
        }
        ImGuiContext& g = *ImGui::GetCurrentContext();
        g.HoveredWindow = f.hovered_window;
        g.CurrentWindow->WorkRect.Min.x = f.work_min;
        g.CurrentWindow->WorkRect.Max.x = f.work_max;
        g.CurrentWindow->ContentRegionRect.Max.x = f.content_max;
        ImGui::PopID();
        keep_rect(f.node, f.min.y, rect_e::NODE);
        f.node = 0;
    }

    void begin_list(u32 list)
    {
        f.list = list;
        f.index = 0;
    }

    void end_list() { add_slot(); }

    void begin_part(u32 id, const title_t& title)
    {
        const canvas_t& c = *f.canvas;
        add_slot();
        f.index++;
        f.part = id;
        f.part_y = f.y;
        ImGui::PushID(static_cast<i32>(id));
        if (f.seen)
        {
            const auto known = c.rects.find(id);
            const f32 height = known != c.rects.end()
                                   ? std::max((known->second.max.y - known->second.min.y) * f.scale, 1.0f)
                                   : ImGui::GetFrameHeight();
            if (overlaps({f.min.x, f.y}, {f.min.x + f.width, f.y + height}))
            {
                ImGui::SetCursorScreenPos({f.min.x, f.y});
                ImGui::SetNextItemAllowOverlap();
                ImGui::InvisibleButton("##part", {f.width, height});
                if (ImGui::IsItemActivated()) { press(id, rect_e::PART, title.label); }
            }
        }
        title_line(id, title, true);
        if (!title.wrong.empty()) { f.wrong = true; }
    }

    void end_part()
    {
        const canvas_t& c = *f.canvas;
        if (f.seen)
        {
            const bool selected = c.is_selected(f.part);
            const bool dragged = c.drag.kind == drag_e::PART && c.drag.id == f.part;
            if (selected || dragged)
            {
                g_channels.SetCurrentChannel(f.draw, LINES);
                f.draw->AddRectFilled({f.min.x, f.part_y}, {f.min.x + f.width, f.y},
                                      theme::color(color_e::ACCENT_SUBTLE, dragged ? 0.5f : 1.0f));
                g_channels.SetCurrentChannel(f.draw, CONTENT);
            }
        }
        ImGui::PopID();
        keep_rect(f.part, f.part_y, rect_e::PART);
        f.part = 0;
    }

    bool row(f32 lines)
    {
        const f32 gap = theme::space(theme::space_e::XXS);
        set_line(std::round(lines * ImGui::GetFrameHeight()) + gap);
        if (!line_seen() || !f.readable) { return false; }

        const f32 pad = theme::space(theme::space_e::L);
        ImGuiWindow* window = ImGui::GetCurrentWindow();
        window->WorkRect.Min.x = f.line_min.x + pad;
        window->WorkRect.Max.x = f.line_max.x - pad;
        window->ContentRegionRect.Max.x = f.line_max.x - pad;
        ImGui::SetCursorScreenPos({f.line_min.x + pad, f.line_min.y});
        return true;
    }

    bool pin(u32 name, bool output, ImU32 color, bool linked)
    {
        canvas_t& c = *f.canvas;
        const pin_t pin = {f.part != 0 ? f.part : f.node, name, output};
        const ImVec2 at = {output ? f.line_max.x : f.line_min.x, std::round(f.line_middle)};
        const bool linking = c.drag.kind == drag_e::LINK;
        const bool faded = linking && c.drag.pin != pin && !between(c.drag.pin, pin);
        c.pins.push_back({pin, at, f.line_min, f.line_max, color, faded});
        if (!line_seen()) { return false; }

        const f32 reach = f.em * 0.7f;
        const f32 height = ImGui::GetFrameHeight();
        ImGui::SetCursorScreenPos({at.x - reach, at.y - height * 0.5f});
        ImGui::PushID(static_cast<i32>(name));
        ImGui::InvisibleButton(output ? "##out" : "##in", {reach * 2.0f, height});
        const bool hovered = ImGui::IsItemHovered();
        const bool rests = !linking && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip);
        if (ImGui::IsItemActive() && !linking && ImGui::IsMouseDragging(ImGuiMouseButton_Left, DRAG_START))
        {
            c.drag = {.kind = drag_e::LINK, .id = pin.node, .pin = pin};
            const auto taken = std::ranges::find_if(c.links_before, [&pin](const canvas_t::drawn_link_t& l)
                                                    { return !pin.output && l.link.to == pin; });
            if (taken != c.links_before.end())
            {
                c.drag.taken = taken->link;
                c.drag.pin = taken->link.from;
            }
        }
        ImGui::PopID();

        const f32 radius = std::max(f.em * (hovered ? 0.36f : 0.28f), 2.0f);
        const ImU32 ink = faded ? ImGui::GetColorU32(color, 0.25f) : color;
        f.draw->AddCircleFilled(at, radius, linked ? ink : theme::color(color_e::CANVAS));
        f.draw->AddCircle(at, radius, ink, 0, std::max(1.0f, 1.5f * f.scale));
        return rests;
    }

    void link(const link_t& link, ImU32 color) { f.canvas->links.push_back({link, color}); }
} // namespace tau::editor::node_canvas
