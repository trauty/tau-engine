#include "ui_document.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/imgui_backend.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau-editor/scene_view.h"
#include "tau-editor/theme.h"
#include "tau-editor/ui_edit.h"
#include "tau-editor/widgets.h"
#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/render/frame.h"
#include "tau/ui/document.h"
#include "tau/ui/draw_list.h"
#include "tau/ui/instance.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace tau::editor::panels
{
    namespace
    {
        using namespace ui;
        using ui_edit::entry_t;
        using ui_edit::NONE;
        using ui_edit::place_t;
        using ui_edit::preset_e;

        constexpr const char* ELEMENT_PAYLOAD = "TAU_UI_ELEMENT";
        constexpr u32 CANVAS = "UIDocument"_h;

        struct output_size_t
        {
            const char* label;
            vec2 size;
        };
        // 0, 0: the document's reference
        constexpr output_size_t SIZES[] = {
            {"Reference",   {}                },
            {"1280 x 720",  {1280.0f, 720.0f} },
            {"1280 x 800",  {1280.0f, 800.0f} },
            {"1920 x 1080", {1920.0f, 1080.0f}},
            {"2560 x 1440", {2560.0f, 1440.0f}},
            {"3440 x 1440", {3440.0f, 1440.0f}},
            {"3840 x 2160", {3840.0f, 2160.0f}},
        };

        enum class backdrop_e : u8
        {
            DARK,
            LIGHT,
            CHECKER,
            SCENE,
            COUNT,
        };
        constexpr const char* BACKDROPS[] = {"Dark", "Light", "Checker", "Scene View"};

        enum class drag_e : u8
        {
            NONE,
            // not moved far enough yet
            PRESSED,
            MOVE,
            REORDER,
            RESIZE,
        };

        struct drag_t
        {
            drag_e kind = drag_e::NONE;
            u32 entry = NONE;
            // selected when let go without a drag
            u32 under = NONE;
            // -1, 0, 1 along x and y: the edges held
            vec2 edges;
            // the pointer's, in the pixels the element (moved: its parent) is laid out in
            vec2 start;
            ui::override_t before;
            // at the document's reference size
            vec2 size;
            vec2 offset;
            // what it was set to last
            vec2 set_size;
            vec2 set_offset;
            std::optional<place_t> to;
            // where it would go, on the screen
            ImVec2 line[2];
        };

        struct window_t
        {
            // folded or unfolded against their default, by entry_t::key
            std::unordered_set<u64> toggled;
            std::vector<u32> rows;
            // scrolled to when the selection came from elsewhere
            u32 seen = NONE;

            u32 renaming = NONE;
            bool rename_focus = false;
            char rename_buf[128] = {};

            u32 size = 0;
            backdrop_e backdrop = backdrop_e::DARK;
            bool fit = true;
            f32 zoom = 1.0f;
            vec2 pan;
            bool frame = false;

            drag_t drag;
            u32 hovered = NONE;
            // an asset over it
            u32 dropped_on = NONE;
            // of each node: what it is drawn under, and what its contents are
            std::vector<u32> own_state;
            std::vector<u32> inner_state;

            // after drawing: the entries must not change mid loop
            std::function<void(world_t&, editor_context_t&)> after;
        };

        window_t g;

        ImVec2 im(vec2 v) { return {v.x, v.y}; }

        // --- the tree

        bool holds_document(const entry_t& e) { return bool(e.element->document); }

        bool is_open(const entry_t& e) { return g.toggled.contains(e.key) == holds_document(e); }

        void set_open(const entry_t& e, bool open)
        {
            if (is_open(e) == open) { return; }
            if (!g.toggled.erase(e.key)) { g.toggled.insert(e.key); }
        }

        void start_rename(u32 entry)
        {
            if (!ui_edit::is_own(entry)) { return; }
            std::snprintf(g.rename_buf, sizeof(g.rename_buf), "%s", ui_edit::entries()[entry].element->name.c_str());
            g.renaming = entry;
            g.rename_focus = true;
        }

        void add_menu(const place_t& at)
        {
            for (u32 i = 0; i < static_cast<u32>(preset_e::COUNT); i++)
            {
                const preset_e preset = static_cast<preset_e>(i);
                if (preset == preset_e::TEXT || preset == preset_e::BUTTON) { ImGui::Separator(); }
                std::string name = ui_edit::label_of(preset);
                std::string icon = "ui." + name;
                icon[3] = static_cast<char>(icon[3] - 'A' + 'a');
                if (!ImGui::MenuItem(icons::label(icon, name).c_str())) { continue; }
                g.after = [preset, at](world_t& world, editor_context_t& ctx) { ui_edit::add(world, ctx, preset, at); };
            }
        }

        void element_menu(editor_context_t& ctx, u32 entry)
        {
            using commands::command_e;
            const bool own = ui_edit::is_own(entry);
            const bool part = own && ui_edit::entries()[entry].parent != NONE;
            if (ImGui::BeginMenu("Add", own))
            {
                add_menu(ui_edit::place_in(entry));
                ImGui::EndMenu();
            }
            if (ImGui::BeginMenu("Wrap in", part))
            {
                for (const preset_e kind : {preset_e::COLUMN, preset_e::ROW, preset_e::OVERLAY})
                {
                    if (!ImGui::MenuItem(ui_edit::label_of(kind))) { continue; }
                    g.after = [entry, kind](world_t& world, editor_context_t&) { ui_edit::wrap(world, entry, kind); };
                }
                ImGui::EndMenu();
            }
            ImGui::Separator();
            commands::menu_item(ctx, command_e::CUT_ELEMENT);
            commands::menu_item(ctx, command_e::COPY_ELEMENT);
            commands::menu_item(ctx, command_e::PASTE_ELEMENT);
            commands::menu_item(ctx, command_e::DUPLICATE_ELEMENT);
            commands::menu_item(ctx, command_e::RENAME_ELEMENT);
            commands::menu_item(ctx, command_e::DELETE_ELEMENT);
            ImGui::Separator();
            commands::menu_item(ctx, command_e::SELECT_PARENT_ELEMENT);
            commands::menu_item(ctx, command_e::FRAME_ELEMENT);
        }

        // an asset over it, delivered: put into or onto the entry
        void accept_asset(u32 entry, bool on_canvas, const vec2* at)
        {
            const std::vector<std::string> paths = payload_paths(ImGui::GetDragDropPayload());
            if (!std::ranges::any_of(paths, &ui_edit::can_drop)) { return; }
            g.dropped_on = entry;
            // the canvas outlines the element
            const ImGuiDragDropFlags flags = on_canvas ? ImGuiDragDropFlags_AcceptNoDrawDefaultRect : 0;
            if (!ImGui::AcceptDragDropPayload(ASSET_PAYLOAD, flags)) { return; }
            const std::optional<vec2> where = at ? std::optional(*at) : std::nullopt;
            g.after = [paths, entry, where](world_t& world, editor_context_t& ctx)
            {
                history::begin_group("Drop Assets");
                // each one makes the entries anew: into the same element while that stays
                for (const std::string& path : paths)
                {
                    if (!ui_edit::sync() || entry >= ui_edit::entries().size()) { break; }
                    ui_edit::drop(world, ctx, path, entry, where ? &*where : nullptr);
                }
                history::end_group(world);
            };
        }

        void drop_target(u32 entry, const ImRect& rect)
        {
            if (!ImGui::BeginDragDropTargetCustom(rect, ImGui::GetID("##drop"))) { return; }
            accept_asset(entry, false, nullptr);

            const f32 edge = rect.GetHeight() * 0.25f;
            const f32 y = ImGui::GetMousePos().y;
            const i32 where = y < rect.Min.y + edge ? -1 : y > rect.Max.y - edge ? 1 : 0;
            const place_t to = where == 0 ? ui_edit::place_in(entry) : ui_edit::place_at(entry, where > 0);
            constexpr ImGuiDragDropFlags FLAGS =
                ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect;
            if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(ELEMENT_PAYLOAD, FLAGS))
            {
                const u32 moved = *static_cast<const u32*>(payload->Data);
                if (moved < ui_edit::entries().size() && ui_edit::can_move(moved, to))
                {
                    const ImU32 color = ImGui::GetColorU32(ImGuiCol_DragDropTarget);
                    ImDrawList* draw = ImGui::GetWindowDrawList();
                    const f32 line = where < 0 ? rect.Min.y : rect.Max.y;
                    if (where == 0) { draw->AddRect(rect.Min, rect.Max, color, 0.0f, 2.0f); }
                    else
                    {
                        draw->AddLine({rect.Min.x, line}, {rect.Max.x, line}, color, 2.0f);
                    }
                    if (payload->IsDelivery())
                    {
                        g.after = [moved, to](world_t& world, editor_context_t& ctx)
                        { ui_edit::move(world, ctx, moved, to); };
                    }
                }
            }
            ImGui::EndDragDropTarget();
        }

        void rename_field(u32 entry, f32 x, f32 right, f32 y)
        {
            ImGui::SetCursorScreenPos({x, y});
            ImGui::SetNextItemWidth(std::max(right - x, 1.0f));
            if (std::exchange(g.rename_focus, false)) { ImGui::SetKeyboardFocusHere(); }
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {ImGui::GetStyle().FramePadding.x, 0.0f});
            const bool entered =
                ImGui::InputTextWithHint("##rename", "no name", g.rename_buf, sizeof(g.rename_buf),
                                         ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
            const bool left = ImGui::IsItemDeactivated();
            ImGui::PopStyleVar();
            if (!entered && !left) { return; }
            g.renaming = NONE;
            if (!entered && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) { return; }
            g.after = [entry, name = std::string(g.rename_buf)](world_t& world, editor_context_t&)
            { ui_edit::rename(world, entry, name); };
        }

        // one line: the arrow, the icon, the name; true: clicked
        bool draw_line(const char* id, u32 depth, bool leaf, bool open, bool selected, std::string_view icon,
                       const std::string& label, theme::color_e color, bool named, bool* toggled, ImRect& rect,
                       f32& name_x)
        {
            ImGui::SetCursorPosX(ImGui::GetCursorStartPos().x +
                                 static_cast<f32>(depth) * ImGui::GetStyle().IndentSpacing);
            const f32 x = ImGui::GetCursorScreenPos().x + ImGui::GetTreeNodeToLabelSpacing();
            ImGuiTreeNodeFlags flags =
                ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanFullWidth | ImGuiTreeNodeFlags_NoTreePushOnOpen;
            // the field over it
            if (!named) { flags |= ImGuiTreeNodeFlags_AllowOverlap; }
            if (leaf) { flags |= ImGuiTreeNodeFlags_Leaf; }
            if (selected) { flags |= ImGuiTreeNodeFlags_Selected; }
            ImGui::SetNextItemOpen(open);
            ImGui::TreeNodeEx(id, flags);
            rect = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
            if (toggled) { *toggled = ImGui::IsItemToggledOpen(); }
            const bool moved_to = ImGui::GetCurrentContext()->NavJustMovedToId == ImGui::GetItemID();
            const bool clicked = (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) || moved_to;

            const f32 size = icons::size();
            icons::draw(ImGui::GetWindowDrawList(), icon, {x + size * 0.5f, rect.GetCenter().y}, size,
                        theme::color(color));
            name_x = x + size + ImGui::GetStyle().ItemInnerSpacing.x;
            if (named)
            {
                ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(color));
                ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), {name_x, rect.Min.y}, rect.Max, rect.Max.x,
                                          label.c_str(), nullptr, nullptr);
                ImGui::PopStyleColor();
            }
            return clicked;
        }

        void draw_row(editor_context_t& ctx, u32 entry)
        {
            using theme::color_e;
            const entry_t& e = ui_edit::entries()[entry];
            const bool selected = ui_edit::selected() == entry;
            const bool own = ui_edit::is_own(entry);
            const auto& s = ui_edit::shown();
            const bool hidden = e.node == NONE || e.node >= s.nodes.size() || !s.nodes[e.node].content.visible;
            const bool parent = e.end > entry + 1;
            const bool open = parent && is_open(e);

            ImGui::PushID(reinterpret_cast<const void*>(e.key ^ u64(entry) << 40));
            const color_e color = e.clash    ? color_e::WARNING_TEXT
                                  : hidden   ? color_e::TEXT_DISABLED
                                  : !own     ? color_e::INFO_TEXT
                                  : selected ? color_e::TEXT
                                             : color_e::TEXT_SECONDARY;
            bool toggled = false;
            ImRect rect;
            f32 name_x = 0.0f;
            const std::string label = ui_edit::label_of(entry);
            // below the document's line
            const bool clicked = draw_line("##row", e.depth + 1, !parent, open, selected, ui_edit::icon_of(entry),
                                           label, color, g.renaming != entry, &toggled, rect, name_x);
            if (toggled) { set_open(e, !open); }
            if (clicked)
            {
                ui_edit::select(ctx, entry);
                g.seen = entry;
            }
            if (ImGui::IsItemHovered())
            {
                g.hovered = entry;
                if (e.clash) { ImGui::SetTooltip("Another element has this name: code reaches only the first one"); }
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && ImGui::GetMousePos().x > name_x)
                {
                    start_rename(entry);
                }
            }
            if (g.renaming != entry)
            {
                if (own && e.parent != NONE && ImGui::BeginDragDropSource())
                {
                    ImGui::SetDragDropPayload(ELEMENT_PAYLOAD, &entry, sizeof(entry));
                    ImGui::TextUnformatted(label.c_str());
                    ImGui::EndDragDropSource();
                }
                if (ImGui::BeginPopupContextItem())
                {
                    if (ImGui::IsWindowAppearing()) { ui_edit::select(ctx, entry); }
                    element_menu(ctx, entry);
                    ImGui::EndPopup();
                }
            }
            else
            {
                rename_field(entry, name_x, rect.Max.x, rect.Min.y);
            }
            drop_target(entry, rect);
            ImGui::PopID();
        }

        void draw_tree(editor_context_t& ctx)
        {
            const std::span<const entry_t> entries = ui_edit::entries();
            const u32 selected = ui_edit::selected();
            const bool moved = selected != g.seen;
            if (moved && selected != NONE)
            {
                for (u32 up = entries[selected].parent; up != NONE; up = entries[up].parent)
                {
                    set_open(entries[up], true);
                }
            }
            g.seen = selected;

            g.rows.clear();
            i32 at = -1;
            for (u32 i = 0; i < entries.size();)
            {
                if (i == selected) { at = static_cast<i32>(g.rows.size()); }
                g.rows.push_back(i);
                i = is_open(entries[i]) ? i + 1 : entries[i].end;
            }

            const std::string file(widgets::asset_file_name(assets::path_of(ui_edit::document())));
            ImRect rect;
            f32 name_x = 0.0f;
            if (draw_line("##document", 0, true, true, selected == NONE, "ui_document", file,
                          selected == NONE ? theme::color_e::TEXT : theme::color_e::TEXT_SECONDARY, true, nullptr, rect,
                          name_x))
            {
                ui_edit::select(ctx, NONE);
                g.seen = NONE;
            }

            ImGuiListClipper clipper;
            clipper.Begin(static_cast<i32>(g.rows.size()));
            if (moved && at >= 0) { clipper.IncludeItemByIndex(at); }
            while (clipper.Step())
            {
                for (i32 i = clipper.DisplayStart; i < clipper.DisplayEnd; i++)
                {
                    draw_row(ctx, g.rows[static_cast<size_t>(i)]);
                    if (moved && i == at) { ImGui::SetScrollHereY(0.5f); }
                }
            }
        }

        // --- the canvas

        // the document's pixels to the canvas's
        state_t view_state(vec2 canvas)
        {
            const vec2 size = ui_edit::output();
            state_t s;
            s.axis_x = {g.zoom, 0.0f};
            s.axis_y = {0.0f, g.zoom};
            s.offset = g.pan;
            s.clip = {
                {std::max(g.pan.x,                   0.0f),     std::max(g.pan.y,                   0.0f)    },
                {std::min(g.pan.x + size.x * g.zoom, canvas.x), std::min(g.pan.y + size.y * g.zoom, canvas.y)}
            };
            return s;
        }

        void frame_rect(const rect_t& rect, vec2 canvas, f32 most)
        {
            const f32 margin = theme::space(theme::space_e::XL);
            const vec2 size = {std::max(rect.max.x - rect.min.x, 1.0f), std::max(rect.max.y - rect.min.y, 1.0f)};
            const vec2 room = {std::max(canvas.x - 2.0f * margin, 16.0f), std::max(canvas.y - 2.0f * margin, 16.0f)};
            g.zoom = std::clamp(std::min(room.x / size.x, room.y / size.y), 0.05f, most);
            g.pan = {std::round((canvas.x - (rect.min.x + rect.max.x) * g.zoom) * 0.5f),
                     std::round((canvas.y - (rect.min.y + rect.max.y) * g.zoom) * 0.5f)};
        }

        void find_states(const detail::shown_t& s)
        {
            using detail::state_kind_e;
            g.own_state.assign(s.nodes.size(), NONE);
            g.inner_state.assign(s.nodes.size(), NONE);
            for (u32 k = 0; k < s.states.size(); k++)
            {
                const detail::own_state_t& state = s.states[k];
                if (state.kind == state_kind_e::BAR) { continue; }
                g.inner_state[state.node] = k + 1;
                if (state.kind == state_kind_e::EFFECT || state.kind == state_kind_e::OPEN)
                {
                    g.own_state[state.node] = k + 1;
                }
            }
            for (u32 i = 0; i < s.nodes.size(); i++)
            {
                const u32 around = s.nodes[i].parent != NONE ? g.inner_state[s.nodes[i].parent] : 0;
                if (g.own_state[i] == NONE) { g.own_state[i] = around; }
                if (g.inner_state[i] == NONE) { g.inner_state[i] = g.own_state[i]; }
            }
        }

        bool within(const rect_t& r, vec2 p)
        { return p.x >= r.min.x && p.y >= r.min.y && p.x < r.max.x && p.y < r.max.y; }

        bool drawn(const detail::shown_t& s, u32 node)
        { return node < s.items.size() && node < g.own_state.size() && !s.items[node].hidden; }

        bool over_node(const detail::shown_t& s, u32 node, vec2 p)
        {
            const state_t& state = s.list.states[g.own_state[node]];
            vec2 at;
            return within(state.clip, p) && detail::back_through(state, p, at) &&
                   within(detail::whole_pixels(s.items[node]), at);
        }

        // the topmost under the pointer: the deepest, an open list's first
        u32 node_at(const detail::shown_t& s, vec2 p)
        {
            u32 list = NONE;
            for (const detail::own_state_t& state : s.states)
            {
                if (state.kind == detail::state_kind_e::OPEN) { list = state.node; }
            }
            if (list != NONE)
            {
                for (u32 i = s.nodes[list].end; i-- > list;)
                {
                    if (drawn(s, i) && over_node(s, i, p)) { return i; }
                }
            }
            for (u32 i = static_cast<u32>(s.nodes.size()); i-- > 0;)
            {
                if (list != NONE && i >= list && i < s.nodes[list].end) { continue; }
                if (drawn(s, i) && over_node(s, i, p)) { return i; }
            }
            return NONE;
        }

        // what a click there selects: a document inside this one first as a whole
        u32 pick(u32 node)
        {
            if (node == NONE) { return NONE; }
            const u32 entry = ui_edit::entry_of_node()[node];
            const u32 host = ui_edit::entries()[entry].host;
            if (host == NONE) { return entry; }
            const u32 selected = ui_edit::selected();
            const bool inside = selected == host || (selected != NONE && ui_edit::entries()[selected].host == host);
            return inside ? entry : host;
        }

        std::array<ImVec2, 4> corners_of(const detail::shown_t& s, u32 node, const rect_t& r, bool inner, vec2 origin)
        {
            const state_t& state = s.list.states[inner ? g.inner_state[node] : g.own_state[node]];
            const vec2 at[4] = {
                r.min, {r.max.x, r.min.y},
                 r.max, {r.min.x, r.max.y}
            };
            std::array<ImVec2, 4> out;
            for (u32 i = 0; i < 4; i++) { out[i] = im(origin + detail::through(state, at[i])); }
            return out;
        }

        void outline(const detail::shown_t& s, u32 node, vec2 origin, ImU32 color, f32 width)
        {
            const auto c = corners_of(s, node, detail::whole_pixels(s.items[node]), false, origin);
            ImGui::GetWindowDrawList()->AddPolyline(c.data(), 4, color, ImDrawFlags_Closed, width);
        }

        constexpr vec2 HANDLES[] = {
            {-1.0f, -1.0f},
            {0.0f,  -1.0f},
            {1.0f,  -1.0f},
            {1.0f,  0.0f },
            {1.0f,  1.0f },
            {0.0f,  1.0f },
            {-1.0f, 1.0f },
            {-1.0f, 0.0f },
        };

        bool can_change(u32 entry) { return ui_edit::is_own(entry) || !ui_edit::entries()[entry].path.empty(); }

        bool resizable(const entry_t& e, u32 entry) { return e.parent != NONE && can_change(entry); }

        ImVec2 handle_at(const std::array<ImVec2, 4>& c, vec2 edges)
        {
            const f32 u = edges.x * 0.5f + 0.5f, v = edges.y * 0.5f + 0.5f;
            const auto mix = [](ImVec2 a, ImVec2 b, f32 t)
            { return ImVec2(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t); };
            return mix(mix(c[0], c[1], u), mix(c[3], c[2], u), v);
        }

        // around a small one, which stays to be seen and moved
        std::array<ImVec2, 4> handle_frame(const std::array<ImVec2, 4>& c)
        {
            const f32 em = ImGui::GetFontSize();
            const vec2 along[2] = {
                {c[1].x - c[0].x, c[1].y - c[0].y},
                {c[3].x - c[0].x, c[3].y - c[0].y}
            };
            vec2 out[2];
            for (u32 a = 0; a < 2; a++)
            {
                const f32 length = std::hypot(along[a].x, along[a].y);
                if (length > 0.0f && length < em * 2.0f) { out[a] = along[a] * (em * 0.4f / length); }
            }
            std::array<ImVec2, 4> frame;
            for (u32 i = 0; i < 4; i++)
            {
                const vec2 by = out[0] * (i == 1 || i == 2 ? 1.0f : -1.0f) + out[1] * (i >= 2 ? 1.0f : -1.0f);
                frame[i] = {c[i].x + by.x, c[i].y + by.y};
            }
            return frame;
        }

        // the edges a press there takes; none: 0, 0
        vec2 handle_under(const detail::shown_t& s, u32 entry, vec2 origin)
        {
            const entry_t& e = ui_edit::entries()[entry];
            if (!resizable(e, entry) || !drawn(s, e.node)) { return {}; }
            const auto c = handle_frame(corners_of(s, e.node, detail::whole_pixels(s.items[e.node]), false, origin));
            const f32 reach = ImGui::GetFontSize() * 0.45f;
            const ImVec2 mouse = ImGui::GetMousePos();
            for (const vec2 edges : HANDLES)
            {
                const ImVec2 at = handle_at(c, edges);
                if (std::abs(mouse.x - at.x) <= reach && std::abs(mouse.y - at.y) <= reach) { return edges; }
            }
            return {};
        }

        void show_cursor(vec2 edges)
        {
            const bool falls = edges.x * edges.y > 0.0f;
            ImGui::SetMouseCursor(edges.y == 0.0f   ? ImGuiMouseCursor_ResizeEW
                                  : edges.x == 0.0f ? ImGuiMouseCursor_ResizeNS
                                  : falls           ? ImGuiMouseCursor_ResizeNWSE
                                                    : ImGuiMouseCursor_ResizeNESW);
        }

        stack_e stack_around(const detail::shown_t& s, u32 node)
        { return s.nodes[node].parent != NONE ? s.items[s.nodes[node].parent].stack : stack_e::COLUMN; }

        // the pointer where the element is laid out, or in what it lies in
        bool pointer_in(const detail::shown_t& s, u32 node, bool around, vec2 pointer, vec2& out)
        {
            const u32 state =
                around && s.nodes[node].parent != NONE ? g.inner_state[s.nodes[node].parent] : g.own_state[node];
            return detail::back_through(s.list.states[state], pointer, out);
        }

        void start_drag(const detail::shown_t& s, vec2 pointer)
        {
            drag_t& d = g.drag;
            const entry_t& e = ui_edit::entries()[d.entry];
            const bool resizes = d.edges.x != 0.0f || d.edges.y != 0.0f;
            if (e.parent == NONE || !can_change(d.entry) || !drawn(s, e.node))
            {
                d.kind = drag_e::NONE;
                return;
            }
            const bool overlay = stack_around(s, e.node) == stack_e::OVERLAY;
            d.kind = resizes                    ? drag_e::RESIZE
                     : overlay                  ? drag_e::MOVE
                     : ui_edit::is_own(d.entry) ? drag_e::REORDER
                                                : drag_e::NONE;
            if (!pointer_in(s, e.node, !resizes, pointer, d.start)) { d.kind = drag_e::NONE; }
            // from where the button went down
            const ImVec2 moved = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left, 0.0f);
            vec2 before;
            if (pointer_in(s, e.node, !resizes, pointer - vec2{moved.x, moved.y}, before)) { d.start = before; }
            d.before = ui_edit::values_of(d.entry);
            d.size = d.set_size = s.items[e.node].extent * (1.0f / s.scale);
            d.offset = d.set_offset = s.nodes[e.node].style.layout.offset;
        }

        // near nothing it is nothing: on its anchor; Ctrl: anywhere
        f32 snapped(f32 value, f32 pixels)
        {
            if (ImGui::GetIO().KeyCtrl) { return std::round(value * 10.0f) * 0.1f; }
            return std::abs(value) * pixels < 5.0f ? 0.0f : std::round(value);
        }

        void drag_move(world_t& world, const detail::shown_t& s, vec2 way)
        {
            drag_t& d = g.drag;
            if (ImGui::GetIO().KeyShift) { (std::abs(way.x) < std::abs(way.y) ? way.x : way.y) = 0.0f; }
            const f32 pixels = s.scale * g.zoom;
            const vec2 offset = {snapped(d.offset.x + way.x, pixels), snapped(d.offset.y + way.y, pixels)};
            if (offset.x == d.set_offset.x && offset.y == d.set_offset.y) { return; }
            d.set_offset = offset;
            ui::override_t values = d.before;
            ui_edit::put<&layout_style_t::offset>(values.own.layout, offset);
            ui_edit::set_values(world, d.entry, values, "Move " + ui_edit::label_of(d.entry));
        }

        void drag_size(world_t& world, const detail::shown_t& s, vec2 way)
        {
            drag_t& d = g.drag;
            const u32 node = ui_edit::entries()[d.entry].node;
            const layout_style_t& now = s.nodes[node].style.layout;
            vec2 size = {std::max(std::round(d.size.x + way.x * d.edges.x), 0.0f),
                         std::max(std::round(d.size.y + way.y * d.edges.y), 0.0f)};
            // a corner keeps the proportions
            if (ImGui::GetIO().KeyShift && d.edges.x != 0.0f && d.edges.y != 0.0f && d.size.x > 0.0f && d.size.y > 0.0f)
            {
                const f32 k = std::max(size.x / d.size.x, size.y / d.size.y);
                size = {std::round(d.size.x * k), std::round(d.size.y * k)};
            }
            if (size.x == d.set_size.x && size.y == d.set_size.y) { return; }
            d.set_size = size;

            const u32 parent = s.nodes[node].parent;
            const rect_t room = detail::inside_of(s.items[parent]);
            const bool overlay = stack_around(s, node) == stack_e::OVERLAY;
            ui::override_t values = d.before;
            layout_style_t& own = values.own.layout;
            vec2 offset = d.offset;
            const auto side = [&](u32 a, length_t before)
            {
                const f32 grown = size[a] - d.size[a];
                // the other edge stays
                if (overlay) { offset[a] += grown * (d.edges[a] > 0.0f ? now.anchor[a] : now.anchor[a] - 1.0f); }
                const f32 inside = (room.max[a] - room.min[a]) / s.scale;
                return before.unit == unit_e::PERCENT && inside > 0.0f
                           ? percent(std::round(size[a] / inside * 1000.0f) * 0.1f)
                           : px(size[a]);
            };
            if (d.edges.x != 0.0f) { ui_edit::put<&layout_style_t::width>(own, side(0, now.width)); }
            if (d.edges.y != 0.0f) { ui_edit::put<&layout_style_t::height>(own, side(1, now.height)); }
            if (offset.x != d.offset.x || offset.y != d.offset.y)
            {
                ui_edit::put<&layout_style_t::offset>(own, offset);
            }
            ui_edit::set_values(world, d.entry, values, "Resize " + ui_edit::label_of(d.entry));
        }

        // among its siblings by where the pointer is, a line where it would go
        void drag_order(const detail::shown_t& s, vec2 pointer, vec2 origin)
        {
            drag_t& d = g.drag;
            d.to.reset();
            const std::span<const entry_t> entries = ui_edit::entries();
            const u32 parent = entries[d.entry].parent;
            const u32 around = entries[parent].node;
            vec2 at;
            if (!drawn(s, around) || !detail::back_through(s.list.states[g.inner_state[around]], pointer, at))
            {
                return;
            }
            const u32 a = s.items[around].stack == stack_e::ROW ? 0 : 1;
            const rect_t room = detail::inside_of(s.items[around]);
            rect_t line = room;
            line.min[a] = line.max[a] = room.min[a];
            place_t to = {parent, 0};
            for (u32 c = parent + 1; c < entries[parent].end; c = entries[c].end)
            {
                if (!ui_edit::is_own(c) || !drawn(s, entries[c].node)) { continue; }
                const rect_t r = detail::whole_pixels(s.items[entries[c].node]);
                if (at[a] < (r.min[a] + r.max[a]) * 0.5f) { break; }
                to.index = detail::step_place(entries[c].step) + 1;
                line.min[a] = line.max[a] = r.max[a];
            }
            d.to = to;
            const auto c = corners_of(s, around, line, true, origin);
            d.line[0] = c[0];
            d.line[1] = c[2];
        }

        void press(editor_context_t& ctx, const detail::shown_t& s, vec2 pointer, vec2 origin)
        {
            const u32 selected = ui_edit::selected();
            const u32 under = pick(node_at(s, pointer));
            g.drag = {.kind = drag_e::PRESSED, .entry = selected, .under = under};
            if (selected != NONE)
            {
                g.drag.edges = handle_under(s, selected, origin);
                if (g.drag.edges.x != 0.0f || g.drag.edges.y != 0.0f)
                {
                    g.drag.under = selected;
                    return;
                }
                const entry_t& e = ui_edit::entries()[selected];
                if (e.parent != NONE && drawn(s, e.node) && over_node(s, e.node, pointer)) { return; }
            }
            ui_edit::select(ctx, under);
            g.drag.entry = under;
        }

        void take_pointer(world_t& world, editor_context_t& ctx, vec2 origin, vec2 pointer, bool hovered)
        {
            const detail::shown_t& s = ui_edit::shown();
            const bool ready = s.items.size() == s.nodes.size() && !s.nodes.empty();
            const ImGuiIO& io = ImGui::GetIO();
            if (hovered && io.MouseWheel != 0.0f)
            {
                const f32 zoom = std::clamp(g.zoom * std::pow(1.15f, io.MouseWheel), 0.05f, 16.0f);
                const f32 k = zoom / g.zoom;
                g.pan = {std::round(pointer.x - (pointer.x - g.pan.x) * k),
                         std::round(pointer.y - (pointer.y - g.pan.y) * k)};
                g.zoom = zoom;
                g.fit = false;
            }
            if (ImGui::IsItemActive() &&
                (ImGui::IsMouseDown(ImGuiMouseButton_Middle) || ImGui::IsMouseDown(ImGuiMouseButton_Right)))
            {
                if (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f) { g.fit = false; }
                g.pan = g.pan + vec2{io.MouseDelta.x, io.MouseDelta.y};
            }
            if (!ready) { return; }

            if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) { press(ctx, s, pointer, origin); }
            drag_t& d = g.drag;
            if (d.kind == drag_e::NONE)
            {
                if (!hovered) { return; }
                g.hovered = pick(node_at(s, pointer));
                if (const u32 selected = ui_edit::selected(); selected != NONE)
                {
                    const vec2 edges = handle_under(s, selected, origin);
                    if (edges.x != 0.0f || edges.y != 0.0f) { show_cursor(edges); }
                }
                return;
            }
            if (d.entry >= ui_edit::entries().size()) { d.entry = NONE; }
            if (d.kind == drag_e::PRESSED && d.entry != NONE && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 4.0f))
            {
                start_drag(s, pointer);
            }
            if (d.kind != drag_e::NONE && d.kind != drag_e::PRESSED)
            {
                const u32 node = ui_edit::entries()[d.entry].node;
                vec2 at;
                if (!drawn(s, node) || !pointer_in(s, node, d.kind != drag_e::RESIZE, pointer, at)) { return; }
                const vec2 way = (at - d.start) * (1.0f / s.scale);
                switch (d.kind)
                {
                case drag_e::MOVE: drag_move(world, s, way); break;
                case drag_e::RESIZE:
                    show_cursor(d.edges);
                    drag_size(world, s, way);
                    break;
                case drag_e::REORDER: drag_order(s, pointer, origin); break;
                case drag_e::NONE:
                case drag_e::PRESSED: break;
                }
            }
            if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) { return; }
            if (d.kind == drag_e::PRESSED) { ui_edit::select(ctx, d.under); }
            if (d.kind == drag_e::REORDER && d.to)
            {
                g.after = [entry = d.entry, to = *d.to](world_t& w, editor_context_t& c)
                { ui_edit::move(w, c, entry, to); };
            }
            d = {};
        }

        void draw_backdrop(ImDrawList* draw, ImVec2 min, ImVec2 max)
        {
            constexpr ImU32 LIGHT = IM_COL32(232, 232, 236, 255);
            switch (g.backdrop)
            {
            case backdrop_e::LIGHT: draw->AddRectFilled(min, max, LIGHT); return;
            case backdrop_e::CHECKER:
            {
                draw->AddRectFilled(min, max, IM_COL32(110, 110, 116, 255));
                const f32 size = std::max(ImGui::GetFontSize(), 4.0f);
                const ImRect seen = ImGui::GetCurrentWindow()->ClipRect;
                const i32 x0 = static_cast<i32>(std::max((seen.Min.x - min.x) / size, 0.0f));
                const i32 y0 = static_cast<i32>(std::max((seen.Min.y - min.y) / size, 0.0f));
                for (i32 y = y0; min.y + static_cast<f32>(y) * size < std::min(max.y, seen.Max.y); y++)
                {
                    for (i32 x = x0 + ((x0 + y) & 1); min.x + static_cast<f32>(x) * size < std::min(max.x, seen.Max.x);
                         x += 2)
                    {
                        const ImVec2 at = {min.x + static_cast<f32>(x) * size, min.y + static_cast<f32>(y) * size};
                        draw->AddRectFilled(at, {std::min(at.x + size, max.x), std::min(at.y + size, max.y)},
                                            IM_COL32(142, 142, 148, 255));
                    }
                }
                return;
            }
            case backdrop_e::SCENE:
                if (const u32 id = renderer::frame::get_target_texture_id("EditorViewport"_h);
                    id != renderer::BINDLESS_NONE)
                {
                    // cut to the document's shape, not stretched
                    const scene_view::view_t& view = scene_view::get();
                    const f32 have = static_cast<f32>(view.width) / static_cast<f32>(std::max(view.height, 1u));
                    const f32 want = (max.x - min.x) / std::max(max.y - min.y, 1.0f);
                    const ImVec2 cut = {have > want ? (1.0f - want / have) * 0.5f : 0.0f,
                                        have > 0.0f && have < want ? (1.0f - have / want) * 0.5f : 0.0f};
                    draw->AddImage(static_cast<ImTextureID>(id), min, max, cut, {1.0f - cut.x, 1.0f - cut.y});
                    return;
                }
                break;
            case backdrop_e::DARK:
            case backdrop_e::COUNT: break;
            }
            draw->AddRectFilled(min, max, theme::color(theme::color_e::SURFACE));
        }

        void draw_marks(const detail::shown_t& s, vec2 origin, ImVec2 max)
        {
            using theme::color_e;
            const std::span<const entry_t> entries = ui_edit::entries();
            const std::span<const u32> entry_of = ui_edit::entry_of_node();
            const u32 selected = ui_edit::selected();
            for (u32 i = 0; i < entry_of.size(); i++)
            {
                if (!drawn(s, i)) { continue; }
                if (entry_of[i] == g.dropped_on)
                {
                    outline(s, i, origin, ImGui::GetColorU32(ImGuiCol_DragDropTarget), 3.0f);
                }
                else if (entry_of[i] == selected && i != entries[selected].node)
                {
                    outline(s, i, origin, theme::color(color_e::INFO_TEXT, 0.4f), 1.0f);
                }
                else if (entry_of[i] == g.hovered && entry_of[i] != selected)
                {
                    outline(s, i, origin, theme::color(color_e::INFO_TEXT, 0.7f), 1.0f);
                }
            }
            if (selected == NONE || !drawn(s, entries[selected].node)) { return; }

            const u32 node = entries[selected].node;
            ImDrawList* draw = ImGui::GetWindowDrawList();
            const ImU32 color = theme::color(color_e::INFO_TEXT);
            const detail::layout_item_t& item = s.items[node];
            if (item.pad_low.x + item.pad_low.y + item.pad_high.x + item.pad_high.y > 0.0f)
            {
                const auto in = corners_of(s, node, detail::inside_of(item), false, origin);
                draw->AddPolyline(in.data(), 4, theme::color(color_e::INFO_TEXT, 0.35f), ImDrawFlags_Closed, 1.0f);
            }
            outline(s, node, origin, color, 2.0f);
            const auto corners = handle_frame(corners_of(s, node, detail::whole_pixels(item), false, origin));
            const f32 half = std::round(ImGui::GetFontSize() * 0.22f);
            if (resizable(entries[selected], selected))
            {
                for (const vec2 edges : HANDLES)
                {
                    const ImVec2 at = handle_at(corners, edges);
                    draw->AddRectFilled({at.x - half, at.y - half}, {at.x + half, at.y + half},
                                        theme::color(color_e::TEXT));
                    draw->AddRect({at.x - half, at.y - half}, {at.x + half, at.y + half}, color);
                }
            }
            // where its offset counts from
            const u32 parent = s.nodes[node].parent;
            if (parent != NONE && s.items[parent].stack == stack_e::OVERLAY)
            {
                const rect_t room = detail::inside_of(s.items[parent]);
                const vec2 at = {room.min.x + (room.max.x - room.min.x) * item.anchor.x,
                                 room.min.y + (room.max.y - room.min.y) * item.anchor.y};
                const vec2 p = origin + detail::through(s.list.states[g.inner_state[parent]], at);
                draw->AddCircle(im(p), half * 2.0f, theme::color(color_e::WARNING_TEXT), 0, 2.0f);
            }
            if (g.drag.kind == drag_e::REORDER && g.drag.to)
            {
                draw->AddLine(g.drag.line[0], g.drag.line[1], ImGui::GetColorU32(ImGuiCol_DragDropTarget), 3.0f);
            }
            if (g.drag.kind != drag_e::MOVE && g.drag.kind != drag_e::RESIZE) { return; }
            char text[64];
            if (g.drag.kind == drag_e::MOVE)
            {
                std::snprintf(text, sizeof(text), "%g, %g", g.drag.set_offset.x, g.drag.set_offset.y);
            }
            else
            {
                std::snprintf(text, sizeof(text), "%g x %g", g.drag.set_size.x, g.drag.set_size.y);
            }
            const ImVec2 mouse = ImGui::GetMousePos();
            const f32 em = ImGui::GetFontSize();
            const ImVec2 size = ImGui::CalcTextSize(text);
            const ImVec2 at = {std::min(mouse.x + em, max.x - size.x - em * 0.5f),
                               std::min(mouse.y + em, max.y - size.y - em * 0.5f)};
            draw->AddRectFilled({at.x - em * 0.3f, at.y - em * 0.15f},
                                {at.x + size.x + em * 0.3f, at.y + size.y + em * 0.15f},
                                theme::color(color_e::CANVAS, 0.85f), theme::radius(theme::radius_e::SMALL));
            draw->AddText(at, theme::color(color_e::TEXT), text);
        }

        void draw_canvas(world_t& world, editor_context_t& ctx)
        {
            const ImVec2 room = ImGui::GetContentRegionAvail();
            const vec2 size = {std::floor(room.x), std::floor(room.y)};
            if (size.x < 1.0f || size.y < 1.0f) { return; }
            const ImVec2 cursor = ImGui::GetCursorScreenPos();
            const vec2 origin = {std::round(cursor.x), std::round(cursor.y)};
            detail::shown_t& s = ui_edit::shown();

            const vec2 output = ui_edit::output();
            if (std::exchange(g.frame, false))
            {
                const u32 selected = ui_edit::selected();
                const u32 node = selected != NONE ? ui_edit::entries()[selected].node : NONE;
                g.fit = !drawn(s, node);
                if (!g.fit)
                {
                    // in the document's pixels
                    const auto c = corners_of(s, node, detail::whole_pixels(s.items[node]), false, {});
                    rect_t r = {
                        {1e9f,  1e9f },
                        {-1e9f, -1e9f}
                    };
                    for (const ImVec2 p : c)
                    {
                        const vec2 at = {(p.x - g.pan.x) / g.zoom, (p.y - g.pan.y) / g.zoom};
                        r.min = {std::min(r.min.x, at.x), std::min(r.min.y, at.y)};
                        r.max = {std::max(r.max.x, at.x), std::max(r.max.y, at.y)};
                    }
                    frame_rect(r, size, 4.0f);
                }
            }
            if (g.fit) { frame_rect({{}, output}, size, 1.0f); }

            ImGui::InvisibleButton("##canvas", {size.x, size.y},
                                   ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight |
                                       ImGuiButtonFlags_MouseButtonMiddle);
            const bool hovered = ImGui::IsItemHovered();
            if (hovered) { ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY); }
            const ImVec2 mouse = ImGui::GetMousePos();
            const vec2 pointer = {mouse.x - origin.x, mouse.y - origin.y};

            ImDrawList* draw = ImGui::GetWindowDrawList();
            const ImVec2 max = {origin.x + size.x, origin.y + size.y};
            draw->PushClipRect(im(origin), max, true);
            draw->AddRectFilled(im(origin), max, theme::color(theme::color_e::CANVAS));

            // as of the last frame's zoom, then this one's
            find_states(s);
            if (ImGui::BeginDragDropTarget())
            {
                const u32 node = node_at(s, pointer);
                const u32 entry = node != NONE ? ui_edit::entry_of_node()[node] : 0;
                vec2 at;
                const bool placed =
                    drawn(s, ui_edit::entries()[entry].node) &&
                    detail::back_through(s.list.states[g.inner_state[ui_edit::entries()[entry].node]], pointer, at);
                if (placed)
                {
                    const rect_t in = detail::inside_of(s.items[ui_edit::entries()[entry].node]);
                    at = {std::round((at.x - in.min.x) / s.scale), std::round((at.y - in.min.y) / s.scale)};
                }
                accept_asset(entry, true, placed ? &at : nullptr);
                ImGui::EndDragDropTarget();
            }
            take_pointer(world, ctx, origin, pointer, hovered);
            detail::set_view(s, view_state(size));
            ui_edit::sync();
            find_states(s);

            const ImVec2 low = {origin.x + g.pan.x, origin.y + g.pan.y};
            const ImVec2 high = {low.x + output.x * g.zoom, low.y + output.y * g.zoom};
            draw_backdrop(draw, low, high);
            renderer::frame::submit_canvas(CANVAS, {static_cast<u32>(size.x), static_cast<u32>(size.y)});
            if (s.ready) { ui::draw(s.list, 0, CANVAS); }
            if (const u32 id = renderer::frame::get_target_texture_id(CANVAS); id != renderer::BINDLESS_NONE)
            {
                draw->AddImage(imgui::premultiplied(id), im(origin), max);
            }
            draw->AddRect(low, high, theme::color(theme::color_e::BORDER_ELEVATED));
            if (s.items.size() == s.nodes.size() && !s.nodes.empty()) { draw_marks(s, origin, max); }
            draw->PopClipRect();
        }

        // --- the bar over both

        bool toggle(const char* label, bool on)
        {
            widgets::push_button_colors(on ? widgets::button_e::TOGGLED : widgets::button_e::NORMAL);
            const bool pressed = ImGui::Button(label);
            widgets::pop_button_colors();
            return pressed;
        }

        // the selected control, as it is in each state
        void draw_states()
        {
            using namespace detail;
            const u32 selected = ui_edit::selected();
            const shown_t& s = ui_edit::shown();
            const u32 node = selected != NONE ? ui_edit::entries()[selected].node : NONE;
            const u32 control = node != NONE && node < s.nodes.size() ? s.nodes[node].control : NONE;
            if (control == NONE) { return; }
            const bool choice = s.nodes[s.controls[control].node].content.control == control_e::CHOICE;
            widgets::group_separator();
            u8 states = ui_edit::states();
            const std::pair<const char*, u8> STATES[] = {
                {choice ? "Open" : "On", ON      },
                {"Focused",              FOCUSED },
                {"Pressed",              PRESSED },
                {"Disabled",             DISABLED}
            };
            bool first = true;
            for (const auto& [label, state] : STATES)
            {
                if (!first) { ImGui::SameLine(0.0f, theme::space(theme::space_e::XS)); }
                first = false;
                if (toggle(label, (states & state) != 0)) { states ^= state; }
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
            {
                ImGui::SetTooltip("Shown here only, not saved");
            }
            ui_edit::set_states(states);
        }

        void draw_bar()
        {
            const f32 em = ImGui::GetFontSize();
            if (ImGui::Button(icons::label("add", "Add").c_str())) { ImGui::OpenPopup("##add"); }
            if (ImGui::BeginPopup("##add"))
            {
                add_menu(ui_edit::place_for_new());
                ImGui::EndPopup();
            }
            widgets::group_separator();

            const ui_document_t* document = data::get(ui_edit::shown().document);
            const vec2 reference = document ? document->reference : vec2{1920.0f, 1080.0f};
            char own[48];
            std::snprintf(own, sizeof(own), "Reference (%g x %g)", reference.x, reference.y);
            ImGui::SetNextItemWidth(em * 13.0f);
            if (ImGui::BeginCombo("##size", g.size == 0 ? own : SIZES[g.size].label))
            {
                for (u32 i = 0; i < std::size(SIZES); i++)
                {
                    if (ImGui::Selectable(i == 0 ? own : SIZES[i].label, g.size == i)) { g.size = i; }
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
            {
                ImGui::SetTooltip("The output it is shown for");
            }
            const vec2 size = g.size == 0 ? reference : SIZES[g.size].size;
            ui_edit::set_output({std::clamp(size.x, 16.0f, 16384.0f), std::clamp(size.y, 16.0f, 16384.0f)});

            ImGui::SameLine();
            ImGui::SetNextItemWidth(em * 7.0f);
            if (ImGui::BeginCombo("##backdrop", BACKDROPS[static_cast<size_t>(g.backdrop)]))
            {
                for (u32 i = 0; i < static_cast<u32>(backdrop_e::COUNT); i++)
                {
                    const backdrop_e kind = static_cast<backdrop_e>(i);
                    if (ImGui::Selectable(BACKDROPS[i], g.backdrop == kind)) { g.backdrop = kind; }
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) { ImGui::SetTooltip("Behind it, here only"); }

            ImGui::SameLine();
            if (widgets::icon_button("##fit", "fit", "Whole document", widgets::button_e::NORMAL, g.fit))
            {
                g.fit = true;
            }
            ImGui::SameLine(0.0f, theme::space(theme::space_e::XS));
            char zoom[16];
            std::snprintf(zoom, sizeof(zoom), "%.0f%%###zoom", g.zoom * 100.0f);
            if (ImGui::Button(zoom, {em * 4.0f, 0.0f}))
            {
                // each pixel one of the output's, around the middle
                g.fit = false;
                const vec2 output = ui_edit::output();
                g.pan = {std::round(g.pan.x + output.x * (g.zoom - 1.0f) * 0.5f),
                         std::round(g.pan.y + output.y * (g.zoom - 1.0f) * 0.5f)};
                g.zoom = 1.0f;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) { ImGui::SetTooltip("Click: 100%%"); }
            if (ui_edit::has_way())
            {
                ImGui::SameLine();
                if (widgets::icon_button("##way", "play", "Out and in again, by the Hidden values of its styles"))
                {
                    ui_edit::show_way();
                }
            }
            draw_states();
        }
    } // namespace

    void init_ui_document()
    {
        using commands::command_e;
        commands::set(command_e::RENAME_ELEMENT, {.id = "rename_element",
                                                  .label = "Rename",
                                                  .keys = {ImGuiKey_F2},
                                                  .scope = commands::scope_e::UI_DOCUMENT,
                                                  .enabled =
                                                      [](const editor_context_t&)
                                                  {
                                                      const u32 selected = ui_edit::selected();
                                                      return selected < ui_edit::entries().size() &&
                                                             ui_edit::is_own(selected);
                                                  },
                                                  .run =
                                                      [](world_t&, editor_context_t&, const commands::request_t&)
                                                  {
                                                      if (ui_edit::sync() && ui_edit::selected() != NONE)
                                                      {
                                                          start_rename(ui_edit::selected());
                                                      }
                                                  }});
        commands::set(command_e::FRAME_ELEMENT,
                      {.id = "frame_element",
                       .label = "Frame",
                       .keys = {ImGuiKey_F},
                       .scope = commands::scope_e::UI_DOCUMENT,
                       .enabled = [](const editor_context_t&) { return ui_edit::document().is_valid(); },
                       .run = [](world_t&, editor_context_t&, const commands::request_t&) { g.frame = true; }});
    }

    void draw_ui_document(world_t& world, editor_context_t& ctx)
    {
        if (!ui_edit::is_open()) { return; }
        const asset_handle_t handle = ui_edit::document();
        const history::doc_t doc = {history::doc_kind_e::ASSET, handle.guid};
        const std::string title = (handle.is_valid() ? std::string(widgets::asset_file_name(assets::path_of(handle)))
                                                     : std::string("UI Document")) +
                                  (handle.is_valid() && history::is_dirty(doc) ? "*" : "") + "###UI Document";
        // beside the scene view at first
        if (const ImGuiWindow* scene = ImGui::FindWindowByName("Scene Viewport"); scene && scene->DockId != 0)
        {
            ImGui::SetNextWindowDockID(scene->DockId, ImGuiCond_FirstUseEver);
        }
        bool open = true;
        g.hovered = NONE;
        g.dropped_on = NONE;
        if (ImGui::Begin(title.c_str(), &open, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse))
        {
            if (!ui_edit::sync()) { ImGui::TextDisabled(handle.is_valid() ? "Not loaded" : "Cooking ..."); }
            else
            {
                ui_edit::begin_edit(world);
                draw_bar();
                const f32 em = ImGui::GetFontSize();
                if (ImGui::BeginChild("##tree", {em * 16.0f, 0.0f}, ImGuiChildFlags_ResizeX)) { draw_tree(ctx); }
                ImGui::EndChild();
                ImGui::SameLine();
                // its keys are commands
                if (ImGui::BeginChild("##view", {}, 0, ImGuiWindowFlags_NoNavInputs)) { draw_canvas(world, ctx); }
                ImGui::EndChild();
            }
            if (ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows))
            {
                commands::set_focus(commands::scope_e::UI_DOCUMENT);
            }
        }
        ImGui::End();
        if (g.after)
        {
            const auto after = std::exchange(g.after, nullptr);
            if (ui_edit::sync()) { after(world, ctx); }
        }
        if (!open)
        {
            ui_edit::close();
            g.drag = {};
            g.renaming = NONE;
        }
    }
} // namespace tau::editor::panels
