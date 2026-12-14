#include "hierarchy.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_camera.h"
#include "tau-editor/handles.h"
#include "tau-editor/history.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/scene_edit.h"
#include "tau/components/guid.h"
#include "tau/components/prefab.h"
#include "tau/components/tag.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/entity.h"
#include "tau/systems/enabled.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tau::editor::panels
{
    // per registry, dies with its world: the entities without a transform, kept by the registry's signals; the
    // version moves with them and with any guid change
    struct hierarchy_loose_t
    {
        std::unordered_set<ecs::entity_t> entities;
        u32 version = 0;
        // tells worlds apart, an address may be reused
        u64 serial = 0;
    };

    namespace
    {
        enum class drop_e : u8
        {
            BEFORE,
            INTO,
            AFTER,
        };

        struct drop_t
        {
            std::vector<ecs::entity_t> moved;
            ecs::entity_t parent = ecs::NULL_ENTITY;
            ecs::entity_t before = ecs::NULL_ENTITY;
        };

        // one visible line of the tree, in drawing order
        struct row_t
        {
            ecs::entity_t entity;
            u64 guid;
            u32 depth;
            bool parent;
        };

        struct state_t
        {
            // rebuilt when the tree, the loose entities, the open set or the world changed
            std::vector<row_t> rows;
            std::unordered_map<u64, u32> row_of;
            u64 rows_serial = 0;
            u32 rows_tree = 0;
            u32 rows_loose = 0;
            u32 rows_open = 0;

            // by guid: open across Play / Stop and reloads
            std::unordered_set<u64> open;
            u32 open_version = 1;

            // the row with the keyboard focus, the primary after a selection request
            i32 focused_row = -1;

            u64 renaming = 0;
            bool rename_focus = false;
            // the tab to the front and focused, for a rename from elsewhere
            bool focus_window = false;
            char rename_buf[256] = {};

            bool reveal_selection = false;
            // scrolled to when drawn
            u64 scroll_to = 0;

            // a drag from a row: its entities once per drag, the row always drawn
            u64 drag_guid = 0;
            std::vector<ecs::entity_t> drag_moved;

            // applied after drawing, the tree must not change mid loop
            // started at the next draw: the double click's row
            ecs::entity_t rename = ecs::NULL_ENTITY;
            std::optional<drop_t> drop;
            std::optional<std::pair<std::string, ecs::entity_t>> asset_drop;
            std::optional<std::pair<u64, bool>> enable;
            std::vector<std::pair<u64, bool>> toggled_open;
        };

        state_t g;
        u64 g_serial = 0;

        // ---- the loose entities through the registry's signals

        void loose_add(ecs::registry_t& reg, ecs::entity_t entity)
        {
            hierarchy_loose_t& l = reg.ctx().get<hierarchy_loose_t>();
            if (l.entities.insert(entity).second) { l.version++; }
        }

        void loose_remove(ecs::registry_t& reg, ecs::entity_t entity)
        {
            hierarchy_loose_t& l = reg.ctx().get<hierarchy_loose_t>();
            if (l.entities.erase(entity) != 0) { l.version++; }
        }

        // a removed transform leaves the entity loose; its destroy removes it again
        void on_transform_destroy(ecs::registry_t& reg, ecs::entity_t entity) { loose_add(reg, entity); }

        void on_guid(ecs::registry_t& reg, ecs::entity_t) { reg.ctx().get<hierarchy_loose_t>().version++; }

        hierarchy_loose_t& loose_of(ecs::registry_t& reg)
        {
            if (hierarchy_loose_t* l = reg.ctx().find<hierarchy_loose_t>()) { return *l; }
            hierarchy_loose_t& l = reg.ctx().emplace<hierarchy_loose_t>();
            l.serial = ++g_serial;
            for (const ecs::entity_t entity : reg.view<ecs::entity_t>())
            {
                if (!reg.all_of<transform_t>(entity)) { l.entities.insert(entity); }
            }
            reg.on_construct<ecs::entity_t>().connect<&loose_add>();
            reg.on_destroy<ecs::entity_t>().connect<&loose_remove>();
            reg.on_construct<transform_t>().connect<&loose_remove>();
            reg.on_destroy<transform_t>().connect<&on_transform_destroy>();
            reg.on_construct<entity_guid_t>().connect<&on_guid>();
            reg.on_update<entity_guid_t>().connect<&on_guid>();
            return l;
        }

        // ---- the rows

        void rebuild_rows(ecs::registry_t& reg, const hierarchy_loose_t& loose)
        {
            g.rows.clear();
            g.row_of.clear();
            const auto add = [&](ecs::entity_t entity, u32 depth, bool parent)
            {
                const u64 guid = guid_system::ensure(reg, entity);
                g.row_of.emplace(guid, static_cast<u32>(g.rows.size()));
                g.rows.push_back({entity, guid, depth, parent});
                return guid;
            };

            // preorder, the open nodes' children only
            std::vector<std::pair<ecs::entity_t, u32>> stack;
            const auto push_children = [&](ecs::entity_t first, u32 depth)
            {
                const size_t at = stack.size();
                for (ecs::entity_t c = first; c != ecs::NULL_ENTITY; c = transform_system::next_sibling(reg, c))
                {
                    stack.emplace_back(c, depth);
                }
                std::reverse(stack.begin() + static_cast<std::ptrdiff_t>(at), stack.end());
            };
            push_children(transform_system::first_root(reg), 0);
            while (!stack.empty())
            {
                const auto [entity, depth] = stack.back();
                stack.pop_back();
                const ecs::entity_t first_child = transform_system::first_child(reg, entity);
                const u64 guid = add(entity, depth, first_child != ecs::NULL_ENTITY);
                if (first_child != ecs::NULL_ENTITY && g.open.contains(guid)) { push_children(first_child, depth + 1); }
            }

            std::vector<ecs::entity_t> flat(loose.entities.begin(), loose.entities.end());
            std::sort(flat.begin(), flat.end());
            for (const ecs::entity_t entity : flat) { add(entity, 0, false); }

            g.rows_serial = loose.serial;
            g.rows_tree = transform_system::version(reg);
            g.rows_loose = loose.version;
            g.rows_open = g.open_version;
        }

        void refresh_rows(ecs::registry_t& reg)
        {
            const hierarchy_loose_t& loose = loose_of(reg);
            if (g.rows_serial != loose.serial || g.rows_tree != transform_system::version(reg) ||
                g.rows_loose != loose.version || g.rows_open != g.open_version)
            {
                rebuild_rows(reg, loose);
            }
        }

        i32 row_index(u64 guid)
        {
            const auto it = g.row_of.find(guid);
            return it != g.row_of.end() ? static_cast<i32>(it->second) : -1;
        }

        void open_above(const world_t& world, ecs::entity_t entity)
        {
            for (ecs::entity_t p = transform_system::parent(world.registry, entity); p != ecs::NULL_ENTITY;
                 p = transform_system::parent(world.registry, p))
            {
                if (g.open.insert(guid_system::of(world.registry, p)).second) { g.open_version++; }
            }
        }

        // ---- actions

        void start_rename(world_t& world, ecs::entity_t entity)
        {
            const std::string name = scene_edit::display_name(world, entity);
            std::snprintf(g.rename_buf, sizeof(g.rename_buf), "%s", name.c_str());

            g.renaming = guid_system::ensure(world.registry, entity);
            g.rename_focus = true;
            g.scroll_to = g.renaming;
            open_above(world, entity);
        }

        void finish_rename(world_t& world, bool apply)
        {
            const ecs::entity_t entity = guid_system::find(world.registry, g.renaming);
            g.renaming = 0;
            if (!apply || entity == ecs::NULL_ENTITY || scene_edit::display_name(world, entity) == g.rename_buf)
            {
                return;
            }

            const history::target_t target = history::entity_target(guid_system::of(world.registry, entity));
            history::begin(world, "Rename", {&target, 1});
            world.registry.emplace_or_replace<tag_t>(entity).name = g.rename_buf;
            history::end(world);
        }

        std::vector<ecs::entity_t> dragged_entities(world_t& world, const editor_context_t& ctx, u64 guid)
        {
            std::vector<ecs::entity_t> moved;
            if (ctx.selection.contains(guid)) { moved = scene_edit::selected_roots(world, ctx); }
            else if (const ecs::entity_t entity = guid_system::find(world.registry, guid); entity != ecs::NULL_ENTITY)
            {
                moved.push_back(entity);
            }

            // only an instance root moves, parts follow the prefab
            std::erase_if(moved,
                          [&](ecs::entity_t e)
                          {
                              const ecs::entity_t root = prefab_edit::instance_root(world, e);
                              return !world.registry.all_of<transform_t>(e) || (root != ecs::NULL_ENTITY && root != e);
                          });
            std::erase(moved, prefab_stage::root(world));
            return moved;
        }

        // once per drag; a drag from elsewhere (another window) asks each frame
        const std::vector<ecs::entity_t>& drag_moved(world_t& world, const editor_context_t& ctx, u64 guid)
        {
            if (g.drag_guid != guid)
            {
                g.drag_guid = guid;
                g.drag_moved = dragged_entities(world, ctx, guid);
            }
            return g.drag_moved;
        }

        bool is_within(const world_t& world, ecs::entity_t entity, ecs::entity_t ancestor)
        {
            for (ecs::entity_t e = entity; e != ecs::NULL_ENTITY; e = transform_system::parent(world.registry, e))
            {
                if (e == ancestor) { return true; }
            }
            return false;
        }

        bool can_move_under(const world_t& world, const std::vector<ecs::entity_t>& moved, ecs::entity_t parent)
        {
            if (moved.empty()) { return false; }
            if (parent == ecs::NULL_ENTITY && prefab_stage::is_open()) { return false; }
            return std::none_of(moved.begin(), moved.end(), [&](ecs::entity_t m)
                                { return parent != ecs::NULL_ENTITY && is_within(world, parent, m); });
        }

        void move_entities(world_t& world, const drop_t& drop)
        {
            std::vector<history::target_t> targets;
            for (const ecs::entity_t entity : drop.moved)
            {
                targets.push_back(history::entity_target(guid_system::of(world.registry, entity)));
            }

            const bool same_parent =
                std::all_of(drop.moved.begin(), drop.moved.end(), [&](ecs::entity_t e)
                            { return transform_system::parent(world.registry, e) == drop.parent; });
            history::begin(world, scene_edit::count_label(same_parent ? "Reorder" : "Reparent", world, drop.moved),
                           targets);
            for (const ecs::entity_t entity : drop.moved)
            {
                transform_system::set_parent_keep_world(world.registry, entity, drop.parent, drop.before);
            }
            history::end(world);

            if (drop.parent != ecs::NULL_ENTITY)
            {
                if (g.open.insert(guid_system::of(world.registry, drop.parent)).second) { g.open_version++; }
            }
        }

        void set_enabled(world_t& world, u64 guid, bool on)
        {
            const entity_ref_t entity = entity::find(world, guid);
            if (!entity.valid() || entity.enabled() == on) { return; }
            const history::target_t target = history::entity_target(guid);
            history::begin(world, on ? "Enable Entity" : "Disable Entity", {&target, 1});
            entity.set_enabled_now(on);
            history::end(world);
        }

        // ---- the selection through ImGui's multi-select: rows by index

        void apply_requests(const ImGuiMultiSelectIO* io, editor_context_t& ctx)
        {
            if (!io || io->Requests.Size == 0) { return; }
            const u64 primary = ctx.selection.primary();
            for (const ImGuiSelectionRequest& r : io->Requests)
            {
                if (r.Type == ImGuiSelectionRequestType_SetAll)
                {
                    ctx.selection.clear();
                    if (r.Selected)
                    {
                        for (const row_t& row : g.rows) { ctx.selection.add(row.guid); }
                    }
                }
                else if (r.Type == ImGuiSelectionRequestType_SetRange)
                {
                    const i64 last = std::min<i64>(r.RangeLastItem, static_cast<i64>(g.rows.size()) - 1);
                    for (i64 i = std::max<i64>(r.RangeFirstItem, 0); i <= last; i++)
                    {
                        r.Selected ? ctx.selection.add(g.rows[i].guid) : ctx.selection.remove(g.rows[i].guid);
                    }
                }
            }
            // the clicked or keyboard-moved row leads (the inspector shows the primary), else the one before stays
            if (g.focused_row >= 0 && g.focused_row < static_cast<i32>(g.rows.size()) &&
                ctx.selection.contains(g.rows[g.focused_row].guid))
            {
                ctx.selection.add(g.rows[g.focused_row].guid);
            }
            else if (ctx.selection.contains(primary)) { ctx.selection.add(primary); }
        }

        // ---- drawing

        void accept_asset(ecs::entity_t parent)
        {
            const ImGuiPayload* peek = ImGui::GetDragDropPayload();
            if (!peek || !peek->IsDataType(ASSET_PAYLOAD)) { return; }

            const asset_editors::asset_editor_t* editor = asset_editors::of_path(static_cast<const char*>(peek->Data));
            if (!editor || !editor->drop_on_entity) { return; }

            if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(ASSET_PAYLOAD))
            {
                g.asset_drop = std::make_pair(std::string(static_cast<const char*>(payload->Data)), parent);
            }
        }

        // the whole row, the tick included
        void draw_drop_target(world_t& world, const editor_context_t& ctx, const row_t& row, const ImRect& rect)
        {
            if (!ImGui::BeginDragDropTargetCustom(rect, ImGui::GetID("##row_drop"))) { return; }
            accept_asset(row.entity);

            const f32 edge = rect.GetHeight() * 0.25f;
            const f32 mouse_y = ImGui::GetMousePos().y;
            const drop_e where = mouse_y < rect.Min.y + edge   ? drop_e::BEFORE
                                 : mouse_y > rect.Max.y - edge ? drop_e::AFTER
                                                               : drop_e::INTO;

            constexpr ImGuiDragDropFlags flags =
                ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect;
            if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(ENTITY_PAYLOAD, flags))
            {
                drop_t drop;
                drop.moved = drag_moved(world, ctx, *static_cast<const u64*>(payload->Data));
                drop.parent = where == drop_e::INTO ? row.entity : transform_system::parent(world.registry, row.entity);
                if (where == drop_e::BEFORE) { drop.before = row.entity; }
                else if (where == drop_e::AFTER)
                {
                    drop.before = transform_system::next_sibling(world.registry, row.entity);
                    while (drop.before != ecs::NULL_ENTITY &&
                           std::find(drop.moved.begin(), drop.moved.end(), drop.before) != drop.moved.end())
                    {
                        drop.before = transform_system::next_sibling(world.registry, drop.before);
                    }
                }

                const bool onto_moved = std::any_of(drop.moved.begin(), drop.moved.end(),
                                                    [&](ecs::entity_t m) { return is_within(world, row.entity, m); });
                if (!onto_moved && can_move_under(world, drop.moved, drop.parent))
                {
                    const ImU32 color = ImGui::GetColorU32(ImGuiCol_DragDropTarget);
                    ImDrawList* draw = ImGui::GetWindowDrawList();
                    if (where == drop_e::INTO) { draw->AddRect(rect.Min, rect.Max, color, 0.0f, 2.0f); }
                    else
                    {
                        const f32 y = where == drop_e::BEFORE ? rect.Min.y : rect.Max.y;
                        draw->AddLine(ImVec2(rect.Min.x, y), ImVec2(rect.Max.x, y), color, 2.0f);
                    }

                    if (payload->IsDelivery())
                    {
                        // checked again against the tree as it is now
                        drop.moved = dragged_entities(world, ctx, *static_cast<const u64*>(payload->Data));
                        g.drop = std::move(drop);
                    }
                }
            }
            ImGui::EndDragDropTarget();
        }

        void draw_context_menu(world_t& world, editor_context_t& ctx, const row_t& row, bool transform)
        {
            if (!ImGui::BeginPopupContextItem()) { return; }
            ImGui::BeginDisabled(!transform);
            commands::menu_item(ctx, {.command = commands::command_e::CREATE_ENTITY, .guid = row.guid}, "Create Child");
            ImGui::EndDisabled();
            commands::menu_item(ctx, commands::command_e::DUPLICATE_ENTITIES);
            commands::menu_item(ctx, {.command = commands::command_e::RENAME_ENTITY, .guid = row.guid});
            commands::menu_item(ctx, commands::command_e::DELETE_ENTITIES);
            if (const ecs::entity_t root = prefab_edit::instance_root(world, row.entity); root != ecs::NULL_ENTITY)
            {
                ImGui::Separator();
                if (ImGui::MenuItem("Open Prefab", nullptr, false,
                                    commands::enabled(ctx, commands::command_e::OPEN_PREFAB)))
                {
                    commands::push(commands::command_e::OPEN_PREFAB, prefab_edit::prefab_path(world, root),
                                   world.registry.get<prefab_part_t>(row.entity).source);
                }
            }
            ImGui::EndPopup();
        }

        void draw_rename_field(world_t& world, f32 label_x, f32 right, f32 y)
        {
            ImGui::SetCursorScreenPos(ImVec2(label_x, y));
            ImGui::SetNextItemWidth(std::max(right - label_x, 1.0f));
            if (g.rename_focus)
            {
                ImGui::SetKeyboardFocusHere();
                g.rename_focus = false;
            }

            constexpr ImGuiInputTextFlags input_flags =
                ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll;
            // the row's height, as the clipper steps by it
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ImGui::GetStyle().FramePadding.x, 0.0f));
            if (ImGui::InputText("##rename", g.rename_buf, sizeof(g.rename_buf), input_flags))
            {
                finish_rename(world, true);
            }
            else if (ImGui::IsItemDeactivated()) { finish_rename(world, !ImGui::IsKeyPressed(ImGuiKey_Escape, false)); }
            ImGui::PopStyleVar();
        }

        void draw_row(world_t& world, editor_context_t& ctx, i32 index)
        {
            const row_t& row = g.rows[index];
            ecs::registry_t& reg = world.registry;
            if (!reg.valid(row.entity)) { return; }

            const bool transform = reg.all_of<transform_t>(row.entity);
            const bool selected = ctx.selection.contains(row.guid);
            const bool renaming = g.renaming == row.guid;
            const ImGuiStyle& style = ImGui::GetStyle();

            ImGui::PushID(reinterpret_cast<void*>(static_cast<intptr_t>(row.guid)));
            ImGui::SetCursorPosX(ImGui::GetCursorStartPos().x + static_cast<f32>(row.depth) * style.IndentSpacing);
            const f32 label_x = ImGui::GetCursorScreenPos().x + ImGui::GetTreeNodeToLabelSpacing();

            ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanFullWidth |
                                       ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_AllowOverlap;
            if (!row.parent) { flags |= ImGuiTreeNodeFlags_Leaf; }
            if (selected) { flags |= ImGuiTreeNodeFlags_Selected; }

            ImGui::SetNextItemOpen(row.parent && g.open.contains(row.guid));
            ImGui::SetNextItemSelectionUserData(index);
            const bool open = ImGui::TreeNodeEx("##row", flags);
            const ImRect rect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
            if (ImGui::IsItemToggledOpen()) { g.toggled_open.emplace_back(row.guid, open); }
            if (ImGui::IsItemFocused()) { g.focused_row = index; }
            if (g.scroll_to == row.guid)
            {
                ImGui::SetScrollHereY(0.5f);
                g.scroll_to = 0;
            }

            const f32 tick = ImGui::GetFontSize();
            const f32 right = rect.Max.x - tick - style.ItemInnerSpacing.x;

            if (!renaming)
            {
                // the name, cut before the tick
                const tag_t* tag = reg.try_get<tag_t>(row.entity);
                char unnamed[32];
                if (!tag) { std::snprintf(unnamed, sizeof(unnamed), "Entity %u", ecs::get_entity_id(row.entity)); }
                const char* name = tag ? tag->name.c_str() : unnamed;
                const bool part = reg.all_of<prefab_part_t>(row.entity);
                const bool off = !enabled_system::enabled_in_hierarchy(reg, row.entity);
                ImVec4 color = part ? ImVec4(0.45f, 0.72f, 1.0f, 1.0f) : style.Colors[ImGuiCol_Text];
                // turned off, or below one
                if (off) { color.w *= 0.45f; }
                ImGui::PushStyleColor(ImGuiCol_Text, color);
                ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), ImVec2(label_x, rect.Min.y),
                                          ImVec2(right, rect.Max.y), right, name, nullptr, nullptr);
                ImGui::PopStyleColor();

                // not a quick second click on the tick
                if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) &&
                    ImGui::GetMousePos().x < right)
                {
                    g.rename = row.entity;
                }

                if (transform && ImGui::BeginDragDropSource())
                {
                    ImGui::SetDragDropPayload(ENTITY_PAYLOAD, &row.guid, sizeof(row.guid));
                    const size_t count = selected ? ctx.selection.size() : 1;
                    if (count > 1) { ImGui::Text("%zu entities", count); }
                    else
                    {
                        ImGui::TextUnformatted(name);
                    }
                    ImGui::EndDragDropSource();
                }
                draw_context_menu(world, ctx, row, transform);
            }
            else
            {
                draw_rename_field(world, label_x, right, rect.Min.y);
            }

            // the entity's own flag; below a turned off one it stays off either way
            ImGui::SameLine();
            ImGui::SetCursorScreenPos(ImVec2(rect.Max.x - tick, rect.Min.y));
            ImGui::PushItemFlag(ImGuiItemFlags_NoNav, true);
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(0.0f, 0.0f));
            bool on = enabled_system::enabled(reg, row.entity);
            if (ImGui::Checkbox("##enabled", &on)) { g.enable = std::make_pair(row.guid, on); }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) { ImGui::SetTooltip(on ? "Enabled" : "Disabled"); }
            ImGui::PopStyleVar();
            ImGui::PopItemFlag();

            if (transform) { draw_drop_target(world, ctx, row, rect); }
            ImGui::PopID();
        }

        // below the rows: a drop there goes to the top level, a right click creates
        void draw_empty_space(world_t& world, editor_context_t& ctx)
        {
            const ImVec2 min = ImGui::GetCursorScreenPos();
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const ImRect rect(min, ImVec2(min.x + std::max(avail.x, 1.0f), min.y + std::max(avail.y, 24.0f)));
            // reserves the space without an item: box selection starts there
            ImGui::Dummy(ImVec2(rect.GetWidth(), rect.GetHeight()));

            if (ImGui::BeginDragDropTargetCustom(rect, ImGui::GetID("##hierarchy_empty")))
            {
                accept_asset(ecs::NULL_ENTITY);

                constexpr ImGuiDragDropFlags flags =
                    ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect;
                if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(ENTITY_PAYLOAD, flags))
                {
                    drop_t drop;
                    drop.moved = drag_moved(world, ctx, *static_cast<const u64*>(payload->Data));
                    if (can_move_under(world, drop.moved, ecs::NULL_ENTITY))
                    {
                        ImGui::GetWindowDrawList()->AddLine(min, ImVec2(rect.Max.x, min.y),
                                                            ImGui::GetColorU32(ImGuiCol_DragDropTarget), 2.0f);
                        if (payload->IsDelivery())
                        {
                            drop.moved = dragged_entities(world, ctx, *static_cast<const u64*>(payload->Data));
                            g.drop = std::move(drop);
                        }
                    }
                }
                ImGui::EndDragDropTarget();
            }

            if (ImGui::BeginPopupContextWindow("##hierarchy_empty_menu",
                                               ImGuiPopupFlags_MouseButtonRight | ImGuiPopupFlags_NoOpenOverItems))
            {
                commands::menu_item(ctx, commands::command_e::CREATE_ENTITY);
                ImGui::EndPopup();
            }
        }

        void draw_rows(world_t& world, editor_context_t& ctx)
        {
            if (g.reveal_selection)
            {
                g.reveal_selection = false;
                const ecs::entity_t primary = guid_system::find(world.registry, ctx.selection.primary());
                if (primary != ecs::NULL_ENTITY)
                {
                    open_above(world, primary);
                    g.scroll_to = ctx.selection.primary();
                }
            }
            refresh_rows(world.registry);

            // selected on release: a drag from a row moves it, a box selection starts from empty space
            constexpr ImGuiMultiSelectFlags ms_flags =
                ImGuiMultiSelectFlags_ClearOnEscape | ImGuiMultiSelectFlags_ClearOnClickVoid |
                ImGuiMultiSelectFlags_BoxSelect1d | ImGuiMultiSelectFlags_SelectOnClickRelease;
            const i32 count = static_cast<i32>(g.rows.size());
            g.focused_row = -1;
            ImGuiMultiSelectIO* io = ImGui::BeginMultiSelect(ms_flags, static_cast<int>(ctx.selection.size()), count);
            apply_requests(io, ctx);

            ImGuiListClipper clipper;
            clipper.Begin(count);
            // drawn wherever they are: the range's source, the renamed, the dragged and the scrolled-to row
            if (io->RangeSrcItem >= 0 && io->RangeSrcItem < count)
            {
                clipper.IncludeItemByIndex(static_cast<int>(io->RangeSrcItem));
            }
            for (const u64 guid : {g.renaming, g.scroll_to})
            {
                if (const i32 i = guid != 0 ? row_index(guid) : -1; i >= 0) { clipper.IncludeItemByIndex(i); }
            }
            if (const ImGuiPayload* payload = ImGui::GetDragDropPayload();
                payload && payload->IsDataType(ENTITY_PAYLOAD) && ImGui::IsDragDropActive())
            {
                if (const i32 i = row_index(*static_cast<const u64*>(payload->Data)); i >= 0)
                {
                    clipper.IncludeItemByIndex(i);
                }
            }
            while (clipper.Step())
            {
                for (i32 i = clipper.DisplayStart; i < clipper.DisplayEnd; i++) { draw_row(world, ctx, i); }
            }
            draw_empty_space(world, ctx);

            io = ImGui::EndMultiSelect();
            apply_requests(io, ctx);

            for (const auto& [guid, open] : g.toggled_open)
            {
                if (open ? g.open.insert(guid).second : g.open.erase(guid) != 0) { g.open_version++; }
            }
            g.toggled_open.clear();
        }

        void run_rename(world_t& world)
        {
            const ecs::entity_t entity = std::exchange(g.rename, ecs::NULL_ENTITY);
            if (world.registry.valid(entity)) { start_rename(world, entity); }
        }
    } // namespace

    void init_hierarchy(editor_context_t&)
    {
        commands::set(commands::command_e::RENAME_ENTITY,
                      {.id = "rename",
                       .label = "Rename",
                       .keys = {ImGuiKey_F2},
                       .scope = commands::scope_e::SCENE,
                       .enabled = [](const editor_context_t& ctx)
                       { return ctx.selection.primary() != 0 && !handles::dragging(); },
                       .run =
                           [](world_t& world, editor_context_t& ctx, const commands::request_t& request)
                       {
                           const u64 guid = request.guid != 0 ? request.guid : ctx.selection.primary();
                           const ecs::entity_t entity = guid_system::find(world.registry, guid);
                           if (entity == ecs::NULL_ENTITY) { return; }
                           start_rename(world, entity);
                           g.focus_window = true;
                       }});
    }

    void reveal_selection() { g.reveal_selection = true; }

    void draw_hierarchy(world_t& world, editor_context_t& ctx)
    {
        if (std::exchange(g.focus_window, false)) { ImGui::SetNextWindowFocus(); }
        if (ImGui::Begin("Hierarchy"))
        {
            commands::button(ctx, commands::command_e::CREATE_ENTITY, "+ Create Entity");

            ImGui::Separator();

            // the multi-select's scope (box selection, a click on nothing) is this child
            if (ImGui::BeginChild("##rows")) { draw_rows(world, ctx); }
            ImGui::EndChild();

            if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !editor_camera::flying())
            {
                commands::set_focus(commands::scope_e::SCENE);
            }

            if (!ImGui::IsDragDropActive()) { g.drag_guid = 0; }
            if (g.asset_drop)
            {
                if (const asset_editors::asset_editor_t* editor = asset_editors::of_path(g.asset_drop->first))
                {
                    editor->drop_on_entity(world, ctx, g.asset_drop->first, g.asset_drop->second);
                }
                g.asset_drop.reset();
            }
            if (g.drop)
            {
                move_entities(world, *g.drop);
                g.drop.reset();
            }
            if (g.enable)
            {
                set_enabled(world, g.enable->first, g.enable->second);
                g.enable.reset();
            }
            run_rename(world);
        }

        ImGui::End();
    }
} // namespace tau::editor::panels
