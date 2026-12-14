#include "hierarchy.h"

#include "imgui.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_camera.h"
#include "tau-editor/handles.h"
#include "tau-editor/history.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/scene_edit.h"
#include "tau/components/prefab.h"
#include "tau/components/tag.h"
#include "tau/components/transform.h"
#include "tau/ecs_fwd.h"
#include "tau/systems/enabled.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tau::editor::panels
{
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

        struct state_t
        {
            std::vector<u64> rows;
            std::vector<u64> last_rows;
            u64 anchor = 0;

            // press on a selected row selects only it on release, unless it became a drag
            u64 pending_click = 0;
            bool dragged = false;

            u64 renaming = 0;
            bool rename_focus = false;
            // the tab to the front and focused, for a rename from elsewhere
            bool focus_window = false;
            char rename_buf[256] = {};

            std::unordered_set<u64> reveal;
            bool reveal_selection = false;

            // applied after drawing, the tree must not change mid loop
            // started at the next draw: the double click's row
            ecs::entity_t rename = ecs::NULL_ENTITY;
            std::optional<drop_t> drop;
            std::optional<std::pair<std::string, ecs::entity_t>> asset_drop;
        };

        state_t g;

        ecs::entity_t parent_of(const world_t& world, ecs::entity_t entity)
        { return transform_system::parent(world.registry, entity); }

        bool is_within(const world_t& world, ecs::entity_t entity, ecs::entity_t ancestor)
        {
            for (ecs::entity_t e = entity; e != ecs::NULL_ENTITY; e = parent_of(world, e))
            {
                if (e == ancestor) { return true; }
            }
            return false;
        }

        void start_rename(world_t& world, ecs::entity_t entity)
        {
            const std::string name = scene_edit::display_name(world, entity);
            std::snprintf(g.rename_buf, sizeof(g.rename_buf), "%s", name.c_str());

            g.renaming = guid_system::ensure(world.registry, entity);
            g.rename_focus = true;
            for (ecs::entity_t p = parent_of(world, entity); p != ecs::NULL_ENTITY; p = parent_of(world, p))
            {
                g.reveal.insert(guid_system::of(world.registry, p));
            }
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

            const bool same_parent = std::all_of(drop.moved.begin(), drop.moved.end(),
                                                 [&](ecs::entity_t e) { return parent_of(world, e) == drop.parent; });
            history::begin(world, scene_edit::count_label(same_parent ? "Reorder" : "Reparent", world, drop.moved),
                           targets);
            for (const ecs::entity_t entity : drop.moved)
            {
                transform_system::set_parent_keep_world(world.registry, entity, drop.parent, drop.before);
            }
            history::end(world);

            if (drop.parent != ecs::NULL_ENTITY) { g.reveal.insert(guid_system::of(world.registry, drop.parent)); }
        }

        void on_press(editor_context_t& ctx, u64 guid, bool selected)
        {
            const ImGuiIO& io = ImGui::GetIO();
            g.dragged = false;

            const u64 anchor = ctx.selection.contains(g.anchor) ? g.anchor : ctx.selection.primary();
            if (io.KeyShift && anchor != 0)
            {
                const auto a = std::find(g.last_rows.begin(), g.last_rows.end(), anchor);
                const auto b = std::find(g.last_rows.begin(), g.last_rows.end(), guid);
                if (a != g.last_rows.end() && b != g.last_rows.end())
                {
                    ctx.selection.clear();
                    for (auto it = std::min(a, b); it <= std::max(a, b); ++it)
                    {
                        if (*it != guid) { ctx.selection.guids.push_back(*it); }
                    }
                    ctx.selection.guids.push_back(guid);
                    return;
                }
            }

            if (io.KeyCtrl) { ctx.selection.toggle(guid); }
            else if (!selected) { ctx.selection.set(guid); }
            else
            {
                g.pending_click = guid;
            }
            g.anchor = guid;
        }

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

        void draw_drop_target(world_t& world, const editor_context_t& ctx, ecs::entity_t entity)
        {
            if (!ImGui::BeginDragDropTarget()) { return; }
            accept_asset(entity);

            const ImVec2 min = ImGui::GetItemRectMin();
            const ImVec2 max = ImGui::GetItemRectMax();
            const f32 edge = (max.y - min.y) * 0.25f;
            const f32 mouse_y = ImGui::GetMousePos().y;
            const drop_e where = mouse_y < min.y + edge   ? drop_e::BEFORE
                                 : mouse_y > max.y - edge ? drop_e::AFTER
                                                          : drop_e::INTO;

            constexpr ImGuiDragDropFlags flags =
                ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect;
            if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(ENTITY_PAYLOAD, flags))
            {
                drop_t drop;
                drop.moved = dragged_entities(world, ctx, *static_cast<const u64*>(payload->Data));
                drop.parent = where == drop_e::INTO ? entity : parent_of(world, entity);
                if (where == drop_e::BEFORE) { drop.before = entity; }
                else if (where == drop_e::AFTER)
                {
                    drop.before = transform_system::next_sibling(world.registry, entity);
                    while (drop.before != ecs::NULL_ENTITY &&
                           std::find(drop.moved.begin(), drop.moved.end(), drop.before) != drop.moved.end())
                    {
                        drop.before = transform_system::next_sibling(world.registry, drop.before);
                    }
                }

                const bool onto_moved = std::any_of(drop.moved.begin(), drop.moved.end(),
                                                    [&](ecs::entity_t m) { return is_within(world, entity, m); });
                if (!onto_moved && can_move_under(world, drop.moved, drop.parent))
                {
                    const ImU32 color = ImGui::GetColorU32(ImGuiCol_DragDropTarget);
                    ImDrawList* draw = ImGui::GetWindowDrawList();
                    if (where == drop_e::INTO) { draw->AddRect(min, max, color, 0.0f, 0, 2.0f); }
                    else
                    {
                        const f32 y = where == drop_e::BEFORE ? min.y : max.y;
                        draw->AddLine(ImVec2(min.x, y), ImVec2(max.x, y), color, 2.0f);
                    }

                    if (payload->IsDelivery()) { g.drop = std::move(drop); }
                }
            }
            ImGui::EndDragDropTarget();
        }

        void draw_node(world_t& world, editor_context_t& ctx, ecs::entity_t entity)
        {
            const bool transform = world.registry.all_of<transform_t>(entity);
            const ecs::entity_t first_child = transform_system::first_child(world.registry, entity);
            const u64 guid = guid_system::ensure(world.registry, entity);
            const bool selected = ctx.selection.contains(guid);
            const bool renaming = g.renaming == guid;
            g.rows.push_back(guid);

            ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth;
            if (first_child == ecs::NULL_ENTITY) { flags |= ImGuiTreeNodeFlags_Leaf; }
            if (selected) { flags |= ImGuiTreeNodeFlags_Selected; }
            if (renaming) { flags |= ImGuiTreeNodeFlags_AllowOverlap; }
            if (g.reveal.contains(guid)) { ImGui::SetNextItemOpen(true); }

            const std::string name = scene_edit::display_name(world, entity);
            const bool part = world.registry.all_of<prefab_part_t>(entity);
            const bool off = !enabled_system::enabled_in_hierarchy(world.registry, entity);
            if (part || off)
            {
                ImVec4 color = part ? ImVec4(0.45f, 0.72f, 1.0f, 1.0f) : ImGui::GetStyleColorVec4(ImGuiCol_Text);
                // turned off, or below one
                if (off) { color.w *= 0.45f; }
                ImGui::PushStyleColor(ImGuiCol_Text, color);
            }
            const bool open = ImGui::TreeNodeEx(reinterpret_cast<void*>(static_cast<intptr_t>(guid)), flags, "%s",
                                                renaming ? "" : name.c_str());
            if (part || off) { ImGui::PopStyleColor(); }

            if (g.reveal_selection && guid == ctx.selection.primary()) { ImGui::SetScrollHereY(0.5f); }

            if (!renaming)
            {
                if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && !ImGui::IsItemToggledOpen())
                {
                    on_press(ctx, guid, selected);
                }
                if (ImGui::IsItemClicked(ImGuiMouseButton_Right) && !selected)
                {
                    ctx.selection.set(guid);
                    g.anchor = guid;
                }
                if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { g.rename = entity; }

                if (transform && ImGui::BeginDragDropSource())
                {
                    g.dragged = true;
                    ImGui::SetDragDropPayload(ENTITY_PAYLOAD, &guid, sizeof(guid));
                    const size_t count = selected ? ctx.selection.guids.size() : 1;
                    if (count > 1) { ImGui::Text("%zu entities", count); }
                    else
                    {
                        ImGui::TextUnformatted(name.c_str());
                    }
                    ImGui::EndDragDropSource();
                }
                if (transform) { draw_drop_target(world, ctx, entity); }

                // the right click selected the row
                if (ImGui::BeginPopupContextItem())
                {
                    ImGui::BeginDisabled(!transform);
                    commands::menu_item(ctx, {.command = commands::command_e::CREATE_ENTITY, .guid = guid},
                                        "Create Child");
                    ImGui::EndDisabled();
                    commands::menu_item(ctx, commands::command_e::DUPLICATE_ENTITIES);
                    commands::menu_item(ctx, {.command = commands::command_e::RENAME_ENTITY, .guid = guid});
                    commands::menu_item(ctx, commands::command_e::DELETE_ENTITIES);
                    if (const ecs::entity_t root = prefab_edit::instance_root(world, entity); root != ecs::NULL_ENTITY)
                    {
                        ImGui::Separator();
                        if (ImGui::MenuItem("Open Prefab", nullptr, false,
                                            commands::enabled(ctx, commands::command_e::OPEN_PREFAB)))
                        {
                            commands::push(commands::command_e::OPEN_PREFAB, prefab_edit::prefab_path(world, root),
                                           world.registry.get<prefab_part_t>(entity).source);
                        }
                    }
                    ImGui::EndPopup();
                }
            }
            else
            {
                ImGui::SameLine();
                ImGui::SetCursorScreenPos(
                    ImVec2(ImGui::GetItemRectMin().x + ImGui::GetTreeNodeToLabelSpacing(), ImGui::GetItemRectMin().y));
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (g.rename_focus)
                {
                    ImGui::SetKeyboardFocusHere();
                    g.rename_focus = false;
                }

                constexpr ImGuiInputTextFlags input_flags =
                    ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll;
                if (ImGui::InputText("##rename", g.rename_buf, sizeof(g.rename_buf), input_flags))
                {
                    finish_rename(world, true);
                }
                else if (ImGui::IsItemDeactivated())
                {
                    finish_rename(world, !ImGui::IsKeyPressed(ImGuiKey_Escape, false));
                }
            }

            if (open)
            {
                for (ecs::entity_t child = first_child; child != ecs::NULL_ENTITY;)
                {
                    // next one first, safe if the tree changes
                    const ecs::entity_t next = transform_system::next_sibling(world.registry, child);
                    draw_node(world, ctx, child);
                    child = next;
                }
                ImGui::TreePop();
            }
        }

        void draw_empty_space(world_t& world, editor_context_t& ctx)
        {
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            ImGui::InvisibleButton("##hierarchy_empty", ImVec2(std::max(avail.x, 1.0f), std::max(avail.y, 24.0f)));

            if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) { ctx.selection.clear(); }

            if (ImGui::BeginDragDropTarget())
            {
                accept_asset(ecs::NULL_ENTITY);

                constexpr ImGuiDragDropFlags flags =
                    ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect;
                if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(ENTITY_PAYLOAD, flags))
                {
                    drop_t drop;
                    drop.moved = dragged_entities(world, ctx, *static_cast<const u64*>(payload->Data));
                    if (can_move_under(world, drop.moved, ecs::NULL_ENTITY))
                    {
                        const ImVec2 min = ImGui::GetItemRectMin();
                        ImGui::GetWindowDrawList()->AddLine(min, ImVec2(ImGui::GetItemRectMax().x, min.y),
                                                            ImGui::GetColorU32(ImGuiCol_DragDropTarget), 2.0f);
                        if (payload->IsDelivery()) { g.drop = std::move(drop); }
                    }
                }
                ImGui::EndDragDropTarget();
            }

            if (ImGui::BeginPopupContextItem("##hierarchy_empty_menu"))
            {
                commands::menu_item(ctx, commands::command_e::CREATE_ENTITY);
                ImGui::EndPopup();
            }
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

            if (g.reveal_selection)
            {
                const ecs::entity_t primary = guid_system::find(world.registry, ctx.selection.primary());
                for (ecs::entity_t p = parent_of(world, primary); p != ecs::NULL_ENTITY; p = parent_of(world, p))
                {
                    g.reveal.insert(guid_system::of(world.registry, p));
                }
            }

            g.rows.clear();
            for (ecs::entity_t root = transform_system::first_root(world.registry); root != ecs::NULL_ENTITY;)
            {
                const ecs::entity_t next = transform_system::next_sibling(world.registry, root);
                draw_node(world, ctx, root);
                root = next;
            }
            for (const ecs::entity_t entity : world.registry.view<ecs::entity_t>())
            {
                if (!world.registry.all_of<transform_t>(entity)) { draw_node(world, ctx, entity); }
            }
            draw_empty_space(world, ctx);

            g.reveal_selection = false;
            g.reveal.clear();
            g.last_rows.swap(g.rows);

            if (g.pending_click != 0 && ImGui::IsMouseReleased(ImGuiMouseButton_Left))
            {
                if (!g.dragged) { ctx.selection.set(g.pending_click); }
                g.pending_click = 0;
            }

            if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !editor_camera::flying())
            {
                commands::set_focus(commands::scope_e::SCENE);
            }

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
            run_rename(world);
        }

        ImGui::End();
    }
} // namespace tau::editor::panels
