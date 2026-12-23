#include "inspector.h"

#include "imgui.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/commands.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/import_edit.h"
#include "tau-editor/outline_feed.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/preview.h"
#include "tau-editor/scene_edit.h"
#include "tau-editor/theme.h"
#include "tau-editor/watch.h"
#include "tau-editor/widgets.h"
#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/scene.h"
#include "tau/assets/shader.h"
#include "tau/assets/texture.h"
#include "tau/components/enabled.h"
#include "tau/components/prefab.h"
#include "tau/components/transform.h"
#include "tau/components/unresolved.h"
#include "tau/ecs_fwd.h"
#include "tau/engine.h"
#include "tau/entity.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/reflection.h"
#include "tau/reflection_visit.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/vfs.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace tau::editor::panels
{
    namespace
    {
        i32 string_resize_cb(ImGuiInputTextCallbackData* data)
        {
            if (data->EventFlag == ImGuiInputTextFlags_CallbackResize)
            {
                std::string* str = static_cast<std::string*>(data->UserData);
                str->resize(data->BufTextLen);
                data->Buf = str->data();
            }

            return 0;
        }

        using reflection::kind_e;

        struct slot_labels_t
        {
            u32 type_id = 0;
            u32 field_id = 0;
            slot_labels_fn_t labels = nullptr;
        };

        std::vector<slot_labels_t> g_slot_labels;

        struct field_drawer_t
        {
            u32 type_id = 0;
            u32 field_id = 0;
            field_drawer_fn_t draw = nullptr;
        };
        std::vector<field_drawer_t> g_field_drawers;

        struct type_drawer_t
        {
            u32 type_id = 0;
            type_drawer_fn_t draw = nullptr;
        };
        std::vector<type_drawer_t> g_type_drawers;

        struct component_notes_t
        {
            u32 type_id = 0;
            notes_fn_t notes = nullptr;
        };
        std::vector<component_notes_t> g_notes;

        struct component_footer_t
        {
            u32 type_id = 0;
            footer_fn_t draw = nullptr;
        };
        std::vector<component_footer_t> g_footers;

        // Frame works on the editor camera: Edit only
        bool g_editing = false;
        // the material slot row under the cursor this frame, -1: none
        i32 g_hovered_slot = -1;

        // the component field being drawn as a watch target (watch.h), entity 0 outside an entity's component
        watch::target_t g_watch_at;
        // inside a list: its elements are not watched
        u32 g_watch_lists = 0;
        // a field right-clicked this frame; the menu's field
        std::optional<watch::target_t> g_watch_clicked;
        watch::target_t g_watch_menu;

        // a right click on a watchable field: its menu, drawn after the fields (outside read-only fields' disabled
        // scope)
        void offer_watch(const reflection::type_t& type)
        {
            if (g_watch_at.entity == 0 || g_watch_lists > 0 || !watch::watchable(type)) { return; }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) &&
                ImGui::IsMouseReleased(ImGuiMouseButton_Right))
            {
                g_watch_clicked = g_watch_at;
            }
        }

        void draw_watch_menu()
        {
            if (g_watch_clicked)
            {
                g_watch_menu = std::move(*g_watch_clicked);
                g_watch_clicked.reset();
                ImGui::OpenPopup("##watch_menu");
            }
            if (!ImGui::BeginPopup("##watch_menu")) { return; }
            const bool watched = watch::watched(g_watch_menu);
            if (ImGui::MenuItem(watched ? "Stop Watching" : "Watch"))
            {
                if (watched) { watch::remove(g_watch_menu); }
                else
                {
                    watch::add(g_watch_menu);
                }
            }
            ImGui::EndPopup();
        }

        // a running component's warnings
        void draw_notes(tau::world_t& world, const reflection::type_t& type, ecs::entity_t entity)
        {
            if (type.component->state(world.registry, entity) != enabled_system::state_e::ON) { return; }
            for (const component_notes_t& entry : g_notes)
            {
                if (entry.type_id != type.hash) { continue; }
                for (const std::string& line : entry.notes(world, entity))
                {
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::WARNING_TEXT));
                    ImGui::TextWrapped("%s", icons::label("console.warning", line).c_str());
                    ImGui::PopStyleColor();
                }
            }
        }

        void draw_footers(tau::world_t& world, editor_context_t& ctx, const reflection::type_t& type,
                          ecs::entity_t entity)
        {
            if (type.component->state(world.registry, entity) != enabled_system::state_e::ON) { return; }
            for (const component_footer_t& entry : g_footers)
            {
                if (entry.type_id == type.hash) { entry.draw(world, ctx, entity); }
            }
        }

        slot_labels_fn_t slot_labels_of(const reflection::type_t& owner, u32 field_id)
        {
            for (const slot_labels_t& entry : g_slot_labels)
            {
                if (entry.type_id == owner.hash && entry.field_id == field_id) { return entry.labels; }
            }
            return nullptr;
        }

        std::vector<asset_handle_t> handles_of(const reflection::type_t& type, const void* list)
        {
            const std::span<const asset_handle_t> handles = reflection::visit_detail::handles_of(type, list);
            return {handles.begin(), handles.end()};
        }

        void set_handles(const reflection::type_t& type, void* list, const std::vector<asset_handle_t>& handles)
        {
            type.list.resize(list, static_cast<u32>(handles.size()));
            if (!handles.empty())
            {
                std::memcpy(type.list.data(list), handles.data(), handles.size() * sizeof(asset_handle_t));
            }
        }

        bool draw_asset_slots(tau::world_t& world, const reflection::field_t& field, void* list_data,
                              const std::vector<std::string>& labels)
        {
            const reflection::type_t& type = *field.type;
            std::vector<asset_handle_t> list = handles_of(type, list_data);

            ImGui::TextColored(theme::color_vec(theme::color_e::TEXT_SECONDARY), "%s", field.label);
            ImGui::Indent();
            bool modified = false;
            for (size_t i = 0; i < labels.size(); i++)
            {
                const asset_handle_t current = i < list.size() ? list[i] : asset_handle_t{};
                asset_handle_t new_handle = current;
                bool clear = false;
                ImGui::BeginGroup();
                const bool picked = widgets::asset_slot(world, labels[i].c_str(), type.asset_type, current, new_handle,
                                                        "##slot_" + std::to_string(field.id) + "_" + std::to_string(i),
                                                        current.is_valid() ? &clear : nullptr, "(imported)");
                ImGui::EndGroup();
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem))
                {
                    g_hovered_slot = static_cast<i32>(i);
                }
                if (picked || clear)
                {
                    if (list.size() <= i) { list.resize(i + 1); }
                    list[i] = clear ? asset_handle_t{} : new_handle;
                    modified = true;
                }
            }
            if (labels.empty()) { ImGui::TextDisabled("no mesh"); }
            ImGui::Unindent();

            if (!modified) { return false; }
            while (!list.empty() && !list.back().is_valid()) { list.pop_back(); }
            set_handles(type, list_data, list);
            return true;
        }

        bool draw_asset_list(tau::world_t& world, reflection::cref_t owner, const reflection::field_t& field,
                             void* list_data)
        {
            if (const slot_labels_fn_t labels = slot_labels_of(*owner.type, field.id))
            {
                return draw_asset_slots(world, field, list_data, labels(owner));
            }

            const reflection::type_t& type = *field.type;
            std::vector<asset_handle_t> list = handles_of(type, list_data);

            bool modified = false;
            const std::string base_id = "##list_" + std::to_string(field.id);

            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::color_vec(theme::color_e::TEXT_SECONDARY), "%s", field.label);
            ImGui::SameLine();
            if (widgets::icon_button(("##add" + base_id).c_str(), "add", "Add a slot"))
            {
                list.emplace_back();
                modified = true;
            }

            ImGui::Indent();

            i32 remove_index = -1;
            for (size_t i = 0; i < list.size(); i++)
            {
                const std::string row_label = std::to_string(i);
                const std::string row_id = base_id + "_" + std::to_string(i);

                bool remove = false;
                asset_handle_t new_handle = list[i];

                if (widgets::asset_slot(world, row_label.c_str(), type.asset_type, list[i], new_handle, row_id,
                                        &remove))
                {
                    list[i] = new_handle;
                    modified = true;
                }

                if (remove) { remove_index = static_cast<i32>(i); }
            }

            if (remove_index >= 0)
            {
                list.erase(list.begin() + remove_index);
                modified = true;
            }

            if (list.empty()) { ImGui::TextDisabled("empty, slips to final pass"); }

            ImGui::Unindent();

            if (modified) { set_handles(type, list_data, list); }
            return modified;
        }

        // overridden: field keys differing from the prefab
        bool draw_struct(tau::world_t& world, const reflection::type_t& type, void* object,
                         const std::unordered_set<std::string>* overridden = nullptr,
                         std::span<const std::string_view> skip = {});

        std::string entity_name(tau::world_t& world, tau::ecs::entity_t entity)
        {
            if (entity == tau::ecs::NULL_ENTITY) { return "None"; }
            if (!world.registry.valid(entity)) { return "Missing"; }
            return tau::editor::scene_edit::display_name(world, entity);
        }

        // the combo (the field's tooltip), then Select and Frame for the entity it names
        bool draw_entity_ref(tau::world_t& world, const char* label, tau::ecs::entity_t& entity, const char* tooltip)
        {
            bool changed = false;

            const std::string id = widgets::label_column(label);
            const f32 gap = theme::space(theme::space_e::XXS);
            const f32 buttons = 2.0f * (ImGui::GetFrameHeight() + gap);
            ImGui::SetNextItemWidth(std::max(ImGui::GetContentRegionAvail().x - buttons, 1.0f));
            if (ImGui::BeginCombo(id.c_str(), entity_name(world, entity).c_str()))
            {
                if (ImGui::Selectable("None", entity == tau::ecs::NULL_ENTITY))
                {
                    entity = tau::ecs::NULL_ENTITY;
                    changed = true;
                }

                for (tau::ecs::entity_t candidate : world.registry.view<tau::ecs::entity_t>())
                {
                    ImGui::PushID(static_cast<i32>(tau::ecs::get_entity_id(candidate)));
                    if (ImGui::Selectable(entity_name(world, candidate).c_str(), candidate == entity))
                    {
                        entity = candidate;
                        changed = true;
                    }
                    ImGui::PopID();
                }

                ImGui::EndCombo();
            }
            widgets::field_tooltip(tooltip);

            const bool named = entity != tau::ecs::NULL_ENTITY && world.registry.valid(entity);
            ImGui::BeginDisabled(!named);
            ImGui::SameLine(0.0f, gap);
            if (widgets::icon_button("##select", "select_entity", "Select it"))
            {
                commands::push(commands::command_e::SELECT_ENTITY, {}, guid_system::ensure(world.registry, entity));
            }
            ImGui::SameLine(0.0f, gap);
            ImGui::BeginDisabled(!g_editing);
            if (widgets::icon_button("##frame", "frame_entity", "Frame it in the scene view"))
            {
                commands::push(commands::command_e::FRAME_SELECTION, {}, guid_system::ensure(world.registry, entity));
            }
            ImGui::EndDisabled();
            ImGui::EndDisabled();

            return changed;
        }

        // the Add Component menu's filter
        char g_add_filter[64] = {};

        bool contains_ci(std::string_view text, std::string_view part)
        {
            const auto lower = [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); };
            return std::ranges::search(text, part, {}, lower, lower).begin() != text.end() || part.empty();
        }

        void show_tooltip(const char* text)
        {
            if (text && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) { ImGui::SetTooltip("%s", text); }
        }

        // a field's tooltip, else its type's
        const char* tooltip_of(const reflection::field_t* field, const reflection::type_t& type)
        {
            if (const char* text = field ? reflection::tooltip_of(*field) : nullptr) { return text; }
            return reflection::tooltip_of(type);
        }

        ImGuiDataType imgui_type(scalar_e scalar)
        {
            switch (scalar)
            {
            case scalar_e::NONE:
            case scalar_e::BOOL: break;
            case scalar_e::I8: return ImGuiDataType_S8;
            case scalar_e::U8: return ImGuiDataType_U8;
            case scalar_e::I16: return ImGuiDataType_S16;
            case scalar_e::U16: return ImGuiDataType_U16;
            case scalar_e::I32: return ImGuiDataType_S32;
            case scalar_e::U32: return ImGuiDataType_U32;
            case scalar_e::I64: return ImGuiDataType_S64;
            case scalar_e::U64: return ImGuiDataType_U64;
            case scalar_e::F32: return ImGuiDataType_Float;
            case scalar_e::F64: return ImGuiDataType_Double;
            }
            return ImGuiDataType_Float;
        }

        // the value's format: precision by type, the unit after it
        std::string value_format(scalar_e scalar, bool logarithmic, const unit_t& unit)
        {
            std::string format;
            switch (scalar)
            {
            case scalar_e::I8:
            case scalar_e::I16:
            case scalar_e::I32: format = "%d"; break;
            case scalar_e::U8:
            case scalar_e::U16:
            case scalar_e::U32: format = "%u"; break;
            case scalar_e::I64: format = "%lld"; break;
            case scalar_e::U64: format = "%llu"; break;
            default: format = logarithmic ? "%.4g" : "%.3f"; break;
            }
            if (unit.symbol && unit.symbol[0] != '\0')
            {
                format += ' ';
                for (const char* c = unit.symbol; *c; ++c)
                {
                    format += *c == '%' ? std::string("%%") : std::string(1, *c);
                }
            }
            return format;
        }

        // a bound in the scalar's type, written to out
        void write_bound(scalar_e scalar, f64 value, void* out)
        {
            switch (scalar)
            {
            case scalar_e::NONE:
            case scalar_e::BOOL: break;
            case scalar_e::I8: *static_cast<i8*>(out) = static_cast<i8>(value); break;
            case scalar_e::U8: *static_cast<u8*>(out) = static_cast<u8>(value); break;
            case scalar_e::I16: *static_cast<i16*>(out) = static_cast<i16>(value); break;
            case scalar_e::U16: *static_cast<u16*>(out) = static_cast<u16>(value); break;
            case scalar_e::I32: *static_cast<i32*>(out) = static_cast<i32>(value); break;
            case scalar_e::U32: *static_cast<u32*>(out) = static_cast<u32>(value); break;
            case scalar_e::I64: *static_cast<i64*>(out) = static_cast<i64>(value); break;
            case scalar_e::U64: *static_cast<u64*>(out) = static_cast<u64>(value); break;
            case scalar_e::F32: *static_cast<f32*>(out) = static_cast<f32>(value); break;
            case scalar_e::F64: *static_cast<f64*>(out) = value; break;
            }
        }

        i64 read_integer(scalar_e scalar, const void* data)
        {
            switch (scalar)
            {
            case scalar_e::I8: return *static_cast<const i8*>(data);
            case scalar_e::U8: return *static_cast<const u8*>(data);
            case scalar_e::I16: return *static_cast<const i16*>(data);
            case scalar_e::U16: return *static_cast<const u16*>(data);
            case scalar_e::I32: return *static_cast<const i32*>(data);
            case scalar_e::U32: return *static_cast<const u32*>(data);
            case scalar_e::I64: return *static_cast<const i64*>(data);
            case scalar_e::U64: return static_cast<i64>(*static_cast<const u64*>(data));
            default: return 0;
            }
        }

        // a value's name, or its number when unnamed
        std::string choice_label(const reflection::choices_t& choices, i64 value)
        {
            const char* name =
                value >= 0 && value < static_cast<i64>(choices.count) ? choices.name(static_cast<u32>(value)) : "";
            return name && *name ? std::string(name) : std::to_string(value);
        }

        bool draw_choice(const char* label, void* data, scalar_e scalar, const reflection::choices_t& choices)
        {
            const i64 current = read_integer(scalar, data);
            bool changed = false;
            const std::string id = widgets::label_column(label);
            if (ImGui::BeginCombo(id.c_str(), choice_label(choices, current).c_str()))
            {
                for (u32 value = 0; value < choices.count; value++)
                {
                    const char* name = choices.name(value);
                    if (!name || !*name) { continue; }
                    const bool selected = static_cast<i64>(value) == current;
                    if (ImGui::Selectable(name, selected))
                    {
                        write_bound(scalar, static_cast<f64>(value), data);
                        changed = true;
                    }
                    if (selected) { ImGui::SetItemDefaultFocus(); }
                }
                ImGui::EndCombo();
            }
            return changed;
        }

        // one that is none of the names stays until another is picked
        bool draw_name_choice(const char* label, std::string& value, const reflection::choices_t& choices)
        {
            const auto name_of = [&](u32 i)
            {
                const char* name = choices.name(i);
                return std::string_view(name ? name : "");
            };
            bool known = false;
            for (u32 i = 0; i < choices.count && !value.empty(); i++) { known |= name_of(i) == value; }
            const std::string shown =
                !value.empty() ? (known ? value : value + " (missing)") : std::string(choices.none ? choices.none : "");

            bool changed = false;
            const std::string id = widgets::label_column(label);
            if (!ImGui::BeginCombo(id.c_str(), shown.c_str())) { return false; }
            if (choices.none && ImGui::Selectable(choices.none, value.empty()))
            {
                changed = !value.empty();
                value.clear();
            }
            for (u32 i = 0; i < choices.count; i++)
            {
                const std::string name(name_of(i));
                if (name.empty()) { continue; }
                const bool selected = name == value;
                if (ImGui::Selectable(name.c_str(), selected) && !selected)
                {
                    value = name;
                    changed = true;
                }
                if (selected) { ImGui::SetItemDefaultFocus(); }
            }
            ImGui::EndCombo();
            return changed;
        }

        // a checkbox per named bit in the value column, wrapped inside it
        bool draw_flags(const char* label, void* data, scalar_e scalar, const reflection::flags_t& flags)
        {
            const u64 current = static_cast<u64>(read_integer(scalar, data));
            u64 next = current;
            widgets::label_column(label);
            const f32 column_x = widgets::value_column_x();
            const ImGuiStyle& style = ImGui::GetStyle();
            ImGui::PushID(label);
            bool first = true;
            for (u32 bit = 0; bit < flags.count && bit < 64; bit++)
            {
                const char* name = flags.name(bit);
                if (!name || !*name) { continue; }
                const f32 width = ImGui::GetFrameHeight() + style.ItemInnerSpacing.x + ImGui::CalcTextSize(name).x;
                if (!first)
                {
                    ImGui::SameLine();
                    if (ImGui::GetContentRegionAvail().x < width)
                    {
                        ImGui::NewLine();
                        ImGui::SetCursorScreenPos(ImVec2(column_x, ImGui::GetCursorScreenPos().y));
                    }
                }
                first = false;
                bool on = ((current >> bit) & 1u) != 0;
                if (widgets::checkbox(name, &on)) { next = on ? next | (1ull << bit) : next & ~(1ull << bit); }
            }
            ImGui::PopID();
            if (next == current) { return false; }
            write_bound(scalar, static_cast<f64>(next), data);
            return true;
        }

        f64 largest_lane(scalar_e scalar, const void* data, u32 count)
        {
            f64 largest = 0.0;
            for (u32 i = 0; i < count; ++i)
            {
                f64 v = 0.0;
                if (scalar == scalar_e::F32) { v = static_cast<const f32*>(data)[i]; }
                else if (scalar == scalar_e::F64) { v = static_cast<const f64*>(data)[i]; }
                largest = std::max(largest, std::abs(v));
            }
            return largest;
        }

        // a scaled unit's shown values, held while dragged: stored -> shown -> stored is not exact
        struct scaled_edit_t
        {
            ImGuiID widget = 0;
            f64 shown[4] = {};
        };

        scaled_edit_t g_scaled_edit;

        // edits data in place and clamps it to the field's bounds; owner: the struct holding it (per-instance units)
        bool draw_pod(const char* label, void* data, kind_e kind, const reflection::field_t* field, const void* owner)
        {
            using reflection::widget_e;
            const pod_layout_t layout = reflection::layout_of(kind);
            const reflection::bounds_t bounds = field ? reflection::bounds_of(*field) : reflection::bounds_t{};
            const bool logarithmic = field && field->logarithmic;
            const reflection::step_t* step = field ? reflection::attr<reflection::step_t>(*field) : nullptr;

            bool changed = false;
            const widget_e widget_kind = reflection::widget_of(field, kind);
            // the others take their own column (choices, flags, colours)
            const bool plain =
                widget_kind == widget_e::CHECKBOX || widget_kind == widget_e::DRAG || widget_kind == widget_e::SLIDER;
            const std::string id = plain ? widgets::label_column(label) : std::string();
            switch (widget_kind)
            {
            case widget_e::NONE: return false;
            case widget_e::CHECKBOX: return widgets::checkbox(id.c_str(), static_cast<bool*>(data));
            case widget_e::CHOICE:
                changed = draw_choice(label, data, layout.scalar, *reflection::attr<reflection::choices_t>(*field));
                break;
            case widget_e::FLAGS:
                changed = draw_flags(label, data, layout.scalar, *reflection::attr<reflection::flags_t>(*field));
                break;
            case widget_e::COLOR:
            {
                ImGuiColorEditFlags flags = ImGuiColorEditFlags_Float;
                if (!(bounds.has_max && bounds.max <= 1.0)) { flags |= ImGuiColorEditFlags_HDR; }
                changed = widgets::color_edit(label, static_cast<f32*>(data), layout.count, flags);
                break;
            }
            case widget_e::DRAG:
            case widget_e::SLIDER:
            {
                const unit_t unit = field ? reflection::unit_of_field(*field, owner) : unit_t{};
                const bool floating = layout.scalar == scalar_e::F32 || layout.scalar == scalar_e::F64;
                const f64 scale = floating ? unit.display_scale : 1.0;
                const ImGuiDataType type = floating ? ImGuiDataType_Double : imgui_type(layout.scalar);
                const std::string format = value_format(layout.scalar, logarithmic, unit);
                const ImGuiID widget = ImGui::GetID(id.c_str());

                // floats are edited as shown (f64, scaled), integers in place
                f64 shown[4] = {};
                void* edited = data;
                if (floating)
                {
                    for (u32 i = 0; i < layout.count; ++i)
                    {
                        shown[i] = (layout.scalar == scalar_e::F32 ? static_cast<const f32*>(data)[i]
                                                                   : static_cast<const f64*>(data)[i]) *
                                   scale;
                    }
                    if (scale != 1.0 && g_scaled_edit.widget == widget)
                    {
                        std::copy(std::begin(g_scaled_edit.shown), std::end(g_scaled_edit.shown), shown);
                    }
                    edited = shown;
                }

                const scalar_e shown_scalar = floating ? scalar_e::F64 : layout.scalar;
                if (reflection::widget_of(field, kind) == widget_e::SLIDER)
                {
                    alignas(8) u8 lo[8];
                    alignas(8) u8 hi[8];
                    write_bound(shown_scalar, bounds.min * scale, lo);
                    write_bound(shown_scalar, bounds.max * scale, hi);
                    ImGuiSliderFlags flags = ImGuiSliderFlags_AlwaysClamp;
                    if (logarithmic) { flags |= ImGuiSliderFlags_Logarithmic; }
                    changed =
                        ImGui::SliderScalarN(id.c_str(), type, edited, layout.count, lo, hi, format.c_str(), flags);
                }
                else
                {
                    f64 speed = step && step->value > 0.0 ? step->value : floating ? 0.01 : 1.0;
                    // a share of the value per pixel
                    if (logarithmic && floating)
                    {
                        speed = std::max(speed, largest_lane(shown_scalar, shown, layout.count) * 0.01);
                    }
                    const ImGuiSliderFlags flags = logarithmic ? ImGuiSliderFlags_NoRoundToFormat : 0;
                    changed = ImGui::DragScalarN(id.c_str(), type, edited, layout.count, static_cast<f32>(speed),
                                                 nullptr, nullptr, format.c_str(), flags);
                }

                if (floating)
                {
                    if (changed)
                    {
                        for (u32 i = 0; i < layout.count; ++i)
                        {
                            if (layout.scalar == scalar_e::F32)
                            {
                                static_cast<f32*>(data)[i] = static_cast<f32>(shown[i] / scale);
                            }
                            else
                            {
                                static_cast<f64*>(data)[i] = shown[i] / scale;
                            }
                        }
                    }
                    if (scale != 1.0 && ImGui::IsItemActive())
                    {
                        g_scaled_edit.widget = widget;
                        std::copy(shown, shown + 4, g_scaled_edit.shown);
                    }
                    else if (g_scaled_edit.widget == widget) { g_scaled_edit = {}; }
                }
                break;
            }
            }

            if (changed && field) { reflection::clamp_value(*field, kind, data); }
            return changed;
        }

        bool draw_enum(const char* label, void* data, const reflection::type_t& type)
        {
            const i64 current = reflection::enum_value(type, data);
            const reflection::enumerator_t* selected = type.enumerator_by_value(current);

            bool changed = false;
            const std::string id = widgets::label_column(label);
            if (ImGui::BeginCombo(id.c_str(), selected ? selected->label : "Unknown"))
            {
                for (const reflection::enumerator_t& e : type.enumerators)
                {
                    const bool is_selected = e.value == current;
                    if (ImGui::Selectable(e.label, is_selected))
                    {
                        reflection::set_enum_value(type, data, e.value);
                        changed = true;
                    }
                    show_tooltip(e.tooltip);
                    if (is_selected) { ImGui::SetItemDefaultFocus(); }
                }

                ImGui::EndCombo();
            }

            return changed;
        }

        bool draw_value(tau::world_t& world, const char* label, const reflection::type_t& type, void* data,
                        const reflection::field_t* field, const void* owner);

        bool draw_list(tau::world_t& world, const char* label, const reflection::type_t& type, void* list,
                       const char* tooltip)
        {
            const reflection::type_t& element = *type.element;
            const auto element_at = [&](u32 i)
            { return static_cast<u8*>(type.list.data(list)) + static_cast<size_t>(i) * element.size; };

            const bool open = ImGui::TreeNodeEx(label, ImGuiTreeNodeFlags_AllowOverlap | ImGuiTreeNodeFlags_DefaultOpen,
                                                "%s (%u)", label, type.list.size(list));
            show_tooltip(tooltip);

            bool changed = false;
            ImGui::SameLine();
            if (widgets::icon_button("##add", "add", "Add an element", widgets::button_e::NORMAL, false, true))
            {
                // a value initialised entity_t is entity 0, not null
                const ecs::entity_t none = ecs::NULL_ENTITY;
                type.list.insert(list, type.list.size(list), element.kind == kind_e::ENTITY ? &none : nullptr);
                changed = true;
            }

            if (!open) { return changed; }

            i64 remove_at = -1;
            i64 move_up = -1;

            // structs with a name show it
            const reflection::field_t* name =
                element.kind == kind_e::STRUCT ? element.field(hash_string("name")) : nullptr;
            if (name && (name->type->kind != kind_e::STRING || name->accessor())) { name = nullptr; }

            const u32 count = type.list.size(list);
            for (u32 index = 0; index < count; index++)
            {
                ImGui::PushID(static_cast<i32>(index));

                if (widgets::icon_button("##remove", "remove", "Remove")) { remove_at = index; }
                ImGui::SameLine(0.0f, theme::space(theme::space_e::XXS));
                ImGui::BeginDisabled(index == 0);
                if (widgets::icon_button("##up", "move_up", "Move up")) { move_up = index; }
                ImGui::EndDisabled();
                ImGui::SameLine();

                std::string element_label = "[" + std::to_string(index) + "]";
                if (name)
                {
                    const auto& text = *reinterpret_cast<const std::string*>(element_at(index) + name->offset);
                    if (!text.empty()) { element_label += " " + text + "###element"; }
                }
                if (draw_value(world, element_label.c_str(), element, element_at(index), nullptr, nullptr))
                {
                    changed = true;
                }

                ImGui::PopID();
            }

            if (remove_at >= 0)
            {
                type.list.erase(list, static_cast<u32>(remove_at));
                changed = true;
            }
            else if (move_up > 0)
            {
                // one element out and back in above its neighbour
                const reflection::value_t moved(&element, element_at(static_cast<u32>(move_up)));
                type.list.erase(list, static_cast<u32>(move_up));
                type.list.insert(list, static_cast<u32>(move_up) - 1, moved.data());
                changed = true;
            }

            ImGui::TreePop();
            return changed;
        }

        // edits data in place: a field's value or a list's element; owner: the struct holding it
        bool draw_value(tau::world_t& world, const char* label, const reflection::type_t& type, void* data,
                        const reflection::field_t* field, const void* owner)
        {
            const char* tooltip = tooltip_of(field, type);

            if (type.kind == kind_e::LIST)
            {
                g_watch_lists++;
                const bool changed = draw_list(world, label, type, data, tooltip);
                g_watch_lists--;
                return changed;
            }
            if (const auto own = std::ranges::find(g_type_drawers, type.hash, &type_drawer_t::type_id);
                own != g_type_drawers.end())
            {
                return own->draw(world, label, data);
            }
            if (type.kind == kind_e::STRUCT)
            {
                // a partial one with nothing set starts folded
                if (const reflection::set_fields_t* set = type.set_fields(data))
                {
                    ImGui::SetNextItemOpen(set->any(), ImGuiCond_Once);
                }
                const bool open = ImGui::TreeNodeEx(label, ImGuiTreeNodeFlags_DefaultOpen);
                show_tooltip(tooltip);
                if (!open) { return false; }

                const bool changed = draw_struct(world, type, data);
                ImGui::TreePop();
                return changed;
            }

            bool changed = false;
            ImGui::BeginGroup();
            if (reflection::is_pod(type.kind)) { changed = draw_pod(label, data, type.kind, field, owner); }
            else if (const reflection::choices_t* names =
                         field ? reflection::attr<reflection::choices_t>(*field) : nullptr;
                     names && type.kind == kind_e::STRING)
            {
                changed = draw_name_choice(label, *static_cast<std::string*>(data), *names);
            }
            else if (type.kind == kind_e::STRING)
            {
                std::string& target = *static_cast<std::string*>(data);
                std::string str = target;
                if (str.capacity() < 32) { str.reserve(32); }

                const std::string id = widgets::label_column(label);
                if (ImGui::InputText(id.c_str(), str.data(), str.capacity() + 1, ImGuiInputTextFlags_CallbackResize,
                                     string_resize_cb, &str))
                {
                    target = std::string(str.data());
                    changed = true;
                }
            }
            else if (type.kind == kind_e::ENTITY)
            {
                changed = draw_entity_ref(world, label, *static_cast<ecs::entity_t*>(data), tooltip);
            }
            else if (type.kind == kind_e::ENUM) { changed = draw_enum(label, data, type); }
            else
            {
                ImGui::TextDisabled("%s: unsupported type", label);
            }
            ImGui::EndGroup();
            // an entity's buttons keep their own
            if (type.kind != kind_e::ENTITY) { widgets::field_tooltip(tooltip); }
            offer_watch(type);
            return changed;
        }

        bool draw_one_field(tau::world_t& world, const reflection::type_t& owner_type, void* object,
                            const reflection::field_t& field)
        {
            for (const field_drawer_t& own : g_field_drawers)
            {
                if (own.type_id == owner_type.hash && own.field_id == field.id)
                {
                    return own.draw(world, {&owner_type, object}, field);
                }
            }

            const reflection::type_t& type = *field.type;
            // an accessor's value goes through a copy, written back on a change
            reflection::value_t copy;
            void* data = static_cast<u8*>(object) + field.offset;
            if (field.accessor())
            {
                copy = reflection::value_t(&type);
                field.get(object, copy.data());
                data = copy.data();
            }

            bool changed = false;
            if (type.kind == kind_e::ASSET_LIST)
            {
                ImGui::BeginGroup();
                changed = draw_asset_list(world, {&owner_type, object}, field, data);
                ImGui::EndGroup();
                widgets::field_tooltip(reflection::tooltip_of(field));
            }
            else if (type.kind == kind_e::ASSET)
            {
                asset_handle_t& handle = *static_cast<asset_handle_t*>(data);
                asset_handle_t new_handle = handle;

                ImGui::BeginGroup();
                const bool picked =
                    widgets::asset_slot(world, field.label, type.asset_type, handle, new_handle,
                                        "##asset_" + std::to_string(field.id), nullptr, "None", type.data_type);
                ImGui::EndGroup();
                widgets::field_tooltip(reflection::tooltip_of(field));
                if (picked)
                {
                    handle = new_handle;
                    changed = true;
                }
            }
            else
            {
                ImGui::PushID(static_cast<i32>(field.id));
                changed = draw_value(world, field.label, type, data, &field, object);
                ImGui::PopID();
            }
            if (changed && field.accessor()) { field.set(object, copy.data()); }
            return changed;
        }

        // a partial struct's: marked and with a reset while it is set, an edit sets it
        bool draw_partial_field(tau::world_t& world, const reflection::type_t& type, void* object,
                                const reflection::field_t& field, reflection::set_fields_t& set)
        {
            const u32 index = type.index_of(field);
            const bool is_set = set.has(index);
            bool changed = false;
            ImGui::PushID(static_cast<i32>(field.id));
            if (ImGui::BeginTable("##partial", 2))
            {
                ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
                ImGui::TableSetupColumn("reset", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight());
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                if (is_set) { mark_override(); }
                if (draw_one_field(world, type, object, field))
                {
                    set.add(index);
                    changed = true;
                }
                ImGui::TableNextColumn();
                if (is_set && widgets::icon_button("##reset", "reset", "Reset: not set here"))
                {
                    // shown as the default again
                    const reflection::value_t defaults(&type);
                    const void* from = static_cast<const u8*>(defaults.data()) + field.offset;
                    field.type->ops.assign(static_cast<u8*>(object) + field.offset, from);
                    set.remove(index);
                    changed = true;
                }
                ImGui::EndTable();
            }
            ImGui::PopID();
            return changed;
        }

        bool draw_struct(tau::world_t& world, const reflection::type_t& type, void* object,
                         const std::unordered_set<std::string>* overridden, std::span<const std::string_view> skip)
        {
            bool was_modified = false;

            bool hidden_overridden = false;
            for (const reflection::field_t& field : type.fields)
            {
                if (overridden && field.hidden && overridden->contains(field.key())) { hidden_overridden = true; }
            }

            reflection::set_fields_t* set = type.set_fields(object);
            for (const reflection::field_t& field : type.fields)
            {
                if (std::find(skip.begin(), skip.end(), field.name) != skip.end()) { continue; }
                if (field.hidden || !reflection::visible(field, object)) { continue; }
                if (set)
                {
                    if (draw_partial_field(world, type, object, field, *set)) { was_modified = true; }
                    continue;
                }

                if (overridden && (overridden->contains(field.key()) || (field.not_saved && hidden_overridden)))
                {
                    mark_override();
                }

                g_watch_at.path.emplace_back(field.name);
                ImGui::BeginDisabled(field.read_only);
                if (draw_one_field(world, type, object, field)) { was_modified = true; }
                ImGui::EndDisabled();
                g_watch_at.path.pop_back();
            }

            return was_modified;
        }
        struct inspected_t
        {
            std::string path;
            asset_handle_t handle;
            // new, its first cook still queued: loaded once it lands
            bool waiting = false;
        };

        inspected_t inspected;

        void release_inspected()
        {
            assets::unpin(inspected.handle);
            inspected = {};
        }

        void draw_asset_inspector(tau::world_t& world, editor_context_t& ctx)
        {
            const std::string& path = ctx.inspected_asset;
            const asset_type_t* type = assets::type_by_path(path);
            if (!type) { return; }

            const asset_editors::asset_editor_t* editor = asset_editors::of(type->id);
            const bool loads = editor && editor->load_when_inspected;
            const bool waiting = loads && !assets::find(assets::guid_of(path)).is_valid() &&
                                 asset_watch::pending(asset_files::source_of(path));
            if (inspected.path != path || inspected.waiting != waiting)
            {
                release_inspected();
                inspected.path = path;
                inspected.waiting = waiting;
                if (loads && !waiting) { inspected.handle = assets::pin(assets::load(type->id, path)); }
            }

            const history::doc_t doc = {history::doc_kind_e::ASSET, inspected.handle.guid};
            const history::doc_t import_doc = history::import_doc(path);
            const bool asset_unsaved = inspected.handle.is_valid() && history::is_dirty(doc);
            const bool import_unsaved = import_doc.id != 0 && history::is_dirty(import_doc);
            const bool unsaved = asset_unsaved || import_unsaved;
            ImGui::TextUnformatted((std::string(widgets::asset_file_name(path)) + (unsaved ? "*" : "")).c_str());
            if (ImGui::BeginPopupContextItem("##asset_menu"))
            {
                const bool editing = ctx.mode == editor_mode_e::EDIT;
                if (ImGui::MenuItem("Save", nullptr, false, unsaved && editing))
                {
                    if (asset_unsaved) { history::save_asset(doc); }
                    if (import_unsaved) { history::save_asset(import_doc); }
                }
                if (ImGui::MenuItem("Revert", nullptr, false, unsaved && editing))
                {
                    if (asset_unsaved) { history::revert_asset(doc); }
                    if (import_unsaved) { import_edit::revert(import_doc.id); }
                }
                ImGui::EndPopup();
            }
            ImGui::TextDisabled("%s, %s", std::string(type->display_name).c_str(), path.c_str());
            const asset_guid_t guid = assets::guid_of(path);
            ImGui::TextDisabled("GUID %s", guid != 0 ? assets::guid_text(guid).c_str() : "none yet");
            ImGui::Separator();

            import_edit::draw(world, path);

            if (inspected.waiting)
            {
                ImGui::TextDisabled("Cooking ...");
                return;
            }

            const bool sub_asset = widgets::part_note(world, type->id, path);
            ImGui::BeginDisabled(sub_asset);
            if (editor && editor->draw_inspector) { editor->draw_inspector(world, ctx, path, inspected.handle); }
            ImGui::EndDisabled();

            if (editor && editor->subject) { preview::draw_live(path); }
        }

        void draw_prefab_header(tau::world_t& world, editor_context_t& ctx, ecs::entity_t root, u64 source)
        {
            const std::string path = prefab_edit::prefab_path(world, root);
            const prefab_instance_t& instance = world.registry.get<prefab_instance_t>(root);
            const bool unsaved = widgets::asset_unsaved(instance.prefab);

            ImGui::TextColored(theme::color_vec(theme::color_e::INFO_TEXT), "%s",
                               icons::label("prefab", "Prefab").c_str());
            ImGui::SameLine();
            ImGui::TextUnformatted(path.empty()
                                       ? "missing"
                                       : (std::string(widgets::asset_file_name(path)) + (unsaved ? "*" : "")).c_str());
            if (ImGui::IsItemHovered() && !path.empty()) { ImGui::SetTooltip("%s", path.c_str()); }

            const u64 root_guid = guid_system::of(world.registry, root);
            ImGui::BeginDisabled(ctx.mode != editor_mode_e::EDIT || path.empty());
            if (ImGui::SmallButton("Select"))
            {
                ctx.inspected_asset = path;
                ctx.selection.clear();
            }

            const bool from_model = assets::split_sub_asset(path).has_value();
            const char* model_note = "A model's prefab is read-only: change the model, or make a variant";

            ImGui::SameLine();
            ImGui::BeginDisabled(from_model);
            if (ImGui::SmallButton("Open")) { commands::push(commands::command_e::OPEN_PREFAB, path, source); }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            {
                ImGui::SetTooltip("%s", from_model ? model_note : "Edit the prefab on its own, its instances follow");
            }
            using commands::command_e;
            ImGui::SameLine();
            if (ImGui::SmallButton("Revert")) { commands::push(command_e::REVERT_PREFAB, {}, root_guid); }
            commands::tooltip(command_e::REVERT_PREFAB, "Back to the prefab, the root keeps its placement");
            ImGui::SameLine();
            ImGui::BeginDisabled(!commands::enabled(ctx, command_e::APPLY_PREFAB));
            if (ImGui::SmallButton("Apply")) { commands::push(command_e::APPLY_PREFAB, {}, root_guid); }
            ImGui::EndDisabled();
            commands::tooltip(command_e::APPLY_PREFAB,
                              from_model ? model_note
                              : prefab_stage::is_open()
                                  ? "Not inside an open prefab, Open edits this one"
                                  : "The prefab becomes this instance, its other instances follow");
            ImGui::SameLine();
            if (ImGui::SmallButton("Unpack")) { commands::push(command_e::UNPACK_PREFAB, {}, root_guid); }
            commands::tooltip(command_e::UNPACK_PREFAB, "Plain entities, no longer linked to the prefab");
            ImGui::EndDisabled();
            ImGui::Separator();
        }

        // what the kept data holds, one line each: parsed again only when it changes
        const std::vector<std::string>& unresolved_lines(const unresolved_components_t& kept)
        {
            static unresolved_components_t seen{.json = {}, .fields = {}};
            static std::vector<std::string> lines;
            if (kept.json == seen.json && kept.fields == seen.fields) { return lines; }

            seen = kept;
            lines.clear();
            const nlohmann::json saved = nlohmann::json::parse(kept.json, nullptr, false);
            if (saved.is_object())
            {
                for (const auto& [key, fields] : saved.items())
                {
                    lines.push_back(key + ": type not registered, kept as saved");
                }
            }
            const nlohmann::json unknown = nlohmann::json::parse(kept.fields, nullptr, false);
            if (unknown.is_object())
            {
                for (const auto& [key, fields] : unknown.items())
                {
                    for (const auto& [field, value] : fields.items())
                    {
                        lines.push_back(key + "." + field + ": no such field, kept as saved");
                    }
                }
            }
            return lines;
        }
    } // namespace

    bool draw_fields(world_t& world, reflection::ref_t value, std::span<const std::string_view> skip)
    { return value && draw_struct(world, *value.type, value.data, nullptr, skip); }

    bool draw_field(world_t& world, reflection::ref_t object, const reflection::field_t& field)
    { return draw_one_field(world, *object.type, object.data, field); }

    void add_slot_labels(u32 type_id, u32 field_id, slot_labels_fn_t labels)
    { g_slot_labels.push_back({type_id, field_id, labels}); }

    void add_field_drawer(u32 type_id, u32 field_id, field_drawer_fn_t draw)
    { g_field_drawers.push_back({type_id, field_id, draw}); }

    void add_type_drawer(u32 type_id, type_drawer_fn_t draw) { g_type_drawers.push_back({type_id, draw}); }

    void mark_override()
    {
        const ImVec2 at = ImGui::GetCursorScreenPos();
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(at.x - 6.0f, at.y + 1.0f),
                                                  ImVec2(at.x - 3.0f, at.y + ImGui::GetFrameHeight() - 1.0f),
                                                  theme::color(theme::color_e::INFO_TEXT));
    }

    void add_component_notes(u32 type_id, notes_fn_t notes) { g_notes.push_back({type_id, notes}); }

    void add_component_footer(u32 type_id, footer_fn_t draw) { g_footers.push_back({type_id, draw}); }

    void draw_inspector(world_t& world, editor_context_t& ctx)
    {
        const ecs::entity_t selected_entity = guid_system::find(world.registry, ctx.selection.primary());
        g_hovered_slot = -1;
        g_editing = ctx.mode == editor_mode_e::EDIT;

        if (ImGui::Begin("Inspector"))
        {
            if (selected_entity != tau::ecs::NULL_ENTITY && world.registry.valid(selected_entity))
            {
                ctx.inspected_asset.clear();

                const history::target_t target = history::entity_target(ctx.selection.primary());
                history::watch(world, target);

                const ecs::entity_t prefab_root = prefab_edit::instance_root(world, selected_entity);
                const prefab_edit::overrides_t& overrides = prefab_edit::overrides_of(world, selected_entity);
                if (prefab_root != ecs::NULL_ENTITY)
                {
                    draw_prefab_header(world, ctx, prefab_root,
                                       world.registry.get<prefab_part_t>(selected_entity).source);
                }

                // the entity's own flag (disabled_t, hidden below); below a turned off one it stays off either way
                {
                    const entity_ref_t entity{&world, selected_entity};
                    bool on = entity.enabled();
                    if (overrides.contains(std::string(type_key<disabled_t>()))) { mark_override(); }
                    if (widgets::checkbox("Enabled", &on))
                    {
                        entity.set_enabled_now(on);
                        history::edited(world, target, on ? "Enable Entity" : "Disable Entity");
                    }
                    if (on && !entity.enabled_in_hierarchy())
                    {
                        ImGui::SameLine();
                        ImGui::TextDisabled("(off: an entity above it is turned off)");
                    }
                }

                for (const reflection::type_t* type : reflection::all())
                {
                    if (const reflection::component_ops_t* ops = type->component)
                    {
                        if (type->hidden) { continue; }

                        void* instance = ops->get(world.registry, selected_entity);

                        if (instance)
                        {
                            const char* header_name = type->label;
                            const enabled_system::state_e state = ops->state(world.registry, selected_entity);

                            ImGui::PushID(static_cast<i32>(type->hash));

                            // vs prefab: missing component or differing fields
                            const auto changed_fields = overrides.find(std::string(type->key));
                            const bool added =
                                changed_fields != overrides.end() && changed_fields->second.contains("*");
                            if (changed_fields != overrides.end()) { mark_override(); }
                            const std::string header =
                                std::string(header_name) + (added ? "  (added)" : "") + "###" + header_name;

                            // greyed while it does not run: off itself or under a turned off entity
                            const bool running = state == enabled_system::state_e::ON;
                            if (!running)
                            {
                                ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::TEXT_DISABLED));
                            }
                            bool header_open = widgets::collapsing_header(
                                header.c_str(), ImGuiTreeNodeFlags_DefaultOpen | ImGuiTreeNodeFlags_AllowOverlap,
                                icons::of_type(*type, instance));
                            if (!running) { ImGui::PopStyleColor(); }
                            show_tooltip(reflection::tooltip_of(*type));

                            // the header's right end, from the window's left
                            const f32 side = ImGui::GetFrameHeight();
                            const f32 header_right = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x;
                            if (!ops->always_enabled)
                            {
                                // the box (the font's size) just left of the remove button
                                ImGui::SameLine(header_right - side - ImGui::GetStyle().ItemInnerSpacing.x -
                                                std::round(ImGui::GetFontSize()));
                                bool on = state != enabled_system::state_e::OFF;
                                if (widgets::checkbox("##enabled", &on))
                                {
                                    ops->set_enabled(world.registry, selected_entity, on);
                                    history::edited(world, target,
                                                    std::string(on ? "Enable " : "Disable ") + header_name);
                                    // instance pointed into the pool it left
                                    ImGui::PopID();
                                    continue;
                                }
                            }

                            ImGui::SameLine(header_right - side);
                            if (widgets::icon_button("##remove", "remove",
                                                     (std::string("Remove ") + header_name).c_str()))
                            {
                                // a transform's children move up to its parent: in the step too
                                std::vector<history::target_t> targets{target};
                                if (type == reflection::type_of<transform_t>())
                                {
                                    for (ecs::entity_t c =
                                             transform_system::first_child(world.registry, selected_entity);
                                         c != ecs::NULL_ENTITY; c = transform_system::next_sibling(world.registry, c))
                                    {
                                        targets.push_back(
                                            history::entity_target(guid_system::ensure(world.registry, c)));
                                    }
                                }
                                history::begin(world, std::string("Remove ") + header_name, targets);
                                ops->remove(world.registry, selected_entity);
                                history::end(world);
                                // instance pointed into the pool the removal changed
                                ImGui::PopID();
                                continue;
                            }

                            if (header_open)
                            {
                                g_watch_at = {ctx.selection.primary(), std::string(type->key), {}};
                                bool changed =
                                    draw_struct(world, *type, instance,
                                                changed_fields != overrides.end() ? &changed_fields->second : nullptr);
                                g_watch_at = {};

                                if (changed)
                                {
                                    if (ops->on_changed) { ops->on_changed(world, selected_entity); }
                                    history::edited(world, target, std::string("Edit ") + header_name);
                                }
                                draw_notes(world, *type, selected_entity);
                                draw_footers(world, ctx, *type, selected_entity);
                            }

                            ImGui::PopID();
                        }
                    }
                }

                if (const unresolved_components_t* kept =
                        world.registry.try_get<unresolved_components_t>(selected_entity))
                {
                    for (const std::string& line : unresolved_lines(*kept)) { ImGui::TextDisabled("%s", line.c_str()); }
                }

                ImGui::Separator();

                const std::string add_label = icons::label("add", "Add Component");
                if (ImGui::Button(add_label.c_str(), ImVec2(-FLT_MIN, 0.0f)))
                {
                    ImGui::OpenPopup("AddComponentPopup");
                    g_add_filter[0] = '\0';
                }

                ImGui::SetNextWindowSizeConstraints(ImVec2(ImGui::GetFontSize() * 16.0f, 0.0f),
                                                    ImVec2(FLT_MAX, FLT_MAX));
                if (ImGui::BeginPopup("AddComponentPopup"))
                {
                    if (ImGui::IsWindowAppearing()) { ImGui::SetKeyboardFocusHere(); }
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    ImGui::InputTextWithHint("##filter", "filter", g_add_filter, sizeof(g_add_filter));
                    for (const reflection::type_t* type : reflection::all())
                    {
                        const reflection::component_ops_t* ops = type->component;
                        if (type->hidden) { continue; }

                        if (ops)
                        {
                            if (!ops->get(world.registry, selected_entity) && contains_ci(type->label, g_add_filter))
                            {
                                const char* menu_name = type->label;
                                const std::string item = icons::label(icons::of_type(*type), menu_name);

                                if (ImGui::MenuItem(item.c_str()))
                                {
                                    ops->add(world.registry, selected_entity);
                                    history::edited(world, target, std::string("Add ") + menu_name);
                                    ImGui::CloseCurrentPopup();
                                }
                                show_tooltip(reflection::tooltip_of(*type));
                            }
                        }
                    }

                    ImGui::EndPopup();
                }
            }
            else if (!ctx.inspected_asset.empty()) { draw_asset_inspector(world, ctx); }
            draw_watch_menu();
        }

        if (ctx.inspected_asset.empty() && !inspected.path.empty()) { release_inspected(); }

        // the hovered material slot's submesh outlined in the viewport
        if (g_hovered_slot >= 0 && selected_entity != ecs::NULL_ENTITY)
        {
            outline_feed::highlight(ctx.selection.primary(), static_cast<u32>(g_hovered_slot), false);
        }

        ImGui::End();
    }
} // namespace tau::editor::panels
