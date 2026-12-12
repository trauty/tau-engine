#include "inspector.h"

#include "imgui.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/commands.h"
#include "tau-editor/history.h"
#include "tau-editor/import_edit.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/widgets.h"
#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/scene.h"
#include "tau/assets/shader.h"
#include "tau/assets/texture.h"
#include "tau/components/enabled.h"
#include "tau/components/prefab.h"
#include "tau/components/tag.h"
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
        // the material slot row under the cursor this frame, -1: none
        i32 g_hovered_slot = -1;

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

            ImGui::Text("%s", field.label);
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

            ImGui::Text("%s", field.label);
            ImGui::SameLine();
            if (ImGui::SmallButton(("+" + base_id).c_str()))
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

            const tau::tag_t* tag = world.registry.try_get<tau::tag_t>(entity);
            return tag ? tag->name : "Entity " + std::to_string(tau::ecs::get_entity_id(entity));
        }

        bool draw_entity_ref(tau::world_t& world, const char* label, tau::ecs::entity_t& entity)
        {
            bool changed = false;

            if (ImGui::BeginCombo(label, entity_name(world, entity).c_str()))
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

            return changed;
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
            if (ImGui::BeginCombo(label, choice_label(choices, current).c_str()))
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

        // a checkbox per named bit, the field's label after them
        bool draw_flags(const char* label, void* data, scalar_e scalar, const reflection::flags_t& flags)
        {
            const u64 current = static_cast<u64>(read_integer(scalar, data));
            u64 next = current;
            ImGui::PushID(label);
            bool first = true;
            for (u32 bit = 0; bit < flags.count && bit < 64; bit++)
            {
                const char* name = flags.name(bit);
                if (!name || !*name) { continue; }
                if (!first) { ImGui::SameLine(); }
                first = false;
                bool on = ((current >> bit) & 1u) != 0;
                if (ImGui::Checkbox(name, &on)) { next = on ? next | (1ull << bit) : next & ~(1ull << bit); }
            }
            ImGui::PopID();
            const char* hidden = std::strstr(label, "##");
            const char* end = hidden ? hidden : label + std::strlen(label);
            if (end != label)
            {
                ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
                ImGui::TextUnformatted(label, end);
            }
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
            switch (reflection::widget_of(field, kind))
            {
            case widget_e::NONE: return false;
            case widget_e::CHECKBOX: return ImGui::Checkbox(label, static_cast<bool*>(data));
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
                changed = layout.count == 3 ? ImGui::ColorEdit3(label, static_cast<f32*>(data), flags)
                                            : ImGui::ColorEdit4(label, static_cast<f32*>(data), flags);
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
                const ImGuiID widget = ImGui::GetID(label);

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
                    changed = ImGui::SliderScalarN(label, type, edited, layout.count, lo, hi, format.c_str(), flags);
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
                    changed = ImGui::DragScalarN(label, type, edited, layout.count, static_cast<f32>(speed), nullptr,
                                                 nullptr, format.c_str(), flags);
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
            if (ImGui::BeginCombo(label, selected ? selected->label : "Unknown"))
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
            if (ImGui::SmallButton("+"))
            {
                // a value initialised entity_t is entity 0, not null
                const ecs::entity_t none = ecs::NULL_ENTITY;
                type.list.insert(list, type.list.size(list), element.kind == kind_e::ENTITY ? &none : nullptr);
                changed = true;
            }

            if (!open) { return changed; }

            i64 remove_at = -1;
            i64 move_up = -1;

            const u32 count = type.list.size(list);
            for (u32 index = 0; index < count; index++)
            {
                ImGui::PushID(static_cast<i32>(index));

                if (ImGui::SmallButton("x")) { remove_at = index; }
                ImGui::SameLine();
                ImGui::BeginDisabled(index == 0);
                if (ImGui::ArrowButton("up", ImGuiDir_Up)) { move_up = index; }
                ImGui::EndDisabled();
                ImGui::SameLine();

                const std::string element_label = "[" + std::to_string(index) + "]";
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

            if (type.kind == kind_e::LIST) { return draw_list(world, label, type, data, tooltip); }
            if (type.kind == kind_e::STRUCT)
            {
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
            else if (type.kind == kind_e::STRING)
            {
                std::string& target = *static_cast<std::string*>(data);
                std::string str = target;
                if (str.capacity() < 32) { str.reserve(32); }

                if (ImGui::InputText(label, str.data(), str.capacity() + 1, ImGuiInputTextFlags_CallbackResize,
                                     string_resize_cb, &str))
                {
                    target = std::string(str.data());
                    changed = true;
                }
            }
            else if (type.kind == kind_e::ENTITY)
            {
                changed = draw_entity_ref(world, label, *static_cast<ecs::entity_t*>(data));
            }
            else if (type.kind == kind_e::ENUM) { changed = draw_enum(label, data, type); }
            else
            {
                ImGui::TextDisabled("%s: unsupported type", label);
            }
            ImGui::EndGroup();
            show_tooltip(tooltip);
            return changed;
        }

        constexpr ImVec4 PREFAB_COLOR = {0.45f, 0.72f, 1.0f, 1.0f};

        void mark_override()
        {
            const ImVec2 at = ImGui::GetCursorScreenPos();
            ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(at.x - 6.0f, at.y + 1.0f),
                                                      ImVec2(at.x - 3.0f, at.y + ImGui::GetFrameHeight() - 1.0f),
                                                      ImGui::GetColorU32(PREFAB_COLOR));
        }

        bool draw_one_field(tau::world_t& world, const reflection::type_t& owner_type, void* object,
                            const reflection::field_t& field)
        {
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
                show_tooltip(reflection::tooltip_of(field));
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
                show_tooltip(reflection::tooltip_of(field));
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

        bool draw_struct(tau::world_t& world, const reflection::type_t& type, void* object,
                         const std::unordered_set<std::string>* overridden, std::span<const std::string_view> skip)
        {
            bool was_modified = false;

            bool hidden_overridden = false;
            for (const reflection::field_t& field : type.fields)
            {
                if (overridden && field.hidden && overridden->contains(field.key())) { hidden_overridden = true; }
            }

            for (const reflection::field_t& field : type.fields)
            {
                if (std::find(skip.begin(), skip.end(), field.name) != skip.end()) { continue; }
                if (field.hidden || !reflection::visible(field, object)) { continue; }

                if (overridden && (overridden->contains(field.key()) || (field.not_saved && hidden_overridden)))
                {
                    mark_override();
                }

                if (draw_one_field(world, type, object, field)) { was_modified = true; }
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
                const bool editing = ctx.cur_mode == editor_mode_e::EDIT;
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
        }

        enum class prefab_action_e : u8
        {
            NONE,
            REVERT,
            APPLY,
            UNPACK,
        };

        struct pending_prefab_t
        {
            prefab_action_e action = prefab_action_e::NONE;
            u64 root = 0;
        };

        pending_prefab_t pending_prefab;

        void draw_prefab_header(tau::world_t& world, editor_context_t& ctx, ecs::entity_t root, u64 source)
        {
            const std::string path = prefab_edit::prefab_path(world, root);
            const prefab_instance_t& instance = world.registry.get<prefab_instance_t>(root);
            const bool unsaved = widgets::asset_unsaved(instance.prefab);

            ImGui::TextColored(PREFAB_COLOR, "Prefab");
            ImGui::SameLine();
            ImGui::TextUnformatted(path.empty()
                                       ? "missing"
                                       : (std::string(widgets::asset_file_name(path)) + (unsaved ? "*" : "")).c_str());
            if (ImGui::IsItemHovered() && !path.empty()) { ImGui::SetTooltip("%s", path.c_str()); }

            const u64 root_guid = guid_system::of(world.registry, root);
            ImGui::BeginDisabled(ctx.cur_mode != editor_mode_e::EDIT || path.empty());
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
            ImGui::SameLine();
            if (ImGui::SmallButton("Revert")) { pending_prefab = {prefab_action_e::REVERT, root_guid}; }
            if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Back to the prefab, the root keeps its placement"); }
            ImGui::SameLine();
            ImGui::BeginDisabled(prefab_stage::is_open() || from_model);
            if (ImGui::SmallButton("Apply")) { pending_prefab = {prefab_action_e::APPLY, root_guid}; }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            {
                ImGui::SetTooltip("%s", from_model ? model_note
                                        : prefab_stage::is_open()
                                            ? "Not inside an open prefab, Open edits this one"
                                            : "The prefab becomes this instance, its other instances follow");
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("Unpack")) { pending_prefab = {prefab_action_e::UNPACK, root_guid}; }
            if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Plain entities, no longer linked to the prefab"); }
            ImGui::EndDisabled();
            ImGui::Separator();
        }

        void run_prefab_action(tau::world_t& world)
        {
            const pending_prefab_t pending = pending_prefab;
            pending_prefab = {};

            const ecs::entity_t root = guid_system::find(world.registry, pending.root);
            if (root == ecs::NULL_ENTITY) { return; }

            switch (pending.action)
            {
            case prefab_action_e::NONE: break;
            case prefab_action_e::REVERT: prefab_edit::revert(world, root); break;
            case prefab_action_e::APPLY: prefab_edit::apply(world, root); break;
            case prefab_action_e::UNPACK: prefab_edit::unpack(world, root); break;
            }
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

    void draw_inspector(world_t& world, editor_context_t& ctx)
    {
        const ecs::entity_t selected_entity = guid_system::find(world.registry, ctx.selection.primary());
        g_hovered_slot = -1;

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
                    if (ImGui::Checkbox("Enabled", &on))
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
                                ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                            }
                            bool header_open = ImGui::CollapsingHeader(
                                header.c_str(), ImGuiTreeNodeFlags_DefaultOpen | ImGuiTreeNodeFlags_AllowOverlap);
                            if (!running) { ImGui::PopStyleColor(); }
                            show_tooltip(reflection::tooltip_of(*type));

                            if (!ops->always_enabled)
                            {
                                ImGui::SameLine(ImGui::GetWindowWidth() - 30.0f - ImGui::GetFrameHeight() -
                                                ImGui::GetStyle().ItemSpacing.x);
                                bool on = state != enabled_system::state_e::OFF;
                                if (ImGui::Checkbox("##enabled", &on))
                                {
                                    ops->set_enabled(world.registry, selected_entity, on);
                                    history::edited(world, target,
                                                    std::string(on ? "Enable " : "Disable ") + header_name);
                                    // instance pointed into the pool it left
                                    ImGui::PopID();
                                    continue;
                                }
                            }

                            ImGui::SameLine(ImGui::GetWindowWidth() - 30.0f);
                            if (ImGui::Button("X"))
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
                                bool changed =
                                    draw_struct(world, *type, instance,
                                                changed_fields != overrides.end() ? &changed_fields->second : nullptr);

                                if (changed)
                                {
                                    if (ops->on_changed) { ops->on_changed(world, selected_entity); }
                                    history::edited(world, target, std::string("Edit ") + header_name);
                                }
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

                if (ImGui::Button("Add Component")) { ImGui::OpenPopup("AddComponentPopup"); }

                if (ImGui::BeginPopup("AddComponentPopup"))
                {
                    for (const reflection::type_t* type : reflection::all())
                    {
                        const reflection::component_ops_t* ops = type->component;
                        if (type->hidden) { continue; }

                        if (ops)
                        {
                            if (!ops->get(world.registry, selected_entity))
                            {
                                const char* menu_name = type->label;

                                if (ImGui::MenuItem(menu_name))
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
        }

        if (ctx.inspected_asset.empty() && !inspected.path.empty()) { release_inspected(); }

        // the hovered material slot's submesh outlined in the viewport
        if (g_hovered_slot >= 0 && selected_entity != ecs::NULL_ENTITY)
        {
            ctx.slot_highlight = {ctx.selection.primary(), static_cast<u32>(g_hovered_slot), false};
        }

        ImGui::End();
        run_prefab_action(world);
    }
} // namespace tau::editor::panels