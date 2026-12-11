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

        bool enum_to_i32(const tau::reflection::any_t& value, i32& out)
        {
            const tau::reflection::any_t converted = value.allow_cast<i32>();
            if (!converted) { return false; }

            out = converted.cast<i32>();
            return true;
        }

        struct slot_labels_t
        {
            u32_t type_id = 0;
            u32_t field_id = 0;
            slot_labels_fn_t labels = nullptr;
        };

        std::vector<slot_labels_t> g_slot_labels;
        // the material slot row under the cursor this frame, -1: none
        i32 g_hovered_slot = -1;

        slot_labels_fn_t slot_labels_of(const tau::reflection::any_t& instance, u32_t field_id)
        {
            const u32_t type_id = instance.type().alias();
            for (const slot_labels_t& entry : g_slot_labels)
            {
                if (entry.type_id == type_id && entry.field_id == field_id) { return entry.labels; }
            }
            return nullptr;
        }

        bool draw_asset_slots(tau::world_t& world, tau::reflection::data_t& data, tau::reflection::any_t& instance,
                              tau::reflection::any_t& field_value, const tau::reflection::field_meta_t& prop, u32_t id,
                              const std::vector<std::string>& labels)
        {
            std::vector<asset_handle_t> list = tau::reflection::assets_of(field_value);

            ImGui::Text("%s", prop.label);
            ImGui::Indent();
            bool modified = false;
            for (std::size_t i = 0; i < labels.size(); i++)
            {
                const asset_handle_t current = i < list.size() ? list[i] : asset_handle_t{};
                asset_handle_t new_handle = current;
                bool clear = false;
                ImGui::BeginGroup();
                const bool picked =
                    widgets::asset_slot(world, labels[i].c_str(), prop.asset_type_hash, current, new_handle,
                                        "##slot_" + std::to_string(id) + "_" + std::to_string(i),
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
            data.set(instance, list);
            return true;
        }

        bool draw_asset_list(tau::world_t& world, tau::reflection::data_t& data, tau::reflection::any_t& instance,
                             tau::reflection::any_t& field_value, const tau::reflection::field_meta_t& prop, u32_t id)
        {
            if (const slot_labels_fn_t labels = slot_labels_of(instance, id))
            {
                return draw_asset_slots(world, data, instance, field_value, prop, id, labels(instance));
            }

            std::vector<asset_handle_t> list = tau::reflection::assets_of(field_value);

            bool modified = false;
            const std::string base_id = "##list_" + std::to_string(id);

            ImGui::Text("%s", prop.label);
            ImGui::SameLine();
            if (ImGui::SmallButton(("+" + base_id).c_str()))
            {
                list.emplace_back();
                modified = true;
            }

            ImGui::Indent();

            i32 remove_index = -1;
            for (std::size_t i = 0; i < list.size(); i++)
            {
                const std::string row_label = std::to_string(i);
                const std::string row_id = base_id + "_" + std::to_string(i);

                bool remove = false;
                asset_handle_t new_handle = list[i];

                if (widgets::asset_slot(world, row_label.c_str(), prop.asset_type_hash, list[i], new_handle, row_id,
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

            if (modified) { data.set(instance, list); }
            return modified;
        }

        // overridden: field keys differing from the prefab
        bool draw_meta_any(tau::world_t& world, tau::reflection::any_t& instance, tau::reflection::type_t type,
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
        const char* tooltip_of(const tau::reflection::field_meta_t* meta, const tau::reflection::type_t& type)
        {
            if (meta && meta->tooltip) { return meta->tooltip; }
            if (!type) { return nullptr; }
            // not through ?: with nullptr: that converts meta_custom to a nullptr_t reference (an entt assert)
            const tau::reflection::type_meta_t* type_meta = type.custom();
            return type_meta ? type_meta->tooltip : nullptr;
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
            case scalar_e::I8: *static_cast<i8_t*>(out) = static_cast<i8_t>(value); break;
            case scalar_e::U8: *static_cast<u8_t*>(out) = static_cast<u8_t>(value); break;
            case scalar_e::I16: *static_cast<i16_t*>(out) = static_cast<i16_t>(value); break;
            case scalar_e::U16: *static_cast<u16_t*>(out) = static_cast<u16_t>(value); break;
            case scalar_e::I32: *static_cast<i32_t*>(out) = static_cast<i32_t>(value); break;
            case scalar_e::U32: *static_cast<u32_t*>(out) = static_cast<u32_t>(value); break;
            case scalar_e::I64: *static_cast<i64_t*>(out) = static_cast<i64_t>(value); break;
            case scalar_e::U64: *static_cast<u64_t*>(out) = static_cast<u64_t>(value); break;
            case scalar_e::F32: *static_cast<f32*>(out) = static_cast<f32>(value); break;
            case scalar_e::F64: *static_cast<f64*>(out) = value; break;
            }
        }

        f64 largest_lane(scalar_e scalar, const void* data, u32_t count)
        {
            f64 largest = 0.0;
            for (u32_t i = 0; i < count; ++i)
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

        // edits data in place and clamps it to the field's range; owner: the struct holding it (per-instance units)
        bool draw_pod(const char* label, void* data, scene_value_type_e tag, const tau::reflection::field_meta_t* meta,
                      const void* owner)
        {
            using tau::reflection::widget_e;
            const pod_layout_t layout = pod_layout(tag);
            const tau::reflection::field_meta_t none{};
            const tau::reflection::field_meta_t& m = meta ? *meta : none;

            bool changed = false;
            switch (tau::reflection::widget_of(meta, tag))
            {
            case widget_e::NONE: return false;
            case widget_e::CHECKBOX: return ImGui::Checkbox(label, static_cast<bool*>(data));
            case widget_e::COLOR:
            {
                ImGuiColorEditFlags flags = ImGuiColorEditFlags_Float;
                if (tag != scene_value_type_e::COLOR && !(m.has_max && m.max <= 1.0))
                {
                    flags |= ImGuiColorEditFlags_HDR;
                }
                changed = layout.count == 3 ? ImGui::ColorEdit3(label, static_cast<f32*>(data), flags)
                                            : ImGui::ColorEdit4(label, static_cast<f32*>(data), flags);
                break;
            }
            case widget_e::DRAG:
            case widget_e::SLIDER:
            {
                const unit_t unit = m.unit_of && owner ? m.unit_of(owner) : m.unit;
                const bool floating = layout.scalar == scalar_e::F32 || layout.scalar == scalar_e::F64;
                const f64 scale = floating ? unit.display_scale : 1.0;
                const ImGuiDataType type = floating ? ImGuiDataType_Double : imgui_type(layout.scalar);
                const std::string format = value_format(layout.scalar, m.logarithmic, unit);
                const ImGuiID widget = ImGui::GetID(label);

                // floats are edited as shown (f64, scaled), integers in place
                f64 shown[4] = {};
                void* edited = data;
                if (floating)
                {
                    for (u32_t i = 0; i < layout.count; ++i)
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
                if (tau::reflection::widget_of(meta, tag) == widget_e::SLIDER)
                {
                    alignas(8) u8_t lo[8];
                    alignas(8) u8_t hi[8];
                    write_bound(shown_scalar, m.min * scale, lo);
                    write_bound(shown_scalar, m.max * scale, hi);
                    ImGuiSliderFlags flags = ImGuiSliderFlags_AlwaysClamp;
                    if (m.logarithmic) { flags |= ImGuiSliderFlags_Logarithmic; }
                    changed = ImGui::SliderScalarN(label, type, edited, layout.count, lo, hi, format.c_str(), flags);
                }
                else
                {
                    f64 speed = m.step > 0.0 ? m.step : floating ? 0.01 : 1.0;
                    // a share of the value per pixel
                    if (m.logarithmic && floating)
                    {
                        speed = std::max(speed, largest_lane(shown_scalar, shown, layout.count) * 0.01);
                    }
                    const ImGuiSliderFlags flags = m.logarithmic ? ImGuiSliderFlags_NoRoundToFormat : 0;
                    changed = ImGui::DragScalarN(label, type, edited, layout.count, static_cast<f32>(speed), nullptr,
                                                 nullptr, format.c_str(), flags);
                }

                if (floating)
                {
                    if (changed)
                    {
                        for (u32_t i = 0; i < layout.count; ++i)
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

            if (changed && meta) { tau::reflection::clamp_value(*meta, tag, data); }
            return changed;
        }

        bool draw_enum(tau::world_t& world, const char* label, tau::reflection::any_t& value,
                       tau::reflection::type_t type)
        {
            i32 cur_val = 0;
            if (!enum_to_i32(value, cur_val)) { return false; }

            const char* preview_name = "Unknown";
            for (auto [enum_data_id, enum_data] : type.data())
            {
                i32 candidate = 0;
                if (!enum_to_i32(enum_data.get({}), candidate)) { continue; }

                if (candidate == cur_val)
                {
                    const tau::reflection::field_meta_t* enum_meta = enum_data.custom();
                    preview_name = enum_meta ? enum_meta->label : "Selected";
                }
            }

            bool changed = false;
            if (ImGui::BeginCombo(label, preview_name))
            {
                for (auto [enum_data_id, enum_data] : type.data())
                {
                    i32 enum_val = 0;
                    if (!enum_to_i32(enum_data.get({}), enum_val)) { continue; }

                    const tau::reflection::field_meta_t* enum_meta = enum_data.custom();
                    const char* enum_name = enum_meta ? enum_meta->label : "Option";

                    bool is_selected = (cur_val == enum_val);
                    if (ImGui::Selectable(enum_name, is_selected))
                    {
                        changed = value.assign(tau::reflection::any_t{*world.reflection_ctx, enum_val});
                    }
                    show_tooltip(enum_meta ? enum_meta->tooltip : nullptr);
                    if (is_selected) { ImGui::SetItemDefaultFocus(); }
                }

                ImGui::EndCombo();
            }

            return changed;
        }

        // removes and moves rebuild the list, its iterators only step one at a time
        void rebuild_list(tau::reflection::any_t& value, const std::vector<std::size_t>& order)
        {
            tau::reflection::any_t original = value;
            auto source = original.as_sequence_container();
            auto target = value.as_sequence_container();

            target.clear();
            for (const std::size_t index : order) { target.insert(target.end(), source[index]); }
        }

        bool draw_value(tau::world_t& world, const char* label, tau::reflection::any_t& value,
                        tau::reflection::type_t type, const tau::reflection::field_meta_t* meta, const void* owner);

        bool draw_list(tau::world_t& world, const char* label, tau::reflection::any_t& value, const char* tooltip)
        {
            auto list = value.as_sequence_container();
            const tau::reflection::type_t element_type = list.value_type();

            const bool open = ImGui::TreeNodeEx(label, ImGuiTreeNodeFlags_AllowOverlap | ImGuiTreeNodeFlags_DefaultOpen,
                                                "%s (%zu)", label, list.size());
            show_tooltip(tooltip);

            bool changed = false;
            ImGui::SameLine();
            if (ImGui::SmallButton("+"))
            {
                // a value initialised entity_t is entity 0, not null
                if (element_type == tau::reflection::resolve<tau::ecs::entity_t>(*world.reflection_ctx))
                {
                    list.insert(list.end(), tau::reflection::any_t{*world.reflection_ctx, tau::ecs::NULL_ENTITY});
                }
                else
                {
                    list.insert(list.end(), element_type.construct());
                }
                changed = true;
            }

            if (!open) { return changed; }

            i64 remove_at = -1;
            i64 move_up = -1;

            i64 index = 0;
            for (tau::reflection::any_t element : list)
            {
                ImGui::PushID(static_cast<i32>(index));

                if (ImGui::SmallButton("x")) { remove_at = index; }
                ImGui::SameLine();
                ImGui::BeginDisabled(index == 0);
                if (ImGui::ArrowButton("up", ImGuiDir_Up)) { move_up = index; }
                ImGui::EndDisabled();
                ImGui::SameLine();

                const std::string element_label = "[" + std::to_string(index) + "]";
                if (draw_value(world, element_label.c_str(), element, element_type, nullptr, nullptr))
                {
                    changed = true;
                }

                ImGui::PopID();
                index++;
            }

            if (remove_at >= 0 || move_up > 0)
            {
                std::vector<std::size_t> order(list.size());
                std::iota(order.begin(), order.end(), std::size_t{0});

                if (remove_at >= 0) { order.erase(order.begin() + remove_at); }
                else
                {
                    std::swap(order[static_cast<std::size_t>(move_up) - 1], order[static_cast<std::size_t>(move_up)]);
                }

                rebuild_list(value, order);
                changed = true;
            }

            ImGui::TreePop();
            return changed;
        }

        // edits value in place, it is a field copy or a reference into a list; owner: the struct holding it
        bool draw_value(tau::world_t& world, const char* label, tau::reflection::any_t& value,
                        tau::reflection::type_t type, const tau::reflection::field_meta_t* meta, const void* owner)
        {
            tau::reflection::ctx_t& ctx = *world.reflection_ctx;
            const char* tooltip = tooltip_of(meta, type);

            if (type.is_sequence_container()) { return draw_list(world, label, value, tooltip); }
            if (!tau::reflection::pod_tag(type) && !type.is_enum() && type.data().begin() != type.data().end() &&
                type != tau::reflection::resolve<std::string>(ctx))
            {
                const bool open = ImGui::TreeNodeEx(label, ImGuiTreeNodeFlags_DefaultOpen);
                show_tooltip(tooltip);
                if (!open) { return false; }

                const bool changed = draw_meta_any(world, value, type);
                ImGui::TreePop();
                return changed;
            }

            bool changed = false;
            ImGui::BeginGroup();
            if (const std::optional<scene_value_type_e> tag = tau::reflection::pod_tag(type))
            {
                void* data = tau::reflection::mutable_value_data(value);
                changed = data && draw_pod(label, data, *tag, meta, owner);
            }
            else if (type == tau::reflection::resolve<std::string>(ctx))
            {
                std::string& target = value.cast<std::string&>();
                std::string str = target;
                if (str.capacity() < 32) { str.reserve(32); }

                if (ImGui::InputText(label, str.data(), str.capacity() + 1, ImGuiInputTextFlags_CallbackResize,
                                     string_resize_cb, &str))
                {
                    target = std::string(str.data());
                    changed = true;
                }
            }
            // before the enum check, entities are an enum
            else if (type == tau::reflection::resolve<tau::ecs::entity_t>(ctx))
            {
                changed = draw_entity_ref(world, label, value.cast<tau::ecs::entity_t&>());
            }
            else if (type.is_enum()) { changed = draw_enum(world, label, value, type); }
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

        bool draw_one_field(tau::world_t& world, tau::reflection::any_t& instance, u32_t id,
                            tau::reflection::data_t data)
        {
            const tau::reflection::field_meta_t* meta = data.custom();
            const char* label = meta ? meta->label : "Unknown";
            tau::reflection::any_t field_value = data.get(instance);

            if (meta && meta->asset_type_hash != 0 && meta->is_list)
            {
                ImGui::BeginGroup();
                const bool changed = draw_asset_list(world, data, instance, field_value, *meta, id);
                ImGui::EndGroup();
                show_tooltip(meta->tooltip);
                return changed;
            }

            if (meta && meta->asset_type_hash != 0)
            {
                const asset_handle_t handle = tau::reflection::asset_of(field_value);
                asset_handle_t new_handle = handle;

                ImGui::BeginGroup();
                const bool picked =
                    widgets::asset_slot(world, label, meta->asset_type_hash, handle, new_handle,
                                        "##asset_" + std::to_string(id), nullptr, "None", meta->data_type);
                ImGui::EndGroup();
                show_tooltip(meta->tooltip);
                if (picked)
                {
                    data.set(instance, new_handle);
                    return true;
                }
                return false;
            }

            ImGui::PushID(static_cast<i32>(id));
            const bool changed =
                draw_value(world, label, field_value, data.type(), meta, tau::reflection::value_data(instance));
            if (changed) { data.set(instance, field_value); }
            ImGui::PopID();
            return changed;
        }

        bool draw_meta_any(tau::world_t& world, tau::reflection::any_t& instance, tau::reflection::type_t type,
                           const std::unordered_set<std::string>* overridden, std::span<const std::string_view> skip)
        {
            bool was_modified = false;

            bool hidden_overridden = false;
            for (auto [id, data] : type.data())
            {
                const tau::reflection::field_meta_t* meta = data.custom();
                if (overridden && meta && meta->hidden &&
                    overridden->contains(tau::reflection::meta_key(data.name(), id)))
                {
                    hidden_overridden = true;
                }
            }

            for (auto [id, data] : type.data())
            {
                if (std::find(skip.begin(), skip.end(), data.name()) != skip.end()) { continue; }

                const tau::reflection::field_meta_t* meta = data.custom();
                if (meta && meta->hidden) { continue; }
                if (meta && meta->visible && !meta->visible(tau::reflection::value_data(instance))) { continue; }

                const bool is_view = meta && meta->not_saved;
                if (overridden && (overridden->contains(tau::reflection::meta_key(data.name(), id)) ||
                                   (is_view && hidden_overridden)))
                {
                    mark_override();
                }

                if (draw_one_field(world, instance, id, data)) { was_modified = true; }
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

        enum class prefab_action_e : u8_t
        {
            NONE,
            REVERT,
            APPLY,
            UNPACK,
        };

        struct pending_prefab_t
        {
            prefab_action_e action = prefab_action_e::NONE;
            u64_t root = 0;
        };

        pending_prefab_t pending_prefab;

        void draw_prefab_header(tau::world_t& world, editor_context_t& ctx, ecs::entity_t root, u64_t source)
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

            const u64_t root_guid = guid_system::of(world.registry, root);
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

    bool draw_fields(world_t& world, reflection::any_t& value, std::span<const std::string_view> skip)
    { return draw_meta_any(world, value, value.type(), nullptr, skip); }

    bool draw_field(world_t& world, reflection::any_t& instance, u32_t id, reflection::data_t data)
    { return draw_one_field(world, instance, id, data); }

    void add_slot_labels(u32_t type_id, u32_t field_id, slot_labels_fn_t labels)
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
                    const tau::reflection::type_t flag = tau::reflection::resolve<disabled_t>(*world.reflection_ctx);
                    if (overrides.contains(tau::reflection::meta_key(flag.name(), static_cast<u32_t>(flag.alias()))))
                    {
                        mark_override();
                    }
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

                for (auto [id, type] : tau::reflection::resolve(*world.reflection_ctx))
                {
                    if (const tau::reflection::component_ops_t* ops = tau::reflection::component_ops(type))
                    {
                        const tau::reflection::type_meta_t* type_meta = type.custom();
                        if (type_meta && type_meta->hidden) { continue; }

                        tau::reflection::any_t instance = ops->get(world.registry, selected_entity);

                        if (instance)
                        {
                            const char* header_name = type_meta ? type_meta->label : "UnknownComponent";
                            const enabled_system::state_e state = ops->state(world.registry, selected_entity);

                            ImGui::PushID(static_cast<i32>(id));

                            // vs prefab: missing component or differing fields
                            const auto changed_fields = overrides.find(
                                tau::reflection::meta_key(type.name(), static_cast<u32_t>(type.alias())));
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
                            show_tooltip(type_meta ? type_meta->tooltip : nullptr);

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
                                if (type == tau::reflection::resolve<transform_t>(*world.reflection_ctx))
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
                                bool changed = draw_meta_any(world, instance, type,
                                                             changed_fields != overrides.end() ? &changed_fields->second
                                                                                               : nullptr);

                                if (changed)
                                {
                                    if (tau::reflection::func_t on_changed = type.func("on_changed"_h); on_changed)
                                    {
                                        on_changed.invoke({}, tau::reflection::forward_as_meta(world.registry),
                                                          selected_entity);
                                    }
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
                    for (auto [id, type] : tau::reflection::resolve(*world.reflection_ctx))
                    {
                        const tau::reflection::component_ops_t* ops = tau::reflection::component_ops(type);
                        const tau::reflection::type_meta_t* type_meta = type.custom();
                        if (type_meta && type_meta->hidden) { continue; }

                        if (ops)
                        {
                            tau::reflection::any_t instance = ops->get(world.registry, selected_entity);

                            if (!instance)
                            {
                                const char* menu_name = type_meta ? type_meta->label : "UnknownComponent";

                                if (ImGui::MenuItem(menu_name))
                                {
                                    ops->add(world.registry, selected_entity);
                                    history::edited(world, target, std::string("Add ") + menu_name);
                                    ImGui::CloseCurrentPopup();
                                }
                                show_tooltip(type_meta ? type_meta->tooltip : nullptr);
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
            ctx.slot_highlight = {ctx.selection.primary(), static_cast<u32_t>(g_hovered_slot), false};
        }

        ImGui::End();
        run_prefab_action(world);
    }
} // namespace tau::editor::panels