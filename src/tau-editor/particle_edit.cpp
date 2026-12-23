#include "particle_edit.h"

#include "imgui.h"
#include "tau-editor/curve_edit.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/icons.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/scene_edit.h"
#include "tau-editor/widgets.h"
#include "tau/assets/data.h"
#include "tau/assets/texture.h"
#include "tau/components/particles.h"
#include "tau/nodes/graph.h"
#include "tau/nodes/library.h"
#include "tau/particles/compile.h"
#include "tau/particles/effect.h"
#include "tau/particles/particles.h"
#include "tau/particles/particles_internal.h"
#include "tau/reflection.h"
#include "tau/systems/guid.h"
#include "tau/time.h"
#include "tau/vfs.h"
#include "tau/world.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace tau::editor::particle_edit
{
    namespace
    {
        bool g_paused = false;
        std::vector<ecs::entity_t> g_playing;

        void source_footer(world_t& world, editor_context_t& ctx, ecs::entity_t)
        {
            if (ctx.mode == editor_mode_e::EDIT)
            {
                if (ImGui::Button(icons::label("loop", "Restart").c_str())) { particles::detail::clear(world); }
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("The selected effects from their start"); }
                ImGui::SameLine();
                if (widgets::icon_button("##pause", g_paused ? "play" : "pause", g_paused ? "Resume" : "Pause",
                                         widgets::button_e::NORMAL, g_paused))
                {
                    g_paused = !g_paused;
                }
                ImGui::SameLine();
                ImGui::AlignTextToFramePadding();
            }
            const particles::stats_t stats = particles::stats(world);
            ImGui::TextDisabled("%u alive", stats.alive);
        }

        // an exposed value by its type, of an input or set over it; true: changed
        template <typename T>
        bool draw_input_value(world_t& world, const char* label, const nodes::input_t& input, T& v)
        {
            using nodes::input_e;
            const f32 lo = input.range.x;
            const f32 hi = input.range.y;
            const bool ranged = hi > lo;
            const auto numbers = [&](i32 count)
            {
                const std::string id = widgets::label_column(label);
                return ranged
                           ? ImGui::SliderScalarN(id.c_str(), ImGuiDataType_Float, &v.number.x, count, &lo, &hi, "%.3g")
                           : ImGui::DragScalarN(id.c_str(), ImGuiDataType_Float, &v.number.x, count, 0.01f, nullptr,
                                                nullptr, "%.3g");
            };
            switch (input.type)
            {
            case input_e::NUMBER: return numbers(1);
            case input_e::VECTOR2: return numbers(2);
            case input_e::VECTOR3: return numbers(3);
            case input_e::WHOLE:
            {
                i32 whole = static_cast<i32>(v.number.x);
                const std::string id = widgets::label_column(label);
                const bool changed =
                    ranged ? ImGui::SliderInt(id.c_str(), &whole, static_cast<i32>(lo), static_cast<i32>(hi))
                           : ImGui::DragInt(id.c_str(), &whole, 0.1f);
                if (changed) { v.number.x = static_cast<f32>(whole); }
                return changed;
            }
            case input_e::SWITCH:
            {
                bool on = v.number.x != 0.0f;
                const bool changed = widgets::checkbox(widgets::label_column(label).c_str(), &on);
                if (changed) { v.number.x = on ? 1.0f : 0.0f; }
                return changed;
            }
            case input_e::COLOR: return widgets::color_edit(label, &v.number.x, 4);
            case input_e::TEXTURE:
            {
                asset_handle_t picked = v.texture.handle;
                if (!widgets::asset_slot(world, label, get_type_id<texture_t>(), v.texture.handle, picked, "##texture"))
                {
                    return false;
                }
                v.texture = asset_t<texture_t>{picked};
                return true;
            }
            case input_e::CURVE: return curve_edit::draw(world, label, v.curve);
            case input_e::GRADIENT: return curve_edit::draw(world, label, v.gradient);
            }
            return false;
        }

        // an effect's exposed values as they are set over its own; true: changed
        bool draw_values(world_t& world, data_ref_t<particle_effect_t> of, std::vector<nodes::value_t>& values)
        {
            const particle_effect_t* effect = data::get(of);
            if (!effect) { return false; }
            bool changed = false;
            const auto row = [&](const char* label, bool set, const auto& draw, const char* reset)
            {
                ImGui::PushID(label);
                if (ImGui::BeginTable("##value", 2))
                {
                    ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
                    ImGui::TableSetupColumn("reset", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight());
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    if (set) { panels::mark_override(); }
                    draw();
                    ImGui::TableNextColumn();
                    if (set && widgets::icon_button("##reset", "reset", reset))
                    {
                        std::erase_if(values, [&](const nodes::value_t& v) { return v.input == label; });
                        changed = true;
                    }
                    ImGui::EndTable();
                }
                ImGui::PopID();
            };

            for (const nodes::input_t& input : effect->inputs)
            {
                const nodes::value_t::field_e field = nodes::field_of(input.type);
                const nodes::value_t* set = nodes::find(values, input.name);
                if (set && !set->set.has(field)) { set = nullptr; }
                row(
                    input.name.c_str(), set != nullptr,
                    [&]
                    {
                        nodes::value_t v;
                        if (set) { v = *set; }
                        else
                        {
                            v.input = input.name;
                            v.set.add(nodes::value_t::INPUT);
                            v.set.add(field);
                            v.number = input.number;
                            v.texture = input.texture;
                            v.curve = input.curve;
                            v.gradient = input.gradient;
                        }
                        ImGui::BeginGroup();
                        const bool edited = draw_input_value(world, input.name.c_str(), input, v);
                        ImGui::EndGroup();
                        const bool plot = input.type == nodes::input_e::CURVE || input.type == nodes::input_e::GRADIENT;
                        if (!plot) { widgets::field_tooltip(input.tooltip.c_str()); }
                        if (!edited) { return; }
                        nodes::set(values, std::move(v));
                        changed = true;
                    },
                    "Reset: the effect's own");
            }
            // of another effect, or renamed
            for (size_t i = 0; i < values.size(); i++)
            {
                const std::string name = values[i].input;
                const auto known = std::ranges::find(effect->inputs, name, &nodes::input_t::name);
                if (known != effect->inputs.end() && values[i].set.has(nodes::field_of(known->type))) { continue; }
                row(
                    name.c_str(), true,
                    [&]
                    {
                        widgets::label_column(name.c_str());
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextDisabled("Not in the effect");
                    },
                    "Remove");
            }
            return changed;
        }

        // the effect's own value, by the type beside it
        bool draw_number(world_t& world, reflection::ref_t object, const reflection::field_t& field)
        {
            nodes::input_t& input = *object.as<nodes::input_t>();
            const bool changed = draw_input_value(world, field.label, input, input);
            widgets::field_tooltip(reflection::tooltip_of(field));
            return changed;
        }

        std::vector<std::string> source_notes(world_t& world, ecs::entity_t entity)
        {
            const particle_source_t& source = world.registry.get<particle_source_t>(entity);
            if (source.effect.is_valid()) { return {}; }
            return {"No effect: nothing plays"};
        }

        // of the last cooks
        std::vector<asset_cook::graph_issue_t> g_cook_issues;
        u32 g_cooks = 0;

        // what is wrong with an effect's nodes, kept while it stays as it is
        struct checked_t
        {
            asset_handle_t effect;
            u32 version = 0;
            u32 library = 0;
            u32 cooks = 0;
            std::vector<nodes::issue_t> issues;
        };
        checked_t g_checked;

        const std::vector<nodes::issue_t>& check(asset_handle_t handle, const particle_effect_t& effect)
        {
            const data_asset_t* asset = assets::get(asset_t<data_asset_t>{handle});
            const nodes::library_t& library = nodes::library();
            checked_t& c = g_checked;
            const u32 version = asset ? asset->version : 0;
            if (c.effect == handle && c.version == version && c.library == library.version && c.cooks == g_cooks)
            {
                return c.issues;
            }
            c = {.effect = handle, .version = version, .library = library.version, .cooks = g_cooks};

            // what is wrong with all of it every emitter says
            const auto add = [&](u32 node, const std::string& text)
            {
                const auto same = [&](const nodes::issue_t& i) { return i.node == node && i.text == text; };
                if (std::ranges::none_of(c.issues, same)) { c.issues.push_back({node, text}); }
            };
            const auto take = [&add](const std::vector<nodes::issue_t>& issues)
            {
                for (const nodes::issue_t& i : issues) { add(i.node, i.text); }
            };
            for (u32 i = 0; i < effect.emitters.size(); i++)
            {
                take(particles::detail::compile(effect, i, library).issues);
            }
            for (u32 i = 0; i < effect.effects.size(); i++)
            {
                take(particles::detail::compile_child(effect, i, library).issues);
            }
            const std::string path = assets::path_of(handle);
            for (const asset_cook::graph_issue_t& i : g_cook_issues)
            {
                if (i.effect == path) { add(i.node, i.text); }
            }
            return c.issues;
        }

        std::vector<std::string> effect_notes(asset_handle_t handle, const void* value)
        {
            const particle_effect_t& effect = *static_cast<const particle_effect_t*>(value);
            std::vector<std::string> out;
            for (const nodes::issue_t& i : check(handle, effect))
            {
                const std::string place = particles::detail::place_of(effect, i.node, nodes::library());
                // empty: of a node removed since the cook
                if (!place.empty()) { out.push_back(place + ": " + i.text); }
            }
            return out;
        }
    } // namespace

    void init(editor_context_t&)
    {
        panels::add_component_footer(reflection::type_hash<particle_source_t>(), &source_footer);
        panels::add_component_notes(reflection::type_hash<particle_source_t>(), &source_notes);
        panels::add_field_drawer(reflection::type_hash<particle_source_t>(), hash_string("values"),
                                 [](world_t& world, reflection::ref_t object, const reflection::field_t&)
                                 {
                                     particle_source_t& source = *object.as<particle_source_t>();
                                     return draw_values(world, source.effect, source.values);
                                 });
        panels::add_field_drawer(reflection::type_hash<particle_child_t>(), hash_string("values"),
                                 [](world_t& world, reflection::ref_t object, const reflection::field_t&)
                                 {
                                     particle_child_t& child = *object.as<particle_child_t>();
                                     return draw_values(world, child.effect, child.values);
                                 });
        panels::add_field_drawer(reflection::type_hash<nodes::input_t>(), hash_string("number"), &draw_number);
        data_edit::add(
            {.type_hash = reflection::type_hash<particle_effect_t>(),
             .before_store = [](void* value) { particles::detail::give_ids(*static_cast<particle_effect_t*>(value)); },
             .notes = &effect_notes});
    }

    void cooked(std::string_view name_space, std::span<const asset_cook::graph_issue_t> issues)
    {
        const std::string prefix = vfs::asset_prefix(name_space);
        std::erase_if(g_cook_issues,
                      [&prefix](const asset_cook::graph_issue_t& i) { return i.effect.starts_with(prefix); });
        g_cook_issues.insert(g_cook_issues.end(), issues.begin(), issues.end());
        g_cooks++;
    }

    void update(world_t& world, editor_context_t& ctx)
    {
        g_playing.clear();
        if (ctx.mode != editor_mode_e::EDIT || ctx.selection.empty())
        {
            g_paused = false;
            return;
        }
        const ecs::registry_t& reg = world.registry;
        for (const ecs::entity_t entity : world.registry.view<particle_source_t>())
        {
            if (ctx.selection.contains(guid_system::of(reg, entity)) || scene_edit::selected_above(world, ctx, entity))
            {
                g_playing.push_back(entity);
            }
        }
        particles::detail::preview(world, g_playing, g_paused ? 0.0 : time::get_dt());
    }
} // namespace tau::editor::particle_edit
