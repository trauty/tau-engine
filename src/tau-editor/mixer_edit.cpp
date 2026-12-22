#include "mixer_edit.h"

#include "imgui.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/project_settings.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/audio/audio_internal.h"
#include "tau/audio/buses.h"
#include "tau/hash.h"
#include "tau/reflection.h"

#include <algorithm>
#include <cstdio>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace tau::editor::mixer_edit
{
    namespace
    {
        using audio::audio_mixer_t;
        using audio::bus_desc_t;
        using audio::bus_layout_t;

        constexpr u32 NONE = bus_layout_t::NONE;

        const char* tooltip_of(const char* field)
        {
            const reflection::type_t* type = reflection::type_of<bus_desc_t>();
            const reflection::field_t* f = type ? type->field(hash_string(field)) : nullptr;
            return f ? reflection::tooltip_of(*f) : nullptr;
        }

        bool has(const audio_mixer_t& mixer, std::string_view name)
        { return std::ranges::find(mixer.buses, name, &bus_desc_t::name) != mixer.buses.end(); }

        // what names it in the mixer follows
        void rename(audio_mixer_t& mixer, u32 index, const std::string& name)
        {
            const std::string before = mixer.buses[index].name;
            mixer.buses[index].name = name;
            if (before.empty() || has(mixer, before)) { return; }
            for (bus_desc_t& bus : mixer.buses)
            {
                if (bus.parent == before) { bus.parent = name; }
            }
            if (mixer.default_bus == before) { mixer.default_bus = name; }
            if (mixer.ui_bus == before) { mixer.ui_bus = name; }
        }

        // the one it went into takes its place
        void remove(audio_mixer_t& mixer, u32 index)
        {
            const bus_desc_t gone = mixer.buses[index];
            mixer.buses.erase(mixer.buses.begin() + index);
            for (bus_desc_t& bus : mixer.buses)
            {
                if (bus.parent == gone.name) { bus.parent = gone.parent; }
            }
            if (mixer.default_bus == gone.name) { mixer.default_bus = gone.parent; }
            if (mixer.ui_bus == gone.name) { mixer.ui_bus = gone.parent; }
        }

        void add(audio_mixer_t& mixer)
        {
            std::string name = "Bus";
            for (u32 i = 2; has(mixer, name); i++) { name = std::format("Bus {}", i); }
            mixer.buses.push_back({.name = name});
        }

        // the text while it is typed, taken when done
        bool draw_name(const std::string& name, std::string& out)
        {
            static ImGuiID editing = 0;
            static char typed[64] = {};
            const std::string id = widgets::label_column("Name");
            const ImGuiID widget = ImGui::GetID(id.c_str());
            char shown[sizeof(typed)];
            std::snprintf(shown, sizeof(shown), "%s", editing == widget ? typed : name.c_str());
            ImGui::InputText(id.c_str(), shown, sizeof(shown));
            if (ImGui::IsItemActive())
            {
                editing = widget;
                std::snprintf(typed, sizeof(typed), "%s", shown);
                return false;
            }
            if (editing != widget) { return false; }
            editing = 0;
            out = ImGui::IsItemDeactivatedAfterEdit() ? shown : name;
            return out != name && !out.empty();
        }

        // the buses of the mixer shown, but those that go into the one named without
        bool draw_bus_choice(const char* label, std::string& value, const bus_layout_t& layout, u32 without)
        {
            bool changed = false;
            const std::string id = widgets::label_column(label);
            const std::string shown = value.empty() ? std::string(audio::MASTER) : value;
            if (!ImGui::BeginCombo(id.c_str(), shown.c_str())) { return false; }
            for (u32 b = 0; b < layout.buses.size(); b++)
            {
                if (without != NONE && layout.goes_into(b, without)) { continue; }
                const std::string& name = layout.buses[b].name;
                if (ImGui::Selectable(name.c_str(), name == shown) && name != shown)
                {
                    value = b == 0 ? std::string() : name;
                    changed = true;
                }
            }
            ImGui::EndCombo();
            return changed;
        }

        // names_right: screen x, the sliders line up behind the longest name
        bool draw_volume(f32& volume, f32 names_right, f32 room)
        {
            ImGui::SameLine();
            ImGui::SetCursorScreenPos({names_right, ImGui::GetCursorScreenPos().y});
            const std::string id = widgets::label_column("##volume");
            ImGui::SetNextItemWidth(room > 0.0f ? -room : -FLT_MIN);
            const bool changed =
                ImGui::SliderFloat(id.c_str(), &volume, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            widgets::field_tooltip(tooltip_of("volume"));
            return changed;
        }

        f32 indent_of(const bus_layout_t& layout, u32 at)
        {
            u32 depth = 0;
            for (u32 b = at; at != NONE && layout.buses[b].into != 0; b = layout.buses[b].into) { depth++; }
            return static_cast<f32>(depth) * ImGui::GetFontSize();
        }

        f32 names_right_of(const bus_layout_t& layout)
        {
            f32 widest = 0.0f;
            for (u32 b = 1; b < layout.buses.size(); b++)
            {
                widest = std::max(widest, indent_of(layout, b) + ImGui::CalcTextSize(layout.buses[b].name.c_str()).x);
            }
            const f32 room = ImGui::GetContentRegionAvail().x * 0.6f;
            return ImGui::GetCursorScreenPos().x + std::min(ImGui::GetTreeNodeToLabelSpacing() + widest, room);
        }

        // at: its place in the layout, NONE: it has none
        bool draw_bus(world_t& world, audio_mixer_t& mixer, u32 index, const bus_layout_t& layout, u32 at,
                      f32 names_right, u32& gone)
        {
            const f32 indent = indent_of(layout, at);
            bus_desc_t& bus = mixer.buses[index];
            bool changed = false;

            ImGui::PushID(static_cast<i32>(index));
            if (indent > 0.0f) { ImGui::Indent(indent); }
            ImGui::AlignTextToFramePadding();
            const bool open =
                ImGui::TreeNodeEx("##bus", ImGuiTreeNodeFlags_AllowOverlap | ImGuiTreeNodeFlags_FramePadding, "%s",
                                  bus.name.empty() ? "(no name)" : bus.name.c_str());
            const f32 button = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x;
            changed |= draw_volume(bus.volume, names_right, button);
            ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
            if (widgets::icon_button("##remove", "remove", "Remove")) { gone = index; }
            if (open)
            {
                std::string name;
                if (draw_name(bus.name, name))
                {
                    rename(mixer, index, name);
                    changed = true;
                }
                changed |= draw_bus_choice("Goes Into", bus.parent, layout, at);
                widgets::field_tooltip(tooltip_of("parent"));
                constexpr std::string_view SKIP[] = {"name", "parent", "volume"};
                changed |= panels::draw_fields(world, reflection::ref_of(bus), SKIP);
                ImGui::TreePop();
            }
            if (indent > 0.0f) { ImGui::Unindent(indent); }
            ImGui::PopID();
            return changed;
        }

        bool draw_mixer(world_t& world, audio_mixer_t& mixer)
        {
            std::vector<std::string> problems;
            const bus_layout_t layout = audio::make_layout(mixer, problems);

            const f32 names_right = names_right_of(layout);

            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted("Master");
            bool changed = draw_volume(mixer.volume, names_right, 0.0f);
            u32 gone = NONE;
            for (u32 b = 1; b < layout.buses.size(); b++)
            {
                changed |= draw_bus(world, mixer, layout.buses[b].from, layout, b, names_right, gone);
            }
            for (u32 i = 0; i < mixer.buses.size(); i++)
            {
                const auto& placed = layout.buses;
                if (std::ranges::find(placed, i, &bus_layout_t::entry_t::from) != placed.end()) { continue; }
                changed |= draw_bus(world, mixer, i, layout, NONE, names_right, gone);
            }
            if (gone != NONE)
            {
                remove(mixer, gone);
                changed = true;
            }

            ImGui::Spacing();
            if (ImGui::Button(icons::label("add", "Add Bus").c_str()))
            {
                add(mixer);
                changed = true;
            }
            changed |= draw_bus_choice("Default Bus", mixer.default_bus, layout, NONE);
            widgets::field_tooltip("Of sounds that name no bus, or one that is not here");
            changed |= draw_bus_choice("UI Sounds", mixer.ui_bus, layout, NONE);
            widgets::field_tooltip("Of the sounds of a UI's controls");

            ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::WARNING_TEXT));
            for (const std::string& problem : problems) { ImGui::TextWrapped("%s", problem.c_str()); }
            ImGui::PopStyleColor();
            return changed;
        }

        void draw_inspector(world_t& world, editor_context_t& ctx, asset_handle_t handle)
        {
            audio_mixer_t* mixer = data_edit::value_of(handle).as<audio_mixer_t>();
            if (!mixer) { return; }

            if (audio::detail::mixer() == handle)
            {
                ImGui::TextDisabled("Used by this project");
                widgets::field_tooltip("Changes are heard at once");
            }
            else
            {
                ImGui::BeginDisabled(ctx.mode != editor_mode_e::EDIT);
                if (ImGui::Button("Use in This Project"))
                {
                    project_settings::set_audio_mixer(ctx, asset_files::rel_of(assets::path_of(handle)));
                }
                ImGui::EndDisabled();
                widgets::field_tooltip("The sounds go into its buses; also in Project Settings");
            }
            ImGui::Separator();

            const history::target_t target = history::asset_target(get_type_id<data_asset_t>(), handle);
            history::watch(world, target);
            if (!draw_mixer(world, *mixer)) { return; }
            data_edit::store(handle);
            history::edited(world, target, "Edit Mixer");
        }
    } // namespace

    void init(editor_context_t&)
    {
        data_edit::add({
            .type_hash = reflection::type_hash<audio_mixer_t>(),
            .draw_inspector = &draw_inspector,
        });
    }
} // namespace tau::editor::mixer_edit
