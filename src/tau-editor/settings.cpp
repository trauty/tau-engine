#include "settings.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_camera.h"
#include "tau-editor/handles.h"
#include "tau-editor/project_manager.h"
#include "tau/log.h"
#include "tau/os.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <fstream>
#include <json/json.hpp>
#include <optional>
#include <string>
#include <utility>

namespace tau::editor::settings
{
    namespace
    {
        enum class theme_e : u8
        {
            DARK,
            LIGHT,
            CLASSIC,
            COUNT,
        };

        constexpr const char* THEME_IDS[] = {"dark", "light", "classic"};
        constexpr const char* THEME_NAMES[] = {"Dark", "Light", "Classic"};

        struct look_t
        {
            theme_e theme = theme_e::DARK;
            f32 ui_scale = 1.0f;
        };

        look_t look;

        using commands::command_e;
        using commands::scope_e;

        struct capture_t
        {
            command_e command;
            bool secondary = false;
        };

        std::optional<capture_t> capture;
        bool g_open = false;
        bool g_focus = false;

        constexpr size_t COMMAND_COUNT = static_cast<size_t>(command_e::COUNT);

        constexpr const char* SCOPE_NAMES[] = {"Everywhere", "Scene view and Hierarchy", "Assets"};

        bool bindable(command_e command) { return commands::get(command).id[0] != '\0'; }

        // keys of different panels never meet
        bool scopes_meet(scope_e a, scope_e b) { return a == b || a == scope_e::ANY || b == scope_e::ANY; }

        std::string settings_path() { return project_manager::user_dir() + "editor_settings.json"; }

        f64 tidy(f32 value) { return std::round(static_cast<f64>(value) * 1e6) / 1e6; }

        void apply_look()
        {
            // from the defaults: sizes scale once
            ImGuiStyle& style = ImGui::GetStyle();
            const f32 font_size = style.FontSizeBase;
            style = ImGuiStyle();
            style.FontSizeBase = font_size;
            switch (look.theme)
            {
            case theme_e::LIGHT: ImGui::StyleColorsLight(&style); break;
            case theme_e::CLASSIC: ImGui::StyleColorsClassic(&style); break;
            default: ImGui::StyleColorsDark(&style); break;
            }

            // keeps platform windows looking like the main one
            style.WindowRounding = 0.0f;
            style.Colors[ImGuiCol_WindowBg].w = 1.0f;
            style.ScaleAllSizes(look.ui_scale);
            style.FontScaleMain = look.ui_scale;
        }

        const char* clash(command_e command, ImGuiKeyChord chord)
        {
            const scope_e scope = commands::get(command).scope;
            for (size_t i = 0; i < COMMAND_COUNT; i++)
            {
                const auto other = static_cast<command_e>(i);
                if (other == command || !bindable(other) || !scopes_meet(scope, commands::get(other).scope))
                {
                    continue;
                }

                const keymap::keys_t& keys = commands::keys(other);
                if (keys.primary == chord || keys.secondary == chord) { return commands::get(other).label; }
            }
            return nullptr;
        }

        bool binding_button(command_e command, bool secondary)
        {
            const keymap::keys_t& keys = commands::keys(command);
            const ImGuiKeyChord chord = secondary ? keys.secondary : keys.primary;
            const bool capturing = capture && capture->command == command && capture->secondary == secondary;
            bool changed = false;

            ImGui::PushID(secondary ? 1 : 0);

            const char* other = chord != 0 ? clash(command, chord) : nullptr;
            if (other) { ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.6f, 0.2f, 1.0f)); }

            const std::string text = capturing ? "Press keys..." : chord != 0 ? keymap::chord_name(chord) : "-";
            if (ImGui::Button((text + "##bind").c_str(), ImVec2(-FLT_MIN, 0.0f)))
            {
                capture = capture_t{command, secondary};
            }

            if (other)
            {
                ImGui::PopStyleColor();
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Also bound to %s", other); }
            }

            if (ImGui::IsItemClicked(ImGuiMouseButton_Right))
            {
                commands::bind(command, {secondary ? keys.primary : 0, secondary ? 0 : keys.secondary});
                capture.reset();
                changed = true;
            }

            if (capturing)
            {
                for (i32 key = ImGuiKey_Keyboard_BEGIN; key < ImGuiKey_Keyboard_END; key++)
                {
                    if (ImGui::IsLRModKey(static_cast<ImGuiKey>(key)) ||
                        !ImGui::IsKeyPressed(static_cast<ImGuiKey>(key), false))
                    {
                        continue;
                    }

                    const ImGuiKeyChord pressed = key | ImGui::GetIO().KeyMods;
                    commands::bind(command, {secondary ? keys.primary : pressed, secondary ? pressed : keys.secondary});
                    capture.reset();
                    changed = true;
                    break;
                }
                if (capture && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !ImGui::IsItemHovered())
                {
                    capture.reset();
                }
            }

            ImGui::PopID();
            return changed;
        }

        bool draw_keymap()
        {
            bool changed = false;
            ImGui::TextDisabled("Click a shortcut and press the keys, right click clears it.");

            for (size_t scope = 0; scope < static_cast<size_t>(scope_e::COUNT); scope++)
            {
                ImGui::SeparatorText(SCOPE_NAMES[scope]);
                ImGui::PushID(static_cast<i32>(scope));

                constexpr ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV;
                if (ImGui::BeginTable("##keymap", 4, flags))
                {
                    ImGui::TableSetupColumn("Command", ImGuiTableColumnFlags_WidthStretch, 1.2f);
                    ImGui::TableSetupColumn("Shortcut", ImGuiTableColumnFlags_WidthStretch, 1.0f);
                    ImGui::TableSetupColumn("Alternative", ImGuiTableColumnFlags_WidthStretch, 1.0f);
                    ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed);
                    if (scope == 0) { ImGui::TableHeadersRow(); }

                    for (size_t i = 0; i < COMMAND_COUNT; i++)
                    {
                        const auto command = static_cast<command_e>(i);
                        const commands::command_t& def = commands::get(command);
                        if (!bindable(command) || static_cast<size_t>(def.scope) != scope) { continue; }

                        ImGui::TableNextRow();
                        ImGui::PushID(static_cast<i32>(i));

                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted(def.label);

                        ImGui::TableNextColumn();
                        changed |= binding_button(command, false);
                        ImGui::TableNextColumn();
                        changed |= binding_button(command, true);

                        ImGui::TableNextColumn();
                        ImGui::BeginDisabled(commands::keys(command) == def.keys);
                        if (ImGui::SmallButton("Reset"))
                        {
                            commands::bind(command, def.keys);
                            changed = true;
                        }
                        ImGui::EndDisabled();

                        ImGui::PopID();
                    }
                    ImGui::EndTable();
                }
                ImGui::PopID();
            }

            if (ImGui::Button("Reset All"))
            {
                commands::reset_keys();
                capture.reset();
                changed = true;
            }
            return changed;
        }

        bool draw_appearance()
        {
            bool changed = false;

            i32 theme = static_cast<i32>(look.theme);
            if (ImGui::Combo("Theme", &theme, THEME_NAMES, static_cast<i32>(theme_e::COUNT)))
            {
                look.theme = static_cast<theme_e>(theme);
                apply_look();
                changed = true;
            }

            if (ImGui::SliderFloat("UI Scale", &look.ui_scale, 0.75f, 2.0f, "%.2f")) { apply_look(); }
            changed |= ImGui::IsItemDeactivatedAfterEdit();

            return changed;
        }

        bool draw_editing()
        {
            bool changed = false;

            handles::snaps_t& snaps = handles::snaps();
            ImGui::SeparatorText("Snapping, while Ctrl is held");
            ImGui::DragFloat("Move", &snaps.move, 0.05f, 0.001f, 1000.0f, "%.3f");
            changed |= ImGui::IsItemDeactivatedAfterEdit();
            ImGui::DragFloat("Rotate", &snaps.rotate_deg, 0.5f, 0.1f, 180.0f, "%.1f deg");
            changed |= ImGui::IsItemDeactivatedAfterEdit();
            ImGui::DragFloat("Scale", &snaps.scale, 0.01f, 0.001f, 10.0f, "%.3f");
            changed |= ImGui::IsItemDeactivatedAfterEdit();

            return changed;
        }
    } // namespace

    void init()
    {
        commands::set(command_e::SETTINGS, {.id = "settings",
                                            .label = "Settings",
                                            .checked = [](const editor_context_t&, u32) { return g_open; },
                                            .run =
                                                [](world_t&, editor_context_t&, const commands::request_t&)
                                            {
                                                g_open = !g_open;
                                                g_focus = g_open;
                                            }});
    }

    void load()
    {
        commands::reset_keys();
        look = {};

        std::ifstream file(settings_path());
        const nlohmann::json data =
            file.is_open() ? nlohmann::json::parse(file, nullptr, false) : nlohmann::json::object();

        if (data.is_object())
        {
            // stores only diffs from defaults
            const nlohmann::json bindings = data.value("keymap", nlohmann::json::object());
            for (size_t i = 0; i < COMMAND_COUNT; i++)
            {
                const auto command = static_cast<command_e>(i);
                if (!bindable(command)) { continue; }
                const nlohmann::json entry = bindings.value(commands::get(command).id, nlohmann::json{});
                if (!entry.is_array()) { continue; }

                auto chord_at = [&](size_t index)
                {
                    return index < entry.size() && entry[index].is_string()
                               ? keymap::parse_chord(entry[index].get<std::string>())
                               : 0;
                };
                commands::bind(command, {chord_at(0), chord_at(1)});
            }

            const std::string theme = data.value("theme", std::string(THEME_IDS[0]));
            for (size_t i = 0; i < std::size(THEME_IDS); i++)
            {
                if (theme == THEME_IDS[i]) { look.theme = static_cast<theme_e>(i); }
            }
            look.ui_scale = std::clamp(data.value("ui_scale", 1.0f), 0.75f, 2.0f);

            const nlohmann::json snap = data.value("snap", nlohmann::json::object());
            handles::snaps_t& snaps = handles::snaps();
            snaps.move = snap.value("move", snaps.move);
            snaps.rotate_deg = snap.value("rotate_deg", snaps.rotate_deg);
            snaps.scale = snap.value("scale", snaps.scale);
            editor_camera::set_fly_speed(data.value("fly_speed", editor_camera::fly_speed()));
        }
        else
        {
            TAU_LOG_WARN("EDITOR", "{} is not valid JSON, using the default settings", settings_path());
        }

        apply_look();
    }

    void save()
    {
        const handles::snaps_t& snaps = handles::snaps();
        nlohmann::json bindings = nlohmann::json::object();
        for (size_t i = 0; i < COMMAND_COUNT; i++)
        {
            const auto command = static_cast<command_e>(i);
            const keymap::keys_t& keys = commands::keys(command);
            if (!bindable(command) || keys == commands::get(command).keys) { continue; }

            bindings[commands::get(command).id] = {keymap::chord_name(keys.primary),
                                                   keymap::chord_name(keys.secondary)};
        }

        nlohmann::json snap = {
            {"move",       tidy(snaps.move)      },
            {"rotate_deg", tidy(snaps.rotate_deg)},
            {"scale",      tidy(snaps.scale)     },
        };
        const nlohmann::json data = {
            {"keymap",    std::move(bindings)                       },
            {"theme",     THEME_IDS[static_cast<size_t>(look.theme)]},
            {"ui_scale",  tidy(look.ui_scale)                       },
            {"snap",      std::move(snap)                           },
            {"fly_speed", tidy(editor_camera::fly_speed())          },
        };

        os::write_file_atomic(settings_path(), data.dump(4) + '\n');
    }

    void draw()
    {
        bool changed = false;

        if (g_open)
        {
            ImGui::SetNextWindowSize(ImVec2(560.0f, 440.0f), ImGuiCond_FirstUseEver);
            if (std::exchange(g_focus, false)) { ImGui::SetNextWindowFocus(); }
            if (ImGui::Begin("Settings", &g_open))
            {
                if (ImGui::BeginTabBar("##settings_tabs"))
                {
                    if (ImGui::BeginTabItem("Keymap"))
                    {
                        changed |= draw_keymap();
                        ImGui::EndTabItem();
                    }
                    if (ImGui::BeginTabItem("Appearance"))
                    {
                        changed |= draw_appearance();
                        ImGui::EndTabItem();
                    }
                    if (ImGui::BeginTabItem("Editing"))
                    {
                        changed |= draw_editing();
                        ImGui::EndTabItem();
                    }
                    ImGui::EndTabBar();
                }
            }
            ImGui::End();
        }

        if (!g_open) { capture.reset(); }
        keymap::set_capturing(capture.has_value());

        if (changed) { save(); }
    }
} // namespace tau::editor::settings
