#include "settings.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_camera.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/effect_preview.h"
#include "tau-editor/events.h"
#include "tau-editor/handles.h"
#include "tau-editor/profiler.h"
#include "tau-editor/project_manager.h"
#include "tau-editor/scene_view.h"
#include "tau-editor/sound_edit.h"
#include "tau-editor/theme.h"
#include "tau-editor/watch.h"
#include "tau-editor/widgets.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/reflection.h"
#include "tau/render/frame.h"
#include "tau/render/settings.h"
#include "tau/window.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <json/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tau::editor::settings
{
    namespace
    {
        struct look_t
        {
            f32 ui_scale = 1.0f;
            // the window manager's decorations instead of the editor's title bar
            bool system_title_bar = false;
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

        // each project's graphics (renderer::settings::save_user()) by its .tauproject path
        nlohmann::json g_graphics = nlohmann::json::object();
        // each project's watched fields (watch.h) by its .tauproject path
        nlohmann::json g_watches = nlohmann::json::object();
        // the open one's key, empty: none
        std::string g_project;
        // its graphics wait for the types: a project switch builds them in game_code::start, after PROJECT_OPENED
        bool g_load_pending = false;
        // Play's graphics are the game's: the editor's come back at Stop, only theirs are saved
        bool g_playing = false;
        std::string g_edit_graphics;

        constexpr size_t COMMAND_COUNT = static_cast<size_t>(command_e::COUNT);

        constexpr const char* SCOPE_NAMES[] = {"Everywhere", "Scene view and Hierarchy", "Assets", "UI Document",
                                               "Node graphs"};

        bool bindable(command_e command) { return commands::get(command).id[0] != '\0'; }

        // keys of different panels never meet
        bool scopes_meet(scope_e a, scope_e b) { return a == b || a == scope_e::ANY || b == scope_e::ANY; }

        std::string settings_path() { return project_manager::user_dir() + "editor_settings.json"; }

        nlohmann::json read_settings()
        {
            std::ifstream file(settings_path());
            return file.is_open() ? nlohmann::json::parse(file, nullptr, false) : nlohmann::json::object();
        }

        bool read_system_title_bar(const nlohmann::json& data)
        {
            const auto it = data.find("system_title_bar");
            return it != data.end() && it->is_boolean() && it->get<bool>();
        }

        f64 tidy(f32 value) { return std::round(static_cast<f64>(value) * 1e6) / 1e6; }

        std::string project_key(const std::string& file)
        {
            std::error_code ec;
            const std::filesystem::path path = std::filesystem::weakly_canonical(file, ec);
            return (ec ? std::filesystem::path(file) : path).generic_string();
        }

        nlohmann::json parse_object(const std::string& text)
        {
            nlohmann::json json = nlohmann::json::parse(text, nullptr, false);
            return json.is_object() ? json : nlohmann::json::object();
        }

        void load_graphics()
        {
            const auto at = g_graphics.find(g_project);
            const bool stored = !g_project.empty() && at != g_graphics.end() && at->is_object();
            renderer::settings::load_user(stored ? at->dump() : "{}");
        }

        nlohmann::json save_scene_view()
        {
            const scene_view::options_t& options = scene_view::options();
            nlohmann::json gizmos = nlohmann::json::array();
            for (u32 i = 0; i < static_cast<u32>(scene_view::gizmo_e::COUNT); i++)
            {
                const auto gizmo = static_cast<scene_view::gizmo_e>(i);
                if (scene_view::shows(gizmo)) { gizmos.push_back(scene_view::gizmo_id(gizmo)); }
            }
            return {
                {"debug_view",      renderer::frame::debug_view_info(options.debug_view).key},
                {"post_processing", options.post_processing                                 },
                {"stats",           options.stats                                           },
                {"gizmos",          std::move(gizmos)                                       },
                {"scene_gizmos",    scene_view::gizmo_level_id(options.scene_gizmos)        },
                {"game_gizmos",     scene_view::gizmo_level_id(options.game_gizmos)         },
                {"follow_play",     options.follow_play                                     },
            };
        }

        void load_scene_view(const nlohmann::json& data)
        {
            scene_view::options_t options;
            if (data.is_object())
            {
                const std::string key = data.value("debug_view", std::string{});
                options.debug_view = renderer::frame::find_debug_view(key).value_or(options.debug_view);
                options.post_processing = data.value("post_processing", options.post_processing);
                options.stats = data.value("stats", options.stats);
                options.follow_play = data.value("follow_play", options.follow_play);
                const nlohmann::json gizmos = data.value("gizmos", nlohmann::json::array());
                for (u32 i = 0; i < static_cast<u32>(scene_view::gizmo_e::COUNT); i++)
                {
                    const char* id = scene_view::gizmo_id(static_cast<scene_view::gizmo_e>(i));
                    if (std::ranges::find(gizmos, nlohmann::json(id)) != gizmos.end()) { options.gizmos |= 1u << i; }
                }
                for (u32 i = 0; i < static_cast<u32>(scene_view::gizmo_level_e::COUNT); i++)
                {
                    const auto level = static_cast<scene_view::gizmo_level_e>(i);
                    const std::string id = scene_view::gizmo_level_id(level);
                    if (data.value("scene_gizmos", std::string()) == id) { options.scene_gizmos = level; }
                    if (data.value("game_gizmos", std::string()) == id) { options.game_gizmos = level; }
                }
            }
            scene_view::set_options(options);
        }

        nlohmann::json save_profiler()
        {
            const profiler::options_t& options = profiler::options();
            return {
                {"open",   options.open                                                       },
                {"span_s", options.span_s                                                     },
                {"gpu",    options.gpu_mode == profiler::gpu_mode_e::FLAT ? "by_cost" : "tree"},
                {"filter", options.filter                                                     },
            };
        }

        void load_profiler(const nlohmann::json& data)
        {
            profiler::options_t options;
            if (data.is_object())
            {
                options.open = data.value("open", options.open);
                options.span_s = data.value("span_s", options.span_s);
                options.gpu_mode = data.value("gpu", std::string{}) == "by_cost" ? profiler::gpu_mode_e::FLAT
                                                                                 : profiler::gpu_mode_e::TREE;
                options.filter = data.value("filter", options.filter);
            }
            profiler::set_options(options);
        }

        nlohmann::json save_effect_preview()
        {
            const effect_preview::options_t& options = effect_preview::options();
            return {
                {"shown",  options.shown                          },
                {"width",  tidy(options.size.x)                   },
                {"height", tidy(options.size.y)                   },
                {"light",  effect_preview::light_id(options.light)},
            };
        }

        void load_effect_preview(const nlohmann::json& data)
        {
            effect_preview::options_t options;
            if (data.is_object())
            {
                options.shown = data.value("shown", options.shown);
                options.size = {data.value("width", options.size.x), data.value("height", options.size.y)};
                const std::string light = data.value("light", std::string());
                for (u32 i = 0; i < static_cast<u32>(effect_preview::light_e::COUNT); i++)
                {
                    const auto l = static_cast<effect_preview::light_e>(i);
                    if (light == effect_preview::light_id(l)) { options.light = l; }
                }
            }
            effect_preview::set_options(options);
        }

        nlohmann::json save_watch()
        {
            const watch::options_t& options = watch::options();
            return {
                {"open",           options.open          },
                {"span_s",         options.span_s        },
                {"hold_unfocused", options.hold_unfocused},
            };
        }

        void load_watch(const nlohmann::json& data)
        {
            watch::options_t options;
            if (data.is_object())
            {
                options.open = data.value("open", options.open);
                options.span_s = data.value("span_s", options.span_s);
                options.hold_unfocused = data.value("hold_unfocused", options.hold_unfocused);
            }
            watch::set_options(options);
        }

        nlohmann::json save_targets()
        {
            nlohmann::json out = nlohmann::json::array();
            for (const watch::target_t& target : watch::targets())
            {
                out.push_back({
                    {"entity",    target.entity   },
                    {"component", target.component},
                    {"path",      target.path     },
                });
            }
            return out;
        }

        void load_targets()
        {
            std::vector<watch::target_t> targets;
            const auto at = g_watches.find(g_project);
            if (!g_project.empty() && at != g_watches.end() && at->is_array())
            {
                for (const nlohmann::json& entry : *at)
                {
                    if (!entry.is_object()) { continue; }
                    watch::target_t target;
                    target.entity = entry.value("entity", u64{0});
                    target.component = entry.value("component", std::string{});
                    target.path = entry.value("path", std::vector<std::string>{});
                    if (target.entity != 0 && !target.component.empty() && !target.path.empty())
                    {
                        targets.push_back(std::move(target));
                    }
                }
            }
            watch::set_targets(targets);
        }

        void apply_look() { theme::set_ui_scale(look.ui_scale); }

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
            if (other) { ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::WARNING_TEXT)); }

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

            if (ImGui::SliderFloat(widgets::label_column("UI Scale").c_str(), &look.ui_scale, 0.75f, 2.0f, "%.2f"))
            {
                apply_look();
            }
            changed |= ImGui::IsItemDeactivatedAfterEdit();

            if (widgets::checkbox(widgets::label_column("System title bar").c_str(), &look.system_title_bar))
            {
                window::set_custom_title_bar(!look.system_title_bar);
                changed = true;
            }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("The window manager's title bar and borders instead of the editor's own");
            }

            return changed;
        }

        bool draw_editing()
        {
            bool changed = false;
            scene_view::options_t view = scene_view::options();
            if (widgets::checkbox(widgets::label_column("Play shows the game").c_str(), &view.follow_play))
            {
                scene_view::set_options(view);
                changed = true;
            }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Play brings the game tab to the front, Stop the tab from before");
            }

            ImGui::SeparatorText("Snapping, while Ctrl is held");
            changed |= handles::edit_snaps();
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

        events::on(events::event_e::PROJECT_OPENED,
                   [](world_t&, editor_context_t& ctx)
                   {
                       g_playing = false;
                       g_project = project_key(ctx.project.file);
                       g_load_pending = true;
                       load_targets();
                   });
        events::on(events::event_e::PLAY_STARTING,
                   [](world_t&, editor_context_t&)
                   {
                       g_edit_graphics = renderer::settings::save_user();
                       if (!g_project.empty()) { g_graphics[g_project] = parse_object(g_edit_graphics); }
                       g_playing = true;
                   });
        events::on(events::event_e::PLAY_STOPPED,
                   [](world_t&, editor_context_t&)
                   {
                       g_playing = false;
                       renderer::settings::load_user(g_edit_graphics);
                   });
    }

    void load()
    {
        commands::reset_keys();
        look = {};

        const nlohmann::json data = read_settings();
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

            look.ui_scale = std::clamp(data.value("ui_scale", 1.0f), 0.75f, 2.0f);
            look.system_title_bar = read_system_title_bar(data);
            window::set_custom_title_bar(!look.system_title_bar);

            const nlohmann::json snap = data.value("snap", nlohmann::json::object());
            handles::snaps_t& snaps = handles::snaps();
            snaps.move = snap.value("move", snaps.move);
            snaps.rotate_deg = snap.value("rotate_deg", snaps.rotate_deg);
            snaps.scale = snap.value("scale", snaps.scale);
            editor_camera::set_fly_speed(data.value("fly_speed", editor_camera::fly_speed()));

            const nlohmann::json graphics = data.value("graphics", nlohmann::json::object());
            g_graphics = graphics.is_object() ? graphics : nlohmann::json::object();
            const nlohmann::json debug = data.value("debug", nlohmann::json::object());
            renderer::settings::load_debug(debug.is_object() ? debug.dump() : "{}");
            sound_edit::set_muted(data.value("muted", false));
            load_scene_view(data.value("scene_view", nlohmann::json::object()));
            load_profiler(data.value("profiler", nlohmann::json::object()));
            load_effect_preview(data.value("effect_preview", nlohmann::json::object()));
            load_watch(data.value("watch", nlohmann::json::object()));
            const nlohmann::json watches = data.value("watches", nlohmann::json::object());
            g_watches = watches.is_object() ? watches : nlohmann::json::object();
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
        if (!g_project.empty() && !g_playing && !g_load_pending)
        {
            g_graphics[g_project] = parse_object(renderer::settings::save_user());
        }
        if (!g_project.empty())
        {
            nlohmann::json targets = save_targets();
            if (targets.empty()) { g_watches.erase(g_project); }
            else
            {
                g_watches[g_project] = std::move(targets);
            }
        }

        const nlohmann::json data = {
            {"keymap",           std::move(bindings)                           },
            {"ui_scale",         tidy(look.ui_scale)                           },
            {"system_title_bar", look.system_title_bar                         },
            {"snap",             std::move(snap)                               },
            {"fly_speed",        tidy(editor_camera::fly_speed())              },
            {"muted",            sound_edit::muted()                           },
            {"scene_view",       save_scene_view()                             },
            {"profiler",         save_profiler()                               },
            {"effect_preview",   save_effect_preview()                         },
            {"watch",            save_watch()                                  },
            {"watches",          g_watches                                     },
            {"debug",            parse_object(renderer::settings::save_debug())},
            {"graphics",         g_graphics                                    },
        };

        os::write_file_atomic(settings_path(), data.dump(4) + '\n');
    }

    bool system_title_bar()
    {
        const nlohmann::json data = read_settings();
        return data.is_object() && read_system_title_bar(data);
    }

    void draw()
    {
        if (g_load_pending && reflection::type_of<renderer::graphics_settings_t>())
        {
            g_load_pending = false;
            load_graphics();
        }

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
