#include "tau-editor/launcher.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/icons.h"
#include "tau-editor/logo.h"
#include "tau-editor/project_manager.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/engine.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/project.h"
#include "tau/window.h"

#include <SDL3/SDL_dialog.h>
#include <SDL3/SDL_error.h>
#include <SDL3/SDL_misc.h>
#include <SDL3/SDL_stdinc.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace tau::editor::launcher
{
    namespace
    {
        using theme::color_e;
        using theme::space_e;

        constexpr const char* NEW_PROJECT_POPUP = "New Project";

        std::string g_status;
        bool g_status_failed = false;

        // SDL may answer on its dialog thread (Windows)
        enum class dialog_e : u8
        {
            NONE,
            OPEN_PROJECT,
            LOCATION,
        };
        std::mutex g_dialog_mutex;
        dialog_e g_dialog_open = dialog_e::NONE;
        dialog_e g_dialog_done = dialog_e::NONE;
        std::string g_dialog_pick;

        // the New Project dialog
        bool g_new_requested = false;
        char g_name[128] = "";
        char g_location[1024] = "";
        std::string g_create_error;

        // which recent projects are on disk, looked up once a second
        std::vector<bool> g_exists;
        f64 g_exists_time = -1.0;

        void SDLCALL dialog_done(void* userdata, const char* const* files, int /*filter*/)
        {
            const std::scoped_lock lock(g_dialog_mutex);
            // null on an error, an empty list when cancelled
            g_dialog_pick = files && files[0] ? files[0] : "";
            g_dialog_done = static_cast<dialog_e>(reinterpret_cast<uintptr_t>(userdata));
            g_dialog_open = dialog_e::NONE;
        }

        void* dialog_tag(dialog_e kind) { return reinterpret_cast<void*>(static_cast<uintptr_t>(kind)); }

        bool dialog_open()
        {
            const std::scoped_lock lock(g_dialog_mutex);
            return g_dialog_open != dialog_e::NONE;
        }

        const char* user_home()
        {
            const char* home = SDL_getenv("HOME");
            if (!home || !*home) { home = SDL_getenv("USERPROFILE"); }
            return (home && *home) ? home : nullptr;
        }

        bool valid_name(const std::string& name)
        {
            if (name.empty()) { return false; }
            return std::all_of(name.begin(), name.end(),
                               [](char c) { return std::isalnum((unsigned char)c) || c == '_' || c == '-'; });
        }

        std::string instantiate_template(const std::string& name, const fs::path& out_dir, std::string& err)
        {
            const fs::path& tpl = project_manager::engine_layout().templates;
            std::error_code ec;
            if (tpl.empty() || !fs::exists(tpl / "${NAME}.tauproject", ec))
            {
                err = "Project template not found (the editor runs outside its engine folder)";
                return "";
            }

            if (fs::exists(out_dir) && !fs::is_empty(out_dir, ec))
            {
                err = "Target directory exists and is not empty: " + out_dir.string();
                return "";
            }

            fs::create_directories(out_dir, ec);
            fs::copy(tpl, out_dir, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
            if (ec)
            {
                err = "Failed to copy template: " + ec.message();
                return "";
            }

            // listed first: the writes below add and rename files in the folders walked
            std::vector<fs::path> files;
            for (auto it = fs::recursive_directory_iterator(out_dir, ec);
                 !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
            {
                if (it->is_regular_file(ec)) { files.push_back(it->path()); }
            }

            for (const fs::path& f : files)
            {
                std::ifstream in(f, std::ios::binary);
                std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                in.close();

                bool changed = false;
                const std::pair<std::string, std::string> tokens[] = {
                    {"${NAME}",           name                                    },
                    {"${ENGINE_VERSION}", tau::major_minor(tau::engine::version())},
                };
                for (const auto& [token, value] : tokens)
                {
                    std::string::size_type pos = 0;
                    while ((pos = content.find(token, pos)) != std::string::npos)
                    {
                        content.replace(pos, token.size(), value);
                        pos += value.size();
                        changed = true;
                    }
                }

                if (changed && !os::write_file_atomic(f, content))
                {
                    err = "Cannot write " + f.generic_string();
                    return "";
                }
            }

            const fs::path templated = out_dir / "${NAME}.tauproject";
            const fs::path final_proj = out_dir / (name + ".tauproject");
            if (fs::exists(templated)) { fs::rename(templated, final_proj, ec); }

            if (!fs::exists(final_proj))
            {
                err = "Template produced no .tauproject";
                return "";
            }

            return final_proj.string();
        }

        // beside the most recent project, else the home folder
        std::string default_location()
        {
            for (const project_manager::recent_t& recent : project_manager::recents())
            {
                const fs::path folder = fs::path(recent.file).parent_path().parent_path();
                std::error_code ec;
                if (!folder.empty() && fs::is_directory(folder, ec)) { return folder.string(); }
            }
            const char* home = user_home();
            return home ? home : "";
        }

        // the project's folder, the home folder as ~
        std::string display_folder(const std::string& file)
        {
            std::string folder = fs::path(file).parent_path().string();
#if !TAU_PLATFORM_WIN
            if (const char* home = user_home())
            {
                const std::string_view h = home;
                if (folder.starts_with(h) && (folder.size() == h.size() || folder[h.size()] == '/'))
                {
                    folder = "~" + folder.substr(h.size());
                }
            }
#endif
            return folder;
        }

        std::string opened_text(i64 opened)
        {
            if (opened <= 0) { return {}; }

            const i64 now =
                std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
                    .count();
            const i64 ago = std::max<i64>(0, now - opened);
            constexpr i64 DAY = 24 * 3600;
            if (ago < 60) { return "just now"; }
            if (ago < 3600) { return std::to_string(ago / 60) + " min ago"; }
            if (ago < DAY) { return std::to_string(ago / 3600) + " h ago"; }
            if (ago < 2 * DAY) { return "yesterday"; }
            if (ago < 30 * DAY) { return std::to_string(ago / DAY) + " days ago"; }

            const std::time_t time = static_cast<std::time_t>(opened);
            std::tm local = {};
#if TAU_PLATFORM_WIN
            localtime_s(&local, &time);
#else
            localtime_r(&time, &local);
#endif
            char text[16] = {};
            std::strftime(text, sizeof(text), "%Y-%m-%d", &local);
            return text;
        }

        // the file manager at the project's folder
        void show_in_folder(const std::string& file)
        {
            const std::string folder = fs::path(file).parent_path().generic_string();
            std::string url = folder.starts_with('/') ? "file://" : "file:///";
            constexpr char HEX[] = "0123456789ABCDEF";
            for (const unsigned char c : folder)
            {
                if (std::isalnum(c) || c == '/' || c == '-' || c == '_' || c == '.' || c == '~' || c == ':')
                {
                    url += static_cast<char>(c);
                }
                else
                {
                    url += '%';
                    url += HEX[c >> 4];
                    url += HEX[c & 15];
                }
            }
            if (!SDL_OpenURL(url.c_str())) { TAU_LOG_WARN("EDITOR", "Could not show {}: {}", folder, SDL_GetError()); }
        }

        void refresh_exists()
        {
            const std::vector<project_manager::recent_t>& recents = project_manager::recents();
            const f64 now = ImGui::GetTime();
            if (g_exists.size() == recents.size() && now - g_exists_time < 1.0) { return; }

            g_exists_time = now;
            g_exists.clear();
            for (const project_manager::recent_t& recent : recents)
            {
                std::error_code ec;
                g_exists.push_back(fs::is_regular_file(recent.file, ec));
            }
        }

        // a dialog's answer from SDL's thread
        void take_dialog_result(std::string& out_project_file, bool& open_now)
        {
            dialog_e done = dialog_e::NONE;
            std::string pick;
            {
                const std::scoped_lock lock(g_dialog_mutex);
                done = std::exchange(g_dialog_done, dialog_e::NONE);
                pick = std::move(g_dialog_pick);
                g_dialog_pick.clear();
            }
            if (done == dialog_e::NONE || pick.empty()) { return; }

            if (done == dialog_e::LOCATION)
            {
                std::snprintf(g_location, sizeof(g_location), "%s", pick.c_str());
                return;
            }

            std::string resolved;
            if (project_manager::resolve_project_arg(pick, resolved))
            {
                out_project_file = resolved;
                open_now = true;
            }
            else
            {
                report_status("Not a .tauproject file: " + pick, true);
            }
        }

        void open_project_dialog()
        {
            static const SDL_DialogFileFilter filters[] = {
                {"tau project", "tauproject"},
            };
            {
                const std::scoped_lock lock(g_dialog_mutex);
                g_dialog_open = dialog_e::OPEN_PROJECT;
            }
            const std::string location = default_location();
            SDL_ShowOpenFileDialog(dialog_done, dialog_tag(dialog_e::OPEN_PROJECT), window::handle(), filters, 1,
                                   location.empty() ? nullptr : location.c_str(), false);
        }

        void location_dialog()
        {
            {
                const std::scoped_lock lock(g_dialog_mutex);
                g_dialog_open = dialog_e::LOCATION;
            }
            SDL_ShowOpenFolderDialog(dialog_done, dialog_tag(dialog_e::LOCATION), window::handle(),
                                     g_location[0] ? g_location : nullptr, false);
        }

        // a button the width of the column, the icon before the text
        bool wide_button(const char* icon, const char* text, widgets::button_e kind)
        {
            widgets::push_button_colors(kind);
            const std::string label = icons::label(icon, text);
            const bool clicked = ImGui::Button(label.c_str(), {-FLT_MIN, std::round(ImGui::GetFrameHeight() * 1.25f)});
            widgets::pop_button_colors();
            return clicked;
        }

        void draw_sidebar(f32 width)
        {
            const f32 pad = theme::space(space_e::XL);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {pad, pad});
            // flattened: keyboard navigation goes to the buttons, no focus ring around the pane
            ImGui::BeginChild("##side", {width, 0.0f},
                              ImGuiChildFlags_AlwaysUseWindowPadding | ImGuiChildFlags_NavFlattened,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoBackground);
            ImGui::PopStyleVar();

            header((std::string("version ") + engine::version()).c_str());
            ImGui::Dummy({0.0f, theme::space(space_e::XXL)});

            if (wide_button("plus", "New Project", widgets::button_e::PRIMARY))
            {
                g_new_requested = true;
                g_create_error.clear();
                if (g_location[0] == '\0')
                {
                    std::snprintf(g_location, sizeof(g_location), "%s", default_location().c_str());
                }
            }
            ImGui::Dummy({0.0f, theme::space(space_e::XXS)});
            ImGui::BeginDisabled(dialog_open());
            if (wide_button("folder-open", "Open Project...", widgets::button_e::NORMAL)) { open_project_dialog(); }
            ImGui::EndDisabled();

            ImGui::EndChild();

            // the edge to the list
            const ImVec2 min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
            ImGui::GetWindowDrawList()->AddLine({max.x - 0.5f, min.y}, {max.x - 0.5f, max.y},
                                                theme::color(color_e::BORDER));
        }

        // a recent project: its name over its folder, when it was opened at the right, a remove cross under the mouse
        void draw_row(i32 index, const project_manager::recent_t& recent, bool exists, std::string& open,
                      std::string& remove)
        {
            ImGui::PushID(index);

            const f32 pad = theme::space(space_e::M);
            const f32 line = ImGui::GetTextLineHeight();
            const f32 height = std::round(pad * 2.0f + line * 2.0f + theme::space(space_e::XXS));
            const f32 width = ImGui::GetContentRegionAvail().x;
            const ImVec2 min = ImGui::GetCursorScreenPos();
            const ImVec2 max = {min.x + width, min.y + height};

            const bool clicked = ImGui::Selectable("##row", false, ImGuiSelectableFlags_None, {width, height});
            const bool hovered = ImGui::IsItemHovered();
            const bool focused = ImGui::IsItemFocused();

            const f32 button = ImGui::GetFrameHeight();
            const ImVec2 cross_min = {max.x - pad - button, std::round(min.y + (height - button) * 0.5f)};
            const ImVec2 cross_max = {cross_min.x + button, cross_min.y + button};
            const bool over_cross = hovered && ImGui::IsMouseHoveringRect(cross_min, cross_max);

            if (clicked)
            {
                if (over_cross) { remove = recent.file; }
                else if (exists) { open = recent.file; }
            }
            if (focused && ImGui::IsKeyPressed(ImGuiKey_Delete)) { remove = recent.file; }

            if (over_cross) { ImGui::SetTooltip("Remove from the list"); }
            else if (!exists && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
            {
                ImGui::SetTooltip("Not found: %s", recent.file.c_str());
            }

            if (ImGui::BeginPopupContextItem("##row_menu"))
            {
                if (ImGui::MenuItem("Open", nullptr, false, exists)) { open = recent.file; }
                if (ImGui::MenuItem("Show in Folder", nullptr, false, exists)) { show_in_folder(recent.file); }
                ImGui::Separator();
                if (ImGui::MenuItem("Remove from List")) { remove = recent.file; }
                ImGui::EndPopup();
            }

            ImDrawList* draw = ImGui::GetWindowDrawList();

            const f32 icon_box = line * 2.0f;
            icons::draw(draw, exists ? "folder-simple" : "warning",
                        {min.x + pad + icon_box * 0.5f, min.y + height * 0.5f}, std::round(icons::size() * 1.5f),
                        theme::color(exists ? color_e::TEXT_MUTED : color_e::WARNING_TEXT));

            const f32 text_x = min.x + pad + icon_box + theme::space(space_e::L);
            // the cross's room kept, so text does not move under the mouse
            const f32 right = cross_min.x - theme::space(space_e::S);
            const f32 name_y = std::round(min.y + pad);
            const f32 folder_y = std::round(name_y + line + theme::space(space_e::XXS));

            const std::string when = exists ? opened_text(recent.opened) : std::string("missing");
            const f32 when_w = ImGui::CalcTextSize(when.c_str()).x;
            if (!when.empty())
            {
                draw->AddText({right - when_w, name_y},
                              theme::color(exists ? color_e::TEXT_MUTED : color_e::WARNING_TEXT), when.c_str());
            }

            const std::string name = fs::path(recent.file).stem().string();
            const f32 name_right = right - (when.empty() ? 0.0f : when_w + theme::space(space_e::L));
            ImGui::PushFont(theme::heading_font(), 0.0f);
            ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(exists ? color_e::TEXT : color_e::TEXT_DISABLED));
            ImGui::RenderTextEllipsis(draw, {text_x, name_y}, {name_right, name_y + line}, name_right, name.c_str(),
                                      nullptr, nullptr);
            ImGui::PopStyleColor();
            ImGui::PopFont();

            const std::string folder = display_folder(recent.file);
            ImGui::PushStyleColor(ImGuiCol_Text,
                                  theme::color_vec(exists ? color_e::TEXT_MUTED : color_e::TEXT_DISABLED));
            ImGui::RenderTextEllipsis(draw, {text_x, folder_y}, {right, folder_y + line}, right, folder.c_str(),
                                      nullptr, nullptr);
            ImGui::PopStyleColor();

            if (hovered)
            {
                if (over_cross)
                {
                    draw->AddRectFilled(
                        cross_min, cross_max,
                        theme::color(color_e::HOVER, ImGui::IsMouseDown(ImGuiMouseButton_Left) ? 2.0f : 1.0f),
                        theme::radius(theme::radius_e::SMALL));
                }
                icons::draw(draw, "x", {cross_min.x + button * 0.5f, cross_min.y + button * 0.5f}, icons::size(),
                            theme::color(over_cross ? color_e::TEXT : color_e::TEXT_SECONDARY));
            }
            ImGui::PopID();
        }

        void draw_recents(std::string& out_project_file, bool& open_now, bool* p_open)
        {
            const f32 pad = theme::space(space_e::XL);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {pad, pad});
            ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::color_vec(color_e::SURFACE));
            ImGui::BeginChild("##recents", {0.0f, 0.0f},
                              ImGuiChildFlags_AlwaysUseWindowPadding | ImGuiChildFlags_NavFlattened,
                              ImGuiWindowFlags_NoScrollbar);
            ImGui::PopStyleColor();
            ImGui::PopStyleVar();

            ImGui::PushFont(theme::heading_font(), 0.0f);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted("Recent Projects");
            ImGui::PopFont();
            if (p_open)
            {
                ImGui::SameLine(ImGui::GetContentRegionMax().x - ImGui::GetFrameHeight());
                if (widgets::icon_button("##close", "x", "Close (Escape)")) { *p_open = false; }
            }
            ImGui::Dummy({0.0f, theme::space(space_e::XS)});

            refresh_exists();
            const std::vector<project_manager::recent_t>& recents = project_manager::recents();

            // the status line pinned under the list
            const f32 status_h =
                g_status.empty() ? 0.0f : ImGui::GetTextLineHeightWithSpacing() * 2.0f + theme::space(space_e::M);
            ImGui::BeginChild("##list", {0.0f, -status_h}, ImGuiChildFlags_NavFlattened, ImGuiWindowFlags_NoBackground);
            std::string open, remove;
            if (recents.empty())
            {
                const f32 avail = ImGui::GetContentRegionAvail().x;
                const char* lines[] = {"No recent projects", "Create a project or open a .tauproject file."};
                const color_e colors[] = {color_e::TEXT_SECONDARY, color_e::TEXT_MUTED};
                ImGui::Dummy({0.0f, theme::space(space_e::XXL)});
                for (i32 i = 0; i < 2; i++)
                {
                    const f32 w = ImGui::CalcTextSize(lines[i]).x;
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, std::round((avail - w) * 0.5f)));
                    ImGui::TextColored(theme::color_vec(colors[i]), "%s", lines[i]);
                }
            }
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                                {ImGui::GetStyle().ItemSpacing.x, theme::space(space_e::XXS)});
            for (i32 i = 0; i < static_cast<i32>(recents.size()); i++)
            {
                draw_row(i, recents[i], i < static_cast<i32>(g_exists.size()) && g_exists[i], open, remove);
            }
            ImGui::PopStyleVar();
            ImGui::EndChild();

            if (!g_status.empty())
            {
                ImGui::Dummy({0.0f, theme::space(space_e::XS)});
                const color_e ink = g_status_failed ? color_e::ERROR_TEXT : color_e::TEXT_SECONDARY;
                ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(ink));
                const std::string line = icons::label(g_status_failed ? "warning-circle" : "info", g_status);
                ImGui::TextWrapped("%s", line.c_str());
                ImGui::PopStyleColor();
            }

            ImGui::EndChild();

            if (!open.empty())
            {
                out_project_file = open;
                open_now = true;
            }
            if (!remove.empty())
            {
                project_manager::remove_recent(remove);
                g_exists_time = -1.0;
            }
        }

        void draw_new_project(std::string& out_project_file, bool& open_now)
        {
            if (std::exchange(g_new_requested, false)) { ImGui::OpenPopup(NEW_PROJECT_POPUP); }

            const ImGuiViewport* vp = ImGui::GetMainViewport();
            ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
            ImGui::SetNextWindowSize({std::round(ImGui::GetFontSize() * 34.0f), 0.0f});
            if (!ImGui::BeginPopupModal(NEW_PROJECT_POPUP, nullptr,
                                        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings))
            {
                return;
            }

            // Enter in a field creates too
            bool entered = false;
            const std::string name_id = widgets::label_column("Name");
            if (ImGui::IsWindowAppearing()) { ImGui::SetKeyboardFocusHere(); }
            entered |= ImGui::InputText(name_id.c_str(), g_name, sizeof(g_name), ImGuiInputTextFlags_EnterReturnsTrue);

            const std::string location_id = widgets::label_column("Location");
            const f32 browse = ImGui::GetFrameHeight();
            ImGui::SetNextItemWidth(
                std::max(1.0f, ImGui::GetContentRegionAvail().x - browse - ImGui::GetStyle().ItemInnerSpacing.x));
            entered |= ImGui::InputText(location_id.c_str(), g_location, sizeof(g_location),
                                        ImGuiInputTextFlags_EnterReturnsTrue);
            ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
            ImGui::BeginDisabled(dialog_open());
            if (widgets::icon_button("##browse", "folder-open", "Browse")) { location_dialog(); }
            ImGui::EndDisabled();

            const std::string name = g_name;
            const fs::path target = fs::path(g_location) / name;
            std::string problem;
            std::error_code ec;
            if (!name.empty() && !valid_name(name)) { problem = "Use letters, digits, _ and - in the name"; }
            else if (g_location[0] == '\0') { problem = "Pick a location"; }
            else if (!name.empty() && fs::exists(target, ec) && !fs::is_empty(target, ec))
            {
                problem = target.string() + " exists and is not empty";
            }
            const bool ready = !name.empty() && problem.empty();

            ImGui::Dummy({0.0f, theme::space(space_e::XS)});
            if (!problem.empty() || !g_create_error.empty())
            {
                ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(color_e::ERROR_TEXT));
                ImGui::TextWrapped("%s", (problem.empty() ? g_create_error : problem).c_str());
                ImGui::PopStyleColor();
            }
            else
            {
                ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(color_e::TEXT_MUTED));
                ImGui::TextWrapped("%s", name.empty() ? "Name the project: its folder is made at the location"
                                                      : ("Creates " + target.string()).c_str());
                ImGui::PopStyleColor();
            }
            ImGui::Dummy({0.0f, theme::space(space_e::S)});

            // the main action on the right, Cancel before it
            const ImGuiStyle& style = ImGui::GetStyle();
            const char* create_label = "Create & Open";
            const f32 create_w = ImGui::CalcTextSize(create_label).x + style.FramePadding.x * 4.0f;
            const f32 cancel_w = ImGui::CalcTextSize("Cancel").x + style.FramePadding.x * 4.0f;
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - create_w - cancel_w -
                                 style.ItemSpacing.x);
            bool close = false;
            widgets::push_button_colors(widgets::button_e::NORMAL);
            if (ImGui::Button("Cancel", {cancel_w, 0.0f})) { close = true; }
            widgets::pop_button_colors();
            ImGui::SameLine();
            ImGui::BeginDisabled(!ready);
            widgets::push_button_colors(widgets::button_e::PRIMARY);
            bool create = ImGui::Button(create_label, {create_w, 0.0f});
            widgets::pop_button_colors();
            ImGui::EndDisabled();

            if (ready && (entered || ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter)))
            {
                create = true;
            }
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) { close = true; }

            if (create)
            {
                std::string error;
                const std::string project = instantiate_template(name, target, error);
                if (project.empty()) { g_create_error = error; }
                else
                {
                    project_manager::add_recent(project);
                    out_project_file = project;
                    open_now = true;
                    close = true;
                }
            }
            if (close)
            {
                g_name[0] = '\0';
                g_create_error.clear();
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    } // namespace

    bool draw(std::string& out_project_file, bool* p_open)
    {
        bool open_now = false;
        take_dialog_result(out_project_file, open_now);

        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(vp->WorkSize);
        ImGui::SetNextWindowViewport(vp->ID);
        const ImGuiWindowFlags flags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                                       ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
                                       ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar |
                                       ImGuiWindowFlags_NoScrollWithMouse;
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0f, 0.0f});
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::color_vec(color_e::CANVAS));
        const bool visible = ImGui::Begin("Project Manager", nullptr, flags);
        ImGui::PopStyleColor();
        ImGui::PopStyleVar(2);
        if (!visible)
        {
            ImGui::End();
            return false;
        }

        draw_sidebar(std::round(ImGui::GetFontSize() * 16.0f));
        ImGui::SameLine(0.0f, 0.0f);
        draw_recents(out_project_file, open_now, p_open);
        draw_new_project(out_project_file, open_now);

        if (p_open && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel) &&
            ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && ImGui::IsKeyPressed(ImGuiKey_Escape))
        {
            *p_open = false;
        }

        ImGui::End();
        return open_now;
    }

    void report_status(const std::string& message, bool failed)
    {
        g_status = message;
        g_status_failed = failed;
    }

    void header(const char* line)
    {
        const f32 font = ImGui::GetFontSize();
        const f32 side = std::round(font * 3.0f);
        logo::image(side);
        ImGui::SameLine(0.0f, theme::space(space_e::L));

        // the two lines centred on the logo
        const f32 name_h = std::round(font * 1.6f);
        const f32 text_h = name_h + theme::space(space_e::XXS) + ImGui::GetTextLineHeight();
        const ImVec2 at = ImGui::GetCursorScreenPos();
        ImGui::SetCursorScreenPos({at.x, std::round(at.y + (side - text_h) * 0.5f)});
        ImGui::BeginGroup();
        ImGui::PushFont(theme::heading_font(), name_h);
        ImGui::TextUnformatted("tau");
        ImGui::PopFont();
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() - ImGui::GetStyle().ItemSpacing.y + theme::space(space_e::XXS));
        ImGui::TextColored(theme::color_vec(color_e::TEXT_MUTED), "%s", line);
        ImGui::EndGroup();
        // the row as tall as the logo
        ImGui::SetCursorScreenPos(
            {ImGui::GetCursorScreenPos().x,
             std::max(ImGui::GetCursorScreenPos().y, at.y + side + ImGui::GetStyle().ItemSpacing.y)});
    }
} // namespace tau::editor::launcher
