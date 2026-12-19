#include "tau-editor/project_manager.h"

#include "imgui/imgui.h"
#include "imgui_internal.h"
#include "tau-editor/launcher.h"
#include "tau-editor/panels/console.h"
#include "tau/os.h"

#include "json/json.hpp"
#include <SDL3/SDL_filesystem.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace tau::editor::project_manager
{
    namespace
    {
        std::vector<recent_t> g_recents;
        bool g_recents_loaded = false;

        constexpr size_t MAX_RECENTS = 10;

        std::string recents_file() { return user_dir() + "recent_projects.json"; }

        // entries are objects; a plain path is a list from before the time was kept
        void load_recents()
        {
            g_recents_loaded = true;
            g_recents.clear();

            const std::string file = recents_file();
            if (file.empty() || !fs::exists(file)) { return; }

            std::ifstream in(file);
            nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
            if (j.is_discarded() || !j.is_array()) { return; }

            for (const auto& e : j)
            {
                if (e.is_string()) { g_recents.push_back({e.get<std::string>(), 0}); }
                else if (e.is_object() && e.contains("file") && e["file"].is_string())
                {
                    const i64 opened =
                        e.contains("opened") && e["opened"].is_number_integer() ? e["opened"].get<i64>() : 0;
                    g_recents.push_back({e["file"].get<std::string>(), opened});
                }
            }
        }

        void save_recents()
        {
            const std::string file = recents_file();
            if (file.empty()) { return; }

            nlohmann::json j = nlohmann::json::array();
            for (const recent_t& r : g_recents)
            {
                j.push_back({
                    {"file",   r.file  },
                    {"opened", r.opened}
                });
            }

            os::write_file_atomic(file, j.dump(4));
        }
    } // namespace

    bool resolve_project_arg(const std::string& arg, std::string& out)
    {
        if (arg.empty()) { return false; }
        std::error_code ec;
        const fs::path p = arg;

        if (fs::is_regular_file(p, ec) && p.extension() == ".tauproject")
        {
            out = fs::absolute(p, ec).lexically_normal().string();
            return !ec;
        }
        if (fs::is_directory(p, ec))
        {
            fs::path found;
            i32 count = 0;
            for (auto it = fs::directory_iterator(p, ec); !ec && it != fs::directory_iterator(); it.increment(ec))
            {
                if (it->path().extension() == ".tauproject")
                {
                    found = it->path();
                    ++count;
                }
            }
            if (count == 1)
            {
                out = fs::absolute(found, ec).lexically_normal().string();
                return !ec;
            }
        }
        return false;
    }

    const std::vector<recent_t>& recents()
    {
        if (!g_recents_loaded) { load_recents(); }
        return g_recents;
    }

    void add_recent(const std::string& project_file)
    {
        if (!g_recents_loaded) { load_recents(); }

        std::error_code ec;
        const std::string abs = fs::absolute(project_file, ec).string();
        const std::string key = ec ? project_file : abs;

        std::erase_if(g_recents, [&](const recent_t& r) { return r.file == key; });
        const i64 now =
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
                .count();
        g_recents.insert(g_recents.begin(), {key, now});
        if (g_recents.size() > MAX_RECENTS) { g_recents.resize(MAX_RECENTS); }

        save_recents();
    }

    void remove_recent(const std::string& project_file)
    {
        if (!g_recents_loaded) { load_recents(); }
        if (std::erase_if(g_recents, [&](const recent_t& r) { return r.file == project_file; }) > 0) { save_recents(); }
    }

    const engine_layout_t& engine_layout()
    {
        static const engine_layout_t layout = []
        {
            const char* base = SDL_GetBasePath();
            if (!base) { return engine_layout_t{}; }

            std::string bp = base;
            while (bp.size() > 1 && (bp.back() == '/' || bp.back() == '\\')) { bp.pop_back(); }

            for (fs::path p(bp);; p = p.parent_path())
            {
                std::error_code ec;
                if (fs::is_regular_file(p / "xmake" / "tau.lua", ec))
                {
                    return engine_layout_t{p, p / "assets", p / "src", p / "template"};
                }
                if (!p.has_parent_path() || p.parent_path() == p) { break; }
            }
            return engine_layout_t{};
        }();
        return layout;
    }

    namespace
    {
        // one id for every step, so the modal stays up from one to the next
        constexpr const char* GATE_MODAL = "##project_gate";
        constexpr ImGuiWindowFlags GATE_FLAGS = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                                                ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
                                                ImGuiWindowFlags_NoTitleBar;

        bool begin_gate_window(const char* name, const char* activity, bool over_project)
        {
            const ImGuiViewport* vp = ImGui::GetMainViewport();
            bool open = false;
            if (over_project)
            {
                if (!ImGui::IsPopupOpen(GATE_MODAL)) { ImGui::OpenPopup(GATE_MODAL); }
                ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
                ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x * 0.6f, vp->WorkSize.y * 0.6f));
                open = ImGui::BeginPopupModal(GATE_MODAL, nullptr, GATE_FLAGS);
            }
            else
            {
                ImGui::SetNextWindowPos(vp->WorkPos);
                ImGui::SetNextWindowSize(vp->WorkSize);
                ImGui::SetNextWindowViewport(vp->ID);
                open = ImGui::Begin(name, nullptr, GATE_FLAGS);
            }
            if (!open) { return false; }

            launcher::header(activity);
            ImGui::Separator();
            ImGui::Spacing();
            return true;
        }

        void end_gate_window(bool over_project, bool open)
        {
            if (!over_project) { ImGui::End(); }
            else if (open) { ImGui::EndPopup(); }
        }
    } // namespace

    bool draw_waiting(const char* activity, const std::string& line, bool cancelling, bool over_project)
    {
        bool cancel = false;

        const bool open = begin_gate_window("Building", activity, over_project);
        if (open)
        {
            ImGui::TextUnformatted(line.c_str());
            ImGui::Spacing();

            const float button_width = 90.0f;
            const float bar_width = ImGui::GetContentRegionAvail().x - button_width - ImGui::GetStyle().ItemSpacing.x;
            ImGui::ProgressBar(-1.0f * (float)ImGui::GetTime(), ImVec2(bar_width, 0.0f),
                               cancelling ? "cancelling..." : nullptr);
            ImGui::SameLine();
            ImGui::BeginDisabled(cancelling);
            if (ImGui::Button("Cancel", ImVec2(button_width, 0.0f))) { cancel = true; }
            ImGui::EndDisabled();

            ImGui::Spacing();
            ImGui::Separator();

            panels::draw_log_view();
        }
        end_gate_window(over_project, open);

        return cancel;
    }

    answer_e draw_question(const char* activity, const std::string& question, const char* yes, const char* no,
                           bool over_project, const char* other)
    {
        answer_e answer = answer_e::NONE;

        const bool open = begin_gate_window("Question", activity, over_project);
        if (open)
        {
            ImGui::TextWrapped("%s", question.c_str());
            ImGui::Spacing();

            if (ImGui::Button(yes)) { answer = answer_e::YES; }
            ImGui::SameLine();
            if (ImGui::Button(no)) { answer = answer_e::NO; }
            if (other)
            {
                ImGui::SameLine();
                if (ImGui::Button(other)) { answer = answer_e::OTHER; }
            }

            ImGui::Spacing();
            ImGui::Separator();

            panels::draw_log_view();
        }
        end_gate_window(over_project, open);

        return answer;
    }

    void close_gate_modal()
    {
        const ImGuiID id = ImGui::GetID(GATE_MODAL);
        const ImGuiContext& g = *ImGui::GetCurrentContext();
        for (i32 level = 0; level < g.OpenPopupStack.Size; level++)
        {
            if (g.OpenPopupStack[level].PopupId == id)
            {
                ImGui::ClosePopupToLevel(level, true);
                return;
            }
        }
    }

    std::string user_dir()
    {
        namespace fs = std::filesystem;

        std::string root = engine_layout().root.string();
        if (root.empty())
        {
            const char* base = SDL_GetBasePath();
            root = base ? base : ".";
        }

        const fs::path dir = fs::path(root) / "user";
        std::error_code ec;
        fs::create_directories(dir, ec);
        return dir.generic_string() + "/";
    }
} // namespace tau::editor::project_manager