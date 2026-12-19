#pragma once

#include "tau/defines.h"

#include <filesystem>
#include <string>
#include <vector>

namespace tau::editor::project_manager
{
    // wait screen while a project builds and cooks, `line` names the step, the log shows the work
    // the whole window, or a modal over the open project
    // returns true the frame Cancel is pressed, `cancelling` greys the button out afterwards
    bool draw_waiting(const char* activity, const std::string& line, bool cancelling, bool over_project);

    enum class answer_e
    {
        NONE,
        YES,
        NO,
        OTHER,
    };

    // a question in the same style, NONE until a button is pressed; other: a third button after the two (OTHER), the
    // question stays open after it
    answer_e draw_question(const char* activity, const std::string& question, const char* yes, const char* no,
                           bool over_project, const char* other = nullptr);
    // the modal the two above leave open over the project
    void close_gate_modal();

    // the engine folder this editor runs from, a checkout or an unpacked release: the one holding xmake/tau.lua, which
    // every game build includes; empty paths outside one
    struct engine_layout_t
    {
        std::filesystem::path root;
        // engine asset sources, every cook's -I
        std::filesystem::path assets;
        // the root shaders include tau/rhi/shader_shared.h from
        std::filesystem::path shader_include;
        std::filesystem::path templates;
    };
    const engine_layout_t& engine_layout();

    // a .tauproject file, or a folder holding exactly one
    bool resolve_project_arg(const std::string& arg, std::string& out);

    // the editor's own state, inside its engine folder, with a trailing separator
    std::string user_dir();

    struct recent_t
    {
        std::string file;
        // seconds since the epoch, 0 in lists from before it was kept
        i64 opened = 0;
    };
    // most recent first, at most 10
    const std::vector<recent_t>& recents();
    // first in the list, opened now
    void add_recent(const std::string& project_file);
    void remove_recent(const std::string& project_file);
} // namespace tau::editor::project_manager