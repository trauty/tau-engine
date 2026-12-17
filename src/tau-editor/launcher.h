#pragma once

#include <string>

// the editor's start with no project open, and File > Project Manager over one: recent projects, New Project, Open
// Project
namespace tau::editor::launcher
{
    // the whole window; true the frame a project is picked (out_project_file); p_open: over an open project, closed by
    // its button or Escape
    bool draw(std::string& out_project_file, bool* p_open);
    // a line under the recent projects: what the last open did, in the error colour when it failed
    void report_status(const std::string& message, bool failed = false);
    // the logo, the name and a line under it: the launcher's head and the build screens'
    void header(const char* line);
} // namespace tau::editor::launcher
