#pragma once

#include "tau/os.h"

#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace tau::editor::asset_cook
{
    // the open project: what every cook but cook_project's goes into
    void set_project(const std::string& project_file);
    const std::string& project_file();

    // written even when part of the batch failed
    struct cook_report_t
    {
        // vfs paths, incl. engine passes cooked against the project's classes
        std::vector<std::string> reload;
        bool classes_changed = false;
    };

    bool cook_asset(const std::filesystem::path& source_file, std::string& out_err);

    // one process; also cooks what was built from the named files
    bool cook_assets(std::span<const std::filesystem::path> source_files, std::string& out_err,
                     cook_report_t* out_report = nullptr, tau::os::process_cancel_t* cancel = nullptr);

    // into the tree engine:// loads from
    bool cook_engine_assets(std::span<const std::filesystem::path> source_files, std::string& out_err,
                            cook_report_t* out_report = nullptr, tau::os::process_cancel_t* cancel = nullptr);

    // empty if unknown
    std::filesystem::path engine_assets_dir();

    // stale cooks, orphan sweep, guid map; runs on open, before the project is set
    bool cook_project(const std::string& project_file, std::string& out_err,
                      tau::os::process_cancel_t* cancel = nullptr, cook_report_t* out_report = nullptr);
} // namespace tau::editor::asset_cook
