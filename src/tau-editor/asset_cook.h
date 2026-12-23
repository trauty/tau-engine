#pragma once

#include "tau/asset.h"
#include "tau/os.h"

#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tau::editor::asset_cook
{
    // the open project: what every cook but cook_project's goes into
    void set_project(const std::string& project_file);
    const std::string& project_file();

    // a node (or an emitter) of a particle effect the compiler has something against
    struct graph_issue_t
    {
        std::string effect;
        u32 node = 0;
        std::string text;
        // the hash of the code it is about (particles/compile.h): with another one it no longer holds
        u64 code = 0;
    };

    // a particle effect as it is in the editor, what its file would hold: a cook makes its graphs' code of this
    struct unsaved_t
    {
        std::filesystem::path source;
        std::string text;
    };

    // written even when part of the batch failed
    struct cook_report_t
    {
        // false: the run came to an end before it
        bool written = false;
        // vfs paths, incl. engine passes cooked against the project's classes
        // a named run also lists the named sources and dependents it found current
        std::vector<std::string> reload;
        bool classes_changed = false;
        // the graphs' node library (nodes/library.h)
        bool nodes_changed = false;
        // the shader of the effects' steps of Pixel (particles/pixels.h)
        bool pixels_changed = false;
        // all there are in the tree that was cooked
        std::vector<graph_issue_t> graph_issues;
        // the guids the run recorded; merged by the caller on the main thread, never by the cook
        std::vector<std::pair<std::string, asset_guid_t>> locations;
    };

    // one process; also cooks what was built from the named files. None named: the effects' graphs alone
    bool cook_assets(std::span<const std::filesystem::path> source_files, std::string& out_err,
                     cook_report_t* out_report = nullptr, tau::os::process_cancel_t* cancel = nullptr,
                     std::span<const unsaved_t> unsaved = {});

    // into the tree engine:// loads from
    bool cook_engine_assets(std::span<const std::filesystem::path> source_files, std::string& out_err,
                            cook_report_t* out_report = nullptr, tau::os::process_cancel_t* cancel = nullptr,
                            std::span<const unsaved_t> unsaved = {});

    // stale cooks, orphan sweep, guid map; runs on open, before the project is set
    bool cook_project(const std::string& project_file, std::string& out_err,
                      tau::os::process_cancel_t* cancel = nullptr, cook_report_t* out_report = nullptr,
                      std::span<const unsaved_t> unsaved = {});
} // namespace tau::editor::asset_cook
