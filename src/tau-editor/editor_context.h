#pragma once

#include "tau-editor/selection.h"

#include <string>

namespace tau
{
    enum class editor_mode_e
    {
        EDIT,
        PLAY,
    };

    // the state every editor module shares; a module's own state lives in the module
    struct editor_context_t
    {
        // changes through the PLAY and STOP commands only
        editor_mode_e mode = editor_mode_e::EDIT;

        tau::editor::selection_t<u64> selection;

        std::string inspected_asset;
        // set through scene_io::set_path
        std::string scene_path;

        struct project_t
        {
            bool loaded = false;
            std::string file;
            std::string dir;
            std::string assets_dir;
            std::string cooked_dir;
        } project;
    };
} // namespace tau
