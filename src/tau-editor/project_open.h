#pragma once

#include <filesystem>

namespace tau { struct editor_context_t; }

namespace tau::editor::project_open
{
    void init(editor_context_t& ctx);

    void request(const std::filesystem::path& project_file, editor_context_t& ctx);

    // a project builds, cooks or waits on the update question
    bool busy();
    // frame start, before anything holds the world: opening replaces it
    void update(editor_context_t& ctx);
    // the picker with no project open, else the steps as a modal over it
    void draw_gate(editor_context_t& ctx);
    void draw_manager(editor_context_t& ctx);

    // cancels the open's cook, before engine shutdown
    void shutdown();
} // namespace tau::editor::project_open
