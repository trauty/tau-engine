#pragma once

#include <filesystem>

namespace tau { struct editor_context_t; }

namespace tau::editor::project_open
{
    void init(editor_context_t& ctx);

    void request(const std::filesystem::path& project_file, editor_context_t& ctx);

    // no project open: picker or open in progress
    void draw_gate(editor_context_t& ctx);
    void draw_manager(editor_context_t& ctx);

    // cancels the open's cook, before engine shutdown
    void shutdown();
} // namespace tau::editor::project_open
