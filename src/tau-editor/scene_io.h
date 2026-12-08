#pragma once

#include "tau-editor/commands.h"
#include "tau/defines.h"

#include <optional>
#include <string>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

namespace tau::editor::scene_io
{
    void init(editor_context_t& ctx);

    bool save(world_t& world, editor_context_t& ctx, const std::string& path);
    // the file dialog, then SAVE_SCENE_TO; then pushed after it unless cancelled
    void save_as(const editor_context_t& ctx, std::optional<commands::request_t> then = std::nullopt);
    bool load(world_t& world, editor_context_t& ctx, const std::string& path);
    void clear(world_t& world, editor_context_t& ctx);

    void add_defaults(world_t& world);

    void set_path(editor_context_t& ctx, const std::string& path);
    // set_path calls so far: an untitled scene is still the same one while this holds
    u64_t path_changes();

    void report_unknown_keys(const world_t& world, const editor_context_t& ctx);
} // namespace tau::editor::scene_io
