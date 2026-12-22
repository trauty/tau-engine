#pragma once

#include <string>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// settings stored in the open project's .tauproject
namespace tau::editor::project_settings
{
    void init();
    void draw(world_t& world, editor_context_t& ctx);

    // saved and in use at once; path: under the project's assets, or a guid
    void set_audio_mixer(const editor_context_t& ctx, const std::string& path);
} // namespace tau::editor::project_settings
