#pragma once

// editor prefs in <engine>/user/editor_settings.json
namespace tau::editor::settings
{
    // the Settings command, before load
    void init();
    void load();
    void save();

    void draw();
} // namespace tau::editor::settings
