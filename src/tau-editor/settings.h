#pragma once

// editor prefs in <engine>/user/editor_settings.json: keys, look, snaps, the scene view's options, the debug switches,
// and each project's graphics (Edit's: Play's revert at Stop)
namespace tau::editor::settings
{
    // the Settings command, before load
    void init();
    void load();
    void save();
    // before the window opens: the editor starts with the system's title bar
    bool system_title_bar();

    void draw();
} // namespace tau::editor::settings
