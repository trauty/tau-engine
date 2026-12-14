#pragma once

#include "imgui.h"

#include <string>
#include <string_view>

// key chords: names, parsing and presses; the bindings are the commands'
namespace tau::editor::keymap
{
    struct keys_t
    {
        ImGuiKeyChord primary = 0;
        ImGuiKeyChord secondary = 0;

        bool operator==(const keys_t&) const = default;
    };

    // false while a text field has the keyboard, a binding is being captured or a modal is open
    bool pressed(const keys_t& keys, bool repeat = false);
    void set_capturing(bool capturing);
    std::string chord_name(ImGuiKeyChord chord);
    ImGuiKeyChord parse_chord(std::string_view text);
} // namespace tau::editor::keymap
