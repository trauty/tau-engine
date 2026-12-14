#include "keymap.h"

#include "imgui_internal.h"
#include "tau/defines.h"

#include <utility>

namespace tau::editor::keymap
{
    namespace
    {
        bool g_capturing = false;

        bool chord_pressed(ImGuiKeyChord chord, bool repeat)
        {
            if (chord == 0) { return false; }
            return ImGui::IsKeyChordPressed(chord, repeat ? ImGuiInputFlags_Repeat : ImGuiInputFlags_None,
                                            ImGuiKeyOwner_Any);
        }
    } // namespace

    bool pressed(const keys_t& keys, bool repeat)
    {
        if (g_capturing || ImGui::GetIO().WantTextInput || ImGui::GetTopMostAndVisiblePopupModal()) { return false; }
        return chord_pressed(keys.primary, repeat) || chord_pressed(keys.secondary, repeat);
    }

    std::string chord_name(ImGuiKeyChord chord) { return chord != 0 ? ImGui::GetKeyChordName(chord) : ""; }

    void set_capturing(bool capturing) { g_capturing = capturing; }

    ImGuiKeyChord parse_chord(std::string_view text)
    {
        constexpr std::pair<std::string_view, ImGuiKeyChord> MODS[] = {
            {"Ctrl+",  ImGuiMod_Ctrl },
            {"Shift+", ImGuiMod_Shift},
            {"Alt+",   ImGuiMod_Alt  },
            {"Super+", ImGuiMod_Super},
        };

        ImGuiKeyChord chord = 0;
        for (const auto& [prefix, mod] : MODS)
        {
            if (text.starts_with(prefix))
            {
                chord |= mod;
                text.remove_prefix(prefix.size());
            }
        }

        for (i32 key = ImGuiKey_NamedKey_BEGIN; key < ImGuiKey_NamedKey_END; key++)
        {
            if (text == ImGui::GetKeyName(static_cast<ImGuiKey>(key))) { return chord | key; }
        }
        return 0;
    }
} // namespace tau::editor::keymap
