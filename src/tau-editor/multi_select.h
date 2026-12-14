#pragma once

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/selection.h"

#include <unordered_set>

// a panel's list on ImGui's multi-select: items by index, the selection by key
namespace tau::editor::multi_select
{
    // ImGui keeps the Shift range's source as an index: re-pointed at its item after the list or (by others) the
    // selection changed
    template <typename K>
    struct anchor_t
    {
        K key{};
        u64 seen_version = 0;
        bool list_changed = false;
        ImGuiID scope = 0;
    };

    // right before BeginMultiSelect, in its ID scope; index_of: -1 when not listed
    template <typename K, typename IndexOf>
    void restore(anchor_t<K>& anchor, const selection_t<K>& selection, IndexOf&& index_of)
    {
        anchor.scope = ImGui::GetCurrentWindow()->IDStack.back();
        const bool others = selection.version() != anchor.seen_version;
        if (!others && !anchor.list_changed) { return; }
        if (others) { anchor.key = selection.primary(); }
        anchor.list_changed = false;

        ImGuiMultiSelectState* state = ImGui::GetMultiSelectState(anchor.scope);
        if (!state) { return; }
        const i32 index = anchor.key == K{} ? -1 : index_of(anchor.key);
        state->RangeSrcItem = index >= 0 ? index : ImGuiSelectionUserData_Invalid;
        state->RangeSelected = index >= 0 ? (selection.contains(anchor.key) ? 1 : 0) : -1;
    }

    // right after EndMultiSelect and its apply
    template <typename K, typename KeyOf>
    void keep(anchor_t<K>& anchor, const selection_t<K>& selection, i32 count, KeyOf&& key_of)
    {
        anchor.seen_version = selection.version();
        const ImGuiMultiSelectState* state = ImGui::GetMultiSelectState(anchor.scope);
        const ImGuiSelectionUserData index = state ? state->RangeSrcItem : ImGuiSelectionUserData_Invalid;
        anchor.key = index >= 0 && index < count ? K(key_of(static_cast<i32>(index))) : K{};
    }

    // BeginMultiSelect's or EndMultiSelect's requests; the focused item leads if selected, else the primary before
    // stays; true when any came
    template <typename K, typename KeyOf>
    bool apply(const ImGuiMultiSelectIO* io, selection_t<K>& selection, i32 count, i32 focused, KeyOf&& key_of)
    {
        if (!io || io->Requests.Size == 0) { return false; }
        const K primary = selection.primary();
        for (const ImGuiSelectionRequest& r : io->Requests)
        {
            if (r.Type == ImGuiSelectionRequestType_SetAll)
            {
                selection.clear();
                if (r.Selected)
                {
                    for (i32 i = 0; i < count; i++) { selection.insert(key_of(i)); }
                }
            }
            else if (r.Type == ImGuiSelectionRequestType_SetRange)
            {
                const i64 first = std::max<i64>(r.RangeFirstItem, 0);
                const i64 last = std::min<i64>(r.RangeLastItem, static_cast<i64>(count) - 1);
                if (r.Selected)
                {
                    for (i64 i = first; i <= last; i++) { selection.insert(key_of(static_cast<i32>(i))); }
                }
                else if (last >= first)
                {
                    // one pass over the selection
                    std::unordered_set<K> gone;
                    for (i64 i = first; i <= last; i++) { gone.insert(key_of(static_cast<i32>(i))); }
                    selection.remove_if([&](const K& key) { return gone.contains(key); });
                }
            }
        }
        if (focused >= 0 && focused < count && selection.contains(key_of(focused))) { selection.add(key_of(focused)); }
        else if (selection.contains(primary)) { selection.add(primary); }
        return true;
    }
} // namespace tau::editor::multi_select
