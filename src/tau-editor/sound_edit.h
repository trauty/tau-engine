#pragma once

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// sounds in the editor: an asset played over its waveform, dropped in as a source, a source listened to in Edit from
// the editor's camera, the mute switch
namespace tau::editor::sound_edit
{
    void init(editor_context_t& ctx);
    // after the panels: what is heard only while its inspector shows it
    void update(world_t& world, editor_context_t& ctx);

    bool muted();
    void set_muted(bool muted);
} // namespace tau::editor::sound_edit
