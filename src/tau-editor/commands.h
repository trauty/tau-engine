#pragma once

#include "tau-editor/keymap.h"
#include "tau/defines.h"

#include <string>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

namespace tau::editor::widgets { enum class button_e : u8; }

// every editor action: menus, buttons, shortcuts and code push requests, the next frame's start runs them
namespace tau::editor::commands
{
    enum class command_e : u8
    {
        PLAY,
        STOP,
        NEW_SCENE,
        // the file dialog, LOAD_SCENE with its answer (asks then)
        OPEN_SCENE,
        LOAD_SCENE,
        // assets, then the open prefab or scene
        SAVE,
        // the file dialog, SAVE_SCENE_TO with its answer
        SAVE_SCENE_AS,
        SAVE_SCENE_TO,
        // path, guid: the entity to select inside it
        OPEN_PREFAB,
        CLOSE_PREFAB,
        OPEN_PROJECT,
        PROJECT_MANAGER,
        QUIT,
        MINIMIZE_WINDOW,
        // maximised or restored
        MAXIMIZE_WINDOW,
        RECOMPILE,
        CANCEL_BUILD,
        REPLAY_ON_RELOAD,
        MUTE_SOUND,

        UNDO,
        REDO,

        // the selection; guid: the parent, the entity or the instance root instead
        CREATE_ENTITY,
        DUPLICATE_ENTITIES,
        RENAME_ENTITY,
        DELETE_ENTITIES,
        FRAME_SELECTION,
        DESELECT,
        // guid: the entity selected and revealed in the hierarchy
        SELECT_ENTITY,
        REVERT_PREFAB,
        APPLY_PREFAB,
        UNPACK_PREFAB,

        SELECT_TOOL,
        MOVE_TOOL,
        ROTATE_TOOL,
        SCALE_TOOL,
        // handle axes: local or world
        HANDLE_SPACE,

        // the asset browser's selection; path: the asset instead
        RENAME_ASSET,
        DUPLICATE_ASSETS,
        DELETE_ASSETS,
        // the primary: a folder entered, a model's parts shown, else its editor; path: the asset instead
        OPEN_ASSET,
        PARENT_FOLDER,

        // the UI document's selected element
        DUPLICATE_ELEMENT,
        DELETE_ELEMENT,
        RENAME_ELEMENT,
        CUT_ELEMENT,
        COPY_ELEMENT,
        PASTE_ELEMENT,
        SELECT_PARENT_ELEMENT,
        // the whole document while none is selected
        FRAME_ELEMENT,

        // a graph's selected nodes, steps and links
        ADD_NODE,
        DELETE_NODES,
        DUPLICATE_NODES,
        CUT_NODES,
        COPY_NODES,
        PASTE_NODES,
        SELECT_ALL_NODES,
        DESELECT_NODES,
        RENAME_NODE,
        // all while none is selected
        FRAME_NODES,
        ARRANGE_NODES,
        // a frame around them
        GROUP_NODES,
        UNGROUP_NODES,
        // the open effect playing in a corner of its graph
        EFFECT_PREVIEW,

        // value: the debug view
        DEBUG_VIEW,
        // value: scene_view::gizmo_e
        GIZMO,
        // value: scene_view::gizmo_level_e, for the tab in front
        GIZMO_LEVEL,
        POST_PROCESSING,
        STATS,

        SETTINGS,
        PROJECT_SETTINGS,
        GRAPHICS_SETTINGS,
        RENDER_DEBUG,
        PROFILER,
        WATCH,
        THEME,
        FREEZE_CULLING,
        CAPTURE_GPU_FRAME,
        COUNT,
    };

    // where a command's keys work: ANY everywhere, the others while their panel has focus (the scene view also
    // while hovered, unless another scope has focus)
    enum class scope_e : u8
    {
        ANY,
        SCENE,
        ASSETS,
        UI_DOCUMENT,
        NODE_GRAPH,
        COUNT,
    };

    // unsaved work a command throws away, asked about first
    enum class discards_e : u8
    {
        NOTHING,
        SCENE,
        EVERYTHING,
    };

    // the unsaved prompt's answer
    enum class answer_e : u8
    {
        NONE,
        SAVE,
        DISCARD,
    };

    struct request_t
    {
        command_e command = command_e::COUNT;
        std::string path;
        u64 guid = 0;
        u32 value = 0;
        answer_e answer = answer_e::NONE;
    };

    struct command_t
    {
        // the binding's key in the editor settings; empty: no keys (it needs a path or value)
        const char* id = "";
        const char* label = "";
        // an icon's name (icons.h): drawn by icon_button
        const char* icon = nullptr;
        keymap::keys_t keys;
        scope_e scope = scope_e::ANY;
        // fires again while held
        bool repeat = false;
        discards_e discards = discards_e::NOTHING;

        bool (*enabled)(const editor_context_t& ctx) = nullptr;
        // a toggle's state, ticked in menus
        bool (*checked)(const editor_context_t& ctx, u32 value) = nullptr;
        void (*run)(world_t& world, editor_context_t& ctx, const request_t& request) = nullptr;
    };

    // binds its keys as the default
    void set(command_e command, const command_t& def);
    const command_t& get(command_e command);
    bool enabled(const editor_context_t& ctx, command_e command);
    bool checked(const editor_context_t& ctx, command_e command, u32 value = 0);

    const keymap::keys_t& keys(command_e command);
    void bind(command_e command, const keymap::keys_t& keys);
    void reset_keys();
    // the primary chord's name, empty without one

    // any thread, file dialogs answer from theirs
    void push(request_t request);
    void push(command_e command, std::string path = {}, u64 guid = 0);

    // start of the frame
    void run_pending(world_t& world, editor_context_t& ctx);

    // this frame, while drawing: the panel owning the scope has focus, or (the scene view) the mouse
    void set_focus(scope_e scope);
    void set_hover(scope_e scope);
    // after the panels: pushes the commands whose keys were pressed in an active scope
    void poll_shortcuts(const editor_context_t& ctx);

    // label, shortcut, tick and enabled state from the command, push on click
    void menu_item(const editor_context_t& ctx, const request_t& request, const char* label = nullptr);
    void menu_item(const editor_context_t& ctx, command_e command, const char* label = nullptr);
    // a ticked toggle draws pressed
    bool button(const editor_context_t& ctx, command_e command, const char* label = nullptr, bool small = false);
    // the command's icon (or icon) alone, its label and shortcut the tooltip; a ticked toggle draws on
    bool icon_button(const editor_context_t& ctx, command_e command, const char* icon = nullptr,
                     widgets::button_e kind = {});
    void checkbox(const editor_context_t& ctx, command_e command, const char* label = nullptr);
    // the hovered item's tooltip, with the shortcut
    void tooltip(command_e command, const char* text);

    // modal for a command waiting on unsaved changes, after the panels
    void draw_unsaved_prompt(const editor_context_t& ctx);
    // a command waits on that prompt
    bool waiting();
} // namespace tau::editor::commands
