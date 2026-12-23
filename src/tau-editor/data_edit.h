#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/reflection.h"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// data assets: inspector (override per field for partial types), undo, save, New > Data
namespace tau::editor::data_edit
{
    void init(editor_context_t& ctx);

    // a data type with an editor of its own
    struct type_editor_t
    {
        u32 type_hash = 0;
        // double click in the Assets panel
        void (*open)(world_t& world, editor_context_t& ctx, const std::string& vfs) = nullptr;
        // the inspector's body in place of the type's fields
        void (*draw_inspector)(world_t& world, editor_context_t& ctx, asset_handle_t handle) = nullptr;
        // an edited value before it goes into the asset, to put right what an edit of single fields leaves
        void (*before_store)(void* value) = nullptr;
        // what is wrong with a value, shown above its fields
        std::vector<std::string> (*notes)(asset_handle_t handle, const void* value) = nullptr;
    };
    void add(const type_editor_t& editor);

    // a loaded asset's value to edit in place, then store(); the same one until the asset changes elsewhere (undo, a
    // reload), a frame that does not ask for it or its types go. Empty: not loaded, of no known type
    reflection::ref_t value_of(asset_handle_t handle);
    // the value into the asset; its undo step is the caller's (history::watch before and edited after, or begin / end)
    void store(asset_handle_t handle);

    // what New > Data makes
    struct new_t
    {
        // 0: nothing picked
        u32 type_hash = 0;
        // a copy of this asset; empty: every field at its default for a full type, none for a partial one
        std::string from;
    };
    // the New > Data submenu; a type offers the engine's assets of it under TEMPLATES too
    inline constexpr std::string_view TEMPLATES = "engine://assets/templates/";
    new_t new_menu(bool enabled);
    // New <Label>.data in dir; returns rel or empty
    std::string create(world_t& world, const std::string& dir, const new_t& what);

    // .data sources under root naming an unknown type or field, logged
    void report_unknown(const std::filesystem::path& root);
} // namespace tau::editor::data_edit
