#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// undo/redo and unsaved state for everything the editor edits
namespace tau::editor::history
{
    enum class doc_kind_e : u8
    {
        SCENE,
        ASSET,
        // id 0, keys: asset_files entries (stable through moves)
        FILES,
        // id: the open prefab's guid, keys: entity guids
        STAGE,
        // id: a foreign sources guid, its .meta import settings; the asset need not be loaded
        IMPORT,
    };

    struct doc_t
    {
        doc_kind_e kind = doc_kind_e::SCENE;
        u64 id = 0;

        bool operator==(const doc_t&) const = default;
    };

    constexpr doc_t OPEN_SCENE = {doc_kind_e::SCENE, 0};
    constexpr doc_t PROJECT_FILES = {doc_kind_e::FILES, 0};

    struct target_t
    {
        doc_t doc;
        u64 key = 0;

        bool operator==(const target_t&) const = default;
    };

    target_t entity_target(u64 guid);
    void set_entity_doc(doc_t doc);
    doc_t entity_doc();

    void set_floor(bool enabled);
    size_t floor();

    u64 doc_state(doc_t doc);

    using capture_fn_t = std::vector<u8> (*)(asset_handle_t handle);
    using apply_fn_t = bool (*)(asset_handle_t handle, std::span<const u8> state);
    // writes the asset's source only, saving cooks every written source together
    using write_fn_t = bool (*)(asset_handle_t handle, std::filesystem::path& out_source);

    void reg_editable(u64 type_id, capture_fn_t capture, apply_fn_t apply, write_fn_t write);
    target_t asset_target(u64 type_id, asset_handle_t handle);
    doc_t asset_doc(const std::string& vfs_path);

    void reg_import(capture_fn_t capture, apply_fn_t apply, write_fn_t write);
    target_t import_target(asset_guid_t guid);
    doc_t import_doc(const std::string& vfs_path);

    void init(editor_context_t& ctx);
    void clear();

    void begin(world_t& world, std::string_view label, std::span<const target_t> targets);
    void end(world_t& world);
    void cancel(world_t& world);
    // the steps begun until end_group are one, under the group's label (several assets dropped at once)
    void begin_group(std::string_view label);
    void end_group(world_t& world);

    // Play records asset and import targets only
    bool records(target_t target);

    // in place widgets: watch before drawing, report changes
    // step stays open while an item is active
    void watch(world_t& world, target_t target);
    void edited(world_t& world, target_t target, std::string_view label);

    // after the panels: ends in place steps
    void update(world_t& world);

    bool can_undo();
    bool can_redo();
    std::string_view undo_label();
    std::string_view redo_label();
    void undo(world_t& world, editor_context_t& ctx);
    void redo(world_t& world, editor_context_t& ctx);

    size_t step_count();
    size_t applied_count();
    std::string_view step_label(size_t index);
    void go_to(world_t& world, editor_context_t& ctx, size_t applied);

    bool is_dirty(doc_t doc);
    bool any_dirty();
    std::vector<doc_t> dirty_docs();
    // asset, import and stage docs
    std::string asset_path(doc_t doc);
    void mark_saved(doc_t doc);
    // disk differs with no step saying so: dirty until saved
    void mark_unsaved(target_t target);
    // asset and import docs: sources first, then one cook per tree: project and engine
    bool save_assets();
    bool save_asset(doc_t doc);
    // back to what is on disk, its undo steps go
    bool revert_asset(doc_t doc);
    // closed scene / asset reloaded from disk: steps dropped, counts as saved
    void drop(doc_t doc);

    struct held_t
    {
        target_t target;
        std::vector<u8> state;
    };

    // unsaved asset edits, taken before a reload and put back after it
    std::vector<held_t> hold_unsaved_assets(world_t& world);
    void restore_unsaved_assets(world_t& world, const std::vector<held_t>& held);
} // namespace tau::editor::history
