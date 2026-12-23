#include "history.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/handles.h"
#include "tau/asset.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/serialization.h"
#include "tau/systems/guid.h"
#include "tau/world.h"

#include <algorithm>
#include <json/json.hpp>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

namespace tau::editor::history
{
    namespace
    {
        constexpr size_t MAX_STEPS = 256;

        struct editable_t
        {
            capture_fn_t capture = nullptr;
            apply_fn_t apply = nullptr;
            write_fn_t write = nullptr;
        };

        struct change_t
        {
            target_t target;
            std::vector<u8> before;
            std::vector<u8> after;
            u64 prev_state = 0;
        };

        struct step_t
        {
            std::string label;
            u64 serial = 0;
            std::vector<change_t> changes;
            selection_t<u64> selection_before;
            selection_t<u64> selection_after;
        };

        struct doc_entry_t
        {
            doc_t doc;
            u64 asset_type = 0;
            u64 current = 0;
            u64 saved = 0;
            // asset with steps stays loaded
            bool pinned = false;
        };

        struct pending_t
        {
            target_t target;
            std::vector<u8> state;
        };

        editor_context_t* g_ctx = nullptr;
        std::unordered_map<u64, editable_t> editables;
        editable_t import_editable;
        std::vector<doc_entry_t> docs;

        std::vector<step_t> steps;
        size_t cursor = 0;
        u64 next_serial = 1;

        doc_t g_entity_doc = OPEN_SCENE;
        std::optional<size_t> g_floor;

        std::optional<step_t> open;
        bool open_in_place = false;
        // begin / end inside a group add to its one step
        std::optional<std::string> group;
        std::vector<pending_t> pending;

        // undo / redo walk a step while file ops inside it drop docs: drops wait for the walk
        bool g_walking = false;
        std::vector<doc_t> g_walk_drops;

        bool editing() { return g_ctx && g_ctx->mode == editor_mode_e::EDIT; }

        doc_entry_t* find_doc(doc_t doc)
        {
            const auto it =
                std::find_if(docs.begin(), docs.end(), [doc](const doc_entry_t& e) { return e.doc == doc; });
            return it != docs.end() ? &*it : nullptr;
        }

        doc_entry_t& doc_entry(doc_t doc)
        {
            if (doc_entry_t* entry = find_doc(doc)) { return *entry; }
            return docs.emplace_back(doc_entry_t{.doc = doc});
        }

        asset_handle_t live_handle(u64 type_id, asset_guid_t guid)
        {
            const asset_handle_t handle = assets::find(guid);
            return handle.is_valid() && assets::type_of(handle) == type_id ? handle : asset_handle_t{};
        }

        void hold(doc_entry_t& entry)
        {
            if (entry.doc.kind != doc_kind_e::ASSET || entry.pinned) { return; }

            assets::pin(asset_handle_t{entry.doc.id});
            entry.pinned = true;
        }

        void let_go(doc_entry_t& entry)
        {
            if (!entry.pinned) { return; }

            assets::unpin(asset_handle_t{entry.doc.id});
            entry.pinned = false;
        }

        const editable_t* editable_of(doc_t doc, asset_handle_t& out_handle)
        {
            const doc_entry_t* entry = find_doc(doc);
            if (!entry) { return nullptr; }

            if (doc.kind == doc_kind_e::IMPORT)
            {
                out_handle = asset_handle_t{doc.id};
                return import_editable.capture ? &import_editable : nullptr;
            }

            const auto it = editables.find(entry->asset_type);
            if (it == editables.end()) { return nullptr; }

            out_handle = live_handle(entry->asset_type, doc.id);
            return out_handle.is_valid() ? &it->second : nullptr;
        }

        std::vector<u8> capture(world_t& world, target_t target)
        {
            switch (target.doc.kind)
            {
            case doc_kind_e::SCENE:
            case doc_kind_e::STAGE:
            {
                const ecs::entity_t entity = guid_system::find(world.registry, target.key);
                if (entity == ecs::NULL_ENTITY) { return {}; }
                return nlohmann::json::to_cbor(serialization::serialize_entity(world, entity));
            }
            case doc_kind_e::ASSET:
            case doc_kind_e::IMPORT:
            {
                asset_handle_t handle;
                const editable_t* editable = editable_of(target.doc, handle);
                return editable ? editable->capture(handle) : std::vector<u8>{};
            }
            case doc_kind_e::FILES: return asset_files::capture(target.key);
            }
            return {};
        }

        void apply(world_t& world, const std::vector<change_t>& changes, bool use_before)
        {
            std::vector<nlohmann::json> parsed;
            parsed.reserve(changes.size());
            std::vector<serialization::entity_state_t> states;

            for (const change_t& c : changes)
            {
                const std::vector<u8>& state = use_before ? c.before : c.after;

                switch (c.target.doc.kind)
                {
                case doc_kind_e::SCENE:
                case doc_kind_e::STAGE:
                    if (state.empty()) { states.push_back({c.target.key, nullptr}); }
                    else
                    {
                        parsed.push_back(nlohmann::json::from_cbor(state));
                        states.push_back({c.target.key, &parsed.back()});
                    }
                    break;
                case doc_kind_e::ASSET:
                case doc_kind_e::IMPORT:
                {
                    asset_handle_t handle;
                    const editable_t* editable = editable_of(c.target.doc, handle);
                    if (!editable || state.empty() || !editable->apply(handle, state))
                    {
                        TAU_LOG_WARN("HISTORY", "Could not put back an asset, it is no longer loaded");
                    }
                    break;
                }
                case doc_kind_e::FILES: asset_files::apply(world, c.target.key, state); break;
                }
            }

            if (!states.empty()) { serialization::apply_entities(world, states); }
        }

        void set_state(doc_t doc, u64 state)
        {
            doc_entry_t& entry = doc_entry(doc);
            entry.current = state;
            if (doc.kind == doc_kind_e::FILES) { entry.saved = state; }
        }

        bool contains(const step_t& step, target_t target)
        {
            return std::any_of(step.changes.begin(), step.changes.end(),
                               [target](const change_t& c) { return c.target == target; });
        }

        void commit(world_t& world)
        {
            step_t step = std::move(*open);
            open.reset();
            open_in_place = false;

            for (change_t& c : step.changes) { c.after = capture(world, c.target); }
            std::erase_if(step.changes, [](const change_t& c) { return c.before == c.after; });
            if (step.changes.empty()) { return; }

            step.serial = next_serial++;
            step.selection_after = g_ctx->selection;

            for (change_t& c : step.changes) { c.prev_state = doc_entry(c.target.doc).current; }
            for (change_t& c : step.changes)
            {
                set_state(c.target.doc, step.serial);
                hold(doc_entry(c.target.doc));
            }

            steps.resize(cursor);
            steps.push_back(std::move(step));
            if (steps.size() > MAX_STEPS)
            {
                steps.erase(steps.begin());
                if (g_floor && *g_floor > 0) { --*g_floor; }
            }
            cursor = steps.size();
        }

        bool input_this_frame()
        {
            const ImGuiIO& io = ImGui::GetIO();
            for (i32 button = 0; button < ImGuiMouseButton_COUNT; button++)
            {
                if (io.MouseClicked[button] || io.MouseReleased[button]) { return true; }
            }
            if (io.InputQueueCharacters.Size > 0) { return true; }

            for (i32 key = ImGuiKey_NamedKey_BEGIN; key < ImGuiKey_NamedKey_END; key++)
            {
                if (ImGui::IsKeyPressed(static_cast<ImGuiKey>(key), true)) { return true; }
            }
            return false;
        }

    } // namespace

    // Stop puts the world back, files change in Edit only
    bool records(target_t target)
    { return editing() || (g_ctx && (target.doc.kind == doc_kind_e::ASSET || target.doc.kind == doc_kind_e::IMPORT)); }

    target_t entity_target(u64 guid) { return {g_entity_doc, guid}; }

    void set_entity_doc(doc_t doc) { g_entity_doc = doc; }
    doc_t entity_doc() { return g_entity_doc; }

    void set_floor(bool enabled)
    {
        if (enabled) { g_floor = cursor; }
        else
        {
            g_floor.reset();
        }
    }

    size_t floor() { return g_floor.value_or(0); }

    u64 doc_state(doc_t doc)
    {
        const doc_entry_t* entry = find_doc(doc);
        return entry ? entry->current : 0;
    }

    void reg_editable(u64 type_id, capture_fn_t capture, apply_fn_t apply, write_fn_t write)
    { editables[type_id] = {capture, apply, write}; }

    doc_t asset_doc(const std::string& vfs_path) { return {doc_kind_e::ASSET, assets::guid_of(vfs_path)}; }

    void reg_import(capture_fn_t capture, apply_fn_t apply, write_fn_t write)
    { import_editable = {capture, apply, write}; }

    target_t import_target(asset_guid_t guid)
    {
        const doc_t doc = {doc_kind_e::IMPORT, guid};
        doc_entry(doc);
        return {doc, 0};
    }

    doc_t import_doc(const std::string& vfs_path) { return {doc_kind_e::IMPORT, assets::guid_of(vfs_path)}; }

    target_t asset_target(u64 type_id, asset_handle_t handle)
    {
        const doc_t doc = {doc_kind_e::ASSET, handle.guid};
        doc_entry(doc).asset_type = type_id;
        return {doc, 0};
    }

    void init(editor_context_t& ctx)
    {
        g_ctx = &ctx;
        events::on(events::event_e::PROJECT_OPENED, [](world_t&, editor_context_t&) { clear(); });

        events::on(events::event_e::PLAY_STARTING,
                   [](world_t& world, editor_context_t&)
                   {
                       if (open) { commit(world); }
                       pending.clear();
                   });

        // a handle drag blocks both
        using commands::command_e;
        commands::set(
            command_e::UNDO,
            {.id = "undo",
             .label = "Undo",
             .keys = {ImGuiMod_Ctrl | ImGuiKey_Z},
             .repeat = true,
             .enabled = [](const editor_context_t&) { return editing() && can_undo() && !handles::dragging(); },
             .run = [](world_t& world, editor_context_t& ctx, const commands::request_t&) { undo(world, ctx); }});
        commands::set(
            command_e::REDO,
            {
                .id = "redo",
                .label = "Redo",
                .keys = {ImGuiMod_Ctrl | ImGuiKey_Y, ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z},
                .repeat = true,
                .enabled = [](const editor_context_t&) { return editing() && can_redo() && !handles::dragging(); },
                .run = [](world_t& world, editor_context_t& ctx, const commands::request_t&) { redo(world, ctx); }
        });
    }

    void clear()
    {
        steps.clear();
        cursor = 0;
        g_entity_doc = OPEN_SCENE;
        g_floor.reset();
        for (doc_entry_t& entry : docs) { let_go(entry); }
        docs.clear();
        open.reset();
        open_in_place = false;
        group.reset();
        pending.clear();
    }

    void begin(world_t& world, std::string_view label, std::span<const target_t> targets)
    {
        if (!editing() && (targets.empty() || !std::all_of(targets.begin(), targets.end(), &records))) { return; }
        if (open && (!group || open_in_place)) { commit(world); }

        if (!open)
        {
            open = step_t{.label = group ? *group : std::string(label), .selection_before = g_ctx->selection};
            open_in_place = false;
        }

        for (const target_t& target : targets)
        {
            if (!contains(*open, target)) { open->changes.push_back({target, capture(world, target)}); }
        }
    }

    void end(world_t& world)
    {
        if (open && !open_in_place && !group) { commit(world); }
    }

    void begin_group(std::string_view label) { group = std::string(label); }

    void end_group(world_t& world)
    {
        group.reset();
        end(world);
    }

    void cancel(world_t& world)
    {
        if (!open) { return; }

        apply(world, open->changes, true);
        g_ctx->selection = open->selection_before;
        open.reset();
        open_in_place = false;
    }

    void watch(world_t& world, target_t target)
    {
        if (!records(target) || (open && contains(*open, target)) || !input_this_frame()) { return; }

        std::vector<u8> state = capture(world, target);
        const auto it =
            std::find_if(pending.begin(), pending.end(), [target](const pending_t& p) { return p.target == target; });
        if (it != pending.end()) { it->state = std::move(state); }
        else
        {
            pending.push_back({target, std::move(state)});
        }
    }

    void edited(world_t&, target_t target, std::string_view label)
    {
        if (!records(target) || (open && !open_in_place)) { return; }

        if (!open)
        {
            open = step_t{.label = std::string(label), .selection_before = g_ctx->selection};
            open_in_place = true;
        }
        if (contains(*open, target)) { return; }

        const auto it =
            std::find_if(pending.begin(), pending.end(), [target](const pending_t& p) { return p.target == target; });
        if (it == pending.end())
        {
            TAU_LOG_WARN("HISTORY", "'{}' changed without a watch before it, it cannot be undone", label);
            return;
        }

        open->changes.push_back({target, std::move(it->state)});
        pending.erase(it);
    }

    void update(world_t& world)
    {
        if (!g_ctx) { return; }

        const bool interacting = ImGui::IsAnyItemActive();
        if (open && open_in_place && !interacting) { commit(world); }
        if (!interacting) { pending.clear(); }
    }

    namespace
    {
        // saved even if the cook fails
        bool save_docs(std::span<const doc_t> to_save)
        {
            bool ok = true;
            std::vector<std::filesystem::path> sources;
            std::vector<std::filesystem::path> reimported;

            for (const doc_t doc : to_save)
            {
                asset_handle_t handle;
                const editable_t* editable = editable_of(doc, handle);
                std::filesystem::path source;
                if (!editable || !editable->write || !editable->write(handle, source))
                {
                    ok = false;
                    continue;
                }

                (doc.kind == doc_kind_e::IMPORT ? reimported : sources).push_back(source);
                mark_saved(doc);
            }

            asset_watch::cook_saved(sources);
            asset_watch::cook_edited(reimported);
            return ok;
        }
    } // namespace

    bool can_undo() { return cursor > floor(); }
    bool can_redo() { return cursor < steps.size(); }
    std::string_view undo_label()
    { return can_undo() ? std::string_view(steps[cursor - 1].label) : std::string_view{}; }
    std::string_view redo_label() { return can_redo() ? std::string_view(steps[cursor].label) : std::string_view{}; }

    namespace
    {
        void end_walk()
        {
            g_walking = false;
            for (const doc_t doc : std::exchange(g_walk_drops, {})) { drop(doc); }
        }
    } // namespace

    void undo(world_t& world, editor_context_t& ctx)
    {
        if (!editing() || open || !can_undo()) { return; }

        g_walking = true;
        const step_t& step = steps[--cursor];
        apply(world, step.changes, true);
        for (const change_t& c : step.changes) { set_state(c.target.doc, c.prev_state); }
        ctx.selection = step.selection_before;
        end_walk();
    }

    void redo(world_t& world, editor_context_t& ctx)
    {
        if (!editing() || open || !can_redo()) { return; }

        g_walking = true;
        const step_t& step = steps[cursor++];
        apply(world, step.changes, false);
        for (const change_t& c : step.changes) { set_state(c.target.doc, step.serial); }
        ctx.selection = step.selection_after;
        end_walk();
    }

    size_t step_count() { return steps.size(); }
    size_t applied_count() { return cursor; }
    std::string_view step_label(size_t index)
    {
        if (index >= steps.size()) { return {}; }
        return steps[index].label;
    }

    void go_to(world_t& world, editor_context_t& ctx, size_t applied)
    {
        // stops when a step refuses (for example mid drag)
        while (cursor > applied)
        {
            const size_t before = cursor;
            undo(world, ctx);
            if (cursor == before) { return; }
        }
        while (cursor < applied && cursor < steps.size())
        {
            const size_t before = cursor;
            redo(world, ctx);
            if (cursor == before) { return; }
        }
    }

    bool is_dirty(doc_t doc)
    {
        const doc_entry_t* entry = find_doc(doc);
        return entry && entry->current != entry->saved;
    }

    bool any_dirty()
    {
        return std::any_of(docs.begin(), docs.end(), [](const doc_entry_t& e) { return e.current != e.saved; });
    }

    std::vector<doc_t> dirty_docs()
    {
        std::vector<doc_t> out;
        for (const doc_entry_t& e : docs)
        {
            if (e.current != e.saved) { out.push_back(e.doc); }
        }
        return out;
    }

    std::string asset_path(doc_t doc)
    {
        const doc_entry_t* entry = find_doc(doc);
        if (!entry || doc.kind == doc_kind_e::SCENE || doc.kind == doc_kind_e::FILES) { return {}; }
        return assets::path_of(asset_handle_t{doc.id});
    }

    void mark_saved(doc_t doc)
    {
        doc_entry_t& entry = doc_entry(doc);
        entry.saved = entry.current;
    }

    void mark_unsaved(target_t target)
    {
        doc_entry_t& entry = doc_entry(target.doc);
        entry.saved = next_serial++;
        hold(entry);
    }

    bool save_asset(doc_t doc) { return save_docs({&doc, 1}); }

    bool save_assets()
    {
        std::vector<doc_t> dirty = dirty_docs();
        std::erase_if(dirty, [](doc_t doc) { return doc.kind != doc_kind_e::ASSET && doc.kind != doc_kind_e::IMPORT; });
        return save_docs(dirty);
    }

    bool revert_asset(doc_t doc)
    {
        const doc_entry_t* entry = find_doc(doc);
        asset_handle_t handle;
        if (!entry || !editable_of(doc, handle)) { return false; }

        asset_watch::flush();
        const std::string path = assets::path_of(handle);
        if (!assets::reload(handle))
        {
            TAU_LOG_ERROR("HISTORY", "Could not revert {}", path);
            return false;
        }

        drop(doc);
        TAU_LOG_INFO("HISTORY", "Reverted {}", path);
        return true;
    }

    void drop(doc_t doc)
    {
        if (g_walking)
        {
            g_walk_drops.push_back(doc);
            return;
        }

        size_t removed_before_cursor = 0;
        size_t removed_before_floor = 0;
        for (size_t i = 0; i < steps.size(); i++)
        {
            std::erase_if(steps[i].changes, [doc](const change_t& c) { return c.target.doc == doc; });
            if (steps[i].changes.empty() && i < cursor) { removed_before_cursor++; }
            if (steps[i].changes.empty() && g_floor && i < *g_floor) { removed_before_floor++; }
        }
        std::erase_if(steps, [](const step_t& s) { return s.changes.empty(); });
        cursor -= removed_before_cursor;
        if (g_floor) { *g_floor -= removed_before_floor; }

        if (open)
        {
            std::erase_if(open->changes, [doc](const change_t& c) { return c.target.doc == doc; });
        }
        std::erase_if(pending, [doc](const pending_t& p) { return p.target.doc == doc; });

        if (doc_entry_t* entry = find_doc(doc))
        {
            entry->current = entry->saved = next_serial++;
            let_go(*entry);
        }
    }

    std::vector<held_t> hold_unsaved_assets(world_t& world)
    {
        std::vector<held_t> held;
        for (const doc_t doc : dirty_docs())
        {
            if (doc.kind != doc_kind_e::ASSET) { continue; }

            const target_t target = {doc, 0};
            held.push_back({target, capture(world, target)});
        }
        return held;
    }

    void restore_unsaved_assets(world_t& world, const std::vector<held_t>& held)
    {
        for (const held_t& h : held)
        {
            // nothing took it back: no new version of what is being edited
            if (h.state.empty() || capture(world, h.target) == h.state) { continue; }

            apply(world,
                  {
                      change_t{.target = h.target, .after = h.state}
            },
                  false);
        }
    }
} // namespace tau::editor::history
