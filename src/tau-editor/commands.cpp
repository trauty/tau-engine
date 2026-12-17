#include "commands.h"

#include "imgui.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/history.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/scene_io.h"
#include "tau-editor/widgets.h"
#include "tau/vfs.h"

#include <array>
#include <filesystem>
#include <mutex>
#include <optional>
#include <vector>

namespace tau::editor::commands
{
    namespace
    {
        constexpr size_t COUNT = static_cast<size_t>(command_e::COUNT);

        std::array<command_t, COUNT> g_defs;
        std::array<keymap::keys_t, COUNT> g_keys;

        std::mutex g_queue_mutex;
        std::vector<request_t> g_queue;

        // waits on the unsaved prompt
        std::optional<request_t> g_parked;

        // scope bits of this frame
        u32 g_focus = 0;
        u32 g_hover = 0;

        const command_t& def_of(command_e command) { return g_defs[static_cast<size_t>(command)]; }

        u32 scope_bit(scope_e scope) { return 1u << static_cast<u32>(scope); }

        bool has_unsaved(discards_e discards)
        {
            switch (discards)
            {
            case discards_e::NOTHING: return false;
            case discards_e::SCENE: return history::is_dirty(history::OPEN_SCENE);
            case discards_e::EVERYTHING: return history::any_dirty();
            }
            return false;
        }

        void park(const request_t& request)
        {
            g_parked = request;
            g_parked->answer = answer_e::NONE;
        }

        // false when something stayed unsaved or waits on the Save As dialog
        bool save_unsaved(world_t& world, editor_context_t& ctx, const request_t& request, discards_e discards)
        {
            bool ok = discards != discards_e::EVERYTHING || history::save_assets();
            if (history::is_dirty(history::OPEN_SCENE))
            {
                if (ctx.scene_path.empty())
                {
                    // re-checked after the dialog: asks again for whatever is left
                    request_t then = request;
                    then.answer = answer_e::NONE;
                    scene_io::save_as(ctx, std::move(then));
                    return false;
                }
                ok = scene_io::save(world, ctx, ctx.scene_path) && ok;
            }

            if (!ok) { park(request); }
            return ok;
        }

        void run_one(world_t& world, editor_context_t& ctx, const request_t& request)
        {
            if (request.command >= command_e::COUNT || !enabled(ctx, request.command)) { return; }
            const command_t& def = def_of(request.command);
            if (!def.run) { return; }

            if (def.discards != discards_e::NOTHING)
            {
                if (request.answer == answer_e::NONE && has_unsaved(def.discards))
                {
                    park(request);
                    return;
                }

                // saved or discarded is the Edit world; the stage's edits stay an unsaved prefab
                if (ctx.mode != editor_mode_e::EDIT && enabled(ctx, command_e::STOP))
                {
                    def_of(command_e::STOP).run(world, ctx, {});
                }
                prefab_stage::close(world, ctx);
                if (request.answer == answer_e::SAVE && !save_unsaved(world, ctx, request, def.discards)) { return; }
            }

            def.run(world, ctx, request);
        }

        std::string doc_label(const editor_context_t& ctx, history::doc_t doc)
        {
            if (doc.kind == history::doc_kind_e::ASSET) { return history::asset_path(doc); }
            if (doc.kind == history::doc_kind_e::IMPORT) { return history::asset_path(doc) + " (import settings)"; }
            if (doc.kind == history::doc_kind_e::STAGE) { return history::asset_path(doc) + " (open prefab)"; }
            return ctx.scene_path.empty() ? "Untitled scene"
                                          : std::filesystem::path(ctx.scene_path).filename().string();
        }
    } // namespace

    void set(command_e command, const command_t& def)
    {
        if (command >= command_e::COUNT) { return; }
        g_defs[static_cast<size_t>(command)] = def;
        g_keys[static_cast<size_t>(command)] = def.keys;
    }

    const command_t& get(command_e command)
    {
        static const command_t NONE;
        return command < command_e::COUNT ? def_of(command) : NONE;
    }

    bool enabled(const editor_context_t& ctx, command_e command)
    {
        if (command >= command_e::COUNT) { return false; }
        const command_t& def = def_of(command);
        return def.run && (!def.enabled || def.enabled(ctx));
    }

    bool checked(const editor_context_t& ctx, command_e command, u32 value)
    {
        if (command >= command_e::COUNT) { return false; }
        const command_t& def = def_of(command);
        return def.checked && def.checked(ctx, value);
    }

    const keymap::keys_t& keys(command_e command)
    {
        static const keymap::keys_t NONE;
        return command < command_e::COUNT ? g_keys[static_cast<size_t>(command)] : NONE;
    }

    void bind(command_e command, const keymap::keys_t& keys)
    {
        if (command < command_e::COUNT) { g_keys[static_cast<size_t>(command)] = keys; }
    }

    void reset_keys()
    {
        for (size_t i = 0; i < COUNT; i++) { g_keys[i] = g_defs[i].keys; }
    }

    namespace
    {
        std::string shortcut(command_e command) { return keymap::chord_name(keys(command).primary); }
    } // namespace

    void push(request_t request)
    {
        const std::lock_guard lock(g_queue_mutex);
        g_queue.push_back(std::move(request));
    }

    void push(command_e command, std::string path, u64 guid)
    { push(request_t{.command = command, .path = std::move(path), .guid = guid}); }

    void run_pending(world_t& world, editor_context_t& ctx)
    {
        std::vector<request_t> batch;
        {
            const std::lock_guard lock(g_queue_mutex);
            batch.swap(g_queue);
        }
        for (const request_t& request : batch) { run_one(world, ctx, request); }
    }

    void set_focus(scope_e scope) { g_focus |= scope_bit(scope); }

    void set_hover(scope_e scope) { g_hover |= scope_bit(scope); }

    void poll_shortcuts(const editor_context_t& ctx)
    {
        // a focused panel's keys win over the hovered scene view's
        const u32 active = (g_focus != 0 ? g_focus : g_hover) | scope_bit(scope_e::ANY);
        g_focus = 0;
        g_hover = 0;

        for (size_t i = 0; i < COUNT; i++)
        {
            const command_e command = static_cast<command_e>(i);
            const command_t& def = g_defs[i];
            if (def.id[0] == '\0' || (active & scope_bit(def.scope)) == 0) { continue; }
            if (keymap::pressed(g_keys[i], def.repeat) && enabled(ctx, command)) { push(command); }
        }
    }

    void menu_item(const editor_context_t& ctx, const request_t& request, const char* label)
    {
        const command_t& def = get(request.command);
        const std::string keys = def.id[0] != '\0' ? shortcut(request.command) : "";
        if (ImGui::MenuItem(label ? label : def.label, keys.empty() ? nullptr : keys.c_str(),
                            checked(ctx, request.command, request.value), enabled(ctx, request.command)))
        {
            push(request);
        }
    }

    void menu_item(const editor_context_t& ctx, command_e command, const char* label)
    { menu_item(ctx, request_t{.command = command}, label); }

    bool button(const editor_context_t& ctx, command_e command, const char* label, bool small)
    {
        const char* text = label ? label : get(command).label;
        const bool on = checked(ctx, command);
        if (on) { widgets::push_button_colors(widgets::button_e::TOGGLED); }
        ImGui::BeginDisabled(!enabled(ctx, command));
        const bool clicked = small ? ImGui::SmallButton(text) : ImGui::Button(text);
        ImGui::EndDisabled();
        if (on) { widgets::pop_button_colors(); }

        if (clicked) { push(command); }
        return clicked;
    }

    bool icon_button(const editor_context_t& ctx, command_e command, const char* icon, widgets::button_e kind)
    {
        const command_t& def = get(command);
        const std::string keys = def.id[0] != '\0' ? shortcut(command) : "";
        const std::string tip = keys.empty() ? std::string(def.label) : std::string(def.label) + " (" + keys + ")";
        ImGui::PushID(static_cast<i32>(command));
        ImGui::BeginDisabled(!enabled(ctx, command));
        const bool clicked = widgets::icon_button("##command",
                                                  icon       ? icon
                                                  : def.icon ? def.icon
                                                             : "",
                                                  tip.c_str(), kind, checked(ctx, command));
        ImGui::EndDisabled();
        ImGui::PopID();
        if (clicked) { push(command); }
        return clicked;
    }

    void checkbox(const editor_context_t& ctx, command_e command, const char* label)
    {
        bool on = checked(ctx, command);
        ImGui::BeginDisabled(!enabled(ctx, command));
        if (widgets::checkbox(label ? label : get(command).label, &on)) { push(command); }
        ImGui::EndDisabled();
    }

    void tooltip(command_e command, const char* text)
    {
        if (!ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) { return; }
        const std::string keys = shortcut(command);
        if (keys.empty()) { ImGui::SetTooltip("%s", text); }
        else
        {
            ImGui::SetTooltip("%s (%s)", text, keys.c_str());
        }
    }

    bool waiting() { return g_parked.has_value(); }

    void draw_unsaved_prompt(const editor_context_t& ctx)
    {
        if (!g_parked) { return; }

        constexpr const char* POPUP = "Unsaved Changes";
        if (!ImGui::IsPopupOpen(POPUP)) { ImGui::OpenPopup(POPUP); }

        // imgui centres a modal only the first time
        ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
        constexpr ImGuiWindowFlags flags =
            ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings;
        if (!ImGui::BeginPopupModal(POPUP, nullptr, flags)) { return; }

        const discards_e discards = def_of(g_parked->command).discards;
        std::vector<std::string> scene;
        std::vector<std::string> project_assets;
        std::vector<std::string> engine_assets;
        for (const history::doc_t doc : history::dirty_docs())
        {
            if (doc.kind == history::doc_kind_e::SCENE) { scene.push_back(doc_label(ctx, doc)); }
            else if (doc.kind != history::doc_kind_e::FILES && discards == discards_e::EVERYTHING)
            {
                const std::string path = history::asset_path(doc);
                const std::optional<vfs::asset_path_parts_t> parts = vfs::split_asset_path(path);
                (parts && parts->ns == vfs::ENGINE_NS ? engine_assets : project_assets).push_back(doc_label(ctx, doc));
            }
        }

        auto group = [](const char* heading, const std::vector<std::string>& names, const char* note)
        {
            if (names.empty()) { return; }
            ImGui::SeparatorText(heading);
            if (note) { ImGui::TextDisabled("%s", note); }
            for (const std::string& name : names) { ImGui::BulletText("%s", name.c_str()); }
        };

        ImGui::TextUnformatted("Unsaved changes:");
        group("Scene", scene, nullptr);
        group("Project assets", project_assets, nullptr);
        group("Engine assets", engine_assets, "Saving writes into the engine's own assets folder.");
        if (ctx.mode != editor_mode_e::EDIT)
        {
            ImGui::Spacing();
            ImGui::TextDisabled("Play stops first: the scene is saved as it was before Play.");
        }
        ImGui::Spacing();

        // run at the next frame's start: the stage closes there, never mid UI frame
        answer_e answer = answer_e::NONE;
        bool close = false;
        if (ImGui::Button("Save")) { answer = answer_e::SAVE; }
        ImGui::SameLine();
        if (ImGui::Button("Don't Save")) { answer = answer_e::DISCARD; }
        ImGui::SameLine();
        if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) { close = true; }

        if (close || answer != answer_e::NONE)
        {
            if (answer != answer_e::NONE)
            {
                g_parked->answer = answer;
                push(std::move(*g_parked));
            }
            g_parked.reset();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
} // namespace tau::editor::commands
