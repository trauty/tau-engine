#include "scene_io.h"

#include "tau-editor/asset_watch.h"
#include "tau-editor/commands.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/history.h"
#include "tau-editor/prefab_stage.h"
#include "tau/asset.h"
#include "tau/asset_sources.h"
#include "tau/assets/prefab.h"
#include "tau/assets/scene.h"
#include "tau/components/environment.h"
#include "tau/components/light.h"
#include "tau/entity.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/prefab_data.h"
#include "tau/scene_internal.h"
#include "tau/serialization.h"
#include "tau/window.h"
#include "tau/world.h"

#include <SDL3/SDL_dialog.h>
#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <json/json.hpp>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

namespace tau::editor::scene_io
{
    namespace
    {
        constexpr SDL_DialogFileFilter SCENE_FILTER = {"Tau Scene", "scene"};

        u64 g_path_changes = 0;

        void SDLCALL open_scene_callback(void*, const char* const* filelist, int)
        {
            if (filelist && filelist[0]) { commands::push(commands::command_e::LOAD_SCENE, filelist[0]); }
        }

        // once per dialog, null list on error, empty on cancel
        void SDLCALL save_scene_callback(void* then, const char* const* filelist, int)
        {
            const std::unique_ptr<commands::request_t> follow_up(static_cast<commands::request_t*>(then));
            if (!filelist || !filelist[0]) { return; }

            // typed without it: not an asset, never cooked
            std::string path = filelist[0];
            if (std::filesystem::path(path).extension() != ".scene") { path += ".scene"; }
            commands::push(commands::command_e::SAVE_SCENE_TO, path);
            if (follow_up) { commands::push(std::move(*follow_up)); }
        }

        const char* dialog_dir(const editor_context_t& ctx)
        { return ctx.project_dir.empty() ? nullptr : ctx.project_dir.c_str(); }

        void save_all(world_t& world, editor_context_t& ctx)
        {
            history::save_assets();

            if (prefab_stage::is_open())
            {
                prefab_stage::save(world);
                return;
            }
            if (!ctx.current_scene_path.empty()) { save(world, ctx, ctx.current_scene_path); }
            else if (history::is_dirty(history::OPEN_SCENE)) { commands::push(commands::command_e::SAVE_SCENE_AS); }
        }

        bool editing(const editor_context_t& ctx) { return ctx.project_loaded && ctx.cur_mode == editor_mode_e::EDIT; }

        // games compare scene::path with what they load: the asset path through the file's guid
        void name_active_scene(world_t& world, const std::string& file_path, asset_guid_t guid)
        {
            const std::string path = guid != 0 ? assets::location_of(guid) : std::string{};
            scene::detail::set_path(world, scene::active(world), path.empty() ? file_path : path);
        }
    } // namespace

    void init(editor_context_t&)
    {
        using commands::command_e;
        using commands::discards_e;

        commands::set(command_e::NEW_SCENE, {.id = "new_scene",
                                             .label = "New Scene",
                                             .discards = discards_e::SCENE,
                                             .enabled = &editing,
                                             .run = [](world_t& world, editor_context_t& ctx,
                                                       const commands::request_t&) { clear(world, ctx); }});
        commands::set(command_e::OPEN_SCENE, {.id = "open_scene",
                                              .label = "Open Scene...",
                                              .enabled = &editing,
                                              .run = [](world_t&, editor_context_t& ctx, const commands::request_t&)
                                              {
                                                  SDL_ShowOpenFileDialog(open_scene_callback, nullptr,
                                                                         window::get_window(), &SCENE_FILTER, 1,
                                                                         dialog_dir(ctx), false);
                                              }});
        commands::set(command_e::LOAD_SCENE,
                      {.label = "Open Scene",
                       .discards = discards_e::SCENE,
                       .enabled = &editing,
                       .run = [](world_t& world, editor_context_t& ctx, const commands::request_t& request)
                       { load(world, ctx, request.path); }});
        commands::set(command_e::SAVE, {.id = "save",
                                        .label = "Save",
                                        .keys = {ImGuiMod_Ctrl | ImGuiKey_S},
                                        .enabled = &editing,
                                        .run = [](world_t& world, editor_context_t& ctx, const commands::request_t&)
                                        { save_all(world, ctx); }});
        commands::set(command_e::SAVE_SCENE_AS,
                      {.id = "save_scene_as",
                       .label = "Save Scene As...",
                       .enabled = [](const editor_context_t& ctx) { return editing(ctx) && !prefab_stage::is_open(); },
                       .run = [](world_t&, editor_context_t& ctx, const commands::request_t&) { save_as(ctx); }});
        commands::set(command_e::SAVE_SCENE_TO,
                      {.label = "Save Scene",
                       .enabled = [](const editor_context_t& ctx) { return editing(ctx) && !prefab_stage::is_open(); },
                       .run = [](world_t& world, editor_context_t& ctx, const commands::request_t& request)
                       { save(world, ctx, request.path); }});
    }

    void save_as(const editor_context_t& ctx, std::optional<commands::request_t> then)
    {
        commands::request_t* follow_up = then ? new commands::request_t(std::move(*then)) : nullptr;
        SDL_ShowSaveFileDialog(save_scene_callback, follow_up, window::get_window(), &SCENE_FILTER, 1, dialog_dir(ctx));
    }

    void set_path(editor_context_t& ctx, const std::string& path)
    {
        g_path_changes++;
        ctx.current_scene_path = path;
        asset_watch::set_open_scene(path);
    }

    bool save(world_t& world, editor_context_t& ctx, const std::string& path)
    {
        nlohmann::json scene_json = serialization::serialize_scene(world);
        // new path = new asset, existing path keeps its guid
        scene_json["guid"] = assets::guid_text(asset_sources::guid_for_writing(path));

        if (!os::write_file_atomic(path, scene_json.dump(4))) { return false; }

        set_path(ctx, path);
        name_active_scene(world, path, assets::parse_guid(scene_json["guid"].get<std::string>()));
        history::mark_saved(history::OPEN_SCENE);
        TAU_LOG_INFO("EDITOR", "Scene saved to {}", path);

        // cooked .tauscene is runtime only, cooks in the background
        const std::filesystem::path source = path;
        asset_watch::cook_saved({&source, 1});
        return true;
    }

    bool load(world_t& world, editor_context_t& ctx, const std::string& path)
    {
        std::ifstream file(path);
        if (!file.is_open())
        {
            TAU_LOG_ERROR("EDITOR", "Failed to open scene file '{}'", path);
            return false;
        }

        nlohmann::json scene_json = nlohmann::json::parse(file, nullptr, false);
        if (scene_json.is_discarded())
        {
            TAU_LOG_ERROR("EDITOR", "Failed to parse scene file '{}'", path);
            return false;
        }
        if (!serialization::check_entities(scene_json, path)) { return false; }

        world.announce(content_e::LOAD);
        world.clear();
        serialization::deserialize_scene(world, scene_json);
        assets::collect();

        set_path(ctx, path);
        const nlohmann::json guid = scene_json.value("guid", nlohmann::json{});
        name_active_scene(world, path, guid.is_string() ? assets::parse_guid(guid.get<std::string>()) : 0);
        ctx.selection.clear();
        history::drop(history::OPEN_SCENE);

        TAU_LOG_INFO("EDITOR", "Scene loaded from {}", path);
        return true;
    }

    void clear(world_t& world, editor_context_t& ctx)
    {
        world.announce(content_e::LOAD);
        world.clear();
        assets::collect();
        add_defaults(world);

        set_path(ctx, {});
        ctx.selection.clear();
        history::drop(history::OPEN_SCENE);

        TAU_LOG_INFO("EDITOR", "New scene created");
    }

    void add_defaults(world_t& world)
    {
        entity::create(world, "Environment").add<environment_t>();

        const entity_ref_t dir_light = entity::create(world, "Directional Light");
        light_t& light = dir_light.add<light_t>();
        light.type = light_type_e::DIRECTIONAL;
        light.color = {1.0f, 0.95f, 0.88f};
        light.intensity = 100000.0f;

        dir_light.transform().local_rotation =
            angle_axis(radians(30.0f), {0.0f, 1.0f, 0.0f}) * angle_axis(radians(-50.0f), {1.0f, 0.0f, 0.0f});
    }

    u64 path_changes() { return g_path_changes; }

    void report_unknown_keys(const editor_context_t& ctx)
    {
        namespace fs = std::filesystem;
        if (ctx.project_assets_dir.empty()) { return; }

        std::vector<std::string_view> extensions;
        for (const u64 type_id : {get_type_id<scene_t>(), get_type_id<prefab_t>()})
        {
            if (const asset_type_t* type = assets::type_by_id(type_id))
            {
                extensions.insert(extensions.end(), type->source_extensions.begin(), type->source_extensions.end());
            }
        }

        const fs::path root = ctx.project_assets_dir;
        const prefab_data::lookup_t lookup = prefab_data::asset_lookup();
        std::map<std::tuple<std::string, std::string, std::string>, std::vector<std::string>> files_of;

        std::error_code ec;
        for (fs::recursive_directory_iterator it(root, ec), end; it != end; it.increment(ec))
        {
            const fs::directory_entry& entry = *it;
            const std::string ext = entry.path().extension().string();
            if (!entry.is_regular_file(ec) || std::find(extensions.begin(), extensions.end(), ext) == extensions.end())
            {
                continue;
            }

            std::ifstream file(entry.path());
            nlohmann::json json = nlohmann::json::parse(file, nullptr, false);
            if (json.is_discarded() || !serialization::check_entities(json, entry.path().generic_string()))
            {
                continue;
            }

            const scene_t scene = serialization::scene_from_json(prefab_data::expand(json, lookup));
            const std::string rel = entry.path().lexically_relative(root).generic_string();
            for (const serialization::unknown_key_t& key : serialization::unknown_keys(scene))
            {
                files_of[{key.component, key.field, key.enum_value}].push_back(rel);
            }
        }
        if (ec) { TAU_LOG_WARN("SCENE", "Stopped checking scenes in {}: {}", root.generic_string(), ec.message()); }

        for (const auto& [key, files] : files_of)
        {
            const auto& [component, field, enum_value] = key;
            std::string where = files.front();
            for (size_t i = 1; i < std::min<size_t>(files.size(), 3); i++) { where += ", " + files[i]; }
            if (files.size() > 3) { where += std::format(" and {} more", files.size() - 3); }

            if (field.empty())
            {
                TAU_LOG_WARN("SCENE", "Saved component '{}' matches no registered type ({}). Renamed or removed?",
                             component, where);
            }
            else if (!enum_value.empty())
            {
                TAU_LOG_WARN("SCENE",
                             "Saved value '{}' of '{}' on '{}' matches no enumerator ({}), it loads by its number",
                             enum_value, field, component, where);
            }
            else
            {
                TAU_LOG_WARN("SCENE",
                             "Saved field '{}' on '{}' matches no registered field ({}). Renamed? "
                             "stable_id{{\"{}\"}} on the new field loads the saved values",
                             field, component, where, field);
            }
        }

        data_edit::report_unknown(root);
    }
} // namespace tau::editor::scene_io
