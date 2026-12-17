#include "import_edit.h"

#include "imgui.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/history.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/widgets.h"
#include "tau/asset.h"
#include "tau/asset_sources.h"
#include "tau/assets/clip.h"
#include "tau/assets/import_settings.h"
#include "tau/assets/material.h"
#include "tau/assets/model.h"
#include "tau/log.h"
#include "tau/project.h"
#include "tau/reflection_json.h"

#include <algorithm>
#include <filesystem>
#include <vector>

namespace tau::editor::import_edit
{
    namespace
    {
        // a model's sub-asset as last read, its stem for the panel
        struct part_name_t
        {
            u64 type_id = 0;
            std::string name;
            std::string stem;
        };

        // no path: a rename or move must not send the save to the old one
        struct entry_t
        {
            asset_guid_t guid = 0;
            nlohmann::json layer = nlohmann::json::object();
            // the panel's value (the defaults, then the layer) and its base: kept while neither changes outside the
            // panel, empty: resolved again
            reflection::value_t base;
            reflection::value_t value;
            std::vector<part_name_t> parts;
        };

        std::vector<entry_t> g_entries;
        nlohmann::json g_defaults = nlohmann::json::object();
        std::filesystem::path g_assets_dir;

        entry_t* entry_for(asset_guid_t guid)
        {
            const auto it =
                std::find_if(g_entries.begin(), g_entries.end(), [guid](const entry_t& e) { return e.guid == guid; });
            if (it != g_entries.end()) { return &*it; }

            const std::string vfs = assets::path_of(asset_handle_t{guid});
            const std::filesystem::path source = asset_files::source_of(vfs);
            if (vfs.empty() || source.empty()) { return nullptr; }

            entry_t entry{guid, nlohmann::json::object()};
            const nlohmann::json meta = asset_sources::read_meta(source.generic_string());
            if (const auto layer = meta.find(import_settings::META_KEY); layer != meta.end() && layer->is_object())
            {
                entry.layer = *layer;
            }
            return &g_entries.emplace_back(std::move(entry));
        }

        std::vector<u8> capture(asset_handle_t handle)
        {
            const entry_t* entry = entry_for(handle.guid);
            return entry ? nlohmann::json::to_cbor(entry->layer) : std::vector<u8>{};
        }

        bool apply(asset_handle_t handle, std::span<const u8> state)
        {
            entry_t* entry = entry_for(handle.guid);
            if (!entry) { return false; }

            nlohmann::json layer = nlohmann::json::from_cbor(state, true, false);
            if (layer.is_discarded()) { return false; }

            entry->layer = std::move(layer);
            entry->value = {};
            return true;
        }

        bool write(asset_handle_t handle, std::filesystem::path& out_source)
        {
            const entry_t* entry = entry_for(handle.guid);
            const std::filesystem::path source =
                entry ? asset_files::source_for_writing(handle) : std::filesystem::path{};
            if (source.empty()) { return false; }

            nlohmann::json meta = asset_sources::read_meta(source.generic_string());
            meta[import_settings::META_KEY] = entry->layer;
            if (!asset_sources::write_meta(source.generic_string(), meta)) { return false; }
            asset_watch::ignore_own_write(asset_sources::meta_path(source.generic_string()));

            out_source = source;
            return true;
        }

        void project_opened(world_t&, editor_context_t& ctx)
        {
            g_entries.clear();
            g_defaults = nlohmann::json::object();
            g_assets_dir.clear();

            project_t project;
            if (ctx.project.file.empty() || !project_t::load(ctx.project.file, project)) { return; }

            g_defaults = std::move(project.import_defaults);
            g_assets_dir = project.assets_dir;
        }
    } // namespace

    namespace
    {
        constexpr std::string_view MODEL_CUSTOM[] = {"skipped_clips", "material_remaps"};

        std::string stem_of(const std::string& name) { return std::filesystem::path(name).stem().string(); }

        // read again only when they change (a reimport)
        const std::vector<part_name_t>& part_names(entry_t& entry, const model_t& model)
        {
            const bool same = std::ranges::equal(model.sub_assets, entry.parts,
                                                 [](const model_sub_asset_t& sub, const part_name_t& part)
                                                 { return sub.type_id == part.type_id && sub.name == part.name; });
            if (!same)
            {
                entry.parts.clear();
                for (const model_sub_asset_t& sub : model.sub_assets)
                {
                    entry.parts.push_back({sub.type_id, sub.name, stem_of(sub.name)});
                }
            }
            return entry.parts;
        }

        bool draw_model_parts(world_t& world, const std::string& vfs, entry_t& entry, model_import_t& settings)
        {
            const model_t* model = assets::get(assets::load<model_t>(vfs));
            if (!model)
            {
                ImGui::TextDisabled("Not imported yet");
                return false;
            }
            const std::vector<part_name_t>& parts = part_names(entry, *model);

            bool changed = false;
            ImGui::SeparatorText("Materials");
            for (const part_name_t& sub : parts)
            {
                if (sub.type_id != get_type_id<material_t>()) { continue; }

                const std::string& name = sub.stem;
                auto remap = std::find_if(settings.material_remaps.begin(), settings.material_remaps.end(),
                                          [&](const material_remap_t& r) { return r.name == name; });
                const asset_handle_t current =
                    remap != settings.material_remaps.end() ? remap->material.handle : asset_handle_t{};

                asset_handle_t picked = current;
                bool clear = false;
                const bool set =
                    widgets::asset_slot(world, name.c_str(), get_type_id<material_t>(), current, picked,
                                        "##remap_" + name, current.is_valid() ? &clear : nullptr, "(imported)");
                if (!set && !clear) { continue; }

                if (remap != settings.material_remaps.end()) { settings.material_remaps.erase(remap); }
                if (set && !clear && picked.is_valid())
                {
                    settings.material_remaps.push_back({name, asset_t<material_t>{picked}});
                }
                changed = true;
            }

            ImGui::SeparatorText("Clips");
            for (const part_name_t& sub : parts)
            {
                if (sub.type_id != get_type_id<clip_t>()) { continue; }
                bool imported = true;
                if (widgets::checkbox(sub.stem.c_str(), &imported))
                {
                    settings.skipped_clips.push_back(sub.stem);
                    changed = true;
                }
            }
            for (auto it = settings.skipped_clips.begin(); it != settings.skipped_clips.end(); ++it)
            {
                bool imported = false;
                if (widgets::checkbox(it->c_str(), &imported))
                {
                    settings.skipped_clips.erase(it);
                    changed = true;
                    break;
                }
            }
            return changed;
        }
    } // namespace

    void init(editor_context_t&)
    {
        history::reg_import(&capture, &apply, &write);
        events::on(events::event_e::PROJECT_OPENED, &project_opened);
        events::on(events::event_e::TYPES_UNLOADING,
                   [](world_t&, editor_context_t&)
                   {
                       for (entry_t& entry : g_entries)
                       {
                           entry.base = {};
                           entry.value = {};
                       }
                   });
    }

    void draw(world_t& world, const std::string& vfs)
    {
        const asset_type_t* type = assets::type_by_path(vfs);
        if (!type || type->import_type == 0) { return; }

        const asset_guid_t guid = assets::guid_of(vfs);
        entry_t* entry = guid != 0 ? entry_for(guid) : nullptr;
        if (!entry) { return; }

        if (!widgets::collapsing_header("Import Settings", ImGuiTreeNodeFlags_DefaultOpen)) { return; }

        if (!entry->value)
        {
            entry->base = import_settings::base(type->id, g_defaults);
            entry->value = entry->base;
            reflection_json::apply(entry->value.ref(), entry->layer);
        }
        reflection::value_t& value = entry->value;

        const history::target_t target = history::import_target(guid);

        ImGui::PushID("import_settings");
        history::watch(world, target);
        const bool model = type->has_sub_assets;
        bool changed = panels::draw_fields(world, value.ref(),
                                           model ? std::span(MODEL_CUSTOM) : std::span<const std::string_view>{});
        if (model_import_t* settings = model ? value.as<model_import_t>() : nullptr)
        {
            changed = draw_model_parts(world, vfs, *entry, *settings) || changed;
        }
        if (changed)
        {
            entry->layer = import_settings::meta_object(value.cref(), entry->base.cref());
            history::edited(world, target, "Import Settings");
        }
        if (history::is_dirty(target.doc)) { ImGui::TextDisabled("Save to reimport"); }
        ImGui::PopID();
        ImGui::Separator();
    }

    bool remap_material(world_t& world, const std::string& model_vfs, const std::string& name, asset_handle_t material)
    {
        const asset_type_t* type = assets::type_by_path(model_vfs);
        const asset_guid_t guid = assets::guid_of(model_vfs);
        entry_t* entry = type && type->has_sub_assets && guid != 0 ? entry_for(guid) : nullptr;
        if (!entry) { return false; }

        const history::target_t target = history::import_target(guid);
        history::begin(world, "Remap " + name, {&target, 1});

        const reflection::value_t base = import_settings::base(type->id, g_defaults);
        reflection::value_t value = base;
        reflection_json::apply(value.ref(), entry->layer);
        if (model_import_t* settings = value.as<model_import_t>())
        {
            std::erase_if(settings->material_remaps, [&](const material_remap_t& r) { return r.name == name; });
            settings->material_remaps.push_back({name, asset_t<material_t>{material}});
        }
        entry->layer = import_settings::meta_object(value.cref(), base.cref());
        entry->value = {};

        history::end(world);
        return history::save_asset(target.doc);
    }

    void revert(asset_guid_t guid)
    {
        std::erase_if(g_entries, [guid](const entry_t& e) { return e.guid == guid; });
        history::drop({history::doc_kind_e::IMPORT, guid});
    }

    const nlohmann::json& project_defaults() { return g_defaults; }

    void set_project_defaults(const nlohmann::json& defaults)
    {
        g_defaults = defaults;
        for (entry_t& entry : g_entries) { entry.value = {}; }

        std::error_code ec;
        if (g_assets_dir.empty() || !std::filesystem::is_directory(g_assets_dir, ec)) { return; }

        std::vector<std::filesystem::path> sources;
        for (std::filesystem::recursive_directory_iterator it(g_assets_dir, ec), end; it != end; it.increment(ec))
        {
            if (ec || !it->is_regular_file(ec)) { continue; }

            const asset_type_t* type = assets::type_by_path(it->path().generic_string());
            if (type && type->import_type != 0) { sources.push_back(it->path()); }
        }

        TAU_LOG_INFO("IMPORT", "Project import defaults changed, checking {} source(s)", sources.size());
        asset_watch::cook_edited(sources);
    }
} // namespace tau::editor::import_edit
