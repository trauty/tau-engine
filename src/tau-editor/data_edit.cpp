#include "data_edit.h"

#include "imgui.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/history.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/panels/override_fields.h"
#include "tau-editor/widgets.h"
#include "tau/asset.h"
#include "tau/asset_sources.h"
#include "tau/assets/data.h"
#include "tau/guid.h"
#include "tau/log.h"
#include "tau/os.h"

#include "json/json.hpp"
#include <algorithm>
#include <cctype>
#include <format>
#include <fstream>
#include <map>
#include <optional>
#include <unordered_map>

namespace tau::editor::data_edit
{
    namespace
    {
        namespace fs = std::filesystem;

        // the source's fields as last saved or edited, unknown keys included
        struct held_t
        {
            nlohmann::json fields = nlohmann::json::object();
            std::string type_name;
            u32 version = 0;
        };

        std::unordered_map<asset_guid_t, held_t> g_held;

        // the shown assets' objects, decoded again when one changes outside its panel; a game type's object goes before
        // its types do (TYPES_UNLOADING)
        struct shown_t
        {
            u32 version = 0;
            i32 used = 0;
            reflection::value_t value;
        };

        std::unordered_map<asset_guid_t, shown_t> g_shown;

        void drop_shown() { g_shown.clear(); }

        std::vector<type_editor_t> g_editors;

        const type_editor_t* editor_of(u32 type_hash)
        {
            const auto it = std::ranges::find(g_editors, type_hash, &type_editor_t::type_hash);
            return it != g_editors.end() ? &*it : nullptr;
        }

        void open_asset(world_t& world, editor_context_t& ctx, const std::string& vfs)
        {
            const type_editor_t* editor = editor_of(data::peek_type(vfs));
            if (editor && editor->open) { editor->open(world, ctx, vfs); }
        }

        void finish_value(reflection::ref_t object)
        {
            const type_editor_t* editor = editor_of(object.type->hash);
            if (editor && editor->before_store) { editor->before_store(object.data); }
        }

        // the engine's assets a type may start from, listed as the menu opens
        std::vector<std::pair<u32, std::string>> g_templates;

        void list_templates()
        {
            g_templates.clear();
            for (auto& [path, guid] : assets::locations(TEMPLATES))
            {
                if (const u32 type = data::peek_type(path)) { g_templates.emplace_back(type, std::move(path)); }
            }
            std::ranges::sort(g_templates);
        }

        // "smoke_trail" -> "Smoke trail"
        std::string template_label(const std::string& path)
        {
            std::string label = fs::path(path).stem().string();
            std::ranges::replace(label, '_', ' ');
            if (!label.empty()) { label[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(label[0]))); }
            return label;
        }

        data_asset_t* asset_of(asset_handle_t handle) { return assets::get(asset_t<data_asset_t>{handle}); }

        nlohmann::json read_source(const fs::path& path)
        {
            std::ifstream file(path);
            nlohmann::json json = nlohmann::json::parse(file, nullptr, false);
            return json.is_object() ? json : nlohmann::json::object();
        }

        // read again when the asset changed outside the editor (reload, revert)
        held_t* held_of(asset_handle_t handle)
        {
            const data_asset_t* asset = asset_of(handle);
            if (asset == nullptr) { return nullptr; }

            held_t& held = g_held[handle.guid];
            if (held.version != asset->version)
            {
                const nlohmann::json source = read_source(asset_files::source_of(assets::path_of(handle)));
                const nlohmann::json fields = source.value("fields", nlohmann::json::object());
                held.fields = fields.is_object() ? fields : nlohmann::json::object();
                held.type_name = source.value("type", asset->type_name);
                held.version = asset->version;
            }
            return &held;
        }

        void set_held(asset_handle_t handle, held_t& held, nlohmann::json fields)
        {
            held.fields = std::move(fields);
            held.version = data::set_fields(handle, data::parse_fields(held.fields));
        }

        std::vector<u8> capture(asset_handle_t handle)
        {
            const held_t* held = held_of(handle);
            return held ? nlohmann::json::to_cbor(held->fields) : std::vector<u8>{};
        }

        bool apply(asset_handle_t handle, std::span<const u8> state)
        {
            held_t* held = held_of(handle);
            if (held == nullptr) { return false; }

            nlohmann::json fields = nlohmann::json::from_cbor(state, true, false);
            if (fields.is_discarded()) { return false; }
            set_held(handle, *held, std::move(fields));
            return true;
        }

        std::string file_text(const held_t& held, asset_guid_t guid)
        {
            const nlohmann::json out = {
                {"guid",   assets::guid_text(guid)},
                {"type",   held.type_name         },
                {"fields", held.fields            },
            };
            return out.dump(4) + '\n';
        }

        bool write(asset_handle_t handle, fs::path& out_source)
        {
            const held_t* held = held_of(handle);
            const fs::path target = held ? asset_files::source_for_writing(handle) : fs::path{};
            if (target.empty()) { return false; }

            const std::string text = file_text(*held, asset_sources::guid_for_writing(target.string()));
            if (!os::write_file_atomic(target, text)) { return false; }
            out_source = target;
            return true;
        }

        u32 key_hash(const std::string& key)
        {
            const bool numeric = !key.empty() && std::ranges::all_of(key, [](char c) { return std::isdigit(c) != 0; });
            return numeric ? static_cast<u32>(std::stoul(key)) : hash_string(key);
        }

        bool is_struct_value(const nlohmann::json& value)
        {
            return value.is_object() && value.value("ty", -1) == static_cast<i32>(scene_value_type_e::STRUCT) &&
                   value.contains("v");
        }

        // the value's fields (set: partial types keep only these leaves) plus the keys the type no longer has
        nlohmann::json merge(const nlohmann::json& encoded, const nlohmann::json& old, const reflection::type_t& type,
                             u32 parent, const std::vector<u32>* set)
        {
            nlohmann::json out = nlohmann::json::object();
            for (const auto& [key, value] : encoded.items())
            {
                const u32 hash = key_hash(key);
                const u32 path = reflection::path_hash(parent, hash);
                const reflection::field_t* field = type.field(hash);

                if (field && is_struct_value(value) && field->type->kind == reflection::kind_e::STRUCT)
                {
                    const auto it = old.find(key);
                    const nlohmann::json old_fields =
                        it != old.end() && is_struct_value(*it) ? (*it)["v"] : nlohmann::json::object();
                    nlohmann::json sub = merge(value["v"], old_fields, *field->type, path, set);
                    if (set == nullptr || !sub.empty())
                    {
                        out[key] = {
                            {"ty", static_cast<u8>(scene_value_type_e::STRUCT)},
                            {"v",  std::move(sub)                             }
                        };
                    }
                }
                else if (set == nullptr || std::ranges::binary_search(*set, path)) { out[key] = value; }
            }

            for (const auto& [key, value] : old.items())
            {
                if (!type.field(key_hash(key)) && !out.contains(key)) { out[key] = value; }
            }
            return out;
        }

        void draw_inspector(world_t& world, editor_context_t& ctx, const std::string&, asset_handle_t handle)
        {
            const data_asset_t* asset = asset_of(handle);
            if (asset == nullptr)
            {
                ImGui::TextDisabled("not loaded");
                return;
            }

            const reflection::type_t* type = data::type_by_hash(asset->type_hash);
            if (!type)
            {
                ImGui::TextDisabled("'%s' is no registered data type", asset->type_name.c_str());
                return;
            }
            if (const type_editor_t* editor = editor_of(asset->type_hash); editor && editor->draw_inspector)
            {
                editor->draw_inspector(world, ctx, handle);
                return;
            }
            const bool partial = reflection::attr<reflection::partial_t>(*type) != nullptr;

            ImGui::TextDisabled("%s%s", type->label, partial ? ", partial: edited fields are set" : "");
            ImGui::Separator();

            held_t* held = held_of(handle);
            if (held == nullptr) { return; }

            const reflection::ref_t object = value_of(handle);
            const history::target_t target = history::asset_target(get_type_id<data_asset_t>(), handle);
            history::watch(world, target);

            std::vector<u32> set = asset->field_set;
            bool changed = false;
            bool reset = false;
            if (!partial) { changed = panels::draw_fields(world, object); }
            else if (const std::optional<panels::override_edit_t> edit = panels::draw_overrides(world, object, set))
            {
                const auto at = std::ranges::lower_bound(set, edit->path);
                const bool is_set = at != set.end() && *at == edit->path;
                if (edit->reset && is_set) { set.erase(at); }
                if (!edit->reset && !is_set) { set.insert(at, edit->path); }
                changed = true;
                reset = edit->reset;
            }
            if (changed)
            {
                finish_value(object);
                set_held(handle, *held,
                         merge(data::encode(asset->type_hash, object.data), held->fields, *type, 0,
                               partial ? &set : nullptr));
                // the panel's own edit: its object is what the new fields decode to; a reset decodes again
                if (!reset) { g_shown[handle.guid].version = asset->version; }
                history::edited(world, target, "Edit Data");
            }
        }
    } // namespace

    void init(editor_context_t&)
    {
        history::reg_editable(get_type_id<data_asset_t>(), &capture, &apply, &write);
        asset_editors::add({
            .type_id = get_type_id<data_asset_t>(),
            .open = &open_asset,
            .load_when_inspected = true,
            .draw_inspector = &draw_inspector,
        });
        events::on(events::event_e::PROJECT_OPENED,
                   [](world_t&, editor_context_t&)
                   {
                       g_held.clear();
                       drop_shown();
                   });
        events::on(events::event_e::TYPES_UNLOADING, [](world_t&, editor_context_t&) { drop_shown(); });
    }

    void add(const type_editor_t& editor) { g_editors.push_back(editor); }

    reflection::ref_t value_of(asset_handle_t handle)
    {
        const data_asset_t* asset = asset_of(handle);
        const reflection::type_t* type = asset ? data::type_by_hash(asset->type_hash) : nullptr;
        if (!type) { return {}; }

        const i32 frame = ImGui::GetFrameCount();
        std::erase_if(g_shown, [frame](const auto& s) { return s.second.used + 1 < frame; });
        shown_t& shown = g_shown[handle.guid];
        shown.used = frame;
        if (shown.version != asset->version || !shown.value)
        {
            shown.value = reflection::value_t(type);
            data::decode(asset->type_hash, shown.value.data(), asset->fields, assets::path_of(handle));
            shown.version = asset->version;
        }
        return shown.value.ref();
    }

    std::string text_of(asset_handle_t handle)
    {
        const held_t* held = held_of(handle);
        return held ? file_text(*held, handle.guid) : std::string();
    }

    void store(asset_handle_t handle)
    {
        const data_asset_t* asset = asset_of(handle);
        const auto shown = g_shown.find(handle.guid);
        held_t* held = held_of(handle);
        if (!asset || !held || shown == g_shown.end()) { return; }
        const reflection::ref_t object = shown->second.value.ref();
        finish_value(object);
        set_held(handle, *held,
                 merge(data::encode(asset->type_hash, object.data), held->fields, *object.type, 0, nullptr));
        shown->second.version = asset->version;
    }

    new_t new_menu(bool enabled)
    {
        new_t picked;
        std::vector<const reflection::type_t*> types = data::types();
        if (!ImGui::BeginMenu("Data", enabled && !types.empty())) { return {}; }
        if (ImGui::IsWindowAppearing()) { list_templates(); }

        std::ranges::sort(types, [](const reflection::type_t* a, const reflection::type_t* b)
                          { return std::string_view(a->label) < std::string_view(b->label); });
        for (const reflection::type_t* type : types)
        {
            const auto of_type =
                std::ranges::equal_range(g_templates, type->hash, {}, &std::pair<u32, std::string>::first);
            if (of_type.empty())
            {
                if (ImGui::MenuItem(type->label)) { picked.type_hash = type->hash; }
                continue;
            }
            if (!ImGui::BeginMenu(type->label)) { continue; }
            if (ImGui::MenuItem("Empty")) { picked.type_hash = type->hash; }
            ImGui::Separator();
            for (const auto& [hash, path] : of_type)
            {
                if (ImGui::MenuItem(template_label(path).c_str())) { picked = {hash, path}; }
            }
            ImGui::EndMenu();
        }
        ImGui::EndMenu();
        return picked;
    }

    std::string create(world_t& world, const std::string& dir, const new_t& what)
    {
        const u32 type_hash = what.type_hash;
        const reflection::type_t* type = data::type_by_hash(type_hash);
        if (!type) { return {}; }

        nlohmann::json fields = nlohmann::json::object();
        if (!what.from.empty())
        {
            fields = read_source(asset_files::source_of(what.from)).value("fields", nlohmann::json::object());
        }
        else if (!reflection::attr<reflection::partial_t>(*type))
        {
            const reflection::value_t value(type);
            fields = data::encode(type_hash, value.data());
        }

        const nlohmann::json file = {
            {"guid",   guid::to_string(guid::generate())},
            {"type",   std::string(type->key)           },
            {"fields", std::move(fields)                },
        };
        const std::string label = std::string("Create ") + type->label;
        const std::string rel = asset_files::unique_path(
            dir, std::string("New ") + (what.from.empty() ? type->label : template_label(what.from)), ".data");
        return asset_files::create_text(world, label, rel, file.dump(4) + "\n");
    }

    void report_unknown(const fs::path& root)
    {
        // what -> files, one line each
        std::map<std::string, std::vector<std::string>> files_of;

        std::error_code ec;
        for (fs::recursive_directory_iterator it(root, ec), end; it != end; it.increment(ec))
        {
            const fs::directory_entry& entry = *it;
            if (!entry.is_regular_file(ec) || entry.path().extension() != ".data") { continue; }

            const nlohmann::json source = read_source(entry.path());
            const std::string type_name = source.value("type", std::string{});
            const u32 hash = hash_string(type_name);
            const std::string rel = entry.path().lexically_relative(root).generic_string();

            if (!data::type_by_hash(hash))
            {
                files_of[std::format("Data asset type '{}' matches no registered data type. Renamed or removed?",
                                     type_name)]
                    .push_back(rel);
                continue;
            }

            const std::vector<scene_property_t> fields =
                data::parse_fields(source.value("fields", nlohmann::json::object()));
            for (const std::string& field : data::unknown_fields(hash, fields))
            {
                files_of[std::format("Saved field '{}' of data type '{}' matches no field, kept as saved. Renamed? "
                                     "id(\"{}\") loads it",
                                     field, type_name, field.substr(field.find_last_of('.') + 1))]
                    .push_back(rel);
            }
        }
        if (ec) { TAU_LOG_WARN("DATA", "Stopped checking data assets in {}: {}", root.generic_string(), ec.message()); }

        for (const auto& [what, files] : files_of)
        {
            std::string where = files.front();
            for (size_t i = 1; i < std::min<size_t>(files.size(), 3); i++) { where += ", " + files[i]; }
            if (files.size() > 3) { where += std::format(" and {} more", files.size() - 3); }
            TAU_LOG_WARN("DATA", "{} ({})", what, where);
        }
    }
} // namespace tau::editor::data_edit
