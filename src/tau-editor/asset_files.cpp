#include "asset_files.h"

#include "tau-editor/asset_cook.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/history.h"
#include "tau-editor/import_edit.h"
#include "tau-editor/scene_io.h"
#include "tau/asset.h"
#include "tau/asset_sources.h"
#include "tau/engine.h"
#include "tau/guid.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/serialization.h"
#include "tau/vfs.h"
#include "tau/world.h"

#include <cctype>
#include <fstream>
#include <json/json.hpp>
#include <optional>
#include <unordered_map>

namespace fs = std::filesystem;

namespace tau::editor::asset_files
{
    namespace
    {

        editor_context_t* g_ctx = nullptr;

        std::unordered_map<u64_t, std::string> entries;
        u64_t next_entry = 1;

        // the open scene a delete left untitled: its file's entry and place inside it
        struct orphan_scene_t
        {
            u64_t entry = 0;
            std::string rel;
            u64_t path_changes = 0;
        };
        std::optional<orphan_scene_t> g_orphan_scene;

        // per deleted entry: assets whose unsaved edits the delete dropped, reloaded when it is undone
        std::unordered_map<u64_t, std::vector<asset_guid_t>> g_discarded;

        fs::path source_root() { return fs::path(g_ctx->project_assets_dir); }
        fs::path cooked_root() { return fs::path(g_ctx->project_cooked_dir) / "game"; }
        fs::path trash_root() { return fs::path(g_ctx->project_cooked_dir) / "trash"; }
        fs::path trash_of(u64_t entry) { return trash_root() / std::to_string(entry); }

        std::string name_of(const std::string& rel)
        {
            const std::size_t slash = rel.rfind('/');
            return slash == std::string::npos ? rel : rel.substr(slash + 1);
        }

        std::string parent_of(const std::string& rel)
        {
            const std::size_t slash = rel.rfind('/');
            return slash == std::string::npos ? std::string{} : rel.substr(0, slash);
        }

        std::string join(const std::string& dir, const std::string& name)
        { return dir.empty() ? name : dir + "/" + name; }

        bool is_within(const std::string& rel, const std::string& dir)
        { return rel == dir || (rel.size() > dir.size() && rel.starts_with(dir) && rel[dir.size()] == '/'); }

        fs::path cooked_of(const std::string& rel, bool is_dir)
        {
            if (is_dir) { return cooked_root() / rel; }

            const asset_type_t* type = assets::type_by_path(rel);
            if (!type) { return {}; }

            fs::path cooked = cooked_root() / rel;
            cooked.replace_extension(std::string(type->cooked_extension));
            return cooked;
        }

        history::target_t target_of(u64_t entry) { return {history::PROJECT_FILES, entry}; }

        u64_t new_entry()
        {
            const u64_t entry = next_entry++;
            entries[entry] = {};
            return entry;
        }

        u64_t entry_for(const std::string& rel)
        {
            for (const auto& [entry, at] : entries)
            {
                if (at == rel) { return entry; }
            }
            const u64_t entry = new_entry();
            entries[entry] = rel;
            return entry;
        }

        // a name every disk takes: no separators, no characters Windows refuses, no trailing dot or space
        std::string sanitize_name(std::string_view name)
        {
            constexpr std::string_view REFUSED = "<>:\"/\\|?*";

            std::string out;
            for (const char c : name)
            {
                const bool refused = static_cast<unsigned char>(c) < 0x20 || REFUSED.find(c) != std::string_view::npos;
                out += refused ? '_' : c;
            }
            while (!out.empty() && (out.back() == '.' || out.back() == ' ')) { out.pop_back(); }
            if (out.empty()) { return "Unnamed"; }

            // device names, with any extension
            std::string upper = out.substr(0, out.find('.'));
            for (char& c : upper) { c = static_cast<char>(std::toupper(static_cast<unsigned char>(c))); }
            const bool numbered = upper.size() == 4 && (upper.starts_with("COM") || upper.starts_with("LPT")) &&
                                  upper[3] >= '1' && upper[3] <= '9';
            if (upper == "CON" || upper == "PRN" || upper == "AUX" || upper == "NUL" || numbered)
            {
                out.insert(upper.size(), "_");
            }
            return out;
        }

        std::string unique_name(const std::string& dir, const std::string& stem, const std::string& ext)
        {
            std::string name = stem + ext;
            for (u32_t i = 1; fs::exists(source_root() / join(dir, name)); i++)
            {
                name = stem + " " + std::to_string(i) + ext;
            }
            return join(dir, name);
        }

        // to and from one file: a case-only rename on a case-insensitive disk
        bool same_file(const fs::path& from, const fs::path& to)
        {
            std::error_code ec;
            return fs::exists(to, ec) && fs::equivalent(from, to, ec);
        }

        bool move_path(const fs::path& from, const fs::path& to)
        {
            std::error_code ec;
            if (from.empty() || to.empty() || !fs::exists(from, ec)) { return true; }

            fs::create_directories(to.parent_path(), ec);
            if (same_file(from, to))
            {
                fs::path temp = from;
                temp += ".tau-rename";
                fs::rename(from, temp, ec);
                if (!ec) { fs::rename(temp, to, ec); }
            }
            else
            {
                fs::rename(from, to, ec);
            }
            if (ec)
            {
                TAU_LOG_ERROR("ASSET_FILES", "Cannot move {} to {}: {}", from.generic_string(), to.generic_string(),
                              ec.message());
                return false;
            }
            return true;
        }

        void write_guid_map()
        {
            const fs::path map = fs::path(g_ctx->project_cooked_dir) / "guid_map.json";
            asset_sources::write_guid_map(map.generic_string(), assets::locations(vfs::asset_prefix(vfs::GAME_NS)),
                                          vfs::asset_prefix(vfs::GAME_NS));
        }

        std::vector<asset_guid_t> forget_assets(const std::string& rel)
        {
            const std::string key = vfs_path(rel);
            std::vector<asset_guid_t> forgotten;
            for (const auto& [path, guid] : assets::locations(key))
            {
                if (path == key || path.starts_with(key + "/"))
                {
                    assets::remove_location(path);
                    forgotten.push_back(guid);
                }
            }
            return forgotten;
        }

        // a deleted asset's edits go with it, undoing the delete brings back the file as saved
        void drop_docs(u64_t entry, const std::vector<asset_guid_t>& guids)
        {
            std::vector<asset_guid_t>& discarded = g_discarded[entry];
            for (const asset_guid_t guid : guids)
            {
                const history::doc_t doc = {history::doc_kind_e::ASSET, guid};
                if (history::is_dirty(doc)) { discarded.push_back(guid); }
                history::drop(doc);
                import_edit::revert(guid);
            }
        }

        // memory still holds the dropped edits
        void reload_discarded(world_t& world, u64_t entry)
        {
            const auto it = g_discarded.find(entry);
            if (it == g_discarded.end()) { return; }

            for (const asset_guid_t guid : it->second)
            {
                const asset_handle_t handle = assets::find(guid);
                if (!handle.is_valid()) { continue; }

                const std::string vfs = assets::path_of(handle);
                const asset_editors::asset_editor_t* editor = asset_editors::of_path(vfs);
                const bool ok = editor && editor->reload ? editor->reload(world, vfs) : assets::reload(handle);
                if (!ok) { TAU_LOG_WARN("ASSET_FILES", "{} came back but kept the edits it had", vfs); }
            }
            g_discarded.erase(it);
        }

        // back in the map (loaded ones follow), the watcher skips them and their .meta
        void adopt_assets(const fs::path& at)
        {
            auto adopt = [](const fs::path& file)
            {
                const asset_type_t* type = assets::type_by_path(file.generic_string());
                if (!type) { return; }

                std::error_code ec;
                const std::string rel = fs::relative(file, source_root(), ec).generic_string();
                if (ec) { return; }

                const std::string key = vfs_path(rel);
                const asset_guid_t file_guid = asset_sources::find_or_create_guid(file.generic_string());
                if (file_guid == 0) { return; }
                assets::set_location(key, file_guid);
                asset_watch::ignore_own_write(file);
                if (!type->guid_in_source)
                {
                    asset_watch::ignore_own_write(asset_sources::meta_path(file.generic_string()));
                }

                // a model's parts follow it
                if (type->has_sub_assets)
                {
                    const nlohmann::json meta = asset_sources::read_meta(file.generic_string());
                    const auto subs = meta.find("sub_assets");
                    if (subs == meta.end() || !subs->is_object()) { return; }
                    for (const auto& [name, guid] : subs->items())
                    {
                        if (guid.is_string())
                        {
                            assets::set_location(key + "/" + name, assets::parse_guid(guid.get<std::string>()));
                        }
                    }
                }
            };

            std::error_code ec;
            if (!fs::is_directory(at, ec))
            {
                adopt(at);
                return;
            }
            for (fs::recursive_directory_iterator it(at, ec), end; it != end; it.increment(ec))
            {
                if (!ec && it->is_regular_file(ec)) { adopt(it->path()); }
            }
        }

        std::string open_scene_rel()
        {
            if (g_ctx->current_scene_path.empty()) { return {}; }

            std::error_code ec;
            const std::string rel = fs::relative(g_ctx->current_scene_path, source_root(), ec).generic_string();
            return ec ? std::string{} : rel;
        }

        // the open scene and the inspector follow a move
        // a deleted open scene stays open untitled, undoing the delete gives it back its file
        void follow(u64_t entry, const std::string& from, const std::string& to)
        {
            if (from.empty())
            {
                // unless another scene was opened or saved since
                if (g_orphan_scene && g_orphan_scene->entry == entry)
                {
                    if (g_orphan_scene->path_changes == scene_io::path_changes())
                    {
                        scene_io::set_path(*g_ctx, source_path(to + g_orphan_scene->rel).string());
                    }
                    g_orphan_scene.reset();
                }
                return;
            }

            const std::string scene_rel = open_scene_rel();
            const std::string inspected_key = vfs::asset_prefix(vfs::GAME_NS);
            const bool inspected_within = g_ctx->inspected_asset.starts_with(inspected_key) &&
                                          is_within(g_ctx->inspected_asset.substr(inspected_key.size()), from);

            if (to.empty())
            {
                if (!scene_rel.empty() && is_within(scene_rel, from))
                {
                    scene_io::set_path(*g_ctx, {});
                    g_orphan_scene = orphan_scene_t{entry, scene_rel.substr(from.size()), scene_io::path_changes()};
                    TAU_LOG_INFO("ASSET_FILES", "The open scene was deleted, it stays open untitled");
                }
                if (inspected_within) { g_ctx->inspected_asset.clear(); }
                return;
            }

            auto rebase = [&](const std::string& rel) { return to + rel.substr(from.size()); };
            if (!scene_rel.empty() && is_within(scene_rel, from))
            {
                scene_io::set_path(*g_ctx, source_path(rebase(scene_rel)).string());
            }
            if (inspected_within)
            {
                g_ctx->inspected_asset = vfs_path(rebase(g_ctx->inspected_asset.substr(inspected_key.size())));
            }
        }

        bool relocate(world_t& world, u64_t entry, const std::string& to)
        {
            const std::string from = entries[entry];
            if (from == to) { return true; }

            std::error_code ec;
            const fs::path src_from = from.empty() ? trash_of(entry) / "src" : source_root() / from;
            if (!fs::exists(src_from, ec))
            {
                TAU_LOG_ERROR("ASSET_FILES", "{} is gone, it cannot be moved",
                              from.empty() ? "A deleted item" : from.c_str());
                return false;
            }

            const bool is_dir = fs::is_directory(src_from, ec);
            const fs::path src_to = to.empty() ? trash_of(entry) / "src" : source_root() / to;
            if (!to.empty() && fs::exists(src_to, ec) && !same_file(src_from, src_to))
            {
                TAU_LOG_ERROR("ASSET_FILES", "{} already exists", to);
                return false;
            }

            const fs::path cooked_from = from.empty() ? trash_of(entry) / "cooked" : cooked_of(from, is_dir);
            const fs::path cooked_to = to.empty() ? trash_of(entry) / "cooked" : cooked_of(to, is_dir);

            if (!move_path(src_from, src_to)) { return false; }

            const std::vector<asset_guid_t> forgotten = forget_assets(from);
            if (to.empty()) { drop_docs(entry, forgotten); }
            if (!is_dir)
            {
                move_path(asset_sources::meta_path(src_from.string()), asset_sources::meta_path(src_to.string()));
            }
            move_path(cooked_from, cooked_to);

            // a model's cooked parts sit in a folder named like its source
            const asset_type_t* type = is_dir ? nullptr : assets::type_by_path(src_to.generic_string());
            if (type && type->has_sub_assets)
            {
                move_path(from.empty() ? trash_of(entry) / "cooked_parts" : cooked_root() / from,
                          to.empty() ? trash_of(entry) / "cooked_parts" : cooked_root() / to);
            }

            entries[entry] = to;
            if (!to.empty()) { adopt_assets(src_to); }
            if (from.empty()) { reload_discarded(world, entry); }
            follow(entry, from, to);
            write_guid_map();
            return true;
        }

        bool run(world_t& world, std::string_view label, const std::vector<std::pair<u64_t, std::string>>& moves)
        {
            if (moves.empty()) { return false; }

            std::vector<history::target_t> targets;
            for (const auto& [entry, to] : moves) { targets.push_back(target_of(entry)); }

            history::begin(world, label, targets);
            bool ok = true;
            for (const auto& [entry, to] : moves) { ok = relocate(world, entry, to) && ok; }
            history::end(world);
            return ok;
        }

        std::string count_label(const char* verb, std::span<const std::string> rels)
        {
            if (rels.size() == 1) { return std::string(verb) + " " + name_of(rels.front()); }
            return std::string(verb) + " " + std::to_string(rels.size()) + " Items";
        }

        std::string create_file(world_t& world, std::string_view label, const std::string& rel, const std::string& text)
        {
            const u64_t entry = new_entry();
            const history::target_t target = target_of(entry);
            history::begin(world, label, {&target, 1});
            const bool ok = write_new_file(entry, rel, text);
            history::end(world);
            return ok ? rel : std::string{};
        }
    } // namespace

    void init(editor_context_t& ctx)
    {
        g_ctx = &ctx;
        events::on(events::event_e::PROJECT_OPENED, [](world_t&, editor_context_t&) { reset(); });
    }

    u64_t reserve_entry() { return new_entry(); }

    bool write_new_file(u64_t entry, const std::string& rel, const std::string& text)
    {
        const fs::path path = source_root() / rel;
        if (!os::write_file_atomic(path, text)) { return false; }

        std::string err;
        if (!asset_cook::cook_asset(path, err)) { TAU_LOG_ERROR("ASSET_FILES", "Cannot cook {}: {}", rel, err); }

        entries[entry] = rel;
        adopt_assets(path);
        write_guid_map();
        return true;
    }

    std::string unique_path(const std::string& dir, const std::string& stem, const std::string& ext)
    { return unique_name(dir, sanitize_name(stem), ext); }

    void reset()
    {
        entries.clear();
        g_orphan_scene.reset();
        g_discarded.clear();

        std::error_code ec;
        if (g_ctx && !g_ctx->project_cooked_dir.empty()) { fs::remove_all(trash_root(), ec); }
    }

    fs::path source_path(const std::string& rel) { return source_root() / rel; }
    std::string vfs_path(const std::string& rel) { return vfs::asset_path(vfs::GAME_NS, rel); }

    fs::path source_of(std::string_view vfs_path)
    {
        const std::optional<vfs::asset_path_parts_t> parts = vfs::split_asset_path(vfs_path);
        if (!parts) { return {}; }
        if (parts->ns == vfs::GAME_NS) { return source_path(std::string(parts->rel)); }
        if (parts->ns == vfs::ENGINE_NS) { return asset_cook::engine_assets_dir() / parts->rel; }
        return {};
    }

    std::string rel_of(std::string_view vfs_path)
    {
        const std::optional<vfs::asset_path_parts_t> parts = vfs::split_asset_path(vfs_path);
        return parts && parts->ns == vfs::GAME_NS ? std::string(parts->rel) : std::string{};
    }

    fs::path source_for_writing(asset_handle_t handle)
    {
        const std::string vfs = assets::path_of(handle);

        // a deleted asset keeps its load path but lost its place in the map; loaded by path hash: never had one
        if (vfs.empty() || (assets::guid_of(vfs) != handle.guid && hash_string64(vfs) != handle.guid))
        {
            TAU_LOG_ERROR("ASSET_FILES", "{} was deleted, its edits are not saved",
                          vfs.empty() ? assets::guid_text(handle.guid) : vfs);
            return {};
        }

        const fs::path source = source_of(vfs);
        if (source.empty()) { TAU_LOG_ERROR("ASSET_FILES", "Cannot map '{}' to a source file", vfs); }
        return source;
    }

    std::vector<u8_t> capture(u64_t entry)
    {
        const auto it = entries.find(entry);
        if (it == entries.end()) { return {}; }
        return {it->second.begin(), it->second.end()};
    }

    bool apply(world_t& world, u64_t entry, std::span<const u8_t> state)
    {
        if (!entries.contains(entry)) { return false; }
        return relocate(world, entry, std::string(state.begin(), state.end()));
    }

    std::string create_folder(world_t& world, const std::string& dir)
    {
        const std::string rel = unique_name(dir, "New Folder", "");

        const u64_t entry = new_entry();
        const history::target_t target = target_of(entry);
        history::begin(world, "Create Folder", {&target, 1});

        std::error_code ec;
        fs::create_directories(source_root() / rel, ec);
        entries[entry] = rel;

        history::end(world);
        return ec ? std::string{} : rel;
    }

    std::string create_material(world_t& world, const std::string& dir)
    {
        const std::string shader = "engine://assets/shaders/pbr.slang";
        nlohmann::json material = {
            {"guid",       guid::to_string(guid::generate())                                            },
            {"shader",     shader                                                                       },
            {"properties", {{"base_color", {1.0, 1.0, 1.0, 1.0}}, {"metallic", 0.0}, {"roughness", 0.5}}},
        };
        if (const asset_guid_t shader_guid = assets::guid_of(shader))
        {
            material["shader_guid"] = assets::guid_text(shader_guid);
        }

        return create_file(world, "Create Material", unique_name(dir, "New Material", ".mat"), material.dump(4) + "\n");
    }

    std::string create_text(world_t& world, std::string_view label, const std::string& rel, const std::string& text)
    { return create_file(world, label, rel, text); }

    std::string create_scene(world_t& world, const std::string& dir)
    {
        world_t scratch;
        scratch.reflection_ctx = world.reflection_ctx;
        scene_io::add_defaults(scratch);
        nlohmann::json scene = serialization::serialize_scene(scratch);
        scene["guid"] = guid::to_string(guid::generate());
        return create_file(world, "Create Scene", unique_name(dir, "New Scene", ".scene"), scene.dump(4) + "\n");
    }

    bool rename(world_t& world, const std::string& rel, const std::string& new_name)
    {
        if (new_name.empty() || sanitize_name(new_name) != new_name)
        {
            TAU_LOG_WARN("ASSET_FILES", "'{}' is not a usable name: no < > : \" / \\ | ? *, no trailing dot or space",
                         new_name);
            return false;
        }

        std::string name = new_name;
        std::error_code ec;
        if (!fs::is_directory(source_root() / rel, ec))
        {
            const std::string ext = fs::path(rel).extension().string();
            if (!ext.empty() && !name.ends_with(ext)) { name += ext; }
        }

        const std::string to = join(parent_of(rel), name);
        if (to == rel) { return true; }

        return run(world, "Rename " + name_of(rel),
                   {
                       {entry_for(rel), to}
        });
    }

    bool move(world_t& world, std::span<const std::string> rels, const std::string& dest_dir)
    {
        std::vector<std::pair<u64_t, std::string>> moves;
        std::vector<std::string> moved;
        for (const std::string& rel : rels)
        {
            if (parent_of(rel) == dest_dir) { continue; }
            if (is_within(dest_dir, rel))
            {
                TAU_LOG_WARN("ASSET_FILES", "Cannot move {} into itself", rel);
                continue;
            }
            moves.emplace_back(entry_for(rel), join(dest_dir, name_of(rel)));
            moved.push_back(rel);
        }
        return run(world, count_label("Move", moved), moves);
    }

    bool remove(world_t& world, std::span<const std::string> rels)
    {
        std::vector<std::pair<u64_t, std::string>> moves;
        std::vector<std::string> removed;
        for (const std::string& rel : rels)
        {
            const bool covered = std::any_of(rels.begin(), rels.end(), [&](const std::string& other)
                                             { return other != rel && is_within(rel, other); });
            if (covered) { continue; }

            moves.emplace_back(entry_for(rel), std::string{});
            removed.push_back(rel);
        }
        return run(world, count_label("Delete", removed), moves);
    }

    std::vector<std::string> duplicate(world_t& world, std::span<const std::string> rels)
    {
        std::vector<std::string> sources;
        for (const std::string& rel : rels)
        {
            std::error_code ec;
            if (fs::is_regular_file(source_root() / rel, ec)) { sources.push_back(rel); }
        }
        if (sources.empty()) { return {}; }

        std::vector<u64_t> copies;
        std::vector<history::target_t> targets;
        for (std::size_t i = 0; i < sources.size(); i++)
        {
            copies.push_back(new_entry());
            targets.push_back(target_of(copies.back()));
        }

        history::begin(world, count_label("Duplicate", sources), targets);

        std::vector<std::string> made;
        for (std::size_t i = 0; i < sources.size(); i++)
        {
            const std::string& rel = sources[i];
            const fs::path ext = fs::path(rel).extension();
            const std::string copy = unique_name(parent_of(rel), fs::path(rel).stem().string() + " Copy", ext.string());

            // the copy gets a new guid
            std::error_code ec;
            const asset_type_t* type = assets::type_by_path(rel);
            if (type && type->guid_in_source)
            {
                std::ifstream in(source_root() / rel);
                nlohmann::json data = nlohmann::json::parse(in, nullptr, false);
                if (!data.is_object())
                {
                    TAU_LOG_ERROR("ASSET_FILES", "Cannot duplicate {}: it is not a JSON object", rel);
                    continue;
                }
                data["guid"] = guid::to_string(guid::generate());
                if (!os::write_file_atomic(source_root() / copy, data.dump(4) + "\n")) { continue; }
            }
            else
            {
                fs::copy_file(source_root() / rel, source_root() / copy, ec);
                if (ec)
                {
                    TAU_LOG_ERROR("ASSET_FILES", "Cannot copy {}: {}", rel, ec.message());
                    fs::remove(source_root() / copy, ec);
                    continue;
                }
            }

            if (type && !type->guid_in_source)
            {
                // import settings come along, a model's parts get guids of their own
                nlohmann::json meta = asset_sources::read_meta(source_path(rel).string());
                meta["guid"] = guid::to_string(guid::generate());
                if (type->has_sub_assets) { meta["sub_assets"] = nlohmann::json::object(); }
                if (!asset_sources::write_meta(source_path(copy).string(), meta))
                {
                    fs::remove(source_root() / copy, ec);
                    continue;
                }
            }

            if (type && type->has_sub_assets)
            {
                std::string err;
                if (!asset_cook::cook_asset(source_root() / copy, err))
                {
                    TAU_LOG_ERROR("ASSET_FILES", "Cannot cook {}: {}", copy, err);
                }
            }
            else if (const fs::path cooked = cooked_of(rel, false); !cooked.empty())
            {
                // missing: cooked by the next full cook
                fs::copy_file(cooked, cooked_of(copy, false), ec);
                if (ec) { TAU_LOG_WARN("ASSET_FILES", "Cannot copy the cooked {}: {}", rel, ec.message()); }
            }

            entries[copies[i]] = copy;
            adopt_assets(source_root() / copy);
            made.push_back(copy);
        }
        write_guid_map();

        history::end(world);
        return made;
    }
} // namespace tau::editor::asset_files
