#include "tau-editor/asset_watch.h"

#include "tau-editor/asset_cook.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/history.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau/asset.h"
#include "tau/assets/prefab.h"
#include "tau/assets/shader.h"
#include "tau/engine.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/render/classes.h"
#include "tau/rhi/context.h"
#include "tau/rhi/pipelines.h"
#include "tau/vfs.h"

#include <algorithm>
#include <chrono>
#include <future>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace fs = std::filesystem;

namespace tau::editor::asset_watch
{
    namespace
    {
        using clock_t = std::chrono::steady_clock;

        constexpr auto POLL_INTERVAL = std::chrono::milliseconds(250);

        // how long a file must hold still to count as written
        // tools save in stages, and cooking on the first movement cooks half a file
        constexpr auto SETTLE_TIME = std::chrono::milliseconds(250);

        struct stamp_t
        {
            i64 write_time = 0;
            u64_t size = 0;

            bool operator==(const stamp_t& other) const { return write_time == other.write_time && size == other.size; }
        };

        struct pending_t
        {
            stamp_t stamp;
            clock_t::time_point last_moved;
        };

        struct polling_backend_t final : backend_t
        {
            fs::path root;
            std::unordered_map<std::string, stamp_t> seen;
            bool primed = false;

            bool start(const fs::path& watch_root) override
            {
                root = watch_root;
                seen.clear();
                primed = false;

                std::error_code ec;
                return fs::is_directory(root, ec);
            }

            void collect(std::vector<fs::path>& out) override
            {
                std::error_code ec;
                std::unordered_set<std::string> present;

                for (fs::recursive_directory_iterator it(root, ec), end; it != end; it.increment(ec))
                {
                    if (ec || !it->is_regular_file(ec)) { continue; }

                    const std::string key = it->path().generic_string();
                    present.insert(key);

                    const stamp_t stamp = {it->last_write_time(ec).time_since_epoch().count(),
                                           static_cast<u64_t>(it->file_size(ec))};
                    if (ec) { continue; }

                    stamp_t& known = seen[key];
                    if (known == stamp) { continue; }

                    known = stamp;

                    // the first walk defines unchanged, it is not a set of edits
                    if (primed) { out.push_back(it->path()); }
                }

                for (auto it = seen.begin(); it != seen.end();)
                {
                    if (present.count(it->first) == 0)
                    {
                        out.emplace_back(it->first);
                        it = seen.erase(it);
                    }
                    else
                    {
                        it++;
                    }
                }

                primed = true;
            }
        };

        struct root_t
        {
            fs::path dir;
            std::string vfs_prefix;
            bool is_engine = false;
            std::unique_ptr<backend_t> backend;
        };

        // reloads include a partly failed batch, whatever cooked is newer than what is loaded
        struct cook_outcome_t
        {
            std::vector<std::string> reload; // vfs names
            bool classes_changed = false;
            std::unordered_set<std::string> saved;
            std::vector<std::pair<std::string, asset_guid_t>> locations;
            std::string error;
        };

        struct state_t
        {
            std::vector<root_t> roots;
            bool running = false;

            clock_t::time_point last_poll = clock_t::now();

            std::unordered_map<std::string, pending_t> settling;
            // what the editor wrote: a later outside write differs from it
            std::unordered_map<std::string, stamp_t> self_written;
            // written outside after the editor's write: the save's cook may have taken the outside content and
            // skipped the reload, so this one reloads even when nothing is left to cook
            std::unordered_set<std::string> reload_always;
            std::vector<fs::path> saved;
            std::vector<fs::path> edited;
            std::string open_scene; // as a vfs name
            // a shader is gone: it may have been a material class, a full cook rescans the list
            bool full_cook = false;

            // the one cook of this editor: every create, save and outside edit goes through it
            std::future<cook_outcome_t> cook;
            // the running batch's own: stop() cancels it
            std::shared_ptr<tau::os::process_cancel_t> cook_cancel;
            // its sources, normalised, and as vfs paths (the touched ones a move raced are cooked again)
            std::vector<std::string> batch;
            std::vector<std::string> batch_vfs;
        };

        state_t g_state;

        std::vector<fs::path> g_candidates;

        bool is_inside(const fs::path& path, const fs::path& dir)
        {
            std::error_code ec;
            const std::string rel = fs::relative(path, dir, ec).generic_string();
            return !ec && !rel.empty() && rel.rfind("..", 0) != 0;
        }

        // the cooker takes disk paths, the registry vfs names: root scheme plus path inside the root
        std::string vfs_name_for(const fs::path& path, const fs::path& root, const std::string& prefix)
        {
            std::error_code ec;
            const std::string rel = fs::relative(path, root, ec).generic_string();
            if (ec || rel.empty() || rel.rfind("..", 0) == 0) { return {}; }

            return prefix + rel;
        }

        const root_t* root_for(const fs::path& path)
        {
            for (const root_t& root : g_state.roots)
            {
                if (is_inside(path, root.dir)) { return &root; }
            }
            return nullptr;
        }

        std::string normalise(const fs::path& path)
        {
            std::error_code ec;
            const fs::path canonical = fs::weakly_canonical(path, ec);
            return (ec ? path : canonical).generic_string();
        }

        bool is_cookable(const fs::path& path) { return tau::assets::type_by_path(path.generic_string()) != nullptr; }

        std::optional<stamp_t> stamp_of(const fs::path& path)
        {
            std::error_code ec;
            const stamp_t stamp = {fs::last_write_time(path, ec).time_since_epoch().count(),
                                   static_cast<u64_t>(fs::file_size(path, ec))};
            return ec ? std::nullopt : std::optional<stamp_t>(stamp);
        }

        fs::path source_of_meta(const fs::path& path)
        {
            if (path.extension() != ".meta") { return {}; }

            fs::path source = path;
            source.replace_extension();
            return is_cookable(source) ? source : fs::path{};
        }

        // sources, their metas, and any other file an asset may read (a glTF buffer, a shader include): the cooker
        // finds what read it; not the editor's atomic-write temps or hidden files
        bool is_watched(const fs::path& path)
        {
            if (path.extension() == ".meta") { return !source_of_meta(path).empty(); }

            const std::string name = path.filename().string();
            return !name.empty() && name.front() != '.' && path.extension() != ".tmp";
        }

        void take_settled(std::vector<fs::path>& out)
        {
            const clock_t::time_point now = clock_t::now();

            for (auto it = g_state.settling.begin(); it != g_state.settling.end();)
            {
                if (now - it->second.last_moved < SETTLE_TIME)
                {
                    it++;
                    continue;
                }

                // the editor's own write, nothing changed after it
                const auto own = g_state.self_written.find(it->first);
                if (own != g_state.self_written.end())
                {
                    const bool same = own->second == it->second.stamp;
                    g_state.self_written.erase(own);
                    if (same)
                    {
                        it = g_state.settling.erase(it);
                        continue;
                    }
                    const fs::path source = source_of_meta(it->first);
                    g_state.reload_always.insert(source.empty() ? it->first : normalise(source));
                }

                out.emplace_back(it->first);
                it = g_state.settling.erase(it);
            }
        }

        // runs off the main thread: engine edits first, into the editor's own engine tree
        // then the project, given the engine files too so only assets that read them are recooked
        // full: the whole project instead of the named files (they are part of it)
        cook_outcome_t cook_batch(std::vector<fs::path> game_files, std::vector<fs::path> engine_files,
                                  std::unordered_set<std::string> saved, std::vector<std::string> reload_always,
                                  bool full, std::shared_ptr<tau::os::process_cancel_t> cancel)
        {
            cook_outcome_t outcome;
            outcome.saved = std::move(saved);
            outcome.reload = std::move(reload_always);

            auto note_error = [&](const std::string& err)
            {
                if (!outcome.error.empty()) { outcome.error += "; "; }
                outcome.error += err;
            };
            auto take = [&](const asset_cook::cook_report_t& report)
            {
                // a class-dependent engine pass comes from both cooks
                for (const std::string& path : report.reload)
                {
                    if (std::find(outcome.reload.begin(), outcome.reload.end(), path) == outcome.reload.end())
                    {
                        outcome.reload.push_back(path);
                    }
                }
                outcome.classes_changed |= report.classes_changed;
                outcome.locations.insert(outcome.locations.end(), report.locations.begin(), report.locations.end());
            };

            if (!engine_files.empty())
            {
                asset_cook::cook_report_t report;
                std::string err;
                if (!asset_cook::cook_engine_assets(engine_files, err, &report, cancel.get())) { note_error(err); }
                take(report);
            }

            std::vector<fs::path> project_batch = std::move(game_files);
            project_batch.insert(project_batch.end(), engine_files.begin(), engine_files.end());

            if (cancel->requested.load()) { return outcome; }

            if (full)
            {
                asset_cook::cook_report_t report;
                std::string err;
                if (!asset_cook::cook_project(asset_cook::project_file(), err, cancel.get(), &report))
                {
                    note_error(err);
                }
                take(report);
            }
            else if (!project_batch.empty())
            {
                asset_cook::cook_report_t report;
                std::string err;
                if (!asset_cook::cook_assets(project_batch, err, &report, cancel.get())) { note_error(err); }
                take(report);
            }

            return outcome;
        }

        // a run's guids, on the main thread: an asset moved or deleted while it cooked keeps its new place
        void merge_locations(const std::vector<std::pair<std::string, asset_guid_t>>& locations)
        {
            std::vector<std::pair<std::string, asset_guid_t>> kept;
            kept.reserve(locations.size());
            const std::string game = tau::vfs::asset_prefix(tau::vfs::GAME_NS);
            for (const auto& [path, guid] : locations)
            {
                if (path.starts_with(game))
                {
                    const std::optional<tau::assets::sub_asset_path_t> part = tau::assets::split_sub_asset(path);
                    std::error_code ec;
                    if (!fs::exists(asset_files::source_of(part ? part->model : std::string_view(path)), ec))
                    {
                        continue;
                    }
                }
                kept.emplace_back(path, guid);
            }
            tau::assets::merge_locations(kept);
        }

        void apply_reloads(const cook_outcome_t& outcome)
        {
            // unsaved edits survive reloads of their deps
            tau::world_t& world = tau::engine::get_active_world();
            const std::vector<history::held_t> held = history::hold_unsaved_assets(world);

            // class ids and the mounted class-dependent passes before those passes are refreshed
            if (outcome.classes_changed) { tau::renderer::classes::load(); }

            for (const std::string& vfs_name : outcome.reload)
            {
                // engine passes hold a pipeline, no asset: swapped in their slot
                if (tau::assets::path_is<tau::shader_t>(vfs_name)) { tau::renderer::pipelines::refresh(vfs_name); }

                // would drop undo steps and only re read memory
                if (outcome.saved.contains(vfs_name)) { continue; }

                // the open scene in memory is the newer copy, reloading would discard unsaved work
                if (!g_state.open_scene.empty() && vfs_name == g_state.open_scene)
                {
                    TAU_LOG_INFO("ASSET_WATCH", "Recooked the open scene but left it alone: {}", vfs_name);
                    continue;
                }

                const history::doc_t doc = history::asset_doc(vfs_name);
                if (history::is_dirty(doc))
                {
                    TAU_LOG_WARN("ASSET_WATCH", "{} changed on disk, kept the unsaved edits made in the editor",
                                 vfs_name);
                    continue;
                }

                if (prefab_stage::on_disk_change(world, vfs_name)) { continue; }

                const asset_editors::asset_editor_t* editor = asset_editors::of_path(vfs_name);
                if (editor && editor->reload ? editor->reload(world, vfs_name) : tau::assets::reload(vfs_name))
                {
                    // stale undo steps
                    history::drop(doc);
                    TAU_LOG_INFO("ASSET_WATCH", "Reloaded {}", vfs_name);
                }
            }

            history::restore_unsaved_assets(world, held);
        }
    } // namespace

    std::unique_ptr<backend_t> make_polling_backend() { return std::make_unique<polling_backend_t>(); }

    void start(const fs::path& game_root, const fs::path& engine_root, backend_factory_t make_backend)
    {
        stop();

        auto add_root = [&](const fs::path& dir, const std::string& prefix, bool is_engine)
        {
            root_t root{dir, prefix, is_engine, make_backend()};
            if (!root.backend->start(dir))
            {
                TAU_LOG_WARN("ASSET_WATCH", "Not watching '{}': it is not a directory", dir.generic_string());
                return;
            }

            TAU_LOG_INFO("ASSET_WATCH", "Watching {}", dir.generic_string());
            g_state.roots.push_back(std::move(root));
        };

        add_root(game_root, tau::vfs::asset_prefix(tau::vfs::GAME_NS), false);
        if (!engine_root.empty()) { add_root(engine_root, tau::vfs::asset_prefix(tau::vfs::ENGINE_NS), true); }

        g_state.running = !g_state.roots.empty();
        g_state.last_poll = clock_t::now();
    }

    void stop()
    {
        // cancelled: the next open's full cook redoes them
        if (g_state.cook.valid() && g_state.cook.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        {
            g_state.cook_cancel->cancel();
            g_state.cook.wait();
            TAU_LOG_INFO("ASSET_WATCH", "Cancelled the running cook");
        }
        if (!g_state.saved.empty() || !g_state.edited.empty())
        {
            TAU_LOG_INFO("ASSET_WATCH", "{} saved or edited source(s) left for the next open's cook",
                         g_state.saved.size() + g_state.edited.size());
        }
        asset_files::write_pending_map(true);

        g_state = {};
    }

    void ignore_own_write(const fs::path& path)
    {
        const std::string key = normalise(path);
        if (const std::optional<stamp_t> stamp = stamp_of(path)) { g_state.self_written[key] = *stamp; }
        else
        {
            g_state.self_written.erase(key);
        }
    }

    void set_open_scene(const fs::path& path)
    {
        g_state.open_scene.clear();
        if (path.empty()) { return; }

        for (const root_t& root : g_state.roots)
        {
            if (root.is_engine) { continue; }
            g_state.open_scene = vfs_name_for(normalise(path), normalise(root.dir), root.vfs_prefix);
        }
    }

    namespace
    {
        void finish_cook()
        {
            const cook_outcome_t outcome = g_state.cook.get();
            g_state.cook = {};
            g_state.batch.clear();

            if (!outcome.error.empty()) { TAU_LOG_ERROR("ASSET_WATCH", "Could not cook: {}", outcome.error); }
            merge_locations(outcome.locations);
            apply_reloads(outcome);

            // the named ones too: a source moved before the cook read it failed there and is in no report
            std::vector<std::string> touched = std::exchange(g_state.batch_vfs, {});
            touched.insert(touched.end(), outcome.reload.begin(), outcome.reload.end());
            asset_files::after_cook(touched);
        }

        // blocks the caller: cook_now, and saves while no project is watched
        void cook_on_caller(std::vector<fs::path> files)
        {
            asset_files::write_pending_map(true);

            asset_cook::cook_report_t report;
            std::string err;
            if (!asset_cook::cook_assets(files, err, &report))
            {
                TAU_LOG_ERROR("ASSET_WATCH", "Could not cook: {}", err);
            }
            merge_locations(report.locations);
        }

        void start_cook(std::vector<fs::path> changed, bool wait)
        {
            std::vector<fs::path> game_files;
            std::vector<fs::path> engine_files;
            std::unordered_set<std::string> saved;
            const auto add = [&](const fs::path& path)
            {
                const root_t* root = root_for(path);
                if (root == nullptr) { return false; }

                std::vector<fs::path>& files = root->is_engine ? engine_files : game_files;
                if (std::find(files.begin(), files.end(), path) == files.end()) { files.push_back(path); }
                return true;
            };

            if (!changed.empty())
            {
                TAU_LOG_INFO("ASSET_WATCH", "{} file(s) changed on disk, reimporting", changed.size());
            }
            for (const fs::path& path : changed)
            {
                const fs::path source = source_of_meta(path);
                add(source.empty() ? path : fs::path(normalise(source)));
            }
            for (const fs::path& path : g_state.edited) { add(path); }
            g_state.edited.clear();

            std::vector<std::string> reload_always;
            for (const std::string& path : g_state.reload_always)
            {
                const root_t* root = root_for(path);
                if (root) { reload_always.push_back(vfs_name_for(path, root->dir, root->vfs_prefix)); }
            }
            g_state.reload_always.clear();

            for (const fs::path& path : g_state.saved)
            {
                const root_t* root = root_for(path);
                if (!root || !add(path)) { continue; }

                const std::string name = vfs_name_for(path, root->dir, root->vfs_prefix);
                const bool outside = std::find(reload_always.begin(), reload_always.end(), name) != reload_always.end();
                if (!outside) { saved.insert(name); }
            }
            g_state.saved.clear();

            const bool full = std::exchange(g_state.full_cook, false);
            if (game_files.empty() && engine_files.empty() && !full) { return; }

            for (const std::vector<fs::path>* files : {&game_files, &engine_files})
            {
                for (const fs::path& path : *files)
                {
                    g_state.batch.push_back(path.generic_string());
                    if (const root_t* root = root_for(path))
                    {
                        g_state.batch_vfs.push_back(vfs_name_for(path, root->dir, root->vfs_prefix));
                    }
                }
            }

            g_state.cook_cancel = std::make_shared<tau::os::process_cancel_t>();
            g_state.cook = std::async(std::launch::async, &cook_batch, std::move(game_files), std::move(engine_files),
                                      std::move(saved), std::move(reload_always), full, g_state.cook_cancel);
            if (wait) { finish_cook(); }
        }
    } // namespace

    bool cooking() { return g_state.cook.valid(); }

    bool pending(const fs::path& source)
    {
        const std::string key = normalise(source);
        const auto has = [&](const auto& list) { return std::find(list.begin(), list.end(), key) != list.end(); };
        return has(g_state.batch) || has(g_state.saved) || has(g_state.edited) || g_state.settling.contains(key);
    }

    void cook_saved(std::span<const fs::path> sources)
    {
        if (!g_state.running)
        {
            cook_on_caller(std::vector<fs::path>(sources.begin(), sources.end()));
            return;
        }

        for (const fs::path& source : sources)
        {
            const std::string key = normalise(source);
            ignore_own_write(source);
            if (std::find(g_state.saved.begin(), g_state.saved.end(), fs::path(key)) == g_state.saved.end())
            {
                g_state.saved.emplace_back(key);
            }
        }
    }

    void cook_edited(std::span<const fs::path> sources)
    {
        if (!g_state.running)
        {
            cook_on_caller(std::vector<fs::path>(sources.begin(), sources.end()));
            return;
        }

        for (const fs::path& source : sources)
        {
            const fs::path key = normalise(source);
            if (std::find(g_state.edited.begin(), g_state.edited.end(), key) == g_state.edited.end())
            {
                g_state.edited.push_back(key);
            }
        }
    }

    void flush()
    {
        if (g_state.cook.valid()) { finish_cook(); }
        asset_files::write_pending_map(true);
        if (!g_state.saved.empty() || !g_state.edited.empty()) { start_cook({}, true); }
    }

    void cook_now(const fs::path& source)
    {
        // its process ends first, its reloads still come at the next tick
        if (g_state.cook.valid()) { g_state.cook.wait(); }

        const fs::path key = normalise(source);
        std::erase(g_state.edited, key);
        std::erase(g_state.saved, key);
        cook_on_caller({key});
    }

    void tick()
    {
        if (!g_state.running) { return; }

        // a finished cook first, so its reloads land before a new one starts
        if (g_state.cook.valid() && g_state.cook.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        {
            finish_cook();
        }

        const clock_t::time_point now = clock_t::now();
        if (now - g_state.last_poll < POLL_INTERVAL) { return; }
        g_state.last_poll = now;

        g_candidates.clear();
        for (root_t& root : g_state.roots) { root.backend->collect(g_candidates); }

        // the backend only nominates, the stat decides, which keeps coalesced or duplicate events harmless
        for (const fs::path& candidate : g_candidates)
        {
            if (!is_watched(candidate)) { continue; }

            std::error_code ec;
            if (!fs::exists(candidate, ec))
            {
                if (candidate.extension() == ".slang") { g_state.full_cook = true; }
                continue;
            }

            const std::optional<stamp_t> stamp = stamp_of(candidate);
            if (!stamp) { continue; }

            pending_t& pending = g_state.settling[normalise(candidate)];
            if (!(pending.stamp == *stamp))
            {
                pending.stamp = *stamp;
                pending.last_moved = now;
            }
        }

        if (g_state.cook.valid()) { return; } // one cook at a time; the rest keeps settling

        // the batch's cooker reads the map: the editor's moves go in first, after any outside cook
        if (!asset_files::write_pending_map(false)) { return; }

        std::vector<fs::path> ready;
        take_settled(ready);

        start_cook(std::move(ready), false);
    }
} // namespace tau::editor::asset_watch
