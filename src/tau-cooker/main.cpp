#include "tau-cooker/cache_manager.h"
#include "tau-cooker/class_list.h"
#include "tau-cooker/cookers.h"
#include "tau-cooker/graph_kernels.h"
#include "tau-cooker/shader_cooker.h"
#include "tau-cooker/texture_cooker.h"
#include "tau/asset.h"
#include "tau/asset_sources.h"
#include "tau/asset_types.h"
#include "tau/assets/class_list_format.h"
#include "tau/assets/import_settings.h"
#include "tau/assets/shader.h"
#include "tau/log.h"
#include "tau/nodes/library.h"
#include "tau/os.h"
#include "tau/particles/compile.h"
#include "tau/particles/pixels.h"
#include "tau/project.h"
#include "tau/reflection.h"
#include "tau/vfs.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__SANITIZE_ADDRESS__) || defined(__has_feature)
    #if __has_feature(address_sanitizer) || defined(__SANITIZE_ADDRESS__)
extern "C" const char* __asan_default_options() { return "alloc_dealloc_mismatch=0"; }
    #endif
#endif

namespace fs = std::filesystem;

namespace
{
    struct source_t
    {
        fs::path path;
        std::string rel_path;
    };

    struct cook_run_t
    {
        tau::cooker::cook_env_t env;
        std::string output_dir = ".tau";
        // beside the output dir: generated/, logs/ and the lock
        std::string root_dir;
        // cook exactly these sources instead of walking the input dirs
        // references resolve through the guid map a previous full cook left on disk
        // repeatable, so a batch pays the ~240 ms process start once
        std::vector<std::string> single_files;
        // the particle effects' graphs and nothing else
        bool graphs_only = false;
        // effects as the editor has them, not yet in their files (cook_env_t::unsaved)
        std::string unsaved_path;
        // where to write the sources this run cooked, dependents included, for the editor to reload
        std::string report_path;

        std::string project_file;
        // --project's, its runtime part written beside the guid map
        std::optional<tau::project_t> project;
        // --jobs: at most this many cooks or shader workers side by side, 0: by cores and memory
        u32 jobs = 0;

        std::vector<source_t> sources;
        std::vector<fs::path> changed_includes;

        std::vector<std::pair<std::string, tau::asset_guid_t>> guid_map;
        bool guid_map_dirty = false;

        std::unordered_set<std::string> expected_outputs;
        std::unordered_set<std::string> live_cache_keys;

        // vfs paths of what this run cooked, for the editor to reload
        std::vector<std::string> reload;
        bool any_failed = false;

        std::vector<tau::cooker::classes::class_t> classes;
        std::string class_module;
        bool classes_changed = false;
        // engine passes cooked against this run's classes, by their shader's guid
        std::vector<tau::asset_guid_t> overrides;

        // what the effects' graphs may use
        tau::nodes::library_t nodes;
        bool nodes_changed = false;
        // some node file is broken: the last library, and kernels already there stay as they are
        bool nodes_broken = false;
        tau::cooker::graphs::graphs_t graphs;
        // what the compiler said of their nodes
        std::vector<tau::cooker::graphs::issue_t> graph_issues;
        bool pixels_failed = false;
        bool pixels_changed = false;

        bool full() const { return single_files.empty() && !graphs_only; }
        std::string vfs_prefix() const { return tau::vfs::asset_prefix(env.name_space); }
        std::string map_file() const { return output_dir + "/" + std::string(tau::assets::GUID_MAP_FILE); }
    };

    // a throw while cooking one asset (a wrong JSON type in a hand edited file) fails that asset, not the run
    template <typename F>
    bool guarded(const std::string& path, F&& body)
    {
        try
        {
            body();
            return true;
        }
        catch (const std::exception& e)
        {
            TAU_LOG_ERROR("ASSET_COOKER", "Could not cook {}: {}", path, e.what());
            return false;
        }
    }

    void parse_args(i32 argc, char** argv, cook_run_t& run)
    {
        for (i32 i = 1; i < argc; i++)
        {
            const std::string arg = argv[i];
            if (arg == "-i" && i + 1 < argc) { run.env.input_dirs.push_back(argv[++i]); }
            else if (arg == "-I" && i + 1 < argc) { run.env.include_dirs.push_back(argv[++i]); }
            else if (arg == "-o" && i + 1 < argc) { run.output_dir = argv[++i]; }
            else if ((arg == "-n" || arg == "--namespace") && i + 1 < argc) { run.env.name_space = argv[++i]; }
            else if (arg == "--file" && i + 1 < argc) { run.single_files.emplace_back(argv[++i]); }
            else if (arg == "--graphs") { run.graphs_only = true; }
            else if (arg == "--unsaved" && i + 1 < argc) { run.unsaved_path = argv[++i]; }
            else if (arg == "--report" && i + 1 < argc) { run.report_path = argv[++i]; }
            else if (arg == "--project" && i + 1 < argc) { run.project_file = argv[++i]; }
            else if (arg == "--jobs" && i + 1 < argc)
            {
                run.jobs = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
            }
        }
    }

    // every dir in one spelling (absolute, canonical, forward slashes), as paths built from them are cache keys
    // xmake and the editor spell the same dir differently, which split one file into two keys
    void canonicalize_dirs(cook_run_t& run)
    {
        auto canonical = [](std::string& dir)
        {
            std::error_code ec;
            const fs::path resolved = fs::weakly_canonical(fs::absolute(dir, ec), ec);
            if (!ec) { dir = resolved.generic_string(); }
        };
        for (std::string& dir : run.env.input_dirs) { canonical(dir); }
        for (std::string& dir : run.env.include_dirs) { canonical(dir); }
        canonical(run.output_dir);

        const std::string parent = fs::path(run.output_dir).parent_path().generic_string();
        run.root_dir = parent.empty() ? "." : parent;

        // beside the cooked trees, never shipped
        run.env.generated_dir = run.root_dir + "/generated/" + run.env.name_space;
        run.class_module = run.env.generated_dir + "/" + std::string(tau::CLASS_MODULE_NAME) + ".slang";
    }

    // {"<source>": {"type": .., "fields": ..}, ..}
    bool read_unsaved(cook_run_t& run)
    {
        if (run.unsaved_path.empty()) { return true; }
        std::ifstream file(run.unsaved_path);
        const nlohmann::json json = nlohmann::json::parse(file, nullptr, false);
        if (!json.is_object())
        {
            TAU_LOG_ERROR("ASSET_COOKER", "--unsaved {} could not be read", run.unsaved_path);
            return false;
        }
        for (const auto& [source, asset] : json.items())
        {
            std::error_code ec;
            run.env.unsaved.emplace(fs::weakly_canonical(source, ec).generic_string(), asset);
        }
        return true;
    }

    // every run, full or not: the list must name every class whatever was named
    bool prepare_classes(cook_run_t& run)
    {
        if (!tau::cooker::classes::discover(run.env, run.classes)) { return false; }

        for (const tau::cooker::classes::class_t& c : run.classes)
        {
            std::error_code ec;
            run.env.class_names[fs::weakly_canonical(c.source, ec).generic_string()] = {c.name, c.shaded};
            run.env.class_order.push_back(c.name);
        }

        // a changed module recooks its importers: a full run through the cache, a named run through its dependents
        const tau::cooker::classes::write_e module = tau::cooker::classes::write_module(run.classes, run.class_module);
        if (module == tau::cooker::classes::write_e::FAILED) { return false; }
        if (module == tau::cooker::classes::write_e::WRITTEN)
        {
            TAU_LOG_INFO("ASSET_COOKER", "The material class list changed, recooking the passes that import it");
            run.classes_changed = true;
            run.changed_includes.emplace_back(run.class_module);
        }
        return true;
    }

    // same path building as the walk, so guid map key, output path and cache entry agree
    std::optional<source_t> place(const cook_run_t& run, const std::string& named)
    {
        std::error_code ec;
        const fs::path file = fs::weakly_canonical(named, ec);

        for (const std::string& dir : run.env.input_dirs)
        {
            const fs::path root = fs::weakly_canonical(dir, ec);
            const std::string rel = fs::relative(file, root, ec).generic_string();

            if (ec || rel.empty() || rel == "." || rel.rfind("..", 0) == 0) { continue; }

            return source_t{fs::path(dir) / rel, rel};
        }

        return std::nullopt;
    }

    bool in_include_dir(const cook_run_t& run, const std::string& named)
    {
        for (const std::string& dir : run.env.include_dirs)
        {
            std::error_code ec;
            const std::string rel =
                fs::relative(fs::weakly_canonical(named, ec), fs::weakly_canonical(dir, ec), ec).generic_string();
            if (!ec && !rel.empty() && rel.rfind("..", 0) != 0) { return true; }
        }
        return false;
    }

    bool collect_named(cook_run_t& run)
    {
        for (const std::string& named : run.single_files)
        {
            std::optional<source_t> placed = place(run, named);

            if (!placed)
            {
                if (in_include_dir(run, named))
                {
                    run.changed_includes.emplace_back(named);
                    continue;
                }

                TAU_LOG_ERROR("ASSET_COOKER", "--file {} is not inside any -i or -I directory", named);
                return false;
            }

            // a file of no asset type (a glTF buffer, a shader include) recooks what read it, like an include
            if (tau::assets::type_by_path(placed->rel_path) == nullptr)
            {
                run.changed_includes.emplace_back(named);
                continue;
            }

            run.sources.push_back(*placed);
        }

        if (!run.sources.empty())
        {
            TAU_LOG_INFO("ASSET_COOKER", "Cooking {} named asset(s), first: {}", run.sources.size(),
                         run.sources[0].rel_path);
        }
        return true;
    }

    // a named file brings what was built from it, found through the sources the cache recorded
    void collect_dependents(cook_run_t& run, const tau::cooker::asset_cache_t& cache)
    {
        std::vector<fs::path> changed = run.changed_includes;
        for (const source_t& source : run.sources) { changed.push_back(source.path); }

        std::vector<std::string> known;
        for (const source_t& source : run.sources)
        {
            std::error_code ec;
            known.push_back(fs::weakly_canonical(source.path, ec).generic_string());
        }

        for (const std::string& dependent : cache.sources_depending_on(changed))
        {
            std::error_code ec;
            const std::string canonical = fs::weakly_canonical(dependent, ec).generic_string();
            if (std::find(known.begin(), known.end(), canonical) != known.end()) { continue; }

            std::optional<source_t> placed = place(run, dependent);
            if (!placed) { continue; }

            TAU_LOG_INFO("ASSET_COOKER", "Also checking {}: it was built from a named file", placed->rel_path);
            known.push_back(canonical);
            run.sources.push_back(*placed);
        }
    }

    void collect_walk(cook_run_t& run)
    {
        for (const std::string& dir : run.env.input_dirs)
        {
            if (!fs::exists(dir)) { continue; }

            TAU_LOG_INFO("ASSET_COOKER", "Scanning for assets: {}", dir);

            std::error_code ec;
            fs::recursive_directory_iterator it(dir, ec);
            for (const fs::recursive_directory_iterator end; !ec && it != end; it.increment(ec))
            {
                if (!it->is_regular_file(ec)) { continue; }

                // only what the cooker can build is an asset, other files get no guid or stray .meta
                const std::string rel = fs::relative(it->path(), dir, ec).generic_string();
                if (ec || tau::assets::type_by_path(rel) == nullptr) { continue; }

                run.sources.push_back({it->path(), rel});
            }
            // a source missed would read as deleted: its output swept, its guid dropped
            if (ec)
            {
                TAU_LOG_ERROR("ASSET_COOKER", "Could not walk {}: {}", dir, ec.message());
                run.any_failed = true;
            }
        }

        // one order on every file system: of two sources sharing a guid, the same one keeps it
        std::sort(run.sources.begin(), run.sources.end(),
                  [](const source_t& a, const source_t& b) { return a.path < b.path; });
    }

    // a guid already held by another asset that still exists: this source is a copy made outside the editor
    enum class holder_e : u8
    {
        NONE,
        OTHER,
        // one file under two names: a case-only rename's old spelling on a case-insensitive disk, or a link
        SAME_FILE,
    };

    // each component as its folder lists it: a case-insensitive disk opens any spelling
    bool spelled_as_on_disk(const fs::path& path, const std::string& rel_path)
    {
        const fs::path rel(rel_path);
        fs::path dir = path;
        for (auto it = rel.begin(); it != rel.end(); it++) { dir = dir.parent_path(); }

        for (const fs::path& part : rel)
        {
            bool listed = false;
            std::error_code ec;
            for (fs::directory_iterator it(dir, ec), end; !ec && it != end && !listed; it.increment(ec))
            {
                listed = it->path().filename().native() == part.native();
            }
            if (!listed) { return false; }
            dir /= part;
        }
        return true;
    }

    // who else the map gives this guid to
    holder_e holder_of(const cook_run_t& run, const std::string& key, tau::asset_guid_t guid, const fs::path& source)
    {
        const std::string owner = tau::assets::location_of(guid);
        if (owner.empty() || owner == key) { return holder_e::NONE; }
        if (!owner.starts_with(run.vfs_prefix())) { return holder_e::OTHER; }

        // its parts sit under the model's path
        const std::optional<tau::assets::sub_asset_path_t> part = tau::assets::split_sub_asset(owner);
        const fs::path owner_source = tau::cooker::resolve_source(run.env, std::string(part ? part->model : owner));
        if (owner_source.empty()) { return holder_e::NONE; }

        std::error_code ec;
        return fs::equivalent(owner_source, source, ec) ? holder_e::SAME_FILE : holder_e::OTHER;
    }

    void assign_guids(cook_run_t& run)
    {
        // engine assets a game references: the engine's own tree beside this cooker holds their map
        if (run.env.name_space != tau::vfs::ENGINE_NS)
        {
            const fs::path engine_map =
                tau::os::executable_dir() / "assets" / tau::vfs::ENGINE_NS / tau::assets::GUID_MAP_FILE;
            tau::assets::read_guid_map(engine_map.generic_string());
        }

        // what a previous cook of this tree recorded
        nlohmann::json existing_map;
        const std::string map_path = run.map_file();
        if (fs::exists(map_path))
        {
            std::ifstream map_file(map_path);
            const std::string text((std::istreambuf_iterator<char>(map_file)), std::istreambuf_iterator<char>());
            existing_map = nlohmann::json::parse(text, nullptr, false);
            tau::assets::merge_guid_map(text);
        }

        // a full walk always rewrites the map, only it knows which entries lost their source
        // a single file run rewrites only for a new asset, as the cost grows with the project
        run.guid_map_dirty = run.full();

        const auto record = [&](const std::string& key, tau::asset_guid_t guid)
        {
            run.guid_map.emplace_back(key, guid);
            tau::assets::set_location(key, guid);

            // the old spelling of the same guid rewrites the map too
            const auto old = existing_map.is_object() ? existing_map.find(key) : existing_map.end();
            if (old == existing_map.end() || !old->is_string() ||
                old->get<std::string>() != tau::assets::guid_text(guid))
            {
                run.guid_map_dirty = true;
            }
        };

        // a source without a saved guid is not cooked: its references would break on the next run
        const std::string prefix = run.vfs_prefix();
        std::erase_if(
            run.sources,
            [&](const source_t& source)
            {
                const std::string key = prefix + source.rel_path;
                const std::string path = source.path.generic_string();

                // moved or deleted since the run was started (the editor cooks its new place after)
                std::error_code ec;
                if (!fs::exists(source.path, ec))
                {
                    TAU_LOG_INFO("ASSET_COOKER", "{} is gone, not cooked", path);
                    return true;
                }

                // first: listing may hand the source's old guid to a sub-asset
                const tau::asset_type_t* type = tau::assets::type_by_path(source.rel_path);
                const tau::cooker::cooker_t cooker =
                    type ? tau::cooker::cooker_for(type->key) : tau::cooker::cooker_t{};
                std::vector<std::pair<std::string, tau::asset_guid_t>> subs;
                if (cooker.list && !guarded(path, [&] { subs = cooker.list(run.env, path); }))
                {
                    run.any_failed = true;
                    return true;
                }

                tau::asset_guid_t guid = tau::asset_sources::find_or_create_guid(path);
                if (guid == 0)
                {
                    TAU_LOG_ERROR("ASSET_COOKER", "{} has no guid saved, not cooked", path);
                    run.any_failed = true;
                    return true;
                }

                // both would cook into one file
                // one file under two names: the spelling the disk lists cooks and takes the map entry
                const holder_e holder = holder_of(run, key, guid, source.path);
                if (holder == holder_e::SAME_FILE && !spelled_as_on_disk(source.path, source.rel_path))
                {
                    TAU_LOG_INFO("ASSET_COOKER", "{} is {} under another name, not cooked", path,
                                 tau::assets::location_of(guid));
                    return true;
                }
                if (holder == holder_e::OTHER)
                {
                    const std::string original = tau::assets::location_of(guid);
                    guid = tau::asset_sources::renew_guid(path);
                    if (guid == 0)
                    {
                        TAU_LOG_ERROR("ASSET_COOKER", "{} shares its guid with {}, not cooked", path, original);
                        run.any_failed = true;
                        return true;
                    }
                    TAU_LOG_WARN("ASSET_COOKER", "{} is a copy of {} with its guid, it got a new one", path, original);
                    if (cooker.list && !guarded(path, [&] { subs = cooker.list(run.env, path); }))
                    {
                        run.any_failed = true;
                        return true;
                    }
                }

                for (const auto& [name, sub] : subs) { record(key + "/" + name, sub); }
                record(key, guid);
                return false;
            });
    }

    // models first: they set the kind of the images they use before those guess it from the name
    std::unordered_map<std::string, nlohmann::json> prepare_all(cook_run_t& run)
    {
        std::vector<const source_t*> order;
        for (const source_t& source : run.sources) { order.push_back(&source); }
        std::stable_sort(order.begin(), order.end(),
                         [](const source_t* a, const source_t* b)
                         {
                             const tau::asset_type_t* ta = tau::assets::type_by_path(a->rel_path);
                             const tau::asset_type_t* tb = tau::assets::type_by_path(b->rel_path);
                             return (ta && ta->has_sub_assets) > (tb && tb->has_sub_assets);
                         });

        std::unordered_map<std::string, nlohmann::json> metas;
        for (const source_t* source : order)
        {
            const tau::asset_type_t* type = tau::assets::type_by_path(source->rel_path);
            const tau::cooker::cooker_t cooker = type ? tau::cooker::cooker_for(type->key) : tau::cooker::cooker_t{};
            if (!cooker.prepare) { continue; }

            const std::string path = source->path.generic_string();
            if (!guarded(path, [&] { metas[path] = cooker.prepare(run.env, path); })) { run.any_failed = true; }
        }
        return metas;
    }

    struct cook_job_t
    {
        std::string path;
        std::string out;
        std::string settings;
        std::string identity;
        const tau::asset_type_t* type = nullptr;
        tau::cooker::cooker_t cooker;
        tau::cooker::cook_result_t result;
        tau::cooker::file_hashes_t before;
    };

    enum class shader_role_e : u8
    {
        // recorded like the other types
        SOURCE,
        // the engine shader it stands in for
        CLASS_PASS,
        // generated from an effect's graph
        GRAPH,
        // and from every effect's steps of Pixel
        PIXELS,
    };

    // what cook_all, the class passes and the graphs want built: one batch cooks them all (shader_cooker.h)
    struct shader_cook_t
    {
        cook_job_t asset;
        shader_role_e role = shader_role_e::SOURCE;
        tau::asset_guid_t guid = 0;
        std::string vfs_path;
    };

    // a cook's result into the run and the cache, on the main thread
    void record(cook_run_t& run, tau::cooker::asset_cache_t& cache, cook_job_t& job)
    {
        tau::cooker::cook_result_t& result = job.result;
        if (!job.type->guid_in_source)
        {
            const fs::path meta_dep = tau::asset_sources::meta_path(job.path);
            if (std::find(result.deps.begin(), result.deps.end(), meta_dep) == result.deps.end())
            {
                result.deps.push_back(meta_dep);
            }
        }

        for (const fs::path& extra : result.outputs) { run.expected_outputs.insert(extra.generic_string()); }

        if (!result.ok)
        {
            run.any_failed = true;
            run.expected_outputs.insert(job.out);
            return;
        }

        if (!result.produced_output)
        {
            cache.mark_non_output(job.path, result.deps, job.identity, &job.before);
            run.live_cache_keys.insert(job.path);
            return;
        }

        run.expected_outputs.insert(job.out);
        cache.update_cache(job.out, result.deps, job.identity, job.path, job.settings, result.outputs, &job.before);
        cache.remember_source(job.out, job.path);
        const std::string vfs_path = tau::cooker::vfs_of(run.env, job.path);
        if (!vfs_path.empty()) { run.reload.push_back(vfs_path); }
    }

    // as many workers as the largest cook's estimate fits into the budget: any set of them fits
    // fewer workers, more encoder threads each
    u32 memory_bound_workers(const cook_run_t& run, const std::vector<cook_job_t>& jobs)
    {
        u64 largest = 0;
        for (const cook_job_t& job : jobs)
        {
            if (!job.cooker.working_set) { continue; }
            // a bad meta fails the cook itself, with its error
            try
            {
                largest = std::max(largest, job.cooker.working_set(run.env, job.path));
            }
            catch (const std::exception&)
            {
            }
        }
        if (largest == 0) { return UINT32_MAX; }

        const u64 budget = tau::cooker::memory_budget();
        const u64 fit = std::max<u64>(1, budget / largest);
        if (fit < jobs.size())
        {
            TAU_LOG_INFO("ASSET_COOKER", "{} cooks side by side: ~{} MB each, {} MB budget", fit, largest >> 20,
                         budget >> 20);
        }
        return static_cast<u32>(std::min<u64>(fit, UINT32_MAX));
    }

    // independent cooks side by side, each with a share of the cores
    void cook_parallel(const cook_run_t& run, std::vector<cook_job_t>& jobs)
    {
        if (jobs.empty()) { return; }

        tau::cooker::texture::init_encoder();
        const u32 cores = std::max(1u, std::thread::hardware_concurrency());
        // beside another cook one at a time, on every core
        tau::os::file_lock_t turn;
        const bool side_by_side = jobs.size() > 1 && tau::cooker::take_turn(turn, false);
        const u32 workers = !side_by_side
                                ? 1
                                : std::min({cores, static_cast<u32>(jobs.size()), memory_bound_workers(run, jobs),
                                            run.jobs > 0 ? run.jobs : UINT32_MAX});

        std::atomic<size_t> next{0};
        auto work = [&]()
        {
            tau::cooker::cook_env_t env = run.env;
            for (size_t i = next++; i < jobs.size(); i = next++)
            {
                // the last ones take the cores the finished workers leave
                const u32 sharing = std::min(workers, static_cast<u32>(jobs.size() - i));
                env.threads = (cores + sharing - 1) / sharing;

                cook_job_t& job = jobs[i];
                if (!guarded(job.path, [&] { job.result = job.cooker.cook(env, job.path, job.out); }))
                {
                    job.result = {};
                }
            }
        };

        std::vector<std::thread> threads;
        for (u32 t = 1; t < workers; t++) { threads.emplace_back(work); }
        work();
        for (std::thread& thread : threads) { thread.join(); }
        tau::os::unlock_file(turn);
    }

    // pass two: cook, every reference resolves to a guid now; shaders go to the run's shader batch
    void cook_all(cook_run_t& run, tau::cooker::asset_cache_t& cache, std::vector<shader_cook_t>& shaders)
    {
        fs::create_directories(run.output_dir);

        const std::unordered_map<std::string, nlohmann::json> prepared = prepare_all(run);
        std::vector<cook_job_t> parallel;

        for (const source_t& source : run.sources)
        {
            const std::string path = source.path.generic_string();

            const tau::asset_type_t* type = tau::assets::type_by_path(source.rel_path);
            if (type == nullptr) { continue; }

            const tau::cooker::cooker_t cooker = tau::cooker::cooker_for(type->key);
            const bool shader = type->id == tau::get_type_id<tau::shader_t>();
            if (cooker.cook == nullptr && !shader) { continue; }
            const std::string identity = cooker.identity ? cooker.identity() : std::string{};

            // last cook produced nothing and nothing it reads changed
            if (cache.is_known_non_output(path, identity))
            {
                run.live_cache_keys.insert(path);
                continue;
            }

            const std::string name =
                tau::assets::cooked_name(type->id, tau::assets::guid_of(run.vfs_prefix() + source.rel_path));
            if (name.empty()) { continue; }
            const std::string out = run.output_dir + "/" + name;

            const auto prepared_meta = prepared.find(path);
            const nlohmann::json meta = prepared_meta != prepared.end() ? prepared_meta->second
                                        : type->guid_in_source          ? nlohmann::json::object()
                                                                        : tau::asset_sources::read_meta(path);
            std::string settings;
            const auto fingerprint = [&]
            {
                settings = tau::import_settings::fingerprint(type->id, run.env.import_defaults, meta, path) +
                           (cooker.other_settings ? cooker.other_settings(run.env) : std::string{});
            };
            if (!guarded(path, fingerprint))
            {
                run.any_failed = true;
                continue;
            }

            // a moved source keeps its cook
            cache.follow_source(out, path);

            tau::cooker::file_hashes_t before;
            if (!cache.needs_cooking(out, {fs::path(path)}, identity, settings, &before))
            {
                // entries from before sources were recorded get them here
                // so dependents and moves are found without a recook
                cache.remember_source(out, path);
                run.expected_outputs.insert(out);
                for (const std::string& extra : cache.outputs_of(out)) { run.expected_outputs.insert(extra); }

                // named because it changed: another process may have cooked it since, the caller reloads it anyway
                if (!run.full())
                {
                    if (const std::string vfs = tau::cooker::vfs_of(run.env, path); !vfs.empty())
                    {
                        run.reload.push_back(vfs);
                    }
                }
                continue;
            }

            cook_job_t job{path, out, settings, identity, type, cooker, {}, std::move(before)};
            if (shader)
            {
                shaders.push_back({std::move(job)});
                continue;
            }
            if (cooker.parallel)
            {
                parallel.push_back(std::move(job));
                continue;
            }
            if (!guarded(path, [&] { job.result = cooker.cook(run.env, path, out); })) { job.result = {}; }
            record(run, cache, job);
        }

        cook_parallel(run, parallel);
        for (cook_job_t& job : parallel) { record(run, cache, job); }
    }

    // engine shaders importing a class module, cooked against this run's classes into .classes/
    // checked in every run: the cache skips what did not change, the rest are known non-outputs
    void collect_class_passes(cook_run_t& run, tau::cooker::asset_cache_t& cache, std::vector<shader_cook_t>& shaders)
    {
        const tau::cooker::cooker_t shader_cooker = tau::cooker::cooker_for("shader");
        const std::string identity = shader_cooker.identity();

        for (const std::string& dir : run.env.include_dirs)
        {
            std::error_code ec;
            if (!fs::is_directory(dir, ec)) { continue; }

            for (fs::recursive_directory_iterator it(dir, ec), end; it != end; it.increment(ec))
            {
                if (ec || !it->is_regular_file(ec) || it->path().extension() != ".slang") { continue; }

                const std::string source = it->path().generic_string();
                const std::string rel = fs::relative(it->path(), dir, ec).generic_string();
                // named like the engine's own cook of the pass, which this one stands in for
                const tau::asset_guid_t guid = tau::asset_sources::find_or_create_guid(source);
                const std::string name = tau::assets::cooked_name(tau::get_type_id<tau::shader_t>(), guid);
                if (name.empty())
                {
                    TAU_LOG_ERROR("ASSET_COOKER", "{} has no guid saved, its class pass is not cooked", source);
                    run.any_failed = true;
                    continue;
                }
                const std::string out = run.output_dir + "/" + std::string(tau::CLASS_LIST_DIR) + "/" + name;

                if (cache.is_known_non_output(source, identity))
                {
                    run.live_cache_keys.insert(source);
                    continue;
                }
                tau::cooker::file_hashes_t before;
                if (!cache.needs_cooking(out, {it->path()}, identity, {}, &before))
                {
                    run.expected_outputs.insert(out);
                    run.overrides.push_back(guid);
                    continue;
                }

                shader_cook_t& pass = shaders.emplace_back();
                pass.asset = {source, out, {}, identity, nullptr, shader_cooker, {}, std::move(before)};
                pass.role = shader_role_e::CLASS_PASS;
                pass.guid = guid;
                pass.vfs_path = tau::vfs::asset_path(tau::vfs::ENGINE_NS, rel);
            }
        }
    }

    // search paths of every shader cook
    std::vector<std::string> shader_dirs(const cook_run_t& run)
    {
        std::vector<std::string> dirs = run.env.input_dirs;
        dirs.insert(dirs.end(), run.env.include_dirs.begin(), run.env.include_dirs.end());
        dirs.push_back(run.env.generated_dir);
        return dirs;
    }

    // the functions the graphs may use, read again when one of their files changed
    void prepare_nodes(cook_run_t& run, tau::cooker::asset_cache_t& cache)
    {
        const std::string out =
            run.output_dir + "/" + std::string(tau::CLASS_LIST_DIR) + "/" + std::string(tau::nodes::LIBRARY_FILE);
        run.expected_outputs.insert(out);
        const std::vector<std::string> files = tau::cooker::graphs::node_files(run.env);
        std::string names;
        for (const std::string& path : files) { names += tau::cooker::vfs_of(run.env, path) + "\n"; }
        const std::string identity = "nodes2." + tau::cooker::shader::identity();

        std::error_code ec;
        std::string bytes;
        if (fs::exists(out, ec))
        {
            std::ifstream file(out, std::ios::binary);
            bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        }
        std::vector<tau::nodes::def_t> functions;
        const bool readable =
            tau::nodes::read_functions({reinterpret_cast<const u8*>(bytes.data()), bytes.size()}, functions);

        tau::cooker::file_hashes_t before;
        const std::vector<fs::path> sources(files.begin(), files.end());
        if (cache.needs_cooking(out, sources, identity, names, &before) || !readable)
        {
            std::vector<tau::nodes::def_t> read;
            std::vector<fs::path> deps;
            if (!tau::cooker::shader::read_nodes(shader_dirs(run), files, read, deps))
            {
                run.any_failed = true;
                run.nodes_broken = true;
            }
            else
            {
                const std::vector<u8> written = tau::nodes::write_functions(read);
                const std::string_view text(reinterpret_cast<const char*>(written.data()), written.size());
                if (text != bytes)
                {
                    run.nodes_changed = tau::os::write_file_atomic(out, text);
                    run.any_failed = run.any_failed || !run.nodes_changed;
                }
                cache.update_cache(out, deps, identity, {}, names, {}, &before);
                functions = std::move(read);
            }
        }
        run.nodes = tau::nodes::make_library(std::move(functions));
    }

    // code the cooker made: its hash is its guid
    void collect_generated(cook_run_t& run, tau::cooker::asset_cache_t& cache, std::vector<shader_cook_t>& shaders,
                           shader_role_e role, u64 hash, const std::string& source, const std::string& vfs_path,
                           bool tell)
    {
        const std::string known = tau::assets::location_of(hash);
        const std::string out =
            run.output_dir + "/" + tau::assets::cooked_name(tau::get_type_id<tau::shader_t>(), hash);
        run.expected_outputs.insert(out);
        if (known.empty()) { run.guid_map_dirty = true; }
        if (run.full() || known.empty() || tell) { run.guid_map.emplace_back(vfs_path, hash); }
        tau::assets::set_location(vfs_path, hash);

        const tau::cooker::cooker_t cooker = tau::cooker::cooker_for("shader");
        const std::string identity = cooker.identity();
        tau::cooker::file_hashes_t before;
        std::error_code ec;
        if (!cache.needs_cooking(out, {fs::path(source)}, identity, {}, &before) ||
            (run.nodes_broken && fs::exists(out, ec)))
        {
            // another process may have cooked them
            if (tell) { run.reload.push_back(vfs_path); }
            return;
        }
        shader_cook_t& cook = shaders.emplace_back();
        cook.asset = {source, out, {}, identity, nullptr, cooker, {}, std::move(before)};
        cook.role = role;
        cook.guid = hash;
        cook.vfs_path = vfs_path;
    }

    // every effect's graphs, whatever was named: a changed node, include or effect shows in their code or its deps
    void collect_graphs(cook_run_t& run, tau::cooker::asset_cache_t& cache, std::vector<shader_cook_t>& shaders)
    {
        std::vector<fs::path> named;
        for (const source_t& source : run.sources) { named.push_back(source.path); }
        const bool all = run.full() || run.nodes_changed;
        if (!tau::cooker::graphs::generate(run.env, run.nodes, named, run.full(), all, run.graphs))
        {
            run.any_failed = true;
        }

        for (const tau::cooker::graphs::code_t& k : run.graphs.kernels)
        {
            const std::string known = tau::assets::location_of(k.hash);
            const std::string vfs_path = tau::particles::detail::kernels_path(run.env.name_space, k.hash);
            // a template as the engine has it: its kernels do
            if (!known.empty() && known != vfs_path && tau::particles::detail::is_kernels_path(known)) { continue; }
            const bool tell = !run.full() && std::ranges::any_of(k.owners, [&run](const tau::cooker::graphs::owner_t& o)
                                                                 { return run.graphs.effects[o.effect].named; });
            collect_generated(run, cache, shaders, shader_role_e::GRAPH, k.hash, k.source, vfs_path, tell);
        }
    }

    std::string pixels_file(const cook_run_t& run)
    {
        return run.output_dir + "/" + std::string(tau::CLASS_LIST_DIR) + "/" +
               std::string(tau::particles::detail::PIXELS_FILE);
    }

    tau::particles::detail::pixel_set_t cooked_pixels(const cook_run_t& run)
    {
        std::ifstream file(pixels_file(run), std::ios::binary);
        const std::string bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        tau::particles::detail::pixel_set_t set;
        tau::particles::detail::read_pixels({reinterpret_cast<const u8*>(bytes.data()), bytes.size()}, set);
        return set;
    }

    // the one shader of all their steps of Pixel
    void collect_pixels(cook_run_t& run, tau::cooker::asset_cache_t& cache, std::vector<shader_cook_t>& shaders)
    {
        run.pixels_failed = false;
        if (!tau::cooker::graphs::write_draw(run.env, run.graphs)) { run.any_failed = true; }
        const u64 hash = run.graphs.draw;
        if (hash == 0) { return; }
        const bool tell = cooked_pixels(run).draw != hash;
        collect_generated(run, cache, shaders, shader_role_e::PIXELS, hash, run.graphs.draw_source,
                          tau::particles::detail::draw_path(run.env.name_space, hash), tell);
    }

    // an effect's nodes at fault, by their names
    void report_issues(cook_run_t& run, const std::vector<tau::cooker::graphs::issue_t>& issues)
    {
        for (const tau::cooker::graphs::issue_t& issue : issues)
        {
            const auto of =
                std::ranges::find(run.graphs.effects, issue.effect, &tau::cooker::graphs::effect_t::vfs_path);
            TAU_LOG_ERROR("PARTICLES", "{}, {}: {}", issue.effect,
                          tau::particles::detail::place_of(of->effect, issue.node, run.nodes), issue.text);
        }
        run.graph_issues.insert(run.graph_issues.end(), issues.begin(), issues.end());
    }

    // which shader draws them and what is in it, once it is there
    void write_pixels(cook_run_t& run)
    {
        const std::string path = pixels_file(run);
        run.expected_outputs.insert(path);
        // the last one goes on
        if (run.pixels_failed) { return; }
        tau::particles::detail::pixel_set_t set = {.draw = run.graphs.draw};
        for (const tau::cooker::graphs::code_t& code : run.graphs.pixels) { set.pixels.push_back(code.hash); }
        if (!tau::cooker::graphs::save_kept(run.env, run.graphs)) { run.any_failed = true; }
        std::error_code ec;
        if (fs::exists(path, ec) && cooked_pixels(run) == set) { return; }
        const std::vector<u8> bytes = tau::particles::detail::write_pixels(set);
        run.pixels_changed =
            tau::os::write_file_atomic(path, {reinterpret_cast<const char*>(bytes.data()), bytes.size()});
        run.any_failed = run.any_failed || !run.pixels_changed;
    }

    // the class scan that built the class list and the compiler agree on a class's source
    bool scan_agrees(const cook_run_t& run, const tau::cooker::shader::job_t& job)
    {
        std::error_code ec;
        const auto listed = run.env.class_names.find(fs::weakly_canonical(job.input_path, ec).generic_string());
        const tau::cooker::cook_env_t::scanned_class_t scanned =
            listed != run.env.class_names.end() ? listed->second : tau::cooker::cook_env_t::scanned_class_t{};
        if (scanned.name != job.class_name)
        {
            TAU_LOG_ERROR("SHADER_COOKER",
                          "{}: the class scan found the class '{}', the compiler '{}'. Keep the attribute right "
                          "before its struct, outside macros",
                          job.input_path, scanned.name, job.class_name);
            return false;
        }
        if (scanned.shaded != job.class_shaded)
        {
            TAU_LOG_ERROR("SHADER_COOKER",
                          "{}: the class scan {} IShadedClass in '{}'s interface list, the compiler {}. Name it in the "
                          "struct's own declaration",
                          job.input_path, scanned.shaded ? "found" : "did not find", job.class_name,
                          job.class_shaded ? "does implement it" : "does not");
            return false;
        }
        return true;
    }

    // what the compiler has against each source by itself, nothing stays of them
    std::vector<std::string> compile_alone(const tau::cooker::shader::batch_t& batch,
                                           std::span<const std::string> sources)
    {
        std::vector<tau::cooker::shader::job_t> jobs(sources.size());
        for (size_t i = 0; i < sources.size(); i++)
        {
            jobs[i].input_path = sources[i];
            jobs[i].output_path = sources[i] + ".cooked";
            jobs[i].quick = true;
        }
        guarded("the shaders one by one", [&] { tau::cooker::shader::cook(batch, jobs); });
        std::vector<std::string> out;
        for (const tau::cooker::shader::job_t& job : jobs)
        {
            const bool cooked = job.status == tau::cooker::shader::cook_status_e::COOKED;
            // a failure without a word is one too
            out.push_back(cooked ? "" : job.diagnostics + "\n");
            std::error_code ec;
            fs::remove(job.output_path, ec);
        }
        return out;
    }

    // every shader of the run in one batch: a kernel pool across files, then each recorded like a serial cook
    // true: some steps of Pixel do not compile, the shader without them is worth a try
    bool cook_shaders(cook_run_t& run, tau::cooker::asset_cache_t& cache, std::vector<shader_cook_t>& shaders)
    {
        if (shaders.empty()) { return false; }
        bool again = false;

        tau::cooker::shader::batch_t batch;
        batch.dirs = shader_dirs(run);
        batch.classes = run.env.class_order;
        batch.max_workers = run.jobs;

        std::vector<tau::cooker::shader::job_t> jobs(shaders.size());
        for (size_t i = 0; i < shaders.size(); i++)
        {
            tau::cooker::shader::job_t& job = jobs[i];
            job.input_path = shaders[i].asset.path;
            job.output_path = shaders[i].asset.out;
            if (shaders[i].role == shader_role_e::CLASS_PASS) { job.require_import = run.class_module; }
            job.quick = shaders[i].role == shader_role_e::GRAPH || shaders[i].role == shader_role_e::PIXELS;
            job.last_ms = cache.kernel_ms(job.output_path);
        }
        if (!guarded("the shader batch", [&] { tau::cooker::shader::cook(batch, jobs); }))
        {
            for (tau::cooker::shader::job_t& job : jobs) { job.status = tau::cooker::shader::cook_status_e::FAILED; }
        }

        for (size_t i = 0; i < shaders.size(); i++)
        {
            shader_cook_t& s = shaders[i];
            tau::cooker::shader::job_t& job = jobs[i];
            std::vector<fs::path> deps = std::move(job.dependencies);
            if (deps.empty()) { deps.emplace_back(job.input_path); }
            const bool cooked = job.status == tau::cooker::shader::cook_status_e::COOKED;

            if (s.role == shader_role_e::SOURCE)
            {
                const bool ok = job.status != tau::cooker::shader::cook_status_e::FAILED && scan_agrees(run, job);
                s.asset.result = {ok, cooked, std::move(deps), {}};
                record(run, cache, s.asset);
                if (ok && cooked) { cache.set_kernel_ms(job.output_path, job.kernel_ms); }
                continue;
            }

            if (s.role == shader_role_e::PIXELS && !cooked)
            {
                run.any_failed = true;
                run.pixels_failed = true;
                // a broken node file fails them all: the last shader stays until it is mended
                if (run.nodes_broken) { continue; }
                const std::vector<tau::cooker::graphs::issue_t> issues = tau::cooker::graphs::drop_failed(
                    run.env, run.nodes, run.graphs, job.diagnostics,
                    [&batch](std::span<const std::string> sources) { return compile_alone(batch, sources); });
                report_issues(run, issues);
                // the others go on without them, if there is anything new to them
                const std::vector<u64> last = cooked_pixels(run).pixels;
                again = !issues.empty() &&
                        std::ranges::any_of(run.graphs.pixels, [&last](const tau::cooker::graphs::code_t& c)
                                            { return std::ranges::find(last, c.hash) == last.end(); });
                continue;
            }

            if (s.role == shader_role_e::GRAPH || s.role == shader_role_e::PIXELS)
            {
                if (!cooked)
                {
                    const auto of = std::ranges::find(run.graphs.kernels, s.guid, &tau::cooker::graphs::code_t::hash);
                    report_issues(run, tau::cooker::graphs::issues_of(run.graphs, run.nodes, *of, job.diagnostics));
                    run.any_failed = true;
                    continue;
                }
                cache.update_cache(s.asset.out, deps, s.asset.identity, s.asset.path, {}, {}, &s.asset.before);
                cache.set_kernel_ms(s.asset.out, job.kernel_ms);
                run.reload.push_back(s.vfs_path);
                continue;
            }

            switch (job.status)
            {
            case tau::cooker::shader::cook_status_e::FAILED:
                run.any_failed = true;
                run.expected_outputs.insert(s.asset.out);
                break;
            case tau::cooker::shader::cook_status_e::SKIPPED:
                cache.forget(s.asset.out);
                cache.mark_non_output(s.asset.path, deps, s.asset.identity, &s.asset.before);
                run.live_cache_keys.insert(s.asset.path);
                break;
            case tau::cooker::shader::cook_status_e::COOKED:
                cache.forget(s.asset.path);
                cache.update_cache(s.asset.out, deps, s.asset.identity, s.asset.path, {}, {}, &s.asset.before);
                cache.set_kernel_ms(s.asset.out, job.kernel_ms);
                run.expected_outputs.insert(s.asset.out);
                run.overrides.push_back(s.guid);
                run.reload.push_back(s.vfs_path);
                break;
            }
        }
        return again;
    }

    void write_class_list(cook_run_t& run)
    {
        const std::string path =
            run.output_dir + "/" + std::string(tau::CLASS_LIST_DIR) + "/" + std::string(tau::CLASS_LIST_FILE);
        run.expected_outputs.insert(path);
        switch (tau::cooker::classes::write_list(run.classes, run.overrides, path))
        {
        case tau::cooker::classes::write_e::SAME: break;
        case tau::cooker::classes::write_e::WRITTEN: run.classes_changed = true; break;
        case tau::cooker::classes::write_e::FAILED: run.any_failed = true; break;
        }
    }

    // full runs only: a single file run's expected_outputs is partial, sweeping on it would delete the cooked tree
    void sweep_orphans(cook_run_t& run, tau::cooker::asset_cache_t& cache)
    {
        if (run.any_failed)
        {
            TAU_LOG_WARN("ASSET_COOKER", "Skipping orphan sweep because something failed to cook");
            return;
        }

        std::vector<fs::path> orphans;
        std::error_code ec;
        fs::recursive_directory_iterator it(run.output_dir, ec);
        for (const fs::recursive_directory_iterator end; !ec && it != end; it.increment(ec))
        {
            if (!it->is_regular_file(ec)) { continue; }

            const std::string filename = it->path().filename().string();
            if (filename == "cooker_cache.json" || filename == tau::assets::GUID_MAP_FILE) { continue; }
            if (run.expected_outputs.contains(it->path().generic_string())) { continue; }

            orphans.push_back(it->path());
        }
        if (ec)
        {
            TAU_LOG_WARN("ASSET_COOKER", "Skipping orphan sweep, {} could not be walked: {}", run.output_dir,
                         ec.message());
            return;
        }

        for (const fs::path& orphan : orphans)
        {
            TAU_LOG_INFO("ASSET_COOKER", "Removing orphaned output (its source is gone): {}", orphan.generic_string());
            cache.forget(orphan.generic_string());

            fs::remove(orphan, ec);
            if (ec) { TAU_LOG_WARN("ASSET_COOKER", "Could not remove {}: {}", orphan.generic_string(), ec.message()); }
        }

        // folders nothing is cooked into any more (path-named trees before guid names), deepest first
        std::vector<fs::path> dirs;
        for (fs::recursive_directory_iterator walk(run.output_dir, ec), end; !ec && walk != end; walk.increment(ec))
        {
            if (walk->is_directory(ec)) { dirs.push_back(walk->path()); }
        }
        std::sort(dirs.begin(), dirs.end(),
                  [](const fs::path& a, const fs::path& b) { return a.native().size() > b.native().size(); });
        for (const fs::path& dir : dirs)
        {
            if (fs::is_empty(dir, ec) && !ec) { fs::remove(dir, ec); }
        }

        // same for the cache: drop entries whose source is gone or that use a path spelling no longer produced
        run.live_cache_keys.insert(run.expected_outputs.begin(), run.expected_outputs.end());
        const size_t dropped = cache.retain_only(run.live_cache_keys);
        if (dropped > 0) { TAU_LOG_INFO("ASSET_COOKER", "Dropped {} stale cook cache entries", dropped); }
    }

    bool write_guid_map(const cook_run_t& run)
    {
        if (!run.guid_map_dirty) { return true; }

        // the prefix retires entries whose source is gone, only a full walk knows that
        // a single file run merges its one entry and leaves the rest
        return tau::asset_sources::write_guid_map(run.map_file(), run.guid_map,
                                                  run.full() ? run.vfs_prefix() : std::string{});
    }

    // written even on failure, what did cook should still reload
    void write_report(const cook_run_t& run)
    {
        if (run.report_path.empty()) { return; }

        nlohmann::json report;
        report["reload"] = run.reload;
        report["classes_changed"] = run.classes_changed;
        report["nodes_changed"] = run.nodes_changed;
        report["pixels_changed"] = run.pixels_changed;
        nlohmann::json issues = nlohmann::json::array();
        for (const tau::cooker::graphs::issue_t& issue : run.graph_issues)
        {
            issues.push_back({
                {"effect", issue.effect                      },
                {"node",   issue.node                        },
                {"text",   issue.text                        },
                {"code",   tau::assets::guid_text(issue.code)}
            });
        }
        report["graph_issues"] = std::move(issues);

        // the caller's registry takes this run's guids from here, not from rereading the whole map
        nlohmann::json locations = nlohmann::json::object();
        for (const auto& [path, guid] : run.guid_map) { locations[path] = tau::assets::guid_text(guid); }
        report["locations"] = std::move(locations);

        tau::os::write_file_atomic(run.report_path, report.dump(4));
    }

    i32 finish(i32 code)
    {
        tau::log::shutdown();
        return code;
    }
} // namespace

int main(int argc, char** argv)
{
    cook_run_t run;
    parse_args(argc, argv, run);

    // logging needs init() first: TAU_LOG_* queues onto the worker it starts
    tau::log::init();
    tau::assets::register_engine_types();
    tau::reflection::build();

    // the namespace is the vfs scheme cooked assets are keyed under
    if (run.env.input_dirs.empty() || run.env.name_space.empty())
    {
        TAU_LOG_ERROR("ASSET_COOKER", "usage: tau-cooker -i <cook_dir> [-I <include_dir>] -o <out_dir> "
                                      "-n <namespace> [--project <file>] [--file <source> ...] [--report <json>] "
                                      "[--graphs] [--unsaved <json>] [--jobs <n>]");
        return finish(1);
    }

    if (!run.project_file.empty())
    {
        tau::project_t project;
        if (!tau::project_t::load(run.project_file, project)) { return finish(1); }
        run.env.import_defaults = std::move(project.import_defaults);
        run.project = std::move(project);
    }

    canonicalize_dirs(run);
    if (!read_unsaved(run)) { return finish(1); }

    // one cook per tree: the cache, the guid map and the outputs are read at the start and written at the end
    // held until exit, a killed cooker frees it
    tau::os::file_lock_t lock;
    const fs::path lock_path = fs::path(run.root_dir) / "cook.lock";
    tau::os::lock_result_e locked = tau::os::lock_file(lock_path, false, lock);
    if (locked == tau::os::lock_result_e::BUSY)
    {
        TAU_LOG_INFO("ASSET_COOKER", "Waiting for another cook of {} to finish", run.root_dir);
        locked = tau::os::lock_file(lock_path, true, lock);
    }
    if (locked != tau::os::lock_result_e::LOCKED) { return finish(1); }

    tau::log::to_file((fs::path(run.root_dir) / "logs" / "cooker.log").string());

    if (run.full())
    {
        TAU_LOG_INFO("ASSET_COOKER", "Cooking assets...");

        // each tree holds its own map now: one beside the trees is from an older engine, nothing reads it
        std::error_code ec;
        if (fs::remove(fs::path(run.root_dir) / tau::assets::GUID_MAP_FILE, ec))
        {
            TAU_LOG_INFO("ASSET_COOKER", "Removed the old guid map beside the cooked trees");
        }
    }
    else if (!collect_named(run)) { return finish(1); }

    // paths saved against the run's dirs: a moved project or engine keeps its cache
    std::vector<tau::cooker::cache_root_t> roots = {
        {"out", run.output_dir       },
        {"gen", run.env.generated_dir},
    };
    for (size_t i = 0; i < run.env.input_dirs.size(); i++)
    {
        roots.push_back({"in" + std::to_string(i), run.env.input_dirs[i]});
    }
    for (size_t i = 0; i < run.env.include_dirs.size(); i++)
    {
        roots.push_back({"inc" + std::to_string(i), run.env.include_dirs[i]});
    }
    tau::cooker::asset_cache_t cache(run.output_dir + "/cooker_cache.json", std::move(roots));
    cache.load();

    if (!prepare_classes(run)) { return finish(1); }

    if (run.full()) { collect_walk(run); }
    else
    {
        collect_dependents(run, cache);
    }

    assign_guids(run);
    prepare_nodes(run, cache);
    std::vector<shader_cook_t> shaders;
    cook_all(run, cache, shaders);
    collect_class_passes(run, cache, shaders);
    collect_graphs(run, cache, shaders);
    collect_pixels(run, cache, shaders);
    while (cook_shaders(run, cache, shaders))
    {
        shaders.clear();
        collect_pixels(run, cache, shaders);
    }
    write_pixels(run);
    write_class_list(run);
    // a standalone build reads it beside its binary
    if (run.project)
    {
        const fs::path runtime_file = fs::path(run.output_dir) / tau::project::RUNTIME_FILE;
        if (!tau::project_t::write_runtime(runtime_file, *run.project)) { run.any_failed = true; }
        run.expected_outputs.insert(runtime_file.generic_string());
    }
    if (run.full())
    {
        if (!run.any_failed) { tau::cooker::graphs::sweep(run.env, run.graphs); }
        sweep_orphans(run, cache);
    }
    if (!write_guid_map(run)) { run.any_failed = true; }
    if (!cache.save()) { run.any_failed = true; }
    write_report(run);

    // a meta or guid written on the way
    if (tau::os::failed_writes() > 0) { run.any_failed = true; }

    if (run.any_failed)
    {
        TAU_LOG_ERROR("ASSET_COOKER", "Cooking finished with errors");
        return finish(1);
    }

    TAU_LOG_INFO("ASSET_COOKER", "Cooking finished");
    return finish(0);
}
