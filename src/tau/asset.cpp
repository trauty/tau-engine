#include "tau/asset.h"

#include "tau/asset_types.h"
#include "tau/guid.h"
#include "tau/jobs.h"
#include "tau/log.h"
#include "tau/modules.h"
#include "tau/os.h"
#include "tau/profiling.h"
#include "tau/rhi/transfer.h"
#include "tau/vfs.h"

#include "json/json.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace tau::assets
{
    namespace
    {
        constexpr u32 CHUNK_SLOTS = 256;
        constexpr u32 MAX_CHUNKS = 4096;
        constexpr u32 MAX_TYPES = 64;
        constexpr u32 NO_SLOT = UINT32_MAX;

        // asset_state_e, with the IO thread's READING / READ and a pending copy's UPLOADING (await_upload)
        enum class slot_state_e : u8
        {
            NONE,
            QUEUED,
            READING,
            READ,
            LOADING,
            UPLOADING,
            READY,
            FAILED,
        };

        struct slot_t
        {
            std::atomic<asset_guid_t> guid = 0;
            std::atomic<slot_state_e> state = slot_state_e::NONE;
            const asset_type_t* type = nullptr;
            void* data = nullptr;
            std::string path;
            u32 pins = 0;
            bool marked = false;
            // path hash from before set_location() gave a guid: old handles resolve
            asset_guid_t alias = 0;
            // READ: the file (nullopt: missing); charged against the read-ahead
            std::optional<std::vector<u8>> bytes;
            u64 charged = 0;
            // UPLOADING: its copy's transfer value
            u64 upload = 0;
        };

        struct chunk_t
        { slot_t slots[CHUNK_SLOTS]; };

        // chunks never move: get() reads without the lock
        std::atomic<chunk_t*> g_chunks[MAX_CHUNKS] = {};

        std::mutex g_mutex;
        u32 g_slot_count = 0;
        std::vector<u32> g_free;
        std::unordered_map<asset_guid_t, u32> g_by_guid;
        std::unordered_map<std::string, asset_guid_t> g_guid_by_path;
        std::unordered_map<asset_guid_t, std::string> g_path_by_guid;
        std::unordered_set<std::string> g_warned;
        std::atomic<bool> g_keep_sources{false};
        std::vector<roots_fn_t> g_roots;
        // game library pins, released at unload
        std::vector<std::pair<void*, asset_guid_t>> g_module_pins;

        asset_type_t g_types[MAX_TYPES];
        u32 g_type_count = 0;

        // queued or running; UPLOADING ones in g_uploading
        std::atomic<u32> g_in_flight = 0;
        std::atomic<u32> g_uploading = 0;
        // stop_loading(): no load starts, async refused
        std::atomic<bool> g_stopping = false;

        // under g_mutex: dep guid -> assets whose loader saw it unloaded
        std::unordered_map<asset_guid_t, std::vector<asset_guid_t>> g_waiters;
        // under g_mutex: finished since the last update(), and {dep, user} to tell
        std::vector<asset_guid_t> g_finished;
        // the reloads among them
        std::vector<asset_guid_t> g_reloaded;
        std::vector<std::pair<asset_guid_t, asset_guid_t>> g_dep_events;
        // under g_mutex: dep guid -> assets failed with it pinned
        std::unordered_map<asset_guid_t, std::vector<asset_guid_t>> g_retry;
        // under g_mutex: failed assets whose dep loaded since update()
        std::vector<asset_guid_t> g_retry_due;
        // under g_mutex: reloads deferred while loads run
        std::vector<asset_guid_t> g_deferred;
        // under g_mutex: UPLOADING assets
        std::vector<asset_guid_t> g_upload_pending;
        // main thread
        std::vector<asset_handle_t> g_ready_frame;
        std::vector<asset_handle_t> g_reloaded_frame;

        // file bytes read and not yet consumed by a loader; the IO thread waits above it
        constexpr u64 READ_AHEAD_LIMIT = 256ull << 20;
        std::mutex g_read_mutex;
        std::condition_variable g_read_cv;
        u64 g_read_ahead = 0;

        bool in_flight_state(slot_state_e state)
        {
            return state == slot_state_e::QUEUED || state == slot_state_e::LOADING || state == slot_state_e::READING ||
                   state == slot_state_e::READ || state == slot_state_e::UPLOADING;
        }

        void release_read_ahead(u64 bytes)
        {
            if (bytes == 0) { return; }
            {
                std::scoped_lock lock(g_read_mutex);
                g_read_ahead -= bytes;
            }
            g_read_cv.notify_all();
        }

        std::optional<std::vector<u8>> read_cooked(const asset_type_t* type, const std::string& path)
        {
            ZoneScopedN("asset read");
            ZoneText(path.data(), path.size());
            const std::string cooked = cooked_path(type->id, path);
            return cooked.empty() ? std::nullopt : vfs::read_bytes(cooked);
        }

        // loader deps pinned until its asset is placed
        struct load_scope_t
        {
            std::vector<asset_handle_t> pinned;
            // the asset being loaded: dep_changed() target for unloaded refs
            asset_guid_t loading = 0;
            // await_upload(): newest copy
            u64 upload = 0;
        };

        thread_local load_scope_t* t_scope = nullptr;

        std::string extension_of(std::string_view path)
        {
            const size_t dot = path.find_last_of('.');
            if (dot == std::string_view::npos) { return {}; }

            const size_t slash = path.find_last_of("/\\");
            if (slash != std::string_view::npos && dot < slash) { return {}; }

            std::string ext(path.substr(dot));
            for (char& c : ext) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }
            return ext;
        }

        slot_t* slot_at(u32 index)
        {
            if (index / CHUNK_SLOTS >= MAX_CHUNKS) { return nullptr; }

            chunk_t* chunk = g_chunks[index / CHUNK_SLOTS].load(std::memory_order_acquire);
            return chunk ? &chunk->slots[index % CHUNK_SLOTS] : nullptr;
        }

        u32 index_of(asset_handle_t handle)
        {
            if (!handle.is_valid()) { return NO_SLOT; }

            const slot_t* slot = slot_at(handle.slot);
            if (slot && slot->guid.load(std::memory_order_relaxed) == handle.guid) { return handle.slot; }

            const auto it = g_by_guid.find(handle.guid);
            return it != g_by_guid.end() ? it->second : NO_SLOT;
        }

        u32 take_slot()
        {
            if (!g_free.empty())
            {
                const u32 index = g_free.back();
                g_free.pop_back();
                return index;
            }

            const u32 index = g_slot_count;
            const u32 chunk = index / CHUNK_SLOTS;
            if (chunk >= MAX_CHUNKS) { return NO_SLOT; }

            if (!g_chunks[chunk].load(std::memory_order_relaxed))
            {
                g_chunks[chunk].store(new chunk_t(), std::memory_order_release);
            }

            g_slot_count++;
            return index;
        }

        asset_guid_t mapped_guid(std::string_view path)
        {
            const auto it = g_guid_by_path.find(std::string(path));
            return it != g_guid_by_path.end() ? it->second : 0;
        }

        asset_guid_t identity(std::string_view path, bool warn)
        {
            if (const asset_guid_t guid = mapped_guid(path)) { return guid; }

            if (warn && g_warned.insert(std::string(path)).second)
            {
                TAU_LOG_ERROR("ASSET",
                              "No guid for '{}', its path stands in: references to it break if it moves. Cook the "
                              "project so it lands in guid_map.json.",
                              path);
            }
            return hash_string64(path);
        }

        void set_location_locked(const std::string& path, asset_guid_t guid)
        {
            if (const auto old = g_guid_by_path.find(path); old != g_guid_by_path.end())
            {
                if (const auto rev = g_path_by_guid.find(old->second);
                    rev != g_path_by_guid.end() && rev->second == path)
                {
                    g_path_by_guid.erase(rev);
                }
                g_guid_by_path.erase(old);
            }
            if (const auto old = g_path_by_guid.find(guid); old != g_path_by_guid.end())
            {
                g_guid_by_path.erase(old->second);
            }

            g_guid_by_path[path] = guid;
            g_path_by_guid[guid] = path;
        }

        void unpin_all(std::span<const asset_handle_t> handles)
        {
            if (handles.empty()) { return; }

            std::scoped_lock lock(g_mutex);
            for (const asset_handle_t& handle : handles)
            {
                const u32 index = index_of(handle);
                if (index == NO_SLOT) { continue; }

                slot_t* slot = slot_at(index);
                if (slot->pins > 0) { slot->pins--; }
            }
        }

        bool claim(slot_t* slot, slot_state_e from, slot_state_e to)
        { return slot->state.compare_exchange_strong(from, to, std::memory_order_acq_rel); }

        std::string path_of_slot(const slot_t* slot)
        {
            std::scoped_lock lock(g_mutex);
            return slot->path;
        }

        // locked: user failed with these deps pinned
        void add_retries_locked(asset_guid_t user, const std::vector<asset_handle_t>& pinned)
        {
            for (const asset_handle_t& dep : pinned)
            {
                if (dep.guid == user) { continue; }

                std::vector<asset_guid_t>& users = g_retry[dep.guid];
                if (std::find(users.begin(), users.end(), user) == users.end()) { users.push_back(user); }
            }
        }

        // locked
        std::vector<asset_guid_t> take_retries_locked(asset_guid_t dep)
        {
            const auto it = g_retry.find(dep);
            if (it == g_retry.end()) { return {}; }

            std::vector<asset_guid_t> users = std::move(it->second);
            g_retry.erase(it);
            return users;
        }

        // end of a load / promotion: state, then finished, retries, waiters
        void mark_done(slot_t* slot, bool ok, const std::vector<asset_handle_t>& pinned)
        {
            slot->state.store(ok ? slot_state_e::READY : slot_state_e::FAILED, std::memory_order_release);
            slot->state.notify_all();

            // after the state: a load_ref() that saw it unloaded registered first
            std::scoped_lock lock(g_mutex);
            const asset_guid_t guid = slot->guid.load(std::memory_order_relaxed);
            if (ok)
            {
                g_finished.push_back(guid);
                for (const asset_guid_t user : take_retries_locked(guid)) { g_retry_due.push_back(user); }
            }
            else
            {
                add_retries_locked(guid, pinned);
            }
            if (const auto it = g_waiters.find(guid); it != g_waiters.end())
            {
                if (ok)
                {
                    for (const asset_guid_t user : it->second) { g_dep_events.push_back({guid, user}); }
                }
                g_waiters.erase(it);
            }
        }

        // claimed (LOADING); bytes nullopt: missing
        void run_loader(slot_t* slot, const std::optional<std::vector<u8>>& bytes)
        {
            const std::string path = path_of_slot(slot);

            bool ok = false;
            load_scope_t scope;
            if (!bytes)
            {
                const std::string cooked = cooked_path(slot->type->id, path);
                if (cooked.empty()) { TAU_LOG_ERROR("ASSET", "{} has no guid in the map, cook the project", path); }
                else
                {
                    TAU_LOG_ERROR("ASSET", "{} not found: {}", path, vfs::resolve(cooked));
                }
            }
            else
            {
                ZoneScopedN("asset load");
                ZoneText(path.data(), path.size());

                scope.loading = slot->guid.load(std::memory_order_relaxed);
                load_scope_t* outer = std::exchange(t_scope, &scope);
                ok = slot->type->load(slot->data, path, *bytes);
                t_scope = outer;
            }

            if (!ok) { TAU_LOG_ERROR("ASSET", "Failed to load {}", path); }

            // copy still running: update() or a blocking load publishes
            const u64 upload = ok ? scope.upload : 0;
            if (upload > 0 && upload > renderer::transfer::completed())
            {
                slot->upload = upload;
                g_uploading.fetch_add(1, std::memory_order_relaxed);
                slot->state.store(slot_state_e::UPLOADING, std::memory_order_release);
                slot->state.notify_all();
                // after the state: update() drops non-UPLOADING entries
                std::scoped_lock lock(g_mutex);
                g_upload_pending.push_back(slot->guid.load(std::memory_order_relaxed));
            }
            else
            {
                if (ok && slot->type->publish) { slot->type->publish(slot->data); }
                mark_done(slot, ok, scope.pinned);
            }
            g_in_flight.fetch_sub(1, std::memory_order_release);

            // after the state: collect() reaches the deps through it
            unpin_all(scope.pinned);
        }

        // copy completed: publish, READY; false if another thread took it
        bool promote(slot_t* slot)
        {
            if (!claim(slot, slot_state_e::UPLOADING, slot_state_e::LOADING)) { return false; }

            if (slot->type->publish) { slot->type->publish(slot->data); }
            mark_done(slot, true, {});
            g_uploading.fetch_sub(1, std::memory_order_release);
            return true;
        }

        // locked; 0: none
        u64 newest_upload_locked()
        {
            u64 newest = 0;
            for (const asset_guid_t guid : g_upload_pending)
            {
                const u32 index = index_of({guid, NO_SLOT});
                const slot_t* slot = index != NO_SLOT ? slot_at(index) : nullptr;
                if (slot && slot->state.load(std::memory_order_acquire) == slot_state_e::UPLOADING)
                {
                    newest = std::max(newest, slot->upload);
                }
            }
            return newest;
        }

        // completed copies publish
        void promote_completed()
        {
            std::vector<slot_t*> done;
            {
                std::scoped_lock lock(g_mutex);
                if (g_upload_pending.empty()) { return; }

                const u64 completed = renderer::transfer::completed();
                std::erase_if(g_upload_pending,
                              [&](asset_guid_t guid)
                              {
                                  const u32 index = index_of({guid, NO_SLOT});
                                  slot_t* slot = index != NO_SLOT ? slot_at(index) : nullptr;
                                  if (!slot || slot->state.load(std::memory_order_acquire) != slot_state_e::UPLOADING)
                                  {
                                      return true;
                                  }
                                  if (slot->upload > completed) { return false; }
                                  done.push_back(slot);
                                  return true;
                              });
            }
            for (slot_t* slot : done) { promote(slot); }
        }

        // stopping: not started yet, fails
        bool fail_unstarted(slot_t* slot)
        {
            if (!claim(slot, slot_state_e::QUEUED, slot_state_e::FAILED) &&
                !claim(slot, slot_state_e::READ, slot_state_e::FAILED))
            {
                return false;
            }

            slot->bytes.reset();
            release_read_ahead(std::exchange(slot->charged, 0));
            slot->state.notify_all();
            g_in_flight.fetch_sub(1, std::memory_order_release);
            return true;
        }

        // READ -> LOADING: the bytes the IO thread left
        bool load_read(slot_t* slot)
        {
            if (!claim(slot, slot_state_e::READ, slot_state_e::LOADING)) { return false; }

            const std::optional<std::vector<u8>> bytes = std::exchange(slot->bytes, std::nullopt);
            const u64 charged = std::exchange(slot->charged, 0);
            run_loader(slot, bytes);
            release_read_ahead(charged);
            return true;
        }

        // the IO thread: waits for read-ahead room before claiming, so a blocking load can still take the slot
        void read_stage(slot_t* slot, asset_guid_t guid)
        {
            std::string path;
            const asset_type_t* type = nullptr;
            {
                // slot reused since the kick: the new asset's job reads it
                std::scoped_lock lock(g_mutex);
                if (slot->guid.load(std::memory_order_relaxed) != guid && slot->alias != guid) { return; }
                path = slot->path;
                type = slot->type;
            }
            if (slot->state.load(std::memory_order_acquire) != slot_state_e::QUEUED) { return; }

            const u64 size = vfs::file_size(cooked_path(type->id, path));
            {
                std::unique_lock lock(g_read_mutex);
                g_read_cv.wait(lock,
                               [slot, size]
                               {
                                   return g_read_ahead == 0 || g_read_ahead + size <= READ_AHEAD_LIMIT ||
                                          slot->state.load(std::memory_order_acquire) != slot_state_e::QUEUED;
                               });
                g_read_ahead += size;
            }

            if (!claim(slot, slot_state_e::QUEUED, slot_state_e::READING))
            {
                release_read_ahead(size);
                return;
            }

            // slot may have been reused while waiting
            {
                std::scoped_lock lock(g_mutex);
                path = slot->path;
                type = slot->type;
            }
            slot->bytes = read_cooked(type, path);
            slot->charged = size;
            // seq_cst with the flag: stop_loading() sees READ or this sees the flag
            slot->state.store(slot_state_e::READ, std::memory_order_seq_cst);
            slot->state.notify_all();

            if (g_stopping.load(std::memory_order_seq_cst))
            {
                fail_unstarted(slot);
                return;
            }

            jobs::kick([slot]() { load_read(slot); }, nullptr, jobs::priority_e::LOW);
        }

        // runs the load, or (wait) waits for its runner and copy; never for a queued job
        void finish(slot_t* slot, bool wait)
        {
            for (;;)
            {
                const slot_state_e state = slot->state.load(std::memory_order_acquire);
                if (state == slot_state_e::QUEUED)
                {
                    if (claim(slot, slot_state_e::QUEUED, slot_state_e::LOADING))
                    {
                        // a parked IO stage for this slot leaves
                        {
                            std::scoped_lock lock(g_read_mutex);
                        }
                        g_read_cv.notify_all();

                        run_loader(slot, read_cooked(slot->type, path_of_slot(slot)));
                        // wait: its copy too
                        if (!wait) { return; }
                    }
                    continue;
                }
                if (state == slot_state_e::READ)
                {
                    if (load_read(slot) && !wait) { return; }
                    continue;
                }
                if (state == slot_state_e::UPLOADING)
                {
                    if (!wait) { return; }
                    renderer::transfer::wait(slot->upload);
                    promote(slot);
                    continue;
                }
                if (!wait || (state != slot_state_e::LOADING && state != slot_state_e::READING)) { return; }

                slot->state.wait(state, std::memory_order_acquire);
            }
        }

        struct freed_t
        {
            const asset_type_t* type = nullptr;
            void* data = nullptr;
            bool ready = false;
        };

        // locked: caller unloads outside it, unload may load assets
        freed_t free_slot(u32 index)
        {
            slot_t* slot = slot_at(index);
            const freed_t freed = {slot->type, slot->data,
                                   slot->state.load(std::memory_order_acquire) == slot_state_e::READY};

            g_by_guid.erase(slot->guid.load(std::memory_order_relaxed));
            if (const auto it = g_by_guid.find(slot->alias);
                slot->alias != 0 && it != g_by_guid.end() && it->second == index)
            {
                g_by_guid.erase(it);
            }
            slot->alias = 0;
            slot->guid.store(0, std::memory_order_release);
            slot->state.store(slot_state_e::NONE, std::memory_order_release);
            slot->type = nullptr;
            slot->data = nullptr;
            slot->path.clear();
            slot->pins = 0;
            slot->bytes.reset();
            release_read_ahead(std::exchange(slot->charged, 0));
            g_free.push_back(index);

            return freed;
        }

        void destroy(const freed_t& freed)
        {
            if (freed.ready && freed.type->unload) { freed.type->unload(freed.data); }
            freed.type->destroy(freed.data);
        }

        // a FAILED asset loads again
        bool retry_slot(asset_guid_t guid, u32 depth);

        bool reload_slot(asset_handle_t handle, u32 depth)
        {
            // deeper means a cycle of assets using each other
            if (depth > 16) { return false; }

            slot_t* slot = nullptr;
            std::string path;
            slot_state_e before = slot_state_e::NONE;
            bool queued = false;
            bool newly_queued = false;
            {
                std::scoped_lock lock(g_mutex);
                const u32 index = index_of(handle);
                if (index == NO_SLOT) { return false; }

                slot = slot_at(index);
                before = slot->state.load(std::memory_order_acquire);
                path = slot->path;
                handle.slot = index;

                // loaders read deps lock-free: no payload moves while one runs
                queued = depth == 0 && g_in_flight.load(std::memory_order_acquire) > 0;
                if (queued)
                {
                    const asset_guid_t guid = slot->guid.load(std::memory_order_relaxed);
                    newly_queued = std::find(g_deferred.begin(), g_deferred.end(), guid) == g_deferred.end();
                    if (newly_queued) { g_deferred.push_back(guid); }
                }
            }
            if (newly_queued) { TAU_LOG_INFO("ASSET", "{} reloads once no load is in flight", path); }
            if (queued) { return true; }

            // a pending copy publishes first
            if (before == slot_state_e::UPLOADING)
            {
                finish(slot, true);
                before = slot->state.load(std::memory_order_acquire);
            }
            if (in_flight_state(before))
            {
                TAU_LOG_WARN("ASSET", "{} is still loading, not reloaded", path);
                return false;
            }

            const asset_type_t* type = slot->type;
            void* fresh = type->create();

            const std::optional<std::vector<u8>> bytes = read_cooked(type, path);
            load_scope_t scope;
            scope.loading = handle.guid;
            load_scope_t* outer = std::exchange(t_scope, &scope);
            const bool ok = bytes && type->load(fresh, path, *bytes);
            t_scope = outer;

            if (!ok)
            {
                TAU_LOG_ERROR("ASSET", "Failed to reload {}, {}", path,
                              before == slot_state_e::READY ? "kept what was loaded" : "it stays missing");
                type->destroy(fresh);
                if (before != slot_state_e::READY)
                {
                    std::scoped_lock lock(g_mutex);
                    add_retries_locked(handle.guid, scope.pinned);
                }
                unpin_all(scope.pinned);
                return false;
            }

            // old payload visible until the new copy completed
            renderer::transfer::wait(scope.upload);
            if (before == slot_state_e::READY && type->unload) { type->unload(slot->data); }
            type->move(slot->data, fresh);
            type->destroy(fresh);
            if (type->publish) { type->publish(slot->data); }
            slot->state.store(slot_state_e::READY, std::memory_order_release);
            unpin_all(scope.pinned);
            std::vector<asset_guid_t> retries;
            {
                // users of it (the render sync) see it like a finished load
                std::scoped_lock lock(g_mutex);
                g_finished.push_back(handle.guid);
                g_reloaded.push_back(handle.guid);
                retries = take_retries_locked(handle.guid);
            }

            TAU_LOG_INFO("ASSET", "Reloaded {}", path);

            // users: each type says if refresh in place is enough
            std::vector<std::pair<asset_handle_t, slot_t*>> users;
            {
                std::scoped_lock lock(g_mutex);
                std::vector<asset_handle_t> deps;
                for (u32 i = 0; i < g_slot_count; i++)
                {
                    slot_t* user = slot_at(i);
                    const asset_guid_t guid = user->guid.load(std::memory_order_relaxed);
                    const slot_state_e state = user->state.load(std::memory_order_acquire);
                    if (guid == 0 || user == slot || !user->type->deps || !user->type->dep_changed ||
                        (state != slot_state_e::READY && state != slot_state_e::UPLOADING))
                    {
                        continue;
                    }

                    deps.clear();
                    user->type->deps(user->data, deps);
                    if (std::find(deps.begin(), deps.end(), handle) != deps.end())
                    {
                        users.push_back({
                            {guid, i},
                            user
                        });
                    }
                }
            }

            u32 refreshed = 0;
            for (const auto& [user_handle, user] : users)
            {
                if (user->type->dep_changed(user->data, handle) == asset_dep_e::RELOAD)
                {
                    reload_slot(user_handle, depth + 1);
                }
                else
                {
                    refreshed++;
                }
            }
            if (refreshed > 0) { TAU_LOG_INFO("ASSET", "Refreshed {} asset(s) using {}", refreshed, path); }

            // failed while it was missing or broken
            for (const asset_guid_t user : retries) { retry_slot(user, depth + 1); }

            return true;
        }

        bool retry_slot(asset_guid_t guid, u32 depth)
        {
            asset_handle_t handle;
            {
                std::scoped_lock lock(g_mutex);
                const auto it = g_by_guid.find(guid);
                if (it == g_by_guid.end() ||
                    slot_at(it->second)->state.load(std::memory_order_acquire) != slot_state_e::FAILED)
                {
                    return false;
                }
                handle = {guid, it->second};
            }
            return reload_slot(handle, depth);
        }

        enum class load_mode_e
        {
            BLOCK,
            ASYNC,
            // runs it here if nobody has; never waits for another thread's or an outer loader's load
            NO_WAIT,
        };

        asset_handle_t load_slot(u64 type_id, std::string_view path, load_mode_e mode);
    } // namespace

    namespace
    {
        asset_handle_t load_slot(u64 type_id, std::string_view path, load_mode_e mode)
        {
            const bool async = mode == load_mode_e::ASYNC;
            const asset_type_t* type = type_by_id(type_id);
            if (!type)
            {
                TAU_LOG_ERROR("ASSET", "No asset type {} is registered, cannot load {}", type_id, path);
                return {};
            }
            if (path.empty()) { return {}; }

            slot_t* slot = nullptr;
            asset_handle_t handle;
            bool created = false;
            {
                std::scoped_lock lock(g_mutex);
                const asset_guid_t guid = identity(path, true);

                if (const auto it = g_by_guid.find(guid); it != g_by_guid.end())
                {
                    slot = slot_at(it->second);
                    if (slot->type != type)
                    {
                        TAU_LOG_ERROR("ASSET", "{} is loaded as a {}, not a {}", path, slot->type->display_name,
                                      type->display_name);
                        return {};
                    }
                    handle = {guid, it->second};
                }
                else
                {
                    const u32 index = take_slot();
                    if (index == NO_SLOT)
                    {
                        TAU_LOG_ERROR("ASSET", "Out of asset slots, cannot load {}", path);
                        return {};
                    }

                    // stopping: would run after its slot is gone
                    const bool refused = async && g_stopping.load(std::memory_order_acquire);

                    slot = slot_at(index);
                    slot->type = type;
                    slot->data = type->create();
                    slot->path = std::string(path);
                    slot->pins = 0;
                    slot->state.store(refused ? slot_state_e::FAILED : slot_state_e::QUEUED, std::memory_order_relaxed);
                    slot->guid.store(guid, std::memory_order_release);

                    g_by_guid.emplace(guid, index);
                    handle = {guid, index};
                    if (!refused)
                    {
                        g_in_flight.fetch_add(1, std::memory_order_relaxed);
                        created = true;
                    }
                }

                if (t_scope)
                {
                    slot->pins++;
                    t_scope->pinned.push_back(handle);
                }
            }

            if (async)
            {
                if (created)
                {
                    const asset_guid_t guid = handle.guid;
                    jobs::kick([slot, guid]() { read_stage(slot, guid); }, nullptr, jobs::priority_e::IO);
                }
                return handle;
            }

            finish(slot, mode == load_mode_e::BLOCK);
            return handle;
        }
    } // namespace

    namespace detail
    {
        asset_handle_t load(u64 type_id, std::string_view path, bool async)
        { return load_slot(type_id, path, async ? load_mode_e::ASYNC : load_mode_e::BLOCK); }

        void* get(u64 type_id, asset_handle_t handle)
        {
            if (!handle.is_valid()) { return nullptr; }

            slot_t* slot = slot_at(handle.slot);
            if (!slot || slot->guid.load(std::memory_order_acquire) != handle.guid)
            {
                std::scoped_lock lock(g_mutex);
                const auto it = g_by_guid.find(handle.guid);
                if (it == g_by_guid.end()) { return nullptr; }
                slot = slot_at(it->second);
            }

            if (slot->state.load(std::memory_order_acquire) != slot_state_e::READY) { return nullptr; }
            return slot->type->id == type_id ? slot->data : nullptr;
        }
    } // namespace detail

    asset_handle_t load(u64 type_id, std::string_view path) { return detail::load(type_id, path, false); }

    namespace
    {
        // locked
        void add_waiter_locked(asset_handle_t dep, asset_guid_t user)
        {
            const u32 index = index_of(dep);
            if (index == NO_SLOT || dep.guid == user ||
                !in_flight_state(slot_at(index)->state.load(std::memory_order_acquire)))
            {
                return;
            }

            std::vector<asset_guid_t>& users = g_waiters[dep.guid];
            if (std::find(users.begin(), users.end(), user) == users.end()) { users.push_back(user); }
        }
    } // namespace

    asset_handle_t load_ref(u64 type_id, std::string_view path)
    {
        const asset_type_t* type = type_by_id(type_id);
        const bool in_loader = t_scope && t_scope->loading != 0;
        if (!type || (!type->async && !in_loader)) { return detail::load(type_id, path, false); }

        // blocking type in a loader: a ref cycle would wait on itself
        const asset_handle_t handle = load_slot(type_id, path, type->async ? load_mode_e::ASYNC : load_mode_e::NO_WAIT);
        if (!handle.is_valid() || !in_loader) { return handle; }

        // the finishing load takes the same lock after its state: one of the two sees the other
        std::scoped_lock lock(g_mutex);
        add_waiter_locked(handle, t_scope->loading);
        return handle;
    }

    void notify(asset_handle_t dep, const void* user)
    {
        // in a loader load_ref() registered it
        if (user == nullptr || !dep.is_valid() || (t_scope && t_scope->loading != 0)) { return; }

        std::scoped_lock lock(g_mutex);
        const u32 index = index_of(dep);
        if (index == NO_SLOT || !in_flight_state(slot_at(index)->state.load(std::memory_order_acquire))) { return; }

        for (u32 i = 0; i < g_slot_count; i++)
        {
            const slot_t* slot = slot_at(i);
            if (slot->data != user) { continue; }

            if (const asset_guid_t guid = slot->guid.load(std::memory_order_relaxed)) { add_waiter_locked(dep, guid); }
            return;
        }
    }

    void await_upload(u64 value)
    {
        if (t_scope && t_scope->loading != 0)
        {
            t_scope->upload = std::max(t_scope->upload, value);
            return;
        }
        renderer::transfer::wait(value);
    }

    void update()
    {
        // before the swaps: listed as ready this frame
        promote_completed();

        std::vector<asset_guid_t> finished;
        std::vector<std::pair<asset_guid_t, asset_guid_t>> events;
        struct tell_t
        {
            asset_handle_t user;
            slot_t* slot;
            asset_handle_t dep;
        };
        std::vector<tell_t> tell;
        std::vector<asset_guid_t> retries;
        std::vector<asset_guid_t> deferred;
        {
            std::scoped_lock lock(g_mutex);
            finished.swap(g_finished);
            events.swap(g_dep_events);
            retries.swap(g_retry_due);
            if (g_in_flight.load(std::memory_order_acquire) == 0) { deferred.swap(g_deferred); }

            g_ready_frame.clear();
            for (const asset_guid_t guid : finished)
            {
                if (const auto it = g_by_guid.find(guid); it != g_by_guid.end())
                {
                    g_ready_frame.push_back({guid, it->second});
                }
            }
            g_reloaded_frame.clear();
            for (const asset_guid_t guid : g_reloaded)
            {
                if (const auto it = g_by_guid.find(guid); it != g_by_guid.end())
                {
                    g_reloaded_frame.push_back({guid, it->second});
                }
            }
            g_reloaded.clear();

            for (const auto& [dep, user] : events)
            {
                const auto user_it = g_by_guid.find(user);
                const auto dep_it = g_by_guid.find(dep);
                if (user_it == g_by_guid.end() || dep_it == g_by_guid.end()) { continue; }

                slot_t* slot = slot_at(user_it->second);
                const slot_state_e state = slot->state.load(std::memory_order_acquire);
                // a user still loading hears it once it is done
                if (in_flight_state(state)) { g_dep_events.push_back({dep, user}); }
                else if (state == slot_state_e::READY && slot->type->dep_changed)
                {
                    tell.push_back({
                        {user, user_it->second},
                        slot, {dep,  dep_it->second }
                    });
                }
            }
        }

        for (const tell_t& t : tell)
        {
            if (t.slot->type->dep_changed(t.slot->data, t.dep) == asset_dep_e::RELOAD) { reload_slot(t.user, 0); }
        }

        for (const asset_guid_t guid : deferred)
        {
            if (const asset_handle_t handle = find(guid); handle.is_valid()) { reload_slot(handle, 0); }
        }
        for (const asset_guid_t guid : retries) { retry_slot(guid, 0); }
    }

    std::span<const asset_handle_t> ready_this_frame() { return g_ready_frame; }
    std::span<const asset_handle_t> reloaded_this_frame() { return g_reloaded_frame; }

    bool wait_all(u32 timeout_ms)
    {
        using clock = std::chrono::steady_clock;
        const clock::time_point end = clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;)
        {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(end - clock::now()).count();
            const bool idle = jobs::wait_idle(static_cast<u32>(std::max<i64>(left, 0)));
            u64 newest = 0;
            {
                std::scoped_lock lock(g_mutex);
                newest = newest_upload_locked();
            }
            // timeline values complete in order
            renderer::transfer::wait(newest);
            // reloads and retries may start loads
            update();
            if (in_flight() == 0) { return true; }
            if (!idle || clock::now() >= end) { return false; }
        }
    }

    u32 in_flight()
    { return g_in_flight.load(std::memory_order_acquire) + g_uploading.load(std::memory_order_acquire); }

    asset_state_e state(asset_handle_t handle)
    {
        std::scoped_lock lock(g_mutex);
        const u32 index = index_of(handle);
        if (index == NO_SLOT) { return asset_state_e::NONE; }

        switch (slot_at(index)->state.load(std::memory_order_acquire))
        {
        case slot_state_e::NONE: return asset_state_e::NONE;
        case slot_state_e::QUEUED: return asset_state_e::QUEUED;
        case slot_state_e::READY: return asset_state_e::READY;
        case slot_state_e::FAILED: return asset_state_e::FAILED;
        case slot_state_e::READING:
        case slot_state_e::READ:
        case slot_state_e::LOADING:
        case slot_state_e::UPLOADING: return asset_state_e::LOADING;
        }
        return asset_state_e::NONE;
    }

    std::vector<asset_handle_t> loaded(u64 type_id)
    {
        std::vector<asset_handle_t> out;
        std::scoped_lock lock(g_mutex);
        for (u32 i = 0; i < g_slot_count; i++)
        {
            const slot_t* slot = slot_at(i);
            const asset_guid_t guid = slot->guid.load(std::memory_order_relaxed);
            const slot_state_e state = slot->state.load(std::memory_order_acquire);
            if (guid != 0 && slot->type && slot->type->id == type_id &&
                (state == slot_state_e::READY || state == slot_state_e::UPLOADING))
            {
                out.push_back(asset_handle_t{guid, i});
            }
        }
        return out;
    }

    void set_keep_sources(bool keep) { g_keep_sources.store(keep, std::memory_order_relaxed); }

    bool keeps_sources() { return g_keep_sources.load(std::memory_order_relaxed); }

    u64 type_of(asset_handle_t handle)
    {
        std::scoped_lock lock(g_mutex);
        const u32 index = index_of(handle);
        return index != NO_SLOT ? slot_at(index)->type->id : 0;
    }

    std::string path_of(asset_handle_t handle)
    {
        if (!handle.is_valid()) { return {}; }

        std::scoped_lock lock(g_mutex);
        if (const u32 index = index_of(handle); index != NO_SLOT) { return slot_at(index)->path; }

        const auto it = g_path_by_guid.find(handle.guid);
        return it != g_path_by_guid.end() ? it->second : std::string{};
    }

    asset_handle_t find(asset_guid_t guid)
    {
        std::scoped_lock lock(g_mutex);
        const auto it = g_by_guid.find(guid);
        return it != g_by_guid.end() ? asset_handle_t{guid, it->second} : asset_handle_t{};
    }

    asset_handle_t find(std::string_view path)
    {
        std::scoped_lock lock(g_mutex);

        // loaded before getting a guid: known by path (late textures)
        for (const asset_guid_t guid : {mapped_guid(path), hash_string64(path)})
        {
            if (const auto it = g_by_guid.find(guid); guid != 0 && it != g_by_guid.end()) { return {guid, it->second}; }
        }
        return {};
    }

    // never inlined: the return address names the pinning module
    TAU_NOINLINE asset_handle_t pin(asset_handle_t handle)
    {
        void* module = modules::base_of(TAU_CALLER_ADDRESS());

        std::scoped_lock lock(g_mutex);
        const u32 index = index_of(handle);
        if (index == NO_SLOT) { return handle; }

        slot_t* slot = slot_at(index);
        slot->pins++;
        if (module != nullptr) { g_module_pins.emplace_back(module, slot->guid.load(std::memory_order_relaxed)); }
        return {handle.guid, index};
    }

    TAU_NOINLINE void unpin(asset_handle_t handle)
    {
        void* module = modules::base_of(TAU_CALLER_ADDRESS());

        std::scoped_lock lock(g_mutex);
        const u32 index = index_of(handle);
        if (index == NO_SLOT) { return; }

        slot_t* slot = slot_at(index);
        if (slot->pins == 0)
        {
            TAU_LOG_WARN("ASSET", "{} was unpinned more often than pinned", slot->path);
            return;
        }
        slot->pins--;

        const auto record =
            std::ranges::find(g_module_pins, std::pair{module, slot->guid.load(std::memory_order_relaxed)});
        if (module != nullptr && record != g_module_pins.end()) { g_module_pins.erase(record); }
    }

    namespace
    {
        u32 release_pins_of(void* module_base)
        {
            std::scoped_lock lock(g_mutex);
            u32 released = 0;
            std::erase_if(g_module_pins,
                          [&](const std::pair<void*, asset_guid_t>& record)
                          {
                              if (record.first != module_base) { return false; }
                              const auto it = g_by_guid.find(record.second);
                              slot_t* slot = it != g_by_guid.end() ? slot_at(it->second) : nullptr;
                              if (slot != nullptr && slot->pins > 0) { slot->pins--; }
                              released++;
                              return true;
                          });
            return released;
        }

        u32 remove_roots_of(void* module_base)
        {
            std::scoped_lock lock(g_mutex);
            return static_cast<u32>(
                std::erase_if(g_roots, [module_base](roots_fn_t fn)
                              { return os::module_base_of(reinterpret_cast<const void*>(fn)) == module_base; }));
        }

        const modules::unload_hook_registrar_t g_unload_pins({"asset pin(s)", &release_pins_of});
        const modules::unload_hook_registrar_t g_unload_roots({"asset root function(s)", &remove_roots_of});
    } // namespace

    pin_scope_t::pin_scope_t(std::vector<asset_handle_t>& out) : out(&out)
    {
        // not a loader's (loading 0): load_ref still blocks and queues as outside one
        auto* own = new load_scope_t();
        scope = own;
        outer = std::exchange(t_scope, own);
    }

    pin_scope_t::~pin_scope_t()
    {
        auto* own = static_cast<load_scope_t*>(scope);
        t_scope = static_cast<load_scope_t*>(outer);
        out->insert(out->end(), own->pinned.begin(), own->pinned.end());
        delete own;
    }

    void unpin(std::span<const asset_handle_t> handles) { unpin_all(handles); }

    namespace
    {
        // locked: every slot the handles reach, each once, the given ones first; a slot's deps once it has loaded
        template <typename Fn>
        void walk_locked(std::span<const asset_handle_t> handles, Fn&& fn)
        {
            std::unordered_set<u32> seen;
            std::vector<u32> work;
            const auto visit = [&](asset_handle_t handle)
            {
                const u32 index = index_of(handle);
                if (index != NO_SLOT && seen.insert(index).second) { work.push_back(index); }
            };
            for (auto it = handles.rbegin(); it != handles.rend(); ++it) { visit(*it); }

            std::vector<asset_handle_t> deps;
            while (!work.empty())
            {
                const u32 index = work.back();
                const slot_t* slot = slot_at(index);
                work.pop_back();

                const slot_state_e state = slot->state.load(std::memory_order_acquire);
                fn(index, *slot, state);
                if (!slot->type->deps || (state != slot_state_e::READY && state != slot_state_e::UPLOADING))
                {
                    continue;
                }

                deps.clear();
                slot->type->deps(slot->data, deps);
                for (auto it = deps.rbegin(); it != deps.rend(); ++it) { visit(*it); }
            }
        }
    } // namespace

    settled_t settled(std::span<const asset_handle_t> handles)
    {
        settled_t out;
        std::scoped_lock lock(g_mutex);
        walk_locked(handles,
                    [&](u32, const slot_t& slot, slot_state_e state)
                    {
                        out.total++;
                        if (state == slot_state_e::UPLOADING || in_flight_state(state)) { return; }
                        // a dep that finished while its user loaded: the user binds its stand-in (a material the
                        // fallback texture) until update() tells it
                        const asset_guid_t guid = slot.guid.load(std::memory_order_relaxed);
                        if (std::none_of(g_dep_events.begin(), g_dep_events.end(),
                                         [guid](const auto& e) { return e.second == guid; }))
                        {
                            out.done++;
                        }
                    });
        return out;
    }

    std::vector<asset_handle_t> closure(std::span<const asset_handle_t> handles)
    {
        std::vector<asset_handle_t> out;
        std::scoped_lock lock(g_mutex);
        walk_locked(handles, [&](u32 index, const slot_t& slot, slot_state_e)
                    { out.push_back({slot.guid.load(std::memory_order_relaxed), index}); });
        return out;
    }

    void collect()
    {
        std::vector<roots_fn_t> root_fns;
        {
            std::scoped_lock lock(g_mutex);
            root_fns = g_roots;
        }

        std::vector<asset_handle_t> roots;
        for (roots_fn_t fn : root_fns) { fn(roots); }

        std::vector<freed_t> freed;
        {
            std::scoped_lock lock(g_mutex);

            std::vector<u32> work;
            const auto mark = [&work](u32 index)
            {
                if (index == NO_SLOT) { return; }

                slot_t* slot = slot_at(index);
                if (slot->marked) { return; }

                slot->marked = true;
                work.push_back(index);
            };

            for (u32 i = 0; i < g_slot_count; i++) { slot_at(i)->marked = false; }

            for (u32 i = 0; i < g_slot_count; i++)
            {
                const slot_t* slot = slot_at(i);
                if (slot->guid.load(std::memory_order_relaxed) == 0) { continue; }

                const slot_state_e state = slot->state.load(std::memory_order_acquire);
                if (slot->pins > 0 || in_flight_state(state)) { mark(i); }
            }

            for (const asset_handle_t& root : roots) { mark(index_of(root)); }

            std::vector<asset_handle_t> deps;
            while (!work.empty())
            {
                const slot_t* slot = slot_at(work.back());
                work.pop_back();

                const slot_state_e state = slot->state.load(std::memory_order_acquire);
                if (!slot->type->deps || (state != slot_state_e::READY && state != slot_state_e::UPLOADING))
                {
                    continue;
                }

                deps.clear();
                slot->type->deps(slot->data, deps);
                for (const asset_handle_t& dep : deps) { mark(index_of(dep)); }
            }

            for (u32 i = 0; i < g_slot_count; i++)
            {
                const slot_t* slot = slot_at(i);
                if (slot->guid.load(std::memory_order_relaxed) == 0 || slot->marked) { continue; }

                freed.push_back(free_slot(i));
            }
        }

        for (const freed_t& f : freed) { destroy(f); }

        if (!freed.empty()) { TAU_LOG_INFO("ASSET", "Unloaded {} unused asset(s)", freed.size()); }
    }

    void add_roots(roots_fn_t fn)
    {
        std::scoped_lock lock(g_mutex);
        if (std::find(g_roots.begin(), g_roots.end(), fn) == g_roots.end()) { g_roots.push_back(fn); }
    }

    bool reload(std::string_view path)
    {
        const asset_handle_t handle = find(path);
        return handle.is_valid() && reload_slot(handle, 0);
    }

    bool reload(asset_handle_t handle) { return reload_slot(handle, 0); }

    void stop_loading()
    {
        g_stopping.store(true, std::memory_order_seq_cst);

        u32 failed = 0;
        {
            std::scoped_lock lock(g_mutex);
            for (u32 i = 0; i < g_slot_count; i++)
            {
                slot_t* slot = slot_at(i);
                if (slot->guid.load(std::memory_order_relaxed) != 0 && fail_unstarted(slot)) { failed++; }
            }
        }

        // a parked IO job sees its slot failed
        {
            std::scoped_lock lock(g_read_mutex);
        }
        g_read_cv.notify_all();

        if (failed > 0) { TAU_LOG_INFO("ASSET", "Stopped {} queued load(s)", failed); }
    }

    void shutdown()
    {
        // device idle: pending copies publish, so unload follows publish
        {
            u64 newest = 0;
            {
                std::scoped_lock lock(g_mutex);
                newest = newest_upload_locked();
            }
            renderer::transfer::wait(newest);
            promote_completed();
        }

        std::vector<freed_t> freed;
        {
            std::scoped_lock lock(g_mutex);
            for (u32 i = 0; i < g_slot_count; i++)
            {
                if (slot_at(i)->guid.load(std::memory_order_relaxed) != 0) { freed.push_back(free_slot(i)); }
            }
        }

        for (const freed_t& f : freed) { destroy(f); }

        std::scoped_lock lock(g_mutex);
        for (std::atomic<chunk_t*>& chunk : g_chunks) { delete chunk.exchange(nullptr); }
        g_slot_count = 0;
        g_free.clear();
        g_by_guid.clear();
        g_guid_by_path.clear();
        g_path_by_guid.clear();
        g_warned.clear();
        g_waiters.clear();
        g_retry.clear();
        g_retry_due.clear();
        g_deferred.clear();
        g_upload_pending.clear();
        g_uploading = 0;
        g_finished.clear();
        g_reloaded.clear();
        g_reloaded_frame.clear();
        g_dep_events.clear();
        g_ready_frame.clear();
        g_stopping = false;
    }

    void read_guid_map(const std::string& path)
    {
        const std::string text = vfs::read_text(path);
        if (text.empty())
        {
            TAU_LOG_INFO("ASSET", "No guid map at {}", path);
            return;
        }

        merge_guid_map(text);
        TAU_LOG_INFO("ASSET", "Read the guid map {}", path);
    }

    void merge_guid_map(const std::string& json_text)
    {
        const nlohmann::json data = nlohmann::json::parse(json_text, nullptr, false);
        if (data.is_discarded() || !data.is_object())
        {
            TAU_LOG_ERROR("ASSET", "The guid map is not a JSON object");
            return;
        }

        std::vector<std::pair<std::string, asset_guid_t>> entries;
        entries.reserve(data.size());
        for (const auto& [path, value] : data.items())
        {
            const asset_guid_t guid = value.is_string() ? parse_guid(value.get<std::string>()) : 0;
            if (guid != 0) { entries.emplace_back(path, guid); }
        }
        merge_locations(entries);
    }

    void merge_locations(std::span<const std::pair<std::string, asset_guid_t>> entries)
    {
        std::scoped_lock lock(g_mutex);
        for (const auto& [path, guid] : entries)
        {
            if (guid == 0) { continue; }

            set_location_locked(path, guid);
            // moved outside the editor: a reload reads the new path
            if (const auto it = g_by_guid.find(guid); it != g_by_guid.end()) { slot_at(it->second)->path = path; }
        }
    }

    std::string location_of(asset_guid_t guid)
    {
        std::scoped_lock lock(g_mutex);
        const auto it = g_path_by_guid.find(guid);
        return it != g_path_by_guid.end() ? it->second : std::string{};
    }

    asset_guid_t guid_of(std::string_view path)
    {
        std::scoped_lock lock(g_mutex);
        return mapped_guid(path);
    }

    std::string resolve(asset_guid_t guid, std::string_view recorded_path)
    {
        if (guid == 0) { return std::string(recorded_path); }

        std::scoped_lock lock(g_mutex);
        if (const auto it = g_path_by_guid.find(guid); it != g_path_by_guid.end()) { return it->second; }

        // deleted or stale map: only the recorded path
        if (g_warned.insert(guid_text(guid)).second)
        {
            TAU_LOG_WARN("ASSET", "Guid {} is not in the map, trying its recorded path '{}'", guid_text(guid),
                         recorded_path);
        }
        return std::string(recorded_path);
    }

    void set_location(std::string_view path, asset_guid_t guid)
    {
        if (guid == 0) { return; }

        std::scoped_lock lock(g_mutex);
        set_location_locked(std::string(path), guid);

        // loaded by path hash: takes the guid, the hash stays an alias
        const asset_guid_t hash = hash_string64(path);
        if (const auto it = g_by_guid.find(hash); hash != guid && it != g_by_guid.end() && !g_by_guid.contains(guid))
        {
            slot_t* slot = slot_at(it->second);
            if (slot->guid.load(std::memory_order_relaxed) == hash)
            {
                slot->alias = hash;
                slot->guid.store(guid, std::memory_order_release);
                g_by_guid.emplace(guid, it->second);

                // a finishing load finds its waiters by guid
                if (auto node = g_waiters.extract(hash)) { g_waiters[guid] = std::move(node.mapped()); }
                if (auto node = g_retry.extract(hash)) { g_retry[guid] = std::move(node.mapped()); }
            }
        }

        // moved asset stays loaded, reload reads the new path
        if (const auto it = g_by_guid.find(guid); it != g_by_guid.end()) { slot_at(it->second)->path = path; }
    }

    void remove_location(std::string_view path)
    {
        std::scoped_lock lock(g_mutex);
        const auto it = g_guid_by_path.find(std::string(path));
        if (it == g_guid_by_path.end()) { return; }

        if (const auto rev = g_path_by_guid.find(it->second); rev != g_path_by_guid.end() && rev->second == path)
        {
            g_path_by_guid.erase(rev);
        }
        g_guid_by_path.erase(it);
    }

    std::vector<std::pair<std::string, asset_guid_t>> locations(std::string_view prefix)
    {
        std::vector<std::pair<std::string, asset_guid_t>> out;
        {
            std::scoped_lock lock(g_mutex);
            for (const auto& [path, guid] : g_guid_by_path)
            {
                if (std::string_view(path).starts_with(prefix)) { out.emplace_back(path, guid); }
            }
        }

        std::sort(out.begin(), out.end());
        return out;
    }

    asset_guid_t parse_guid(std::string_view text) { return guid::from_string(text); }

    std::string guid_text(asset_guid_t guid) { return guid != 0 ? guid::to_string(guid) : std::string{}; }

    void add_type(const asset_type_t& type)
    {
        for (u32 i = 0; i < g_type_count; i++)
        {
            if (g_types[i].id == type.id)
            {
                g_types[i] = type;
                return;
            }
        }

        if (g_type_count == MAX_TYPES)
        {
            TAU_LOG_ERROR("ASSET", "Too many asset types, '{}' is not registered", type.key);
            return;
        }

        g_types[g_type_count++] = type;
    }

    std::span<const asset_type_t> types() { return {g_types, g_type_count}; }

    const asset_type_t* type_by_id(u64 id)
    {
        for (u32 i = 0; i < g_type_count; i++)
        {
            if (g_types[i].id == id) { return &g_types[i]; }
        }
        return nullptr;
    }

    const asset_type_t* type_by_key(std::string_view key)
    {
        for (u32 i = 0; i < g_type_count; i++)
        {
            if (g_types[i].key == key) { return &g_types[i]; }
        }
        return nullptr;
    }

    const asset_type_t* type_by_path(std::string_view path_or_ext)
    {
        const std::string ext = extension_of(path_or_ext);
        if (ext.empty()) { return nullptr; }

        for (u32 i = 0; i < g_type_count; i++)
        {
            const std::vector<std::string_view>& sources = g_types[i].source_extensions;
            if (std::find(sources.begin(), sources.end(), ext) != sources.end()) { return &g_types[i]; }
        }
        for (u32 i = 0; i < g_type_count; i++)
        {
            if (!g_types[i].sub_extension.empty() && g_types[i].sub_extension == ext) { return &g_types[i]; }
        }
        return nullptr;
    }

    bool path_is(std::string_view path, u64 type_id)
    {
        const asset_type_t* type = type_by_path(path);
        return type && type->id == type_id;
    }

    std::string cooked_name(u64 type_id, asset_guid_t guid)
    {
        const asset_type_t* type = type_by_id(type_id);
        if (!type || guid == 0) { return {}; }
        return guid_text(guid) + std::string(type->cooked_extension);
    }

    std::string cooked_path(u64 type_id, std::string_view source_path)
    {
        const std::optional<vfs::asset_path_parts_t> parts = vfs::split_asset_path(source_path);
        if (!parts) { return {}; }

        asset_guid_t guid = 0;
        {
            std::scoped_lock lock(g_mutex);
            guid = mapped_guid(source_path);
        }
        const std::string name = cooked_name(type_id, guid);
        return name.empty() ? std::string{} : vfs::asset_path(parts->ns, name);
    }

    std::optional<sub_asset_path_t> split_sub_asset(std::string_view path)
    {
        for (size_t slash = path.find('/'); slash != std::string_view::npos; slash = path.find('/', slash + 1))
        {
            const std::string_view head = path.substr(0, slash);
            const std::string_view name = path.substr(slash + 1);
            if (name.empty() || name.find('/') != std::string_view::npos) { continue; }

            const asset_type_t* type = type_by_path(head);
            if (type && type->has_sub_assets) { return sub_asset_path_t{head, name}; }
        }
        return std::nullopt;
    }
} // namespace tau::assets
