#pragma once

#include "tau/defines.h"
#include "tau/hash.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace entt { class meta_ctx; }

namespace tau
{
    using asset_guid_t = u64_t;

    enum class asset_state_e : u8_t
    {
        NONE,
        QUEUED,
        LOADING,
        READY,
        FAILED,
        // state() reports these as LOADING
        READING,
        READ,
        // copy pending (await_upload)
        UPLOADING,
    };

    struct asset_handle_t
    {
        asset_guid_t guid = 0;
        u32_t slot = UINT32_MAX;

        bool is_valid() const { return guid != 0; }
        explicit operator bool() const { return is_valid(); }
        bool operator==(const asset_handle_t& other) const { return guid == other.guid; }
    };

    template <typename T>
    struct asset_t
    {
        asset_handle_t handle;

        asset_t() = default;
        explicit asset_t(asset_handle_t untyped) : handle(untyped) {}

        asset_guid_t guid() const { return handle.guid; }
        bool is_valid() const { return handle.is_valid(); }
        explicit operator bool() const { return is_valid(); }
        operator asset_handle_t() const { return handle; }
        bool operator==(const asset_t& other) const { return handle == other.handle; }
    };

    enum class asset_dep_e : u8_t
    {
        KEEP,
        RELOAD,
    };

    // specialized next to each asset type, static:
    //   load(path, bytes) -> std::optional<T>   required
    //   unload(T&)
    //   deps(const T&, out)                     under the table lock: copy only
    //   dep_changed(T&, dep) -> asset_dep_e     dep reloaded in place, or loaded after this saw it unloaded
    //   publish(T&)                             uploads done, before READY; main or blocking-load thread
    template <typename T>
    struct asset_loader_t;

    struct asset_type_t
    {
        // id: its hash
        std::string_view key;
        std::string_view display_name;

        std::string_view cooked_extension;
        // lowercase with dot
        std::vector<std::string_view> source_extensions;

        // engine JSON; foreign formats keep it in a .meta
        bool guid_in_source = false;

        u32_t import_type = 0;

        bool has_sub_assets = false;
        std::string_view sub_extension;

        // load_ref() queues instead of blocking
        bool async = false;

        u64_t id = 0;

        void* (*create)() = nullptr;
        void (*destroy)(void* asset) = nullptr;
        void (*move)(void* to, void* from) = nullptr;
        bool (*load)(void* out, const std::string& path, std::span<const u8_t> bytes) = nullptr;
        void (*unload)(void* asset) = nullptr;
        void (*deps)(const void* asset, std::vector<asset_handle_t>& out) = nullptr;
        asset_dep_e (*dep_changed)(void* asset, asset_handle_t dep) = nullptr;
        void (*publish)(void* asset) = nullptr;
        void (*reflect)(entt::meta_ctx& ctx) = nullptr;
    };
} // namespace tau

// no refcounts: collect() frees what no world, pin or kept asset reaches
namespace tau::assets
{
    namespace detail
    {
        TAU_ENGINE_API asset_handle_t load(u64_t type_id, std::string_view path, bool async);
        TAU_ENGINE_API void* get(u64_t type_id, asset_handle_t handle);
    } // namespace detail

    // loads once per path; other threads wait
    template <typename T>
    asset_t<T> load(std::string_view path)
    { return asset_t<T>{detail::load(get_type_id<T>(), path, false)}; }

    // returns at once, a job loads it, state() follows it
    template <typename T>
    asset_t<T> load_async(std::string_view path)
    { return asset_t<T>{detail::load(get_type_id<T>(), path, true)}; }

    // async types queue, the rest block
    // in a loader: never waits (refs may cycle), dep_changed() once it finishes
    TAU_ENGINE_API asset_handle_t load_ref(u64_t type_id, std::string_view path);
    // outside a loader: user's asset hears dep_changed() once the in-flight dep finishes
    TAU_ENGINE_API void notify(asset_handle_t dep, const void* user);

    template <typename T>
    asset_t<T> load_ref(std::string_view path)
    { return asset_t<T>{load_ref(get_type_id<T>(), path)}; }

    // in a loader: READY once the transfer timeline reaches value; outside: waits
    TAU_ENGINE_API void await_upload(u64_t value);

    // null until loaded; valid until collect / reload
    template <typename T>
    T* get(asset_t<T> asset)
    { return static_cast<T*>(detail::get(get_type_id<T>(), asset.handle)); }

    TAU_ENGINE_API asset_handle_t load(u64_t type_id, std::string_view path);

    TAU_ENGINE_API asset_state_e state(asset_handle_t handle);
    // incl. pending copies
    TAU_ENGINE_API u32_t in_flight();

    // main thread, once per frame
    TAU_ENGINE_API void update();
    TAU_ENGINE_API std::span<const asset_handle_t> ready_this_frame();
    TAU_ENGINE_API std::span<const asset_handle_t> reloaded_this_frame();
    // update() per round
    TAU_ENGINE_API bool wait_all(u32_t timeout_ms);
    TAU_ENGINE_API u64_t type_of(asset_handle_t handle);
    // load path, else guid map path
    TAU_ENGINE_API std::string path_of(asset_handle_t handle);

    TAU_ENGINE_API asset_handle_t find(asset_guid_t guid);
    TAU_ENGINE_API asset_handle_t find(std::string_view path);
    // the loaded ones of a type (ready or uploading)
    TAU_ENGINE_API std::vector<asset_handle_t> loaded(u64_t type_id);

    // loaders keep what only an editor reads (a prefab's source); set before the first load
    TAU_ENGINE_API void set_keep_sources(bool keep);
    TAU_ENGINE_API bool keeps_sources();

    // survives collect()
    TAU_ENGINE_API asset_handle_t pin(asset_handle_t handle);
    TAU_ENGINE_API void unpin(asset_handle_t handle);

    template <typename T>
    asset_t<T> pin(asset_t<T> asset)
    {
        pin(asset.handle);
        return asset;
    }

    // every asset loaded on this thread while it lives is pinned and listed in out, as often as loaded: a decode off
    // the main thread keeps what it loaded past a collect(); unpin them once the world holds them
    struct TAU_ENGINE_API pin_scope_t
    {
        explicit pin_scope_t(std::vector<asset_handle_t>& out);
        ~pin_scope_t();
        pin_scope_t(const pin_scope_t&) = delete;
        pin_scope_t& operator=(const pin_scope_t&) = delete;

      private:
        std::vector<asset_handle_t>* out = nullptr;
        void* scope = nullptr;
        void* outer = nullptr;
    };
    TAU_ENGINE_API void unpin(std::span<const asset_handle_t> handles);

    struct settled_t
    {
        u32_t done = 0;
        u32_t total = 0;
    };
    // the assets and every dep of theirs, each once: how many finished (ready or failed); a dep counts from when its
    // user has loaded, so the total grows as they do
    TAU_ENGINE_API settled_t settled(std::span<const asset_handle_t> handles);

    // in-flight loads stay
    TAU_ENGINE_API void collect();

    // what collect() keeps besides the worlds' components (handles a game holds elsewhere); a game library's go at its
    // unload
    using roots_fn_t = void (*)(std::vector<asset_handle_t>& out);
    TAU_ENGINE_API void add_roots(roots_fn_t fn);

    // TAU_ASSET_ROOTS's registrar
    struct roots_registrar_t
    {
        explicit roots_registrar_t(roots_fn_t fn) { add_roots(fn); }
    };

    // in place, handles stay valid; a failed reload keeps the old one
    // loads in flight: queued for update() (true)
    TAU_ENGINE_API bool reload(std::string_view path);
    TAU_ENGINE_API bool reload(asset_handle_t handle);

    // engine::stop_jobs: queued loads fail, async ones refused
    TAU_ENGINE_API void stop_loading();
    // after the job threads ended
    TAU_ENGINE_API void shutdown();

    // in each cooked tree (<tree>/guid_map.json): that tree's source paths and their guids
    inline constexpr std::string_view GUID_MAP_FILE = "guid_map.json";

    TAU_ENGINE_API void read_guid_map(const std::string& path);
    TAU_ENGINE_API void merge_guid_map(const std::string& json_text);
    // as merge_guid_map, already parsed
    TAU_ENGINE_API void merge_locations(std::span<const std::pair<std::string, asset_guid_t>> entries);
    // the map's path for the guid, empty if it has none (never loaded, deleted)
    TAU_ENGINE_API std::string location_of(asset_guid_t guid);

    TAU_ENGINE_API asset_guid_t guid_of(std::string_view path);
    // guid first, recorded path as fallback
    TAU_ENGINE_API std::string resolve(asset_guid_t guid, std::string_view recorded_path);
    // map and loaded asset follow
    TAU_ENGINE_API void set_location(std::string_view path, asset_guid_t guid);
    TAU_ENGINE_API void remove_location(std::string_view path);
    TAU_ENGINE_API std::vector<std::pair<std::string, asset_guid_t>> locations(std::string_view prefix = {});

    // 16 hex digits
    TAU_ENGINE_API asset_guid_t parse_guid(std::string_view text);
    TAU_ENGINE_API std::string guid_text(asset_guid_t guid);

    TAU_ENGINE_API std::span<const asset_type_t> types();
    TAU_ENGINE_API const asset_type_t* type_by_id(u64_t id);
    TAU_ENGINE_API const asset_type_t* type_by_key(std::string_view key);
    TAU_ENGINE_API const asset_type_t* type_by_path(std::string_view path_or_ext);
    TAU_ENGINE_API bool path_is(std::string_view path, u64_t type_id);

    template <typename T>
    bool path_is(std::string_view path)
    { return path_is(path, get_type_id<T>()); }
    // a cooked file's name in its tree: <16 hex digits of the guid><cooked extension>
    TAU_ENGINE_API std::string cooked_name(u64_t type_id, asset_guid_t guid);
    // "<ns>://assets/<cooked_name>" through the guid map; empty without a guid or outside the asset namespaces
    TAU_ENGINE_API std::string cooked_path(u64_t type_id, std::string_view source_path);

    struct sub_asset_path_t
    {
        std::string_view model;
        std::string_view name;
    };

    // <model>/<name>, nullopt for any other path
    TAU_ENGINE_API std::optional<sub_asset_path_t> split_sub_asset(std::string_view path);
} // namespace tau::assets

// after `void fn(std::vector<tau::assets::asset_handle_t>& out)`: TAU_ASSET_ROOTS(fn)
#define TAU_ASSET_ROOTS(fn) static const tau::assets::roots_registrar_t TAU_CAT(tau_asset_roots_, __COUNTER__)(&fn)
