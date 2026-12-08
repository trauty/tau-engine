#pragma once

#include "tau/defines.h"

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace tau::editor::asset_watch
{
    // answers only which paths may have changed
    struct backend_t
    {
        virtual ~backend_t() = default;

        virtual bool start(const std::filesystem::path& root) = 0;

        // candidates only
        virtual void collect(std::vector<std::filesystem::path>& out) = 0;
    };

    // mtime / size moved, or gone
    std::unique_ptr<backend_t> make_polling_backend();

    using backend_factory_t = std::unique_ptr<backend_t> (*)();

    // engine_root: engine asset sources; its edits also recook project assets built from them
    void start(const std::filesystem::path& game_root, const std::filesystem::path& engine_root = {},
               backend_factory_t make_backend = &make_polling_backend);
    // cancels the running cook; pending saves wait for the next open's full cook
    void stop();

    // per frame: cooks off thread, reloads on the caller
    void tick();

    // after the write: skipped while the file keeps the stamp written, a later write cooks
    void ignore_own_write(const std::filesystem::path& path);

    // after the write; not reloaded (memory holds them), their dependents are
    void cook_saved(std::span<const std::filesystem::path> sources);

    // .meta changed: cooked and reloaded
    void cook_edited(std::span<const std::filesystem::path> sources);

    void flush();

    // cooked, never reloaded
    void set_open_scene(const std::filesystem::path& path);

    bool is_cooking();
} // namespace tau::editor::asset_watch
