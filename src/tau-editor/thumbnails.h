#pragma once

#include "tau/defines.h"
#include "tau/math.h"

#include <optional>
#include <span>
#include <string>

namespace tau { struct editor_context_t; } // namespace tau

// the asset tiles' images: rendered once per change in a preview stage of their own (a world subject at 256 px, a
// texture at the level that fits), kept as 128 px tiles of one GPU atlas (the least recently asked for give way) and
// on disk under <cooked_dir>/thumbnails with the stamps of every cooked file they show: a restart reads them back
// without loading the assets, a recook of any of those files renders the tile again
namespace tau::editor::thumbnails
{
    struct tile_t
    {
        // sampled id
        u32 image = 0;
        vec2 uv0;
        vec2 uv1;
    };

    void init(editor_context_t& ctx);
    // its disk jobs finish first
    void shutdown();

    // the tile's image; nullopt: none (yet), the type's tile. Asking makes it wanted: the tiles asked for in the last
    // frames render first, the newest first
    std::optional<tile_t> request(const std::string& vfs);
    // once a frame after the UI: reads, renders (Edit only), uploads, writes
    void update(const editor_context_t& ctx);
    // recooked assets (vfs names): their tiles and those showing them render again
    void cooked(std::span<const std::string> vfs_names);

    struct stats_t
    {
        u32 entries = 0;
        u32 in_atlas = 0;
        // wanted tiles not settled yet (read, queued, rendering, stale)
        u32 pending = 0;
        // since the project opened
        u32 rendered = 0;
        u32 read = 0;
        u32 written = 0;
    };
    stats_t stats();
} // namespace tau::editor::thumbnails
