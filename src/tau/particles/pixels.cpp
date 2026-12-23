#include "tau/particles/pixels.h"

#include "tau/assets/class_list_format.h"
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/particles/compile.h"
#include "tau/particles/particles.h"
#include "tau/vfs.h"

#include <algorithm>
#include <string>
#include <utility>

namespace tau::particles
{
    namespace detail
    {
        namespace
        {
            namespace pipelines = renderer::pipelines;

            constexpr u32 MAGIC = 0x58495054; // "TPIX"
            constexpr u32 VERSION = 1;

            // as cooked: the namespace its shader is under
            struct cooked_t
            {
                pixel_set_t set;
                std::string_view name_space;
            };

            // the one that draws
            pixel_set_t g_set;
            pixel_pipelines_t g_pipelines;
            cooked_t g_cooked;
            // it is not that one yet
            bool g_waits = false;
            // pipelines::version() as they were last looked for
            u64 g_looked = 0;
        } // namespace

        std::vector<u8> write_pixels(const pixel_set_t& set)
        {
            byte_writer_t out;
            out.write(MAGIC);
            out.write(VERSION);
            out.write(set.draw);
            out.write(static_cast<u32>(set.pixels.size()));
            for (const u64 hash : set.pixels) { out.write(hash); }
            return std::move(out.data);
        }

        bool read_pixels(std::span<const u8> bytes, pixel_set_t& out)
        {
            out = {};
            byte_reader_t in{bytes};
            u32 magic = 0;
            u32 version = 0;
            u32 count = 0;
            if (!in.read(magic) || magic != MAGIC || !in.read(version) || version != VERSION || !in.read(out.draw) ||
                !in.read(count) || !in.fits(count, sizeof(u64)))
            {
                out = {};
                return false;
            }
            out.pixels.resize(count);
            for (u64& hash : out.pixels) { in.read(hash); }
            return in.ok;
        }

        void update_pixels()
        {
            if (!g_waits) { return; }
            pixel_pipelines_t found;
            if (g_cooked.set.draw != 0)
            {
                const u64 there = pipelines::version();
                if (g_looked == there) { return; }
                g_looked = there;
                const std::string path = draw_path(g_cooked.name_space, g_cooked.set.draw);
                found = {pipelines::lookup(path, DRAW_OVER), pipelines::lookup(path, DRAW_MASKED),
                         pipelines::lookup(path, DRAW_FRONT)};
                for (const pipelines::pipeline_h p : {found.over, found.masked, found.front})
                {
                    if (pipelines::get(p) == VK_NULL_HANDLE) { return; }
                }
            }
            g_set = g_cooked.set;
            g_pipelines = found;
            g_waits = false;
        }

        u32 pixel_place(u64 pixel)
        {
            const auto it = std::ranges::find(g_set.pixels, pixel);
            return it != g_set.pixels.end() ? static_cast<u32>(it - g_set.pixels.begin()) : NO_PLACE;
        }

        bool is_cooked(u64 pixel) { return std::ranges::find(g_cooked.set.pixels, pixel) != g_cooked.set.pixels.end(); }

        const pixel_pipelines_t& pixel_pipelines() { return g_pipelines; }

        void clear_pixels()
        {
            g_set = {};
            g_pipelines = {};
            g_waits = true;
            g_looked = 0;
        }
    } // namespace detail

    void load()
    {
        using namespace detail;
        g_cooked = {};
        for (const std::string_view ns : {vfs::GAME_NS, vfs::ENGINE_NS})
        {
            const std::string file = vfs::asset_path(ns, std::string(CLASS_LIST_DIR) + "/" + std::string(PIXELS_FILE));
            if (!vfs::exists(file)) { continue; }
            if (!read_pixels(vfs::read_bytes(file).value_or(std::vector<u8>{}), g_cooked.set))
            {
                TAU_LOG_ERROR("PARTICLES", "{} is not of this engine version, recook", file);
            }
            g_cooked.name_space = ns;
            break;
        }
        g_waits = true;
        g_looked = 0;
    }
} // namespace tau::particles