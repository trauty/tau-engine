#include "thumbnails.h"

#include "stb/stb_image.h"
#include "stb/stb_image_write.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/preview.h"
#include "tau/asset.h"
#include "tau/assets/texture.h"
#include "tau/hash.h"
#include "tau/jobs.h"
#include "tau/log.h"
#include "tau/render/frame.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/readback.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/shader_shared.h"
#include "tau/vfs.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <vector>

namespace tau::editor::thumbnails
{
    namespace
    {
        namespace fs = std::filesystem;
        namespace graph = renderer::graph;

        constexpr u32 TILE = 128;
        constexpr u32 RENDER = 256;
        constexpr u32 ATLAS = 2048;
        constexpr u32 PER_ROW = ATLAS / TILE;
        constexpr u32 SLOTS = PER_ROW * PER_ROW;
        constexpr u32 NO_SLOT = ~0u;
        // disk reads in flight, subjects loading ahead of the one rendering
        constexpr u32 MAX_READS = 8;
        constexpr u32 MAX_AHEAD = 4;
        // frames a request stays wanted
        constexpr u64 WANTED_FRAMES = 3;
        // renders between collects of what they loaded
        constexpr u32 COLLECT_EVERY = 32;
        constexpr char MAGIC[4] = {'T', 'A', 'U', 'T'};
        // the rig's look or the layout changed: every file renders again
        constexpr u32 FILE_VERSION = 1;

        constexpr u32 OUTPUT = "ThumbnailOutput"_h;
        constexpr u32 VIEW = "Thumbnail"_h;
        constexpr const char* ATLAS_NAME = "ThumbnailAtlas";

        const graph::image_desc_t ATLAS_DESC = {
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .width = ATLAS,
            .height = ATLAS,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            .sampled_alias = true,
        };

        enum class state_e : u8
        {
            // not looked for on disk yet
            UNKNOWN,
            READING,
            // needs a render
            QUEUED,
            RENDERING,
            // in the atlas
            READY,
            // on disk, not in the atlas
            STORED,
            // nothing to show (no subject, failed): the type's tile until a dep is recooked
            NONE,
        };

        // a cooked file the tile shows
        struct dep_t
        {
            asset_guid_t guid = 0;
            std::string file;
            i64 mtime = 0;
            u64 size = 0;
        };

        struct entry_t
        {
            std::string vfs;
            state_e state = state_e::UNKNOWN;
            u32 slot = NO_SLOT;
            // the frame it was last asked for
            u64 wanted = 0;
            // READY with an old image: renders again, shown until then
            bool stale = false;
            std::vector<dep_t> deps;
        };

        // on the IO thread: the file read, its stamps checked, the PNG decoded
        struct read_t
        {
            asset_guid_t guid = 0;
            fs::path path;
            bool valid = false;
            std::vector<dep_t> deps;
            std::vector<u8> pixels;
            std::atomic<bool> done = false;
        };

        // on the IO thread: the PNG encoded and written beside, then renamed over
        struct write_t
        {
            fs::path path;
            std::vector<dep_t> deps;
            std::vector<u8> pixels;
            bool ok = false;
            std::atomic<bool> done = false;
        };

        struct readback_t
        {
            asset_guid_t guid = 0;
            renderer::readback_ticket_t ticket = renderer::READBACK_NONE;
            std::vector<dep_t> deps;
            // its pass recorded: no ticket then means it did not fit
            bool recorded = false;
        };

        struct upload_t
        {
            u32 slot = NO_SLOT;
            std::vector<u8> pixels;
        };

        // what this frame's producers capture into a slot
        struct capture_t
        {
            bool active = false;
            u32 slot = NO_SLOT;
            u32 readback = 0;
            // a view: alpha from its depth
            bool alpha = false;
            gpu::ThumbnailParams params = {};
        };

        struct state_t
        {
            std::unordered_map<asset_guid_t, entry_t> entries;
            std::array<asset_guid_t, SLOTS> slots = {};
            // <cooked_dir>/thumbnails; empty: no project open
            fs::path dir;

            preview::stage_t stage;
            // the stage's entry, 0: none
            asset_guid_t rendering = 0;
            // captured this frame: the stage clears next frame
            bool captured = false;
            // subjects loading ahead of their turn, pinned
            std::vector<std::pair<asset_guid_t, asset_handle_t>> ahead;
            u32 since_collect = 0;

            capture_t capture;
            std::vector<upload_t> uploads;
            std::vector<readback_t> readbacks;
            std::vector<std::unique_ptr<read_t>> reads;
            std::vector<std::unique_ptr<write_t>> writes;
            jobs::counter_t jobs;

            // the atlas' sampled id, from the last frame's graph
            u32 atlas_id = renderer::BINDLESS_NONE;
            u64 frame = 1;
            stats_t stats;
        };

        state_t g;
        renderer::pipelines::pipeline_h g_kernel;

        fs::path file_of(asset_guid_t guid) { return g.dir / (assets::guid_text(guid) + ".thumb"); }

        bool stamp(dep_t& dep)
        {
            std::error_code ec;
            const fs::file_time_type time = fs::last_write_time(dep.file, ec);
            if (ec) { return false; }
            const u64 size = fs::file_size(dep.file, ec);
            if (ec) { return false; }
            dep.mtime = static_cast<i64>(time.time_since_epoch().count());
            dep.size = size;
            return true;
        }

        // the subject's cooked files as they are now
        std::vector<dep_t> deps_of(asset_handle_t asset)
        {
            std::vector<dep_t> out;
            for (const asset_handle_t& h : assets::closure({&asset, 1}))
            {
                dep_t dep;
                dep.guid = h.guid;
                const std::string cooked = assets::cooked_path(assets::type_of(h), assets::path_of(h));
                if (!cooked.empty())
                {
                    dep.file = vfs::resolve(cooked);
                    stamp(dep);
                }
                out.push_back(std::move(dep));
            }
            return out;
        }

        // the file: magic, version, deps (guid, mtime, size, path), the PNG
        template <typename T>
        void put(std::vector<u8>& out, const T& value)
        {
            const u8* bytes = reinterpret_cast<const u8*>(&value);
            out.insert(out.end(), bytes, bytes + sizeof(T));
        }

        template <typename T>
        bool take(std::span<const u8>& in, T& value)
        {
            if (in.size() < sizeof(T)) { return false; }
            std::memcpy(&value, in.data(), sizeof(T));
            in = in.subspan(sizeof(T));
            return true;
        }

        void run_read(read_t& r)
        {
            std::vector<u8> bytes;
            if (std::FILE* f = std::fopen(r.path.string().c_str(), "rb"))
            {
                std::fseek(f, 0, SEEK_END);
                const long size = std::ftell(f);
                std::fseek(f, 0, SEEK_SET);
                if (size > 0)
                {
                    bytes.resize(static_cast<size_t>(size));
                    if (std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) { bytes.clear(); }
                }
                std::fclose(f);
            }

            std::span<const u8> in = bytes;
            char magic[4] = {};
            u32 version = 0;
            u32 count = 0;
            if (!take(in, magic) || std::memcmp(magic, MAGIC, sizeof(MAGIC)) != 0 || !take(in, version) ||
                version != FILE_VERSION || !take(in, count))
            {
                return;
            }
            for (u32 i = 0; i < count; i++)
            {
                dep_t dep;
                u32 length = 0;
                if (!take(in, dep.guid) || !take(in, dep.mtime) || !take(in, dep.size) || !take(in, length) ||
                    in.size() < length)
                {
                    return;
                }
                dep.file.assign(reinterpret_cast<const char*>(in.data()), length);
                in = in.subspan(length);

                // a file changed since: the tile is stale
                dep_t now = dep;
                if (!dep.file.empty() && (!stamp(now) || now.mtime != dep.mtime || now.size != dep.size)) { return; }
                r.deps.push_back(std::move(dep));
            }

            u32 png_size = 0;
            if (!take(in, png_size) || in.size() < png_size) { return; }
            int w = 0;
            int h = 0;
            int channels = 0;
            u8* pixels = stbi_load_from_memory(in.data(), static_cast<int>(png_size), &w, &h, &channels, 4);
            if (!pixels) { return; }
            if (w == static_cast<int>(TILE) && h == static_cast<int>(TILE))
            {
                r.pixels.assign(pixels, pixels + TILE * TILE * 4);
                r.valid = true;
            }
            stbi_image_free(pixels);
        }

        void run_write(write_t& w)
        {
            std::vector<u8> bytes;
            bytes.insert(bytes.end(), MAGIC, MAGIC + sizeof(MAGIC));
            put(bytes, FILE_VERSION);
            put(bytes, static_cast<u32>(w.deps.size()));
            for (const dep_t& dep : w.deps)
            {
                put(bytes, dep.guid);
                put(bytes, dep.mtime);
                put(bytes, dep.size);
                put(bytes, static_cast<u32>(dep.file.size()));
                bytes.insert(bytes.end(), dep.file.begin(), dep.file.end());
            }

            std::vector<u8> png;
            stbi_write_png_to_func(
                [](void* context, void* data, int size)
                {
                    auto* out = static_cast<std::vector<u8>*>(context);
                    out->insert(out->end(), static_cast<const u8*>(data), static_cast<const u8*>(data) + size);
                },
                &png, static_cast<int>(TILE), static_cast<int>(TILE), 4, w.pixels.data(), static_cast<int>(TILE * 4));
            if (png.empty()) { return; }
            put(bytes, static_cast<u32>(png.size()));
            bytes.insert(bytes.end(), png.begin(), png.end());

            std::error_code ec;
            fs::create_directories(w.path.parent_path(), ec);
            fs::path temp = w.path;
            temp += ".tmp";
            std::FILE* f = std::fopen(temp.string().c_str(), "wb");
            if (!f) { return; }
            const bool written = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
            std::fclose(f);
            if (!written)
            {
                fs::remove(temp, ec);
                return;
            }
            fs::rename(temp, w.path, ec);
            w.ok = !ec;
        }

        // the entry gives its slot back
        void free_slot(entry_t& e)
        {
            if (e.slot != NO_SLOT) { g.slots[e.slot] = 0; }
            e.slot = NO_SLOT;
        }

        // a free slot, else the least recently wanted one not wanted this frame (its entry stays on disk); NO_SLOT:
        // every slot is on screen
        u32 claim_slot(asset_guid_t guid, entry_t& e)
        {
            if (e.slot != NO_SLOT) { return e.slot; }

            u32 best = NO_SLOT;
            u64 oldest = ~0ull;
            for (u32 i = 0; i < SLOTS; i++)
            {
                const auto owner = g.entries.find(g.slots[i]);
                if (g.slots[i] == 0 || owner == g.entries.end())
                {
                    best = i;
                    break;
                }
                if (owner->second.wanted < g.frame && owner->second.wanted < oldest)
                {
                    oldest = owner->second.wanted;
                    best = i;
                }
            }
            if (best == NO_SLOT) { return NO_SLOT; }

            if (const auto owner = g.entries.find(g.slots[best]); owner != g.entries.end() && g.slots[best] != 0)
            {
                owner->second.slot = NO_SLOT;
                owner->second.state = state_e::STORED;
            }
            g.slots[best] = guid;
            e.slot = best;
            return best;
        }

        bool wanted(const entry_t& e) { return e.wanted + WANTED_FRAMES >= g.frame; }

        bool needs_render(const entry_t& e)
        { return e.state == state_e::QUEUED || (e.state == state_e::READY && e.stale); }

        void drop_ahead()
        {
            for (const auto& [guid, handle] : g.ahead) { assets::unpin(handle); }
            g.ahead.clear();
        }

        void finish_reads()
        {
            for (auto it = g.reads.begin(); it != g.reads.end();)
            {
                read_t& r = **it;
                if (!r.done.load(std::memory_order_acquire))
                {
                    ++it;
                    continue;
                }

                const auto found = g.entries.find(r.guid);
                if (found != g.entries.end() && found->second.state == state_e::READING)
                {
                    entry_t& e = found->second;
                    if (!r.valid) { e.state = state_e::QUEUED; }
                    else if (const u32 slot = claim_slot(r.guid, e); slot != NO_SLOT)
                    {
                        e.deps = std::move(r.deps);
                        e.state = state_e::READY;
                        e.stale = false;
                        g.uploads.push_back({slot, std::move(r.pixels)});
                        g.stats.read++;
                    }
                    else
                    {
                        e.deps = std::move(r.deps);
                        e.state = state_e::STORED;
                    }
                }
                it = g.reads.erase(it);
            }
        }

        void start_reads()
        {
            for (auto& [guid, e] : g.entries)
            {
                if (g.reads.size() >= MAX_READS) { break; }
                if ((e.state != state_e::UNKNOWN && e.state != state_e::STORED) || !wanted(e)) { continue; }

                auto r = std::make_unique<read_t>();
                r->guid = guid;
                r->path = file_of(guid);
                read_t* job = r.get();
                g.reads.push_back(std::move(r));
                e.state = state_e::READING;
                jobs::kick(
                    [job]
                    {
                        run_read(*job);
                        job->done.store(true, std::memory_order_release);
                    },
                    &g.jobs, jobs::priority_e::IO);
            }
        }

        void finish_writes()
        {
            std::erase_if(g.writes,
                          [](const std::unique_ptr<write_t>& w)
                          {
                              if (!w->done.load(std::memory_order_acquire)) { return false; }
                              if (w->ok) { g.stats.written++; }
                              else
                              {
                                  TAU_LOG_WARN("EDITOR", "Could not write the thumbnail {}", w->path.generic_string());
                              }
                              return true;
                          });
        }

        // the frames recorded them: written once the GPU is done
        void fetch_readbacks()
        {
            std::vector<u8> texels;
            for (auto it = g.readbacks.begin(); it != g.readbacks.end();)
            {
                readback_t& rb = *it;
                if (!rb.recorded)
                {
                    ++it;
                    continue;
                }
                if (rb.ticket == renderer::READBACK_NONE)
                {
                    it = g.readbacks.erase(it);
                    continue;
                }
                if (!renderer::fetch_readback(rb.ticket, texels))
                {
                    ++it;
                    continue;
                }

                auto w = std::make_unique<write_t>();
                w->path = file_of(rb.guid);
                w->deps = std::move(rb.deps);
                w->pixels = texels;
                write_t* job = w.get();
                g.writes.push_back(std::move(w));
                jobs::kick(
                    [job]
                    {
                        run_write(*job);
                        job->done.store(true, std::memory_order_release);
                    },
                    &g.jobs, jobs::priority_e::IO);
                it = g.readbacks.erase(it);
            }
        }

        // the next wanted tile to render: the newest asked for
        asset_guid_t next_to_render()
        {
            asset_guid_t best = 0;
            u64 newest = 0;
            for (const auto& [guid, e] : g.entries)
            {
                if (!needs_render(e) || !wanted(e) || e.wanted < newest) { continue; }
                newest = e.wanted;
                best = guid;
            }
            return best;
        }

        // the next few subjects load while one renders
        void load_ahead()
        {
            std::vector<std::pair<u64, asset_guid_t>> next;
            for (const auto& [guid, e] : g.entries)
            {
                if (guid != g.rendering && needs_render(e) && wanted(e)) { next.push_back({e.wanted, guid}); }
            }
            const size_t count = std::min<size_t>(next.size(), MAX_AHEAD);
            std::partial_sort(next.begin(), next.begin() + static_cast<std::ptrdiff_t>(count), next.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            next.resize(count);

            std::erase_if(g.ahead,
                          [&](const std::pair<asset_guid_t, asset_handle_t>& a)
                          {
                              const bool keep = std::any_of(next.begin(), next.end(),
                                                            [&](const auto& n) { return n.second == a.first; });
                              if (!keep) { assets::unpin(a.second); }
                              return !keep;
                          });
            for (const auto& [wanted_frame, guid] : next)
            {
                if (std::any_of(g.ahead.begin(), g.ahead.end(), [&](const auto& a) { return a.first == guid; }))
                {
                    continue;
                }
                const asset_editors::asset_editor_t* editor = asset_editors::of_path(g.entries[guid].vfs);
                if (!editor || !editor->subject) { continue; }
                const preview::subject_t subject = editor->subject(g.entries[guid].vfs);
                if (subject.asset.is_valid()) { g.ahead.push_back({guid, assets::pin(subject.asset)}); }
            }
        }

        // the stage's subject into a slot this frame: a view of it, or its texture sampled
        void capture(entry_t& e)
        {
            const u32 slot = claim_slot(g.rendering, e);
            if (slot == NO_SLOT) { return; }

            bool alpha = false;
            gpu::ThumbnailParams p = {};
            p.dst_offset = {slot % PER_ROW * TILE, slot / PER_ROW * TILE};
            p.tile = TILE;
            p.scale = 1.0f;
            if (const texture_t* tex = g.stage.subject.image ? g.stage.subject.image(g.stage.subject.asset) : nullptr)
            {
                const u32 size = static_cast<u32>(std::max(tex->width, tex->height));
                const f32 per_tile = tex->cube ? static_cast<f32>(TILE) / 4.0f : static_cast<f32>(TILE);
                p.mode = tex->cube ? TAU_THUMB_CUBE : TAU_THUMB_TEXTURE;
                p.src = tex->cube ? tex->cube_id : tex->bindless_id;
                p.src_size = {static_cast<u32>(tex->width), static_cast<u32>(tex->height)};
                p.lod = std::clamp(std::log2(static_cast<f32>(size) / per_tile), 0.0f,
                                   static_cast<f32>(std::max(tex->mips, 1u) - 1));
                if (tex->cube)
                {
                    // an HDRI: its mean at mid grey, tone mapped
                    const f32 mean = std::max(dot(tex->mean, vec3(0.2126f, 0.7152f, 0.0722f)), 1e-4f);
                    p.scale = 0.18f / mean;
                    p.tonemap = 1u;
                }
            }
            else
            {
                p.mode = TAU_THUMB_VIEW;
                // transparent surfaces write no depth: their tile keeps the sky
                alpha = !g.stage.transparent;
                p.src_size = {RENDER, RENDER};
                renderer::frame::submit_output_target(OUTPUT, {RENDER, RENDER}, VIEW);
                renderer::frame::submit_view(VIEW,
                                             preview::view(g.stage, preview::default_orbit(), 1.0f, "Thumbnails"));
            }

            g.readbacks.push_back({g.rendering, renderer::READBACK_NONE, deps_of(g.stage.subject.asset), false});
            g.capture = {true, slot, static_cast<u32>(g.readbacks.size() - 1), alpha, p};
            e.state = state_e::READY;
            e.stale = false;
            e.deps = g.readbacks.back().deps;
            g.captured = true;
            g.stats.rendered++;
            g.since_collect++;
        }

        void render(const editor_context_t& ctx)
        {
            if (g.captured)
            {
                preview::clear(g.stage);
                g.rendering = 0;
                g.captured = false;
            }
            if (ctx.mode != editor_mode_e::EDIT) { return; }

            // gone from view while it loads: the newest wanted goes first
            if (g.rendering != 0)
            {
                const auto it = g.entries.find(g.rendering);
                if (it == g.entries.end() || !wanted(it->second))
                {
                    if (it != g.entries.end())
                    {
                        it->second.state = it->second.slot != NO_SLOT ? state_e::READY : state_e::QUEUED;
                    }
                    preview::clear(g.stage);
                    g.rendering = 0;
                }
            }
            if (g.rendering == 0)
            {
                g.rendering = next_to_render();
                if (g.rendering == 0)
                {
                    drop_ahead();
                    if (g.since_collect > 0)
                    {
                        g.since_collect = 0;
                        assets::collect();
                    }
                    return;
                }
                entry_t& e = g.entries[g.rendering];
                if (e.state == state_e::QUEUED) { e.state = state_e::RENDERING; }
                preview::show(g.stage, e.vfs);
            }
            load_ahead();

            preview::update(g.stage);
            entry_t& e = g.entries[g.rendering];
            if (g.stage.state == preview::state_e::READY) { capture(e); }
            else if (g.stage.state == preview::state_e::NONE)
            {
                if (e.state != state_e::READY) { e.state = state_e::NONE; }
                e.stale = false;
                if (g.stage.subject.asset.is_valid()) { e.deps = deps_of(g.stage.subject.asset); }
                preview::clear(g.stage);
                g.rendering = 0;
            }

            if (g.since_collect >= COLLECT_EVERY)
            {
                g.since_collect = 0;
                assets::collect();
            }
        }

        // the frame's atlas: lost (a first frame, a reset) every tile goes back to disk
        graph::image_h declare_atlas(graph::graph_t& graph)
        {
            const graph::image_h atlas = graph::persistent_image(graph, ATLAS_NAME, ATLAS_DESC);
            if (graph::restarted(graph, atlas))
            {
                for (auto& [guid, e] : g.entries)
                {
                    if (e.state == state_e::READY)
                    {
                        e.state = state_e::UNKNOWN;
                        e.slot = NO_SLOT;
                    }
                }
                g.slots = {};
                g.uploads.clear();
                g.capture = {};
            }
            return atlas;
        }

        struct capture_pass_t
        {
            graph::image_h src;
            graph::image_h depth;
            graph::image_h atlas;
            u32 view_hash = 0;
            gpu::ThumbnailParams params;
        };

        void record_capture(const graph::record_ctx_t& rc, const void* data)
        {
            const capture_pass_t& d = *static_cast<const capture_pass_t*>(data);
            gpu::ThumbnailParams p = d.params;
            if (d.src.valid()) { p.src = graph::sampled_id(*rc.graph, d.src); }
            p.depth = d.depth.valid() ? graph::sampled_id(*rc.graph, d.depth) : renderer::BINDLESS_NONE;
            p.dst = graph::storage_id(*rc.graph, d.atlas);
            if (!renderer::pipelines::bind(rc, g_kernel, renderer::frame::view_globals_offset(d.view_hash))) { return; }
            renderer::pipelines::push(rc.cmd, {renderer::upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, TILE / 8, TILE / 8, 1);
        }

        struct readback_pass_t
        {
            graph::image_h atlas;
            u32 slot = 0;
            u32 readback = 0;
        };

        void record_tile_readback(const graph::record_ctx_t& rc, const void* data)
        {
            const readback_pass_t& d = *static_cast<const readback_pass_t*>(data);
            const VkRect2D rect = {
                {static_cast<i32>(d.slot % PER_ROW * TILE), static_cast<i32>(d.slot / PER_ROW * TILE)},
                {TILE,                                      TILE                                     }
            };
            if (d.readback >= g.readbacks.size()) { return; }
            readback_t& rb = g.readbacks[d.readback];
            rb.ticket =
                renderer::record_readback(rc.cmd, graph::image(*rc.graph, d.atlas), VK_IMAGE_ASPECT_COLOR_BIT, 4, rect);
            rb.recorded = true;
        }

        // the capture's tile into the atlas, then copied back for its file
        void add_capture(graph::graph_t& graph, graph::image_h atlas, graph::image_h src, graph::image_h depth,
                         u32 view_hash)
        {
            const capture_t c = std::exchange(g.capture, {});
            renderer::reserve_readback(TILE * TILE * 4);
            const graph::pass_h pass =
                graph::add_pass(graph, "ThumbnailCapture", &record_capture,
                                capture_pass_t{src, depth, atlas, view_hash, c.params}, graph::PASS_SIDE_EFFECT);
            if (src.valid()) { graph::use(graph, pass, src, graph::access_e::SAMPLED); }
            if (depth.valid()) { graph::use(graph, pass, depth, graph::access_e::SAMPLED); }
            graph::use(graph, pass, atlas, graph::access_e::STORAGE_WRITE);

            const graph::pass_h copy =
                graph::add_pass(graph, "ThumbnailReadback", &record_tile_readback,
                                readback_pass_t{atlas, c.slot, c.readback}, graph::PASS_SIDE_EFFECT);
            graph::use(graph, copy, atlas, graph::access_e::TRANSFER_SRC);
        }

        // the thumbnail view's output and depth after everything drew
        void build_view_capture(graph::graph_t& graph, const renderer::frame::world_targets_t&,
                                const renderer::frame::view_targets_t& v, ecs::registry_t&)
        {
            if (v.view.name_hash != VIEW || !g.capture.active || g.capture.params.mode != TAU_THUMB_VIEW) { return; }
            if (!v.final_output.valid() || v.final_is_swapchain) { return; }

            const graph::image_h atlas = declare_atlas(graph);
            if (!g.capture.active) { return; }
            const bool alpha = g.capture.alpha && v.scene_depth.valid();
            add_capture(graph, atlas, v.final_output, alpha ? v.scene_depth : graph::image_h{}, VIEW);
        }

        struct upload_pass_t
        { graph::image_h atlas; };

        struct upload_copy_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceSize offset = 0;
            u32 slot = 0;
        };

        void record_uploads(const graph::record_ctx_t& rc, const void* data)
        {
            const upload_pass_t& d = *static_cast<const upload_pass_t*>(data);
            const VkImage image = graph::image(*rc.graph, d.atlas);
            for (const upload_copy_t& c : graph::pass_list<upload_pass_t, upload_copy_t>(data))
            {
                const VkBufferImageCopy region = {
                    .bufferOffset = c.offset,
                    .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                    .imageOffset = {static_cast<i32>(c.slot % PER_ROW * TILE),
                                         static_cast<i32>(c.slot / PER_ROW * TILE), 0},
                    .imageExtent = {TILE, TILE, 1},
                };
                vkCmdCopyBufferToImage(rc.cmd, c.buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            }
        }

        void record_atlas_id(const graph::record_ctx_t& rc, const void* data)
        { g.atlas_id = graph::sampled_id(*rc.graph, *static_cast<const graph::image_h*>(data)); }

        // the tiles read from disk, a texture's capture, then the atlas readable for the UI after it
        void build_frame(graph::graph_t& graph, const renderer::frame::frame_targets_t&, ecs::registry_t&)
        {
            if (g.dir.empty()) { return; }
            const graph::image_h atlas = declare_atlas(graph);

            if (!g.uploads.empty())
            {
                std::vector<upload_copy_t> copies;
                for (const upload_t& u : g.uploads)
                {
                    const renderer::frame_upload_t up = renderer::upload_frame_buffer(u.pixels.data(), u.pixels.size());
                    if (up.buffer != VK_NULL_HANDLE) { copies.push_back({up.buffer, up.offset, u.slot}); }
                }
                g.uploads.clear();
                const graph::pass_h pass =
                    graph::add_pass(graph, "ThumbnailUploads", &record_uploads, upload_pass_t{atlas},
                                    std::span<const upload_copy_t>(copies), graph::PASS_SIDE_EFFECT);
                graph::use(graph, pass, atlas, graph::access_e::TRANSFER_DST);
            }

            if (g.capture.active && g.capture.params.mode != TAU_THUMB_VIEW)
            {
                add_capture(graph, atlas, {}, {}, renderer::frame::MAIN_VIEW);
            }
            else if (g.capture.active)
            {
                // its view did not draw: rendered again
                g.readbacks.erase(g.readbacks.begin() + g.capture.readback);
                if (const auto it = g.entries.find(g.slots[g.capture.slot]); it != g.entries.end())
                {
                    free_slot(it->second);
                    it->second.state = state_e::QUEUED;
                }
                g.capture = {};
            }

            // the UI samples it after this: its layout and its id
            const graph::pass_h pass =
                graph::add_pass(graph, "ThumbnailAtlas", &record_atlas_id, atlas, graph::PASS_SIDE_EFFECT);
            graph::use(graph, pass, atlas, graph::access_e::SAMPLED, graph::load_e::LOAD,
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        }

        void wait_jobs()
        {
            if (!jobs::wait(&g.jobs, 10000)) { TAU_LOG_WARN("EDITOR", "Thumbnail jobs still running"); }
            g.reads.clear();
            g.writes.clear();
        }

        // the next project's thumbnails, or none
        void reset(const std::string& cooked_dir)
        {
            wait_jobs();
            drop_ahead();
            preview::reset(g.stage);
            g.entries.clear();
            g.slots = {};
            g.rendering = 0;
            g.captured = false;
            g.capture = {};
            g.uploads.clear();
            g.readbacks.clear();
            g.since_collect = 0;
            g.stats = {};
            g.dir = cooked_dir.empty() ? fs::path{} : fs::path(cooked_dir) / "thumbnails";
        }
    } // namespace

    void init(editor_context_t&)
    {
        g_kernel = renderer::pipelines::find("engine://assets/shaders/thumbnail.slang", "cs_thumbnail");
        renderer::frame::register_producer("EditorThumbnailCapture", renderer::FEATURE_ORDER_UI, &build_view_capture);
        renderer::frame::register_frame_producer("EditorThumbnails", renderer::FEATURE_ORDER_UI - 1, &build_frame);

        events::on(events::event_e::PROJECT_OPENED,
                   [](world_t&, editor_context_t& ctx) { reset(ctx.project.cooked_dir); });
        // the stage's world may hold the closing library's components
        events::on(events::event_e::TYPES_UNLOADING,
                   [](world_t&, editor_context_t&)
                   {
                       if (g.rendering != 0 && !g.captured)
                       {
                           entry_t& e = g.entries[g.rendering];
                           if (e.state == state_e::RENDERING) { e.state = state_e::QUEUED; }
                       }
                       g.rendering = 0;
                       g.captured = false;
                       drop_ahead();
                       preview::reset(g.stage);
                   });
    }

    void shutdown() { reset({}); }

    std::optional<tile_t> request(const std::string& vfs)
    {
        if (g.dir.empty()) { return std::nullopt; }
        const asset_guid_t guid = assets::guid_of(vfs);
        if (guid == 0) { return std::nullopt; }

        auto it = g.entries.find(guid);
        if (it == g.entries.end())
        {
            const asset_editors::asset_editor_t* editor = asset_editors::of_path(vfs);
            if (!editor || !editor->subject) { return std::nullopt; }
            it = g.entries.emplace(guid, entry_t{}).first;
        }
        entry_t& e = it->second;
        if (e.vfs != vfs) { e.vfs = vfs; }
        e.wanted = g.frame;
        if (e.state != state_e::READY || e.slot == NO_SLOT || g.atlas_id == renderer::BINDLESS_NONE)
        {
            return std::nullopt;
        }
        constexpr f32 STEP = static_cast<f32>(TILE) / static_cast<f32>(ATLAS);
        const vec2 corner(static_cast<f32>(e.slot % PER_ROW) * STEP, static_cast<f32>(e.slot / PER_ROW) * STEP);
        return tile_t{g.atlas_id, corner, corner + vec2(STEP, STEP)};
    }

    void update(const editor_context_t& ctx)
    {
        if (g.dir.empty()) { return; }

        finish_reads();
        start_reads();
        finish_writes();
        fetch_readbacks();
        render(ctx);
        g.frame++;
    }

    void cooked(std::span<const std::string> vfs_names)
    {
        std::vector<asset_guid_t> changed;
        for (const std::string& name : vfs_names)
        {
            if (const asset_guid_t guid = assets::guid_of(name); guid != 0) { changed.push_back(guid); }
            for (const auto& [path, guid] : assets::locations(name + "/")) { changed.push_back(guid); }
        }
        if (changed.empty()) { return; }

        for (auto& [guid, e] : g.entries)
        {
            const bool shows =
                std::find(changed.begin(), changed.end(), guid) != changed.end() ||
                std::any_of(e.deps.begin(), e.deps.end(), [&](const dep_t& d)
                            { return std::find(changed.begin(), changed.end(), d.guid) != changed.end(); });
            if (!shows) { continue; }
            if (e.state == state_e::READY) { e.stale = true; }
            else if (e.state == state_e::STORED || e.state == state_e::NONE) { e.state = state_e::QUEUED; }
        }
    }

    stats_t stats()
    {
        stats_t out = g.stats;
        out.entries = static_cast<u32>(g.entries.size());
        out.in_atlas =
            static_cast<u32>(std::count_if(g.slots.begin(), g.slots.end(), [](asset_guid_t s) { return s != 0; }));
        for (const auto& [guid, e] : g.entries)
        {
            const bool settled = e.state == state_e::NONE || (e.state == state_e::READY && !e.stale);
            if (wanted(e) && !settled) { out.pending++; }
        }
        return out;
    }
} // namespace tau::editor::thumbnails
