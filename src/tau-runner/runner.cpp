#include "runner.h"

#include "tau-tools/gpu_telemetry.h"
#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/components/camera.h"
#include "tau/components/irradiance_volume.h"
#include "tau/components/reflection_probe.h"
#include "tau/components/renderer.h"
#include "tau/components/skinning.h"
#include "tau/components/tag.h"
#include "tau/components/transform.h"
#include "tau/engine.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/render/frame.h"
#include "tau/render/geometry.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/gi.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/path_trace.h"
#include "tau/render/post/exposure.h"
#include "tau/render/ray_view.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/scene.h"
#include "tau/render/transparency.h"
#include "tau/render/volumetrics.h"
#include "tau/render/world_grid.h"
#include "tau/rhi/context.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_timers.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/readback.h"
#include "tau/rhi/renderdoc.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/shader_shared.h"
#include "tau/rhi/static_image.h"
#include "tau/systems/guid.h"
#include "tau/time.h"
#include "tau/world.h"

#include <SDL3/SDL_timer.h>
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string_view>
#include <vector>

namespace tau::runner
{
    namespace
    {
        constexpr f64 TIMING_WARMUP_SECONDS = 3.0;
        // loads can start while the first frames draw, so idle has to hold a while
        constexpr u32_t SETTLE_FRAMES = 10;
        constexpr u32_t HDR_FORMAT_RGBA16F = 97;
        constexpr u32_t FORMAT_RGBA32F = 109;
        constexpr u32_t FORMAT_R8_UINT = 13;

        enum class phase_e : u8_t
        {
            LOADING,
            RUNNING,
            WAIT_DUMP,
            DONE,
        };

        options_t opts;
        phase_e phase = phase_e::LOADING;
        u32_t idle_frames = 0;
        u32_t frame = 0;
        u64_t run_start_ns = 0;
        bool capture_this_frame = false;
        renderer::readback_ticket_t ticket = renderer::READBACK_NONE;
        renderer::readback_ticket_t ldr_ticket = renderer::READBACK_NONE;
        VkFormat ldr_format = VK_FORMAT_UNDEFINED;
        renderer::readback_ticket_t rayhit_ticket = renderer::READBACK_NONE;
        renderer::readback_ticket_t instance_ticket = renderer::READBACK_NONE;
        renderer::readback_ticket_t query_ticket = renderer::READBACK_NONE;
        bool hdr_written = false;
        bool query_printed = false;

        struct walk_t
        {
            ecs::entity_t camera = ecs::NULL_ENTITY;
            vec3 from_position;
            vec3 to_position;
            quat from_rotation;
            quat to_rotation;
            f32 time = 0.0f;
        };
        walk_t walk;
        bool ldr_written = false;
        bool rayhit_written = false;
        // the G-buffer: albedo, normal, material, emissive, motion, depth
        struct gbuffer_dump_t
        {
            const char* name;
            u32_t texel_size;
            u32_t format;
            renderer::readback_ticket_t ticket = renderer::READBACK_NONE;
        };
        gbuffer_dump_t gbuffer_dumps[6] = {
            {"albedo",   4, VK_FORMAT_R8G8B8A8_UNORM         },
            {"normal",   8, VK_FORMAT_R16G16B16A16_SNORM     },
            {"material", 2, VK_FORMAT_R8G8_UNORM             },
            {"emissive", 4, VK_FORMAT_B10G11R11_UFLOAT_PACK32},
            {"motion",   4, VK_FORMAT_R16G16_SFLOAT          },
            {"depth",    4, VK_FORMAT_D32_SFLOAT             },
        };
        bool gbuffer_written = false;
        // beside the G-buffer: the directional light cascades' depth atlas, when drawn
        renderer::readback_ticket_t dir_light_atlas_ticket = renderer::READBACK_NONE;
        VkExtent2D dir_light_atlas_extent = {};

        // --gbuffer-from: the files' texels back to back, image by image (16-byte aligned)
        struct gbuffer_source_t
        {
            std::vector<u8_t> bytes;
            VkExtent2D extent = {};
            VkDeviceSize offsets[5] = {};
            bool uploaded = false;
        } gbuffer_source;
        VkExtent2D captured_extent = {};
        bool ok = true;

        // over the timed frames; a value < 0 never counts
        struct telemetry_sum_t
        {
            u32_t samples = 0;
            f64 gpu_mhz = 0.0, mem_mhz = 0.0, power_w = 0.0, temp_c = 0.0, power_limited = 0.0;
            f32 gpu_mhz_min = 1e9f, gpu_mhz_max = 0.0f, temp_c_max = 0.0f;
        } telemetry;

        void add_telemetry(const tools::gpu_telemetry::sample_t& s)
        {
            if (s.gpu_mhz < 0.0f) { return; }
            telemetry.samples++;
            telemetry.gpu_mhz += s.gpu_mhz;
            telemetry.mem_mhz += std::max(s.mem_mhz, 0.0f);
            telemetry.power_w += std::max(s.power_w, 0.0f);
            telemetry.temp_c += std::max(s.temp_c, 0.0f);
            telemetry.power_limited += std::max(s.power_limited, 0.0f);
            telemetry.gpu_mhz_min = std::min(telemetry.gpu_mhz_min, s.gpu_mhz);
            telemetry.gpu_mhz_max = std::max(telemetry.gpu_mhz_max, s.gpu_mhz);
            telemetry.temp_c_max = std::max(telemetry.temp_c_max, s.temp_c);
        }

        template <typename T>
        bool parse_number(std::string_view text, T& out)
        {
            const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
            return ec == std::errc{} && end == text.data() + text.size();
        }

        f64 seconds_since(u64_t start_ns) { return static_cast<f64>(SDL_GetTicksNS() - start_ns) * 1e-9; }

        void record_dump(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const renderer::graph::image_h color = *static_cast<const renderer::graph::image_h*>(data);
            const VkRect2D rect = {
                {0, 0},
                captured_extent
            };
            ticket =
                renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, color),
                                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 8, rect);
        }

        void build_dump_pass(renderer::graph::graph_t& g, const renderer::frame::targets_t& t, ecs::registry_t&)
        {
            if (!capture_this_frame || opts.dump_hdr.empty() || !t.scene_color.valid()) { return; }

            captured_extent = renderer::frame::render_extent();
            const renderer::graph::pass_h pass = renderer::graph::add_pass(
                g, "RunnerHdrDump", &record_dump, t.scene_color, renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, t.scene_color, renderer::graph::access_e::TRANSFER_SRC);
        }

        void record_ldr(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const renderer::graph::image_h output = *static_cast<const renderer::graph::image_h*>(data);
            const VkRect2D rect = {
                {0, 0},
                captured_extent
            };
            ldr_ticket =
                renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, output),
                                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 4, rect);
        }

        struct query_pass_t
        {
            renderer::graph::buffer_h out;
            u64_t size = 0;
        };

        void record_query(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const query_pass_t& q = *static_cast<const query_pass_t*>(data);
            query_ticket = renderer::record_readback(rc.cmd, renderer::graph::buffer(*rc.graph, q.out), 0, q.size);
        }

        // after the GI's update
        void build_query_pass(renderer::graph::graph_t& g, const renderer::frame::targets_t& t, ecs::registry_t&)
        {
            if (!capture_this_frame) { return; }
            const query_pass_t q = {renderer::gi::query(g, t, opts.probe_query), opts.probe_query.size() * 6 * 16};
            if (!q.out.valid()) { return; }
            // the frame's image dumps beside it (recorded after it: the buffer grows before a first copy only)
            const VkExtent2D e = renderer::frame::render_extent();
            renderer::reserve_readback(u64_t(e.width) * e.height * 16 + q.size);
            const renderer::graph::pass_h pass =
                renderer::graph::add_pass(g, "RunnerProbeQuery", &record_query, q, renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, q.out, renderer::graph::access_e::TRANSFER_SRC);
        }

        // a line per point: the finest cascade holding it, the luminance per normal, the local volume reading it
        void print_query(const std::vector<u8_t>& bytes)
        {
            constexpr const char* NAMES[6] = {"+x", "-x", "+y", "-y", "+z", "-z"};
            const std::size_t count = std::min(bytes.size() / sizeof(vec4), opts.probe_query.size() * 6);
            for (std::size_t i = 0; i < count; i++)
            {
                vec4 o;
                std::memcpy(&o, &bytes[i * sizeof(vec4)], sizeof(vec4));
                const vec3& p = opts.probe_query[i / 6];
                const i32 volume = static_cast<i32>(o.w / TAU_GI_QUERY_VOLUME_STEP) - 1;
                const f32 cascade = o.w - static_cast<f32>(volume + 1) * TAU_GI_QUERY_VOLUME_STEP;
                if (i % 6 == 0) { std::printf("probe-query: (%.2f %.2f %.2f) cascade %.0f:", p.x, p.y, p.z, cascade); }
                std::printf(" %s %.4f", NAMES[i % 6], 0.2126f * o.x + 0.7152f * o.y + 0.0722f * o.z);
                if (i % 6 == 5) { std::printf(volume >= 0 ? " volume %d\n" : "\n", volume); }
            }
        }

        // after everything, the UI included
        void build_ldr_pass(renderer::graph::graph_t& g, const renderer::frame::targets_t& t, ecs::registry_t&)
        {
            if (!capture_this_frame || opts.dump_ldr.empty() || !t.final_output.valid()) { return; }

            captured_extent = renderer::graph::extent(g, t.final_output);
            ldr_format = renderer::graph::format(g, t.final_output);
            const renderer::graph::pass_h pass = renderer::graph::add_pass(
                g, "RunnerLdrDump", &record_ldr, t.final_output, renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, t.final_output, renderer::graph::access_e::TRANSFER_SRC);
        }

        struct rayhit_images_t
        {
            renderer::graph::image_h hits;
            renderer::graph::image_h instance;
        };

        void record_rayhit(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const rayhit_images_t& images = *static_cast<const rayhit_images_t*>(data);
            const VkRect2D rect = {
                {0, 0},
                captured_extent
            };
            rayhit_ticket =
                renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, images.hits),
                                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 16, rect);
            instance_ticket =
                renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, images.instance),
                                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 4, rect);
        }

        void build_rayhit_pass(renderer::graph::graph_t& g, const renderer::frame::targets_t& t, ecs::registry_t&)
        {
            if (!capture_this_frame || opts.dump_rayhit.empty() || !t.ray_hits.valid()) { return; }

            captured_extent = renderer::graph::extent(g, t.ray_hits);
            const renderer::graph::pass_h pass = renderer::graph::add_pass(g, "RunnerRayHitDump", &record_rayhit,
                                                                           rayhit_images_t{t.ray_hits, t.ray_instance},
                                                                           renderer::graph::PASS_SIDE_EFFECT);
            renderer::graph::use(g, pass, t.ray_hits, renderer::graph::access_e::TRANSFER_SRC);
            renderer::graph::use(g, pass, t.ray_instance, renderer::graph::access_e::TRANSFER_SRC);
        }

        struct gbuffer_images_t
        {
            renderer::graph::image_h images[6];
            renderer::graph::image_h dir_light_atlas;
        };

        void record_gbuffer(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const gbuffer_images_t& gb = *static_cast<const gbuffer_images_t*>(data);
            const VkRect2D rect = {
                {0, 0},
                captured_extent
            };
            for (u32_t i = 0; i < 6; i++)
            {
                gbuffer_dumps[i].ticket = renderer::record_readback(
                    rc.cmd, renderer::graph::image(*rc.graph, gb.images[i]), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    i == 5 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, gbuffer_dumps[i].texel_size, rect);
            }
            if (gb.dir_light_atlas.valid())
            {
                dir_light_atlas_ticket =
                    renderer::record_readback(rc.cmd, renderer::graph::image(*rc.graph, gb.dir_light_atlas),
                                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT, 4,
                                              {
                                                  {0, 0},
                                                  dir_light_atlas_extent
                });
            }
        }

        void build_gbuffer_pass(renderer::graph::graph_t& g, const renderer::frame::targets_t& t, ecs::registry_t&)
        {
            if (!capture_this_frame || opts.dump_gbuffer.empty() || !t.gbuffer.albedo.valid()) { return; }

            captured_extent = renderer::graph::extent(g, t.gbuffer.albedo);
            u64_t bytes = 0;
            for (const gbuffer_dump_t& d : gbuffer_dumps)
            {
                bytes += (u64_t(captured_extent.width) * captured_extent.height * d.texel_size + 15) & ~u64_t(15);
            }
            if (t.dir_light.atlas.valid())
            {
                dir_light_atlas_extent = renderer::graph::extent(g, t.dir_light.atlas);
                bytes += u64_t(dir_light_atlas_extent.width) * dir_light_atlas_extent.height * 4;
            }
            // the other dumps of the frame beside it
            renderer::reserve_readback(bytes * 2);
            const gbuffer_images_t images = {
                {t.gbuffer.albedo, t.gbuffer.normal, t.gbuffer.material, t.gbuffer.emissive, t.gbuffer.motion,
                 t.scene_depth},
                t.dir_light.atlas,
            };
            const renderer::graph::pass_h pass = renderer::graph::add_pass(g, "RunnerGBufferDump", &record_gbuffer,
                                                                           images, renderer::graph::PASS_SIDE_EFFECT);
            for (const renderer::graph::image_h h : images.images)
            {
                renderer::graph::use(g, pass, h, renderer::graph::access_e::TRANSFER_SRC);
            }
            if (t.dir_light.atlas.valid())
            {
                renderer::graph::use(g, pass, t.dir_light.atlas, renderer::graph::access_e::TRANSFER_SRC);
            }
        }

        bool load_gbuffer_source(const std::string& prefix)
        {
            // albedo: sRGB-encoded bytes, an R8G8B8A8_SRGB dump holds the same
            constexpr u32_t ALBEDO_SRGB = VK_FORMAT_R8G8B8A8_SRGB;
            for (u32_t i = 0; i < 5; i++)
            {
                const gbuffer_dump_t& d = gbuffer_dumps[i == 4 ? 5 : i];
                const std::string path = prefix + "_" + d.name + ".bin";
                std::ifstream file(path, std::ios::binary | std::ios::ate);
                if (!file)
                {
                    TAU_LOG_ERROR("RUNNER", "--gbuffer-from: cannot open {}", path);
                    return false;
                }
                const u64_t size = static_cast<u64_t>(file.tellg());
                u32_t header[4] = {};
                file.seekg(0);
                file.read(reinterpret_cast<char*>(header), sizeof(header));
                const VkExtent2D extent = {header[0], header[1]};
                const bool format_ok = header[3] == d.format || (i == 0 && header[3] == ALBEDO_SRGB);
                if (!file || header[2] != d.texel_size || !format_ok ||
                    size != sizeof(header) + u64_t(extent.width) * extent.height * d.texel_size ||
                    (i > 0 &&
                     (extent.width != gbuffer_source.extent.width || extent.height != gbuffer_source.extent.height)))
                {
                    TAU_LOG_ERROR("RUNNER", "--gbuffer-from: {} is not a {} dump of the others' size", path, d.name);
                    return false;
                }
                gbuffer_source.extent = extent;
                const u64_t offset = (gbuffer_source.bytes.size() + 15) & ~u64_t(15);
                gbuffer_source.offsets[i] = offset;
                gbuffer_source.bytes.resize(offset + size - sizeof(header));
                file.read(reinterpret_cast<char*>(gbuffer_source.bytes.data() + offset),
                          static_cast<std::streamsize>(size - sizeof(header)));
                // the albedo alpha marks a shaded class's pixels (0): a loaded G-buffer is lit by the standard model
                if (i == 0)
                {
                    for (u64_t a = offset + 3; a < offset + size - sizeof(header); a += 4)
                    {
                        gbuffer_source.bytes[a] = 255;
                    }
                }
            }
            return true;
        }

        struct gbuffer_load_t
        {
            renderer::graph::buffer_h source;
            renderer::graph::image_h images[5];
        };

        void record_gbuffer_load(const renderer::graph::record_ctx_t& rc, const void* data)
        {
            const gbuffer_load_t& load = *static_cast<const gbuffer_load_t*>(data);
            const VkBuffer source = renderer::graph::buffer(*rc.graph, load.source);
            if (!gbuffer_source.uploaded)
            {
                const renderer::frame_upload_t up =
                    renderer::upload_frame_buffer(gbuffer_source.bytes.data(), gbuffer_source.bytes.size());
                const VkBufferCopy region = {up.offset, 0, gbuffer_source.bytes.size()};
                vkCmdCopyBuffer(rc.cmd, up.buffer, source, 1, &region);
                const VkMemoryBarrier barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                                 .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                                 .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
                vkCmdPipelineBarrier(rc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                     &barrier, 0, nullptr, 0, nullptr);
                gbuffer_source.uploaded = true;
            }
            for (u32_t i = 0; i < 5; i++)
            {
                const VkImageAspectFlags aspect = i == 4 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
                const VkBufferImageCopy region = {
                    .bufferOffset = gbuffer_source.offsets[i],
                    .imageSubresource = {aspect, 0, 0, 1},
                    .imageExtent = {gbuffer_source.extent.width, gbuffer_source.extent.height, 1},
                };
                vkCmdCopyBufferToImage(rc.cmd, source, renderer::graph::image(*rc.graph, load.images[i]),
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            }
        }

        void build_gbuffer_load(renderer::graph::graph_t& g, const renderer::frame::targets_t& t, ecs::registry_t&)
        {
            if (!t.gbuffer.albedo.valid()) { return; }
            const VkExtent2D extent = renderer::graph::extent(g, t.gbuffer.albedo);
            if (extent.width != gbuffer_source.extent.width || extent.height != gbuffer_source.extent.height)
            {
                if (ok) { TAU_LOG_ERROR("RUNNER", "--gbuffer-from: the files' size differs from the frame's"); }
                ok = false;
                return;
            }

            const gbuffer_load_t load = {
                renderer::graph::persistent_buffer(g, "RunnerGBufferSource", {gbuffer_source.bytes.size()}
                  ),
                {t.gbuffer.albedo, t.gbuffer.normal, t.gbuffer.material, t.gbuffer.emissive, t.scene_depth},
            };
            const renderer::graph::pass_h pass =
                renderer::graph::add_pass(g, "RunnerGBufferLoad", &record_gbuffer_load, load);
            renderer::graph::use(g, pass, load.source, renderer::graph::access_e::TRANSFER_DST);
            renderer::graph::use(g, pass, load.source, renderer::graph::access_e::TRANSFER_SRC);
            for (const renderer::graph::image_h h : load.images)
            {
                renderer::graph::use(g, pass, h, renderer::graph::access_e::TRANSFER_DST);
            }
        }

        // instance slot -> 1 where the slot's material is alpha masked; a scan over the renderers, once per dump
        std::vector<u8_t> masked_slots(world_t& world)
        {
            std::vector<u8_t> out;
            if (!world.render_scene) { return out; }
            auto view = world.registry.view<mesh_renderer_t>();
            for (const ecs::entity_t e : view)
            {
                const mesh_renderer_t& mr = view.get<mesh_renderer_t>(e);
                const renderer::scene::renderer_info_t info = renderer::scene::renderer_info(*world.render_scene, e);
                const mesh_t* mesh = assets::get(mr.mesh);
                if (!info.found || info.count == 0 || !mesh) { continue; }
                // one instance per mesh part, in part order
                if (out.size() < info.first + info.count) { out.resize(info.first + info.count, 0); }
                for (u32_t i = 0; i < info.count && i < mesh->parts.size(); i++)
                {
                    const material_t* m = assets::get(slot_material(mr, mesh, mesh->parts[i].submesh));
                    out[info.first + i] = m && m->domain == material_domain_e::MASKED ? 1 : 0;
                }
            }
            return out;
        }

        bool write_dump(const std::vector<u8_t>& texels, const std::string& path, u32_t texel_size, u32_t format,
                        VkExtent2D extent = {})
        {
            if (extent.width == 0) { extent = captured_extent; }
            const u32_t header[4] = {extent.width, extent.height, texel_size, format};
            std::ofstream file(path, std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char*>(header), sizeof(header));
            file.write(reinterpret_cast<const char*>(texels.data()), static_cast<std::streamsize>(texels.size()));
            if (!file)
            {
                TAU_LOG_ERROR("RUNNER", "Could not write {}", path);
                return false;
            }
            std::printf("runner: wrote %s (%ux%u, frame %u)\n", path.c_str(), extent.width, extent.height, frame);
            return true;
        }

        void print_timings()
        {
            const std::vector<renderer::gpu_timers::result_t> results = renderer::gpu_timers::results();
            std::printf("timing: render %ux%u, means over %u frames after a %.0f s warm-up\n",
                        renderer::frame::render_extent().width, renderer::frame::render_extent().height,
                        results.empty() ? 0u : results.front().frames, TIMING_WARMUP_SECONDS);
            for (const renderer::gpu_timers::result_t& r : results)
            {
                std::printf("timing: %-40s %.3f ms\n", r.name.c_str(), r.mean_ms);
            }
            // a pass that ran on some frames only: its mean is over those
            const u32_t total = results.empty() ? 0u : results.front().frames;
            for (const renderer::gpu_timers::result_t& r : results)
            {
                if (r.frames < total) { std::printf("timing frames: %-40s %u\n", r.name.c_str(), r.frames); }
            }

            std::printf("telemetry: %s\n", tools::gpu_telemetry::source().c_str());
            if (telemetry.samples > 0)
            {
                const f64 n = telemetry.samples;
                std::printf("telemetry: gpu %.0f MHz (%.0f-%.0f), mem %.0f MHz, %.1f W, %.0f C (max %.0f), "
                            "power limited %.0f %% of %u frames\n",
                            telemetry.gpu_mhz / n, telemetry.gpu_mhz_min, telemetry.gpu_mhz_max, telemetry.mem_mhz / n,
                            telemetry.power_w / n, telemetry.temp_c / n, telemetry.temp_c_max,
                            telemetry.power_limited / n, telemetry.samples);
            }
        }

        void print_memory_table()
        {
            const std::vector<renderer::device::memory_row_t> rows = renderer::device::memory_table();
            u64_t total = 0;
            u32_t count = 0;
            for (const renderer::device::memory_row_t& row : rows)
            {
                total += row.bytes;
                count += row.count;
            }
            constexpr f64 MB = 1024.0 * 1024.0;
            std::printf("memory table (%ux%u render): %.1f MB in %u allocations\n",
                        renderer::frame::render_extent().width, renderer::frame::render_extent().height,
                        static_cast<f64>(total) / MB, count);
            for (const renderer::device::memory_row_t& row : rows)
            {
                std::printf("%9.1f MB %5u x %-6s %s\n", static_cast<f64>(row.bytes) / MB, row.count, row.kind,
                            row.group.c_str());
            }
            std::fflush(stdout);
        }

        void finish()
        {
            if (opts.timings) { print_timings(); }
            tools::gpu_telemetry::stop();
            if (!stress::finish(engine::get_active_world())) { ok = false; }
            if (renderer::ctx.caps.validation)
            {
                const u32_t errors = renderer::device::validation_errors();
                std::printf("validation errors: %u\n", errors);
                if (errors > 0) { ok = false; }
            }

            const renderer::geometry_cull::stats_t cull = renderer::geometry_cull::stats();
            if (cull.valid)
            {
                std::printf("culling: instances %u + %u, clusters %u + %u, triangles %u + %u (phase 0 + 1); held back "
                            "%u instances, %u clusters; cluster capacity %u%s\n",
                            cull.instances[0], cull.instances[1], cull.clusters[0], cull.clusters[1], cull.triangles[0],
                            cull.triangles[1], cull.occluded_instances, cull.occluded_clusters, cull.capacity,
                            cull.overflow > 0 ? ", OVERFLOW" : "");
                std::printf("culling look-back: %u waiting polls, at most %u in one (last frame); at most %u in one "
                            "since start\n",
                            cull.waits, cull.wait_max, cull.wait_max_run);
            }
            else
            {
                std::printf("culling: no stats\n");
            }
            for (u32_t i = 0; i < static_cast<u32_t>(renderer::world_grid::grid_e::COUNT); i++)
            {
                const auto grid = static_cast<renderer::world_grid::grid_e>(i);
                const renderer::world_grid::stats_t gs = renderer::world_grid::stats(grid);
                if (!gs.valid) { continue; }
                std::printf("%s: most in a cell %u, %u cells over %u", renderer::world_grid::name(grid),
                            gs.most_in_cell, gs.overflow_cells, renderer::world_grid::cap(grid));
                if (grid == renderer::world_grid::grid_e::LIGHTS)
                {
                    std::printf(", %u slots", renderer::light_grid::slots());
                }
                std::printf("\n");
            }
            const renderer::light_shadows::stats_t ls = renderer::light_shadows::stats();
            if (ls.valid)
            {
                std::printf("local shadows: %u lights shadowed of %u candidates (atlas holds %u groups), %u faces "
                            "rendered last frame, oldest pending light %u frames now, %u at most, %u moving casters\n",
                            ls.shadowed, ls.candidates, ls.groups, ls.faces, ls.pending, ls.pending_max, ls.moving);
            }
            const renderer::exposure::stats_t& ex = renderer::exposure::stats();
            if (ex.valid)
            {
                std::printf("exposure: %s, EV100 %.3f (metered %.3f), next %.6g, %u samples\n",
                            ex.is_auto ? "auto" : "fixed", ex.ev100, ex.target, ex.exposure, ex.samples);
            }
            const renderer::gi::stats_t gs = renderer::gi::stats();
            if (gs.active)
            {
                std::printf("gi: world exposure 2^%d, %u steps, %u resets, %u boosts, %u region changes, %u volumes\n",
                            gs.world_ev, gs.world_steps, gs.resets, gs.boosts, gs.region_changes, gs.volumes);
            }

            const renderer::reflection_probes::stats_t rp = renderer::reflection_probes::stats();
            if (rp.active && rp.probes > 0)
            {
                std::printf("reflection probes: %u, %u ready (all at frame %d), %u captures, %u faces last frame\n",
                            rp.probes, rp.ready, rp.all_ready == ~0u ? -1 : static_cast<i32>(rp.all_ready), rp.captures,
                            rp.faces);
            }

            const renderer::volumetrics::stats_t vs = renderer::volumetrics::stats();
            if (vs.medium)
            {
                std::printf("fog: %u volumes, grid %ux%ux%u to %.1f m, history %u frames, %.1f MB, %u lights reach "
                            "a volume%s, %u lights per pixel (%.1f MB)\n",
                            vs.volumes, vs.dims[0], vs.dims[1], vs.dims[2], vs.far, vs.history_frames,
                            static_cast<f64>(vs.bytes) / (1024.0 * 1024.0), vs.lights_in_volumes,
                            vs.lights_in_medium ? " (the lights through the medium)" : "", vs.pixel_lights,
                            static_cast<f64>(vs.pixel_bytes) / (1024.0 * 1024.0));
                if (vs.dense > 0)
                {
                    std::printf("dense fog: %u volumes, %.1f MB, last frame %u baked / %u grids, march %.1f MB\n",
                                vs.dense, static_cast<f64>(vs.dense_bytes) / (1024.0 * 1024.0), vs.dense_baked,
                                vs.dense_grids, static_cast<f64>(vs.march_bytes) / (1024.0 * 1024.0));
                }
            }

            const renderer::transparency::stats_t ts = renderer::transparency::stats();
            if (ts.listed > 0)
            {
                std::printf("transparent: %u instances, %u drawn, %u meshlets in %u draws%s\n", ts.listed, ts.drawn,
                            ts.meshlets, ts.draws, ts.copied ? ", lit image copied" : "");
            }

            const renderer::path_trace::stats_t pt = renderer::path_trace::stats();
            if (pt.valid)
            {
                std::printf("path tracer: %u samples (cap %u), %u resets\n", pt.samples, pt.max_samples, pt.resets);
            }

            const u32_t late = renderer::pipelines::late_count();
            std::printf("late pipelines: %u\n", late);
            if (late > 0) { ok = false; }
            if (opts.capture_frame > 0)
            {
                const std::string capture = renderer::renderdoc::last_capture();
                std::printf("capture: %s\n", capture.empty() ? "none" : capture.c_str());
                if (capture.empty()) { ok = false; }
            }
            std::fflush(stdout);
            phase = phase_e::DONE;
            engine::exit();
        }

        void add_volumes(world_t& world)
        {
            ecs::registry_t& reg = world.registry;
            for (const options_t::volume_t& v : opts.volumes)
            {
                const ecs::entity_t e = reg.create();
                guid_system::ensure(reg, e);
                transform_t& t = reg.emplace<transform_t>(e);
                t.local_position = v.center;
                t.local_scale = v.size;
                reg.emplace<irradiance_volume_t>(e, irradiance_volume_t{v.probes[0], v.probes[1], v.probes[2]});
            }
        }

        void add_refl_probes(world_t& world)
        {
            ecs::registry_t& reg = world.registry;
            for (const options_t::refl_probe_t& p : opts.refl_probes)
            {
                const ecs::entity_t e = reg.create();
                guid_system::ensure(reg, e);
                transform_t& t = reg.emplace<transform_t>(e);
                t.local_position = p.center;
                t.local_scale = p.size;
                reg.emplace<reflection_probe_t>(e, reflection_probe_t{.capture_offset = p.capture - p.center});
            }
        }

        bool start_walk(world_t& world)
        {
            ecs::registry_t& reg = world.registry;
            ecs::entity_t to = ecs::NULL_ENTITY;
            for (auto [entity, camera, tag] : reg.view<camera_t, tag_t>().each())
            {
                if (tag.name == opts.walk_to) { to = entity; }
            }
            auto active = reg.view<active_camera_tag, transform_t>();
            if (to == ecs::NULL_ENTITY || active.begin() == active.end())
            {
                TAU_LOG_ERROR("RUNNER", "--walk: no camera tagged '{}', or no active camera", opts.walk_to);
                return false;
            }
            walk.camera = *active.begin();
            const transform_t& a = reg.get<transform_t>(walk.camera);
            const transform_t& b = reg.get<transform_t>(to);
            walk.from_position = a.local_position;
            walk.from_rotation = a.local_rotation;
            walk.to_position = b.local_position;
            walk.to_rotation = b.local_rotation;
            walk.time = 0.0f;
            return true;
        }

        void step_walk(world_t& world, f32 dt)
        {
            if (walk.camera == ecs::NULL_ENTITY || !world.registry.valid(walk.camera)) { return; }
            const f32 u = std::min(walk.time / opts.walk_seconds, 1.0f);
            transform_t& t = world.registry.get<transform_t>(walk.camera);
            t.local_position = walk.from_position + (walk.to_position - walk.from_position) * u;
            t.local_rotation = slerp(walk.from_rotation, walk.to_rotation, u);
            walk.time += dt;
        }

        void step_auto_camera(world_t& world)
        {
            if ((opts.auto_move == 0.0f && opts.auto_turn == 0.0f) ||
                (opts.stability.frames > 0 && !noise::camera_moves(frame)))
            {
                return;
            }
            auto active = world.registry.view<active_camera_tag, transform_t>();
            if (active.begin() == active.end()) { return; }
            transform_t& t = world.registry.get<transform_t>(*active.begin());
            const f32 dt =
                std::min(opts.camera_fps > 0.0f ? 1.0f / opts.camera_fps : static_cast<f32>(time::get_dt()), 0.1f);
            t.local_position = t.local_position + forward(t.local_rotation) * (opts.auto_move * dt);
            t.local_rotation = angle_axis(-opts.auto_turn * dt, {0.0f, 1.0f, 0.0f}) * t.local_rotation;
        }

        void before_frame()
        {
            if (opts.anim_time >= 0.0)
            {
                for (auto [e, player] : engine::get_active_world().registry.view<clip_player_t>().each())
                {
                    player.time = static_cast<f32>(opts.anim_time);
                    player.playing = false;
                }
            }

            if (opts.width > 0) { renderer::frame::submit_output_target("RunnerOutput"_h, {opts.width, opts.height}); }

            if (phase == phase_e::LOADING)
            {
                // the BLASes too: rays see a part only once it has one
                idle_frames = assets::in_flight() == 0 && renderer::geometry::blas_queued() == 0 ? idle_frames + 1 : 0;
                if (idle_frames < SETTLE_FRAMES) { return; }

                phase = phase_e::RUNNING;
                // the counted frames do not depend on how long the load took
                renderer::measure::start();
                if (opts.memory_table) { print_memory_table(); }
                stress::start(engine::get_active_world(), opts.stress);
                add_volumes(engine::get_active_world());
                add_refl_probes(engine::get_active_world());
                if (!opts.walk_to.empty() && !start_walk(engine::get_active_world()))
                {
                    ok = false;
                    finish();
                    return;
                }
                run_start_ns = SDL_GetTicksNS();
                renderer::gpu_timers::enable(opts.timings);
            }

            if (phase == phase_e::RUNNING)
            {
                stress::step(engine::get_active_world(), static_cast<f32>(time::get_dt()));
                step_walk(engine::get_active_world(), static_cast<f32>(time::get_dt()));
                step_auto_camera(engine::get_active_world());
                if (opts.stability.frames > 0) { noise::before_frame(frame); }
            }

            if (phase == phase_e::RUNNING && frame + 1 == opts.capture_frame)
            {
                renderer::renderdoc::capture_next_frame();
            }

            capture_this_frame = phase == phase_e::RUNNING &&
                                 (!opts.dump_hdr.empty() || !opts.dump_ldr.empty() || !opts.dump_rayhit.empty() ||
                                  !opts.dump_gbuffer.empty() || !opts.probe_query.empty()) &&
                                 opts.frames > 0 && frame + 1 == opts.frames;

            if (phase == phase_e::RUNNING && opts.timings && seconds_since(run_start_ns) >= TIMING_WARMUP_SECONDS)
            {
                renderer::gpu_timers::accumulate(true);
                add_telemetry(tools::gpu_telemetry::latest());
            }
        }

        void after_frame()
        {
            if (phase == phase_e::RUNNING && opts.stability.frames > 0)
            {
                frame++;
                // readbacks still in flight hold the exit a few frames
                const bool overrun = frame > noise::length() + 64;
                if (noise::after_frame(ok) || overrun)
                {
                    if (overrun) { TAU_LOG_ERROR("RUNNER", "--stability: readbacks never arrived"); }
                    ok = ok && !overrun;
                    finish();
                }
                return;
            }

            if (phase == phase_e::RUNNING)
            {
                frame++;
                if (capture_this_frame)
                {
                    capture_this_frame = false;
                    if ((!opts.dump_hdr.empty() && ticket == renderer::READBACK_NONE) ||
                        (!opts.dump_ldr.empty() && ldr_ticket == renderer::READBACK_NONE) ||
                        (!opts.probe_query.empty() && query_ticket == renderer::READBACK_NONE) ||
                        (!opts.dump_rayhit.empty() && rayhit_ticket == renderer::READBACK_NONE) ||
                        (!opts.dump_gbuffer.empty() &&
                         std::any_of(std::begin(gbuffer_dumps), std::end(gbuffer_dumps),
                                     [](const gbuffer_dump_t& d) { return d.ticket == renderer::READBACK_NONE; })))
                    {
                        TAU_LOG_ERROR("RUNNER", "A readback was not recorded (no SceneColor / output / ray view / "
                                                "G-buffer / GI this frame?)");
                        ok = false;
                        finish();
                        return;
                    }
                    phase = phase_e::WAIT_DUMP;
                }
                else if ((opts.frames > 0 && frame >= opts.frames) ||
                         (opts.quit_after > 0.0 && seconds_since(run_start_ns) >= opts.quit_after))
                {
                    finish();
                    return;
                }
            }

            if (phase == phase_e::WAIT_DUMP)
            {
                std::vector<u8_t> texels;
                if (!opts.dump_hdr.empty() && !hdr_written)
                {
                    if (!renderer::fetch_readback(ticket, texels)) { return; }
                    ok &= write_dump(texels, opts.dump_hdr + "_hdr.bin", 8, HDR_FORMAT_RGBA16F);
                    hdr_written = true;
                }
                if (!opts.probe_query.empty() && !query_printed)
                {
                    if (!renderer::fetch_readback(query_ticket, texels)) { return; }
                    print_query(texels);
                    query_printed = true;
                }
                if (!opts.dump_ldr.empty() && !ldr_written)
                {
                    if (!renderer::fetch_readback(ldr_ticket, texels)) { return; }
                    ok &= write_dump(texels, opts.dump_ldr + "_ldr.bin", 4, static_cast<u32_t>(ldr_format));
                    ldr_written = true;
                }
                if (!opts.dump_rayhit.empty() && !rayhit_written)
                {
                    std::vector<u8_t> instances;
                    if (!renderer::fetch_readback(rayhit_ticket, texels) ||
                        !renderer::fetch_readback(instance_ticket, instances))
                    {
                        return;
                    }
                    ok &= write_dump(texels, opts.dump_rayhit + "_rayhit.bin", 16, FORMAT_RGBA32F);
                    // a byte per pixel: the hit's material is alpha masked
                    const std::vector<u8_t> masked = masked_slots(engine::get_active_world());
                    std::vector<u8_t> bytes(instances.size() / 4);
                    for (std::size_t i = 0; i < bytes.size(); i++)
                    {
                        u32_t slot;
                        std::memcpy(&slot, &instances[i * 4], sizeof(slot));
                        bytes[i] = slot < masked.size() ? masked[slot] : 0;
                    }
                    ok &= write_dump(bytes, opts.dump_rayhit + "_rayhit_masked.bin", 1, FORMAT_R8_UINT);
                    rayhit_written = true;
                }
                if (!opts.dump_gbuffer.empty() && !gbuffer_written)
                {
                    std::vector<std::vector<u8_t>> images(6);
                    for (u32_t i = 0; i < 6; i++)
                    {
                        if (!renderer::fetch_readback(gbuffer_dumps[i].ticket, images[i])) { return; }
                    }
                    std::vector<u8_t> atlas;
                    const bool has_atlas = dir_light_atlas_ticket != renderer::READBACK_NONE;
                    if (has_atlas && !renderer::fetch_readback(dir_light_atlas_ticket, atlas)) { return; }
                    for (u32_t i = 0; i < 6; i++)
                    {
                        ok &= write_dump(images[i], opts.dump_gbuffer + "_" + gbuffer_dumps[i].name + ".bin",
                                         gbuffer_dumps[i].texel_size, gbuffer_dumps[i].format);
                    }
                    if (has_atlas)
                    {
                        ok &= write_dump(atlas, opts.dump_gbuffer + "_dir_light_atlas.bin", 4, VK_FORMAT_D32_SFLOAT,
                                         dir_light_atlas_extent);
                    }
                    gbuffer_written = true;
                }
                finish();
            }
        }
    } // namespace

    bool parse(i32 argc, char** argv, i32 first, options_t& out)
    {
        // measurements compare unjittered images: anti-aliasing only when a --set asks for it (later overrides win)
        out.settings.overrides.push_back("aa.mode=OFF");
        for (i32 i = first; i < argc; i++)
        {
            if (renderer::settings::take_arg(argc, argv, i, out.settings)) { continue; }

            const std::string_view arg = argv[i];
            const std::size_t eq = arg.find('=');
            const std::string_view key = arg.substr(0, eq);
            const std::string_view value = eq == std::string_view::npos ? std::string_view{} : arg.substr(eq + 1);

            bool good = true;
            if (key == "--scene") { out.scene = value; }
            else if (key == "--camera") { out.camera = value; }
            else if (key == "--walk")
            {
                const std::size_t comma = value.find(',');
                good = comma != std::string_view::npos && parse_number(value.substr(comma + 1), out.walk_seconds) &&
                       out.walk_seconds > 0.0f;
                if (good) { out.walk_to = value.substr(0, comma); }
            }
            else if (key == "--size")
            {
                const std::size_t x = value.find('x');
                good = x != std::string_view::npos && parse_number(value.substr(0, x), out.width) &&
                       parse_number(value.substr(x + 1), out.height) && out.width > 0 && out.height > 0;
            }
            else if (key == "--frames") { good = parse_number(value, out.frames) && out.frames > 0; }
            else if (key == "--fps") { good = parse_number(value, out.fps) && out.fps > 0.0f; }
            else if (key == "--camera-fps") { good = parse_number(value, out.camera_fps) && out.camera_fps >= 0.0f; }
            else if (key == "--auto-move") { good = parse_number(value, out.auto_move); }
            else if (key == "--auto-turn") { good = parse_number(value, out.auto_turn); }
            else if (key == "--seed") { good = parse_number(value, out.measure.noise_seed); }
            else if (key == "--history-rate")
            {
                good = parse_number(value, out.measure.history_rate) && out.measure.history_rate > 0.0f;
            }
            else if (key == "--stability")
            {
                good = parse_number(value, out.stability.frames) && out.stability.frames > 0;
            }
            else if (key == "--warmup") { good = parse_number(value, out.stability.warmup); }
            else if (key == "--noise-dump") { out.stability.dump = value; }
            else if (key == "--noise-ref") { out.stability.ref = value; }
            else if (key == "--turn-ref") { out.stability.turn_ref = true; }
            else if (key == "--dump-hdr") { out.dump_hdr = value; }
            else if (key == "--dump-ldr") { out.dump_ldr = value; }
            else if (key == "--smaa-input") { out.smaa_input = value; }
            else if (key == "--dump-rayhit") { out.dump_rayhit = value; }
            else if (key == "--dump-gbuffer") { out.dump_gbuffer = value; }
            else if (key == "--gbuffer-from") { out.gbuffer_from = value; }
            else if (key == "--exposure-mult")
            {
                good = parse_number(value, out.measure.exposure_mult) && out.measure.exposure_mult > 0.0f;
            }
            else if (key == "--display-gain")
            {
                good = parse_number(value, out.measure.display_gain) && out.measure.display_gain > 0.0f;
            }
            else if (key == "--view")
            {
                using renderer::frame::debug_view_e;
                struct view_key_t
                {
                    std::string_view key;
                    debug_view_e view;
                };
#define TAU_DEBUG_VIEW_KEY(name, value, label, key, kind, output) {key, debug_view_e::name},
                static constexpr view_key_t VIEWS[] = {TAU_DEBUG_VIEW_LIST(TAU_DEBUG_VIEW_KEY)};
#undef TAU_DEBUG_VIEW_KEY
                good = false;
                for (const view_key_t& v : VIEWS)
                {
                    if (v.key != value) { continue; }
                    out.view = v.view;
                    out.has_view = good = true;
                }
            }
            else if (key == "--probe-query")
            {
                vec3 q;
                const std::size_t a = value.find(',');
                const std::size_t b = a == std::string_view::npos ? a : value.find(',', a + 1);
                good = b != std::string_view::npos && out.probe_query.size() < TAU_GI_QUERY_MAX / 6 &&
                       parse_number(value.substr(0, a), q.x) && parse_number(value.substr(a + 1, b - a - 1), q.y) &&
                       parse_number(value.substr(b + 1), q.z);
                if (good) { out.probe_query.push_back(q); }
            }
            else if (key == "--irr-volume")
            {
                f32 f[9] = {};
                u32_t n = 0;
                good = true;
                for (std::string_view rest = value; good && n < 9;)
                {
                    const std::size_t c = rest.find(',');
                    good = parse_number(rest.substr(0, c), f[n++]);
                    if (c == std::string_view::npos) { break; }
                    rest = rest.substr(c + 1);
                }
                good = good && (n == 6 || n == 9) && f[3] > 0.0f && f[4] > 0.0f && f[5] > 0.0f;
                if (good)
                {
                    options_t::volume_t v = {
                        .center = {f[0], f[1], f[2]},
                          .size = {f[3], f[4], f[5]}
                    };
                    for (int k = 0; n == 9 && k < 3; k++) { v.probes[k] = static_cast<u32_t>(f[6 + k]); }
                    out.volumes.push_back(v);
                }
            }
            else if (key == "--refl-probe")
            {
                f32 f[9] = {};
                u32_t n = 0;
                good = true;
                for (std::string_view rest = value; good && n < 9;)
                {
                    const std::size_t c = rest.find(',');
                    good = parse_number(rest.substr(0, c), f[n++]);
                    if (c == std::string_view::npos) { break; }
                    rest = rest.substr(c + 1);
                }
                good = good && (n == 6 || n == 9) && f[3] > 0.0f && f[4] > 0.0f && f[5] > 0.0f;
                if (good)
                {
                    const vec3 center = {f[0], f[1], f[2]};
                    out.refl_probes.push_back({
                        .center = center,
                        .size = {f[3], f[4], f[5]},
                        .capture = n == 9 ? vec3{f[6], f[7], f[8]}
                          : center
                    });
                }
            }
            else if (key == "--timings") { out.timings = true; }
            else if (key == "--animate-lights") { out.stress.animate_lights = true; }
            else if (key == "--memory-table") { out.memory_table = true; }
            else if (key == "--taa-accumulate")
            {
                // bare: the window starts with the counted frames
                out.measure.taa_accumulate_from = 0;
                good = eq == std::string_view::npos ||
                       (parse_number(value, out.measure.taa_accumulate_from) && out.measure.taa_accumulate_from >= 0);
            }
            else if (key == "--headless") { out.headless = true; }
            else if (key == "--validation") { out.validation = true; }
            else if (key == "--renderdoc") { out.renderdoc = true; }
            else if (key == "--capture-frame")
            {
                good = parse_number(value, out.capture_frame) && out.capture_frame > 0;
            }
            else if (key == "--quit-after") { good = parse_number(value, out.quit_after) && out.quit_after > 0.0; }
            else if (key == "--anim-time") { good = parse_number(value, out.anim_time) && out.anim_time >= 0.0; }
            else if (key == "--churn") { good = parse_number(value, out.stress.churn) && out.stress.churn > 0; }
            else if (key == "--movers")
            {
                const std::size_t comma = value.find(',');
                good = parse_number(value.substr(0, comma), out.stress.movers) && out.stress.movers > 0 &&
                       (comma == std::string_view::npos ||
                        (parse_number(value.substr(comma + 1), out.stress.mover_amplitude) &&
                         out.stress.mover_amplitude > 0.0f));
            }
            else
            {
                good = false;
            }

            const bool is_switch = key == "--timings" || key == "--memory-table" || key == "--headless" ||
                                   key == "--animate-lights" || key == "--validation" || key == "--renderdoc" ||
                                   key == "--turn-ref" || (key == "--taa-accumulate" && eq == std::string_view::npos);
            if (!good || (eq == std::string_view::npos) != is_switch)
            {
                TAU_LOG_ERROR("RUNNER", "Bad argument: {}", arg);
                return false;
            }
        }

        if ((!out.dump_hdr.empty() || !out.dump_ldr.empty() || !out.dump_rayhit.empty() || !out.dump_gbuffer.empty() ||
             !out.probe_query.empty()) &&
            out.frames == 0)
        {
            TAU_LOG_ERROR("RUNNER",
                          "--dump-hdr / --dump-ldr / --dump-rayhit / --dump-gbuffer / --probe-query need --frames");
            return false;
        }
        const bool stability = out.stability.frames > 0;
        if (stability && (out.frames > 0 || out.quit_after > 0.0))
        {
            TAU_LOG_ERROR("RUNNER", "--stability sets the run's length: no --frames / --quit-after");
            return false;
        }
        if (!stability && (!out.stability.dump.empty() || !out.stability.ref.empty() || out.stability.turn_ref))
        {
            TAU_LOG_ERROR("RUNNER", "--noise-dump / --noise-ref / --turn-ref need --stability");
            return false;
        }
        if (!out.dump_rayhit.empty() && !renderer::ray_view::is_ray_view(out.view))
        {
            TAU_LOG_ERROR("RUNNER", "--dump-rayhit needs a ray view (--view=distance / normal / instance)");
            return false;
        }
        if (out.headless && out.width == 0)
        {
            TAU_LOG_ERROR("RUNNER", "--headless needs --size");
            return false;
        }
        return true;
    }

    bool select_camera(world_t& world, const std::string& name)
    {
        ecs::entity_t found = ecs::NULL_ENTITY;
        for (auto [entity, camera, tag] : world.registry.view<camera_t, tag_t>().each())
        {
            if (tag.name == name) { found = entity; }
        }
        if (found == ecs::NULL_ENTITY)
        {
            TAU_LOG_ERROR("RUNNER", "No camera tagged '{}' in the scene", name);
            return false;
        }

        world.registry.clear<active_camera_tag>();
        world.registry.emplace<active_camera_tag>(found);
        return true;
    }

    namespace
    {
        // the --smaa-input image: header (width, height, 4, VkFormat) then RGBA8 rows; kept for the run
        renderer::static_image::image_t g_smaa_input;

        bool load_smaa_input(const std::string& path)
        {
            renderer::static_image::image_t& image = g_smaa_input;
            std::ifstream f(path, std::ios::binary);
            u32_t header[4] = {};
            if (!f || !f.read(reinterpret_cast<char*>(header), sizeof(header)) || header[2] != 4 ||
                header[3] != VK_FORMAT_R8G8B8A8_UNORM)
            {
                TAU_LOG_ERROR("RUNNER", "--smaa-input: {} is not an RGBA8 dump", path);
                return false;
            }
            std::vector<u8_t> texels(size_t(header[0]) * header[1] * 4);
            if (!f.read(reinterpret_cast<char*>(texels.data()), static_cast<std::streamsize>(texels.size())))
            {
                TAU_LOG_ERROR("RUNNER", "--smaa-input: {} is short", path);
                return false;
            }
            image = renderer::static_image::create(
                {
                    .name = "SMAA input", .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {header[0], header[1], 1}
            },
                texels);
            if (!image.valid()) { return false; }
            return true;
        }
    } // namespace

    void start(const options_t& options)
    {
        opts = options;
        // its own volk copy: --gbuffer-from records commands
        volkInitialize();
        volkLoadInstance(renderer::ctx.instance);
        volkLoadDevice(renderer::ctx.device);
        if (opts.frames > 0 || opts.stability.frames > 0) { time::set_frame_step(1.0 / opts.fps); }
        if (opts.stability.frames > 0 && !noise::start(opts.stability)) { ok = false; }
        if (opts.timings) { tools::gpu_telemetry::start(renderer::device::identity()); }
        if (opts.capture_frame > 0 && !renderer::renderdoc::active())
        {
            TAU_LOG_ERROR("RUNNER", "--capture-frame needs RenderDoc: --renderdoc, or launch through RenderDoc");
            ok = false;
        }
        if (!opts.dump_hdr.empty())
        {
            renderer::frame::register_producer("RunnerHdrDump"_h, renderer::FEATURE_ORDER_AFTER_POST - 1,
                                               &build_dump_pass);
        }
        if (!opts.probe_query.empty())
        {
            renderer::frame::register_producer("RunnerProbeQuery"_h, renderer::FEATURE_ORDER_AFTER_POST - 2,
                                               &build_query_pass);
        }
        if (!opts.dump_ldr.empty())
        {
            renderer::frame::register_producer("RunnerLdrDump"_h, renderer::FEATURE_ORDER_UI + 10, &build_ldr_pass);
        }
        if (!opts.dump_rayhit.empty())
        {
            renderer::frame::register_producer("RunnerRayHitDump"_h, renderer::FEATURE_ORDER_AFTER_POST,
                                               &build_rayhit_pass);
        }
        if (!opts.dump_gbuffer.empty())
        {
            renderer::frame::register_producer("RunnerGBufferDump"_h, renderer::FEATURE_ORDER_AFTER_POST,
                                               &build_gbuffer_pass);
        }
        if (!opts.gbuffer_from.empty())
        {
            if (load_gbuffer_source(opts.gbuffer_from))
            {
                renderer::frame::register_producer("RunnerGBufferLoad"_h, renderer::FEATURE_ORDER_LIGHTING - 1,
                                                   &build_gbuffer_load);
            }
            else
            {
                ok = false;
            }
        }
        if (opts.has_view) { renderer::frame::set_view_debug_view("PrimaryView"_h, opts.view); }
        if (!opts.smaa_input.empty() && !load_smaa_input(opts.smaa_input)) { ok = false; }
        renderer::measure::switches_t measure = opts.measure;
        measure.smaa_input = g_smaa_input.valid() ? g_smaa_input.id() : renderer::BINDLESS_NULL_HANDLE;
        renderer::measure::set(measure);
        std::printf("runner: GPU %s%s\n", renderer::ctx.properties.deviceName,
                    renderer::ctx.caps.headless ? " (headless)" : "");

        engine::set_ui_callback(&before_frame);
        engine::set_post_render_callback(&after_frame);
    }

    void stop()
    {
        renderer::measure::set({});
        renderer::static_image::destroy(g_smaa_input);
    }

    bool succeeded() { return ok && phase == phase_e::DONE; }
} // namespace tau::runner
