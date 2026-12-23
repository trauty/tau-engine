#pragma once

#include "tau/defines.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/vulkan.h"

#include <filesystem>
#include <functional>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    struct shader_file_t;
    enum class class_kind_e : u32;
} // namespace tau

namespace tau::renderer::graph { struct record_ctx_t; }

// every pipeline in a table of stable slots; one build before the first frame takes every cooked shader mounted by
// then, handles asked for earlier are filled by it
// a rebuild swaps the slot's pipeline at a frame start and retires the old one
namespace tau::renderer::pipelines
{
    // a slot, valid for the run; 0: none
    struct pipeline_h
    {
        u32 index = 0;

        bool valid() const { return index != 0; }
        bool operator==(const pipeline_h&) const = default;
    };

    // an entry's kernels: one per combination of its compile-time switches (bool `let` parameters), times the material
    // or particle classes for an entry generic over one
    struct family_h
    {
        u32 index = 0;

        bool valid() const { return index != 0; }
    };

    // how a kernel with cull "Dynamic" rasterises: single sided (counter-clockwise front faces, clockwise for
    // mirrored transforms) or two sided
    enum class raster_mode_e : u8
    {
        CULL_CCW,
        CULL_CW,
        TWO_SIDED,
    };
    // a cull bucket per mode, TWO_SIDED the last
    static_assert(static_cast<u32>(raster_mode_e::TWO_SIDED) == TAU_CULL_TWO_SIDED_MODE &&
                  TAU_CULL_TWO_SIDED_MODE + 1u == TAU_CULL_MODES);

    // the shared layout (set 0 bindless, set 1 frame globals, PushConstants on every stage); builds nothing
    void init();
    void shutdown();

    // every kernel of every cooked shader: new ones built, changed ones (content hash) rebuilt; on job threads
    // drops the queued refreshes; the first one also checks the handles asked for before it
    TAU_ENGINE_API void build_all();
    // the first build if none ran (the first frame of a host that never freezes), then the finished refreshes
    void update();

    // a kernel by source path and entry name; before the first build a handle it fills, after it built now if missing
    // (late after freeze); none, or logged by the build: no such kernel, or an entry with switches or a class
    // parameter (find_family)
    TAU_ENGINE_API pipeline_h find(std::string_view shader_path, std::string_view entry);
    // the same for an entry that may not be there (yet): only what a build or a refresh has installed, nothing is
    // logged
    TAU_ENGINE_API pipeline_h lookup(std::string_view shader_path, std::string_view entry);
    // another number once kernels were installed that were not there: worth a lookup again
    TAU_ENGINE_API u64 version();
    // an entry with switches or a class parameter; `switches` names every switch of the entry (lowercase), bit i of
    // kernel()'s `switches` is the i-th; a missing, extra or unknown name: logged (by the first build if asked for
    // before it), no kernels
    TAU_ENGINE_API family_h find_family(std::string_view shader_path, std::string_view entry,
                                        std::initializer_list<std::string_view> switches = {});
    // the kind its class parameter is of
    family_h find_family(std::string_view shader_path, std::string_view entry,
                         std::initializer_list<std::string_view> switches, class_kind_e kind);
    // the kernel for these switches and class (ignored by an entry without a class parameter); none: a class without
    // one (added after the cook, or not meeting the entry's constraint)
    TAU_ENGINE_API pipeline_h kernel(family_h h, u32 switches, u32 class_id = 0);
    // a kind's structs in id order (render/classes on every load): families resolve anew
    void set_class_names(class_kind_e kind, std::span<const std::string> names);

    // the files' changed kernels rebuilt on background threads, the frames go on with the old ones; installed together
    // at a frame start, `on_install` first (on the main thread); batches install in order
    TAU_ENGINE_API void refresh(std::vector<std::string> shader_paths, std::function<void()> on_install = {});
    // batches queued, building or waiting for their frame start
    TAU_ENGINE_API u32 refreshing();
    // the shader loader: installs the file it already read, returns its first raster kernel (else its first)
    pipeline_h acquire(std::string_view shader_path, const shader_file_t& file);

    // VK_NULL_HANDLE until built or after a failed build
    TAU_ENGINE_API VkPipeline get(pipeline_h h);
    TAU_ENGINE_API VkPipelineLayout layout();

    // pipeline + both descriptor sets, the frame set at `view_offset`; false: nothing to bind
    TAU_ENGINE_API bool bind(VkCommandBuffer cmd, pipeline_h h, u32 view_offset);
    // inside a graph pass: false also marks the pass failed (graph::failed)
    TAU_ENGINE_API bool bind(const graph::record_ctx_t& rc, pipeline_h h, u32 view_offset);
    TAU_ENGINE_API void push(VkCommandBuffer cmd, const gpu::PushConstants& pc);
    // cull mode and front face of a kernel with cull "Dynamic"
    TAU_ENGINE_API void set_raster(VkCommandBuffer cmd, raster_mode_e mode);
    // a mesh entry's x * y workgroups; without mesh shaders its [VertexFallback] entry's triangle slots: x *
    // TAU_MESHLET_SLOT_VERTICES vertices, y instances (tau_meshlet's group_corner)
    TAU_ENGINE_API void draw_groups(VkCommandBuffer cmd, u32 x, u32 y);
    // the most x or y of one draw_groups
    TAU_ENGINE_API u32 max_groups();

    // a project about to open: its cooked shaders' pipelines created on background threads and dropped, so the build
    // at its open finds them in the pipeline cache; nothing installed, the running frames are not touched
    struct warm_progress_t
    {
        u32 done = 0;
        u32 total = 0;
        bool running = false;
    };

    TAU_ENGINE_API void warm_start(std::vector<std::filesystem::path> cooked_files);
    TAU_ENGINE_API warm_progress_t warm_progress();
    // stops after the pipelines in flight; `wait` joins
    TAU_ENGINE_API void warm_cancel(bool wait = false);

    // the first build if none ran; later builds count as late
    TAU_ENGINE_API void freeze();
    TAU_ENGINE_API u32 late_count();

    struct named_t
    {
        // path:name<class>, the name with its switches (shader_kernel_header_t::name)
        std::string name;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };
    // every built pipeline (measure::shader_stats)
    std::vector<named_t> list();
} // namespace tau::renderer::pipelines
