#pragma once

#include "tau/defines.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/vulkan.h"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau { struct shader_file_t; }

namespace tau::renderer::graph { struct record_ctx_t; }

// every pipeline in a table of stable slots, built before the first frame
// a rebuild swaps the slot's pipeline at a frame boundary and retires the old one
namespace tau::renderer::pipelines
{
    // a slot, valid for the run; 0: none
    struct pipeline_h
    {
        u32_t index = 0;

        bool valid() const { return index != 0; }
        bool operator==(const pipeline_h&) const = default;
    };

    // the kernels an entry generic over a material class was specialised into, looked up by class id
    struct class_pipelines_h
    {
        u32_t index = 0;

        bool valid() const { return index != 0; }
    };

    // how a kernel with cull "Dynamic" rasterises: single sided (counter-clockwise front faces, clockwise for
    // mirrored transforms) or two sided
    enum class raster_mode_e : u8_t
    {
        CULL_CCW,
        CULL_CW,
        TWO_SIDED,
    };

    // the shared layout (set 0 bindless, set 1 frame globals, PushConstants on every stage), then build_all
    void init();
    void shutdown();

    // every kernel of every cooked shader: new ones built, changed ones (content hash) rebuilt; on job threads
    TAU_ENGINE_API void build_all();

    // a kernel by source path and entry name, built now if missing (late after freeze); none: no such kernel
    TAU_ENGINE_API pipeline_h find(std::string_view shader_path, std::string_view entry);
    // a generic entry's kernels; a class without one (added after the cook) gets none
    TAU_ENGINE_API class_pipelines_h find_classes(std::string_view shader_path, std::string_view entry);
    TAU_ENGINE_API pipeline_h variant(class_pipelines_h h, u32_t class_id);
    // the class list's structs in id order (render/classes on every load): variants resolve anew
    TAU_ENGINE_API void set_class_names(std::span<const std::string> names);

    // rebuilds the file's changed kernels
    TAU_ENGINE_API void refresh(std::string_view shader_path);
    // the shader loader: installs the file it already read, returns its first raster kernel (else its first)
    pipeline_h acquire(std::string_view shader_path, const shader_file_t& file);

    // VK_NULL_HANDLE until built or after a failed build
    TAU_ENGINE_API VkPipeline get(pipeline_h h);
    TAU_ENGINE_API VkPipelineLayout layout();

    // pipeline + both descriptor sets, the frame set at `view_offset`; false: nothing to bind
    TAU_ENGINE_API bool bind(VkCommandBuffer cmd, pipeline_h h, u32_t view_offset);
    // inside a graph pass: false also marks the pass failed (graph::failed)
    TAU_ENGINE_API bool bind(const graph::record_ctx_t& rc, pipeline_h h, u32_t view_offset);
    TAU_ENGINE_API void push(VkCommandBuffer cmd, const gpu::PushConstants& pc);
    // cull mode and front face of a kernel with cull "Dynamic"
    TAU_ENGINE_API void set_raster(VkCommandBuffer cmd, raster_mode_e mode);

    // a project about to open: its cooked shaders' pipelines created on background threads and dropped, so the build
    // at its open finds them in the pipeline cache; nothing installed, the running frames are not touched
    struct warm_progress_t
    {
        u32_t done = 0;
        u32_t total = 0;
        bool running = false;
    };

    TAU_ENGINE_API void warm_start(std::vector<std::filesystem::path> cooked_files);
    TAU_ENGINE_API warm_progress_t warm_progress();
    // stops after the pipelines in flight; `wait` joins
    TAU_ENGINE_API void warm_cancel(bool wait = false);

    // later builds count as late
    TAU_ENGINE_API void freeze();
    TAU_ENGINE_API u32_t late_count();

    struct named_t
    {
        // path:entry<class>
        std::string name;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };
    // every built pipeline (measure::shader_stats)
    std::vector<named_t> list();
} // namespace tau::renderer::pipelines
