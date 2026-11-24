#pragma once

#include "tau/defines.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/vulkan.h"

#include <string_view>

namespace tau { struct shader_file_t; }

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

    // the shared layout (set 0 bindless, set 1 frame globals, PushConstants on every stage), then build_all
    void init();
    void shutdown();

    // every cooked shader: new ones built, changed ones (content hash) rebuilt; on job threads
    TAU_ENGINE_API void build_all();

    // the slot of a shader by source path, built now if missing (late after freeze); none: no pipeline (class)
    TAU_ENGINE_API pipeline_h find(std::string_view shader_path);
    // rebuilds from the cooked file if it changed
    TAU_ENGINE_API void refresh(std::string_view shader_path);
    // the shader loader: the file it already read
    pipeline_h acquire(std::string_view shader_path, const shader_file_t& file);

    // VK_NULL_HANDLE until built or after a failed build
    TAU_ENGINE_API VkPipeline get(pipeline_h h);
    TAU_ENGINE_API VkPipelineLayout layout();

    // pipeline + both descriptor sets, the frame set at `view_offset`; false: nothing to bind
    TAU_ENGINE_API bool bind(VkCommandBuffer cmd, pipeline_h h, u32_t view_offset);
    TAU_ENGINE_API void push(VkCommandBuffer cmd, const gpu::PushConstants& pc);

    // later builds count as late
    TAU_ENGINE_API void freeze();
    TAU_ENGINE_API u32_t late_count();
} // namespace tau::renderer::pipelines
