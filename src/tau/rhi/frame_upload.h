#pragma once

#include "tau/defines.h"
#include "tau/rhi/vulkan.h"

namespace tau::renderer
{
    // host data the gpu reads this frame, by device address
    TAU_ENGINE_API VkDeviceAddress upload_frame_data(const void* data, u64 size);

    struct frame_upload_t
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceAddress address = 0;
    };
    // the same, as a copy source for this frame's command buffer
    TAU_ENGINE_API frame_upload_t upload_frame_buffer(const void* data, u64 size);

    // a kernel's parameters as constants (TAU_PARAMS in the shader): the offset pipelines::bind takes; ~0u: no room
    // left this frame, the bind fails. Against a pointer in the push constants: no load, no registers held for ids and
    // flags read late in the kernel. Larger or per-element data stays behind upload_frame_data
    constexpr u32 MAX_PARAMS = 1024;
    TAU_ENGINE_API u32 upload_params(const void* data, u32 size);
    template <typename T>
    u32 upload_params(const T& p)
    {
        static_assert(sizeof(T) <= MAX_PARAMS);
        return upload_params(&p, sizeof(T));
    }

    namespace frame_upload
    {
        // after the bindless sets
        void init();
        void reset(u32 frame_slot);
        void shutdown();
    } // namespace frame_upload
} // namespace tau::renderer
