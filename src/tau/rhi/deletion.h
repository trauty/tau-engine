#pragma once

#include "tau/defines.h"
#include "tau/rhi/vulkan.h"

// GPU objects destroyed once the render timeline passed their value
// one FIFO: nothing is destroyed before an entry retired earlier, so a larger explicit value delays the entries behind
// it uploads are complete when upload_* returns: the render timeline covers every GPU use
namespace tau::renderer::deletion
{
    enum class kind_e : u8_t
    {
        IMAGE,
        BUFFER,
        IMAGE_VIEW,
        PIPELINE,
        SWAPCHAIN,
        SEMAPHORE,
        BINDLESS,
        MATERIAL_RANGE,
        // a module's own range, given back through its function
        CALLBACK,
        ACCELERATION_STRUCTURE,
    };

    struct entry_t
    {
        kind_e kind = kind_e::IMAGE;
        union
        {
            struct
            {
                VkImage image;
                VmaAllocation allocation;
                VkImageView view;
            } image;

            struct
            {
                VkBuffer buffer;
                VmaAllocation allocation;
            } buffer;

            VkPipeline pipeline;

            struct
            {
                u32_t kind;
                u32_t index;
            } bindless;

            struct
            {
                u32_t offset;
                u32_t size;
            } range;

            struct
            {
                void (*fn)(u32_t, u32_t);
                u32_t a;
                u32_t b;
            } callback;

            struct
            {
                VkAccelerationStructureKHR as;
                VkBuffer buffer;
                VmaAllocation allocation;
            } accel;

            VkImageView view;
            VkSwapchainKHR swapchain;
            VkSemaphore semaphore;
        } handle = {};
        u64_t value = 0;
    };

    // value 0: render_value()
    TAU_ENGINE_API void retire(const entry_t& e, u64_t value = 0);

    inline entry_t image(VkImage image, VmaAllocation allocation, VkImageView view = VK_NULL_HANDLE)
    {
        entry_t e{.kind = kind_e::IMAGE};
        e.handle.image = {image, allocation, view};
        return e;
    }

    inline entry_t acceleration_structure(VkAccelerationStructureKHR as, VkBuffer buffer, VmaAllocation allocation)
    {
        entry_t e{.kind = kind_e::ACCELERATION_STRUCTURE};
        e.handle.accel = {as, buffer, allocation};
        return e;
    }

    inline entry_t callback(void (*fn)(u32_t, u32_t), u32_t a, u32_t b)
    {
        entry_t e{.kind = kind_e::CALLBACK};
        e.handle.callback = {fn, a, b};
        return e;
    }

    inline entry_t buffer(VkBuffer buffer, VmaAllocation allocation)
    {
        entry_t e{.kind = kind_e::BUFFER};
        e.handle.buffer = {buffer, allocation};
        return e;
    }

    inline entry_t view(VkImageView view)
    {
        entry_t e{.kind = kind_e::IMAGE_VIEW};
        e.handle.view = view;
        return e;
    }

    inline entry_t pipeline(VkPipeline pipeline)
    {
        entry_t e{.kind = kind_e::PIPELINE};
        e.handle.pipeline = pipeline;
        return e;
    }

    // the value a retire made now waits for: past the frame being recorded, on any thread
    TAU_ENGINE_API u64_t render_value();

    // the render timeline's completed value
    void process(u64_t done);
    // device idle: everything
    void flush();
} // namespace tau::renderer::deletion
