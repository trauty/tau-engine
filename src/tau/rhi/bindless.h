#pragma once

#include "tau/defines.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/vulkan.h"

namespace tau::renderer
{
    // shaders read the index; the generation catches a handle kept past its remove()
    struct bindless_h
    {
        u32 index = BINDLESS_NONE;
        u32 generation = 0;
        bool valid() const { return index != BINDLESS_NONE; }
    };
} // namespace tau::renderer

// the global descriptor set: samplers (fixed slots), sampled images, storage images; every id goes through here
namespace tau::renderer::bindless
{
    enum class kind_e : u8
    {
        SAMPLED,
        STORAGE,
        COUNT,
    };

    struct limits_t
    {
        u32 samplers = MAX_SAMPLERS;
        u32 sampled = MAX_SAMPLED_TEXTURES;
        u32 storage = MAX_STORAGE_TEXTURES;
    };

    // clamped to the device's update-after-bind limits
    bool init(const limits_t& wanted);
    void shutdown();

    // any thread
    // depth: a depth image, sampled in the layout it is tested in
    TAU_ENGINE_API bindless_h add_sampled(VkImageView view, bool depth = false);
    // sampled slot 0 (TAU_BINDLESS_NONE): the context's 1x1 zero image
    void set_none_image(VkImageView view);
    TAU_ENGINE_API bindless_h add_storage(VkImageView view);
    // the id is reused once the GPU finished the frame being recorded
    TAU_ENGINE_API void remove(bindless_h h);
    // debug builds log a removed handle
    TAU_ENGINE_API u32 index(bindless_h h);

    TAU_ENGINE_API VkDescriptorSetLayout global_layout();
    TAU_ENGINE_API VkDescriptorSet global_set();
    // set 1, dynamic uniform buffers: the per view globals, a dispatch's parameters (frame_upload.h upload_params)
    constexpr u32 GLOBALS_BINDING = 0;
    constexpr u32 PARAMS_BINDING = 1;
    TAU_ENGINE_API VkDescriptorSetLayout frame_layout();
    TAU_ENGINE_API VkDescriptorSet frame_set();
    // shader instances' own sets
    TAU_ENGINE_API VkDescriptorPool instance_pool();
    // by its fixed slot (sampler_type_e)
    TAU_ENGINE_API VkSampler sampler(u32 slot);

    struct stats_t
    {
        u32 in_use[static_cast<u32>(kind_e::COUNT)] = {};
        u32 capacity[static_cast<u32>(kind_e::COUNT)] = {};
    };
    stats_t stats();

    // from the deletion queue
    void release(kind_e kind, u32 index);
} // namespace tau::renderer::bindless
