#pragma once

#include "tau/defines.h"
#include "tau/rhi/vulkan.h"

#include <utility>
#include <vector>

namespace tau::renderer
{
    using readback_ticket_t = u64_t;
    constexpr readback_ticket_t READBACK_NONE = 0;

    // call inside a pass callback, the image handed over as a transfer source; READBACK_NONE: it did not fit this
    // frame, or no memory (logged)
    TAU_ENGINE_API readback_ticket_t record_readback(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                                                     u32_t texel_size, VkRect2D rect);

    // call inside a pass callback, the buffer handed over as a transfer source
    TAU_ENGINE_API readback_ticket_t record_readback(VkCommandBuffer cmd, VkBuffer buffer, u64_t offset, u64_t size);

    // while building the frame, before any pass records: room for this many bytes of readbacks this frame (16-byte
    // aligned each); without it the frame's first readback sizes the buffer
    TAU_ENGINE_API void reserve_readback(u64_t bytes);

    // true once done, `out` = texels row by row
    TAU_ENGINE_API bool fetch_readback(readback_ticket_t ticket, std::vector<u8_t>& out);

    namespace readback
    {
        // a fixed-size copy read back in every frame that records it: a mapped buffer per frame in flight, the newest
        // completed copy kept on the CPU. Move-only; its buffers go through the deletion queue
        struct persistent_t
        {
            persistent_t() = default;
            persistent_t(persistent_t&& o) noexcept : id(std::exchange(o.id, 0u)) {}
            TAU_ENGINE_API persistent_t& operator=(persistent_t&& o) noexcept;
            persistent_t(const persistent_t&) = delete;
            persistent_t& operator=(const persistent_t&) = delete;
            ~persistent_t() { reset(); }
            bool valid() const { return id != 0; }
            TAU_ENGINE_API void reset();

            u32_t id = 0;
        };

        // bytes per copy (a valid one is replaced); stays invalid without memory (logged)
        TAU_ENGINE_API void create(persistent_t& p, u64_t bytes, const char* name);
        // inside a pass callback, src handed over as a transfer source: p's bytes from src at offset into this frame's
        // buffer, host visible once the frame completed
        TAU_ENGINE_API void record(VkCommandBuffer cmd, const persistent_t& p, VkBuffer src, u64_t offset = 0);
        // the newest completed copy not taken yet, valid until the next frame's wait, and the frame slot that recorded
        // it; nullptr: none
        TAU_ENGINE_API const void* take(const persistent_t& p, u32_t* slot = nullptr);

        void collect(u32_t frame_slot);
        void shutdown();
    } // namespace readback
} // namespace tau::renderer
