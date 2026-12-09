#include "alloc_count.h"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>

#if defined(__linux__)
namespace
{
    std::atomic<u64_t> g_all = 0;
    std::atomic<u64_t> g_bytes = 0;
    thread_local u64_t t_own = 0;

    void* allocate(std::size_t size, std::size_t align) noexcept
    {
        g_all.fetch_add(1, std::memory_order_relaxed);
        g_bytes.fetch_add(size, std::memory_order_relaxed);
        t_own++;
        size = size == 0 ? 1 : size;
        if (align <= alignof(std::max_align_t)) { return std::malloc(size); }
        // aligned_alloc: a multiple of the alignment
        return std::aligned_alloc(align, (size + align - 1) / align * align);
    }

    // the standard's loop: the new handler frees memory or throws
    void* allocate_or_throw(std::size_t size, std::size_t align)
    {
        for (;;)
        {
            if (void* p = allocate(size, align)) { return p; }
            const std::new_handler handler = std::get_new_handler();
            if (!handler) { throw std::bad_alloc(); }
            handler();
        }
    }
} // namespace

// every form, so each new pairs with its delete (malloc / free underneath, as the default ones)
void* operator new(std::size_t size) { return allocate_or_throw(size, 0); }
void* operator new[](std::size_t size) { return allocate_or_throw(size, 0); }
void* operator new(std::size_t size, std::align_val_t align)
{ return allocate_or_throw(size, static_cast<std::size_t>(align)); }
void* operator new[](std::size_t size, std::align_val_t align)
{ return allocate_or_throw(size, static_cast<std::size_t>(align)); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return allocate(size, 0); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return allocate(size, 0); }
void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept
{ return allocate(size, static_cast<std::size_t>(align)); }
void* operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept
{ return allocate(size, static_cast<std::size_t>(align)); }

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }

namespace tau::runner::alloc_count
{
    bool counting() { return true; }

    counts_t now()
    {
        return {
            .all = g_all.load(std::memory_order_relaxed),
            .bytes = g_bytes.load(std::memory_order_relaxed),
            .own = t_own,
        };
    }
} // namespace tau::runner::alloc_count
#else
namespace tau::runner::alloc_count
{
    bool counting() { return false; }
    counts_t now() { return {}; }
} // namespace tau::runner::alloc_count
#endif
