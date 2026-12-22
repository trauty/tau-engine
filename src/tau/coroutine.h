#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/entity.h"
#include "tau/jobs.h"
#include "tau/scene.h"
#include "tau/tween.h"
#include "tau/world.h"

#include <atomic>
#include <cmath>
#include <coroutine>
#include <new>
#include <optional>
#include <source_location>
#include <type_traits>
#include <utility>

// gameplay over several frames, written top to bottom; during Play, on the world's thread:
//   co::task_t open_for(entity_ref_t door, f32 time) { door.set_enabled(false); co_await co::seconds(time); ... }
//   co::start(world, open_for(door, 4.0f));
// they go on after a frame's UPDATE systems (next_step: after a step's FIXED ones), in the order their waits end.
// Across a co_await keep values and entity_ref_t: a component's reference may be gone after it
namespace tau::co
{
    namespace detail
    {
        struct scheduler_t;
        struct promise_t;

        using frame_t = std::coroutine_handle<promise_t>;

        enum class wait_e : u8
        {
            NONE,
            START,
            FRAME,
            STEP,
            TIME,
            REAL_TIME,
            POLL,
        };

        // true: the wait is over
        using poll_fn_t = bool (*)(void* wait, world_t& world);

        // pooled by size, the world's thread only
        TAU_ENGINE_API void* allocate(size_t size);
        TAU_ENGINE_API void release(void* memory, size_t size);

        TAU_ENGINE_API world_t& wait(frame_t frame, wait_e kind);
        TAU_ENGINE_API void wait_time(frame_t frame, wait_e clock, f64 seconds);
        // first checked in the next frame; limit: game seconds
        TAU_ENGINE_API void wait_poll(frame_t frame, poll_fn_t poll, void* wait, f64 limit);
        // false: over already, it goes on at once
        TAU_ENGINE_API bool wait_unless_over(frame_t frame, poll_fn_t poll, void* wait);
        TAU_ENGINE_API std::coroutine_handle<> ended(frame_t frame) noexcept;
        [[noreturn]] TAU_ENGINE_API void threw(const char* name) noexcept;

        template <typename T>
        concept wait_type = requires { requires std::remove_cvref_t<T>::IS_WAIT; };
    } // namespace detail

    // what a coroutine returns: a free function, its parameters values
    struct [[nodiscard]] task_t
    {
        detail::frame_t frame;

        task_t() = default;
        explicit task_t(detail::frame_t f) : frame(f) {}
        task_t(task_t&& other) noexcept : frame(std::exchange(other.frame, {})) {}
        task_t& operator=(task_t&& other) noexcept
        {
            std::swap(frame, other.frame);
            return *this;
        }
        ~task_t()
        {
            if (frame) { frame.destroy(); }
        }
    };

    struct handle_t
    {
        u32 index = 0;
        u32 generation = 0;

        bool operator==(const handle_t& other) const = default;
    };

    struct start_desc_t
    {
        // goes on while its owner is off (one that turns its own entity on again)
        bool run_while_off = false;
    };

    // first runs after this frame's UPDATE systems, never inside start. It ends with its owner; while the owner is
    // off it pauses, a timed wait keeps what was left
    TAU_ENGINE_API handle_t start(entity_ref_t owner, task_t task, const start_desc_t& desc = {});
    // the world's: goes on across scene changes, until Stop
    TAU_ENGINE_API handle_t start(world_t& world, task_t task);

    // a paused one is
    TAU_ENGINE_API bool is_active(const world_t& world, handle_t handle);
    // never goes on again; its locals are destroyed at the end of the running stage
    TAU_ENGINE_API void cancel(world_t& world, handle_t handle);
    TAU_ENGINE_API void cancel_all(entity_ref_t owner);
    TAU_ENGINE_API u32 active_count(const world_t& world);

    struct tick_wait_t
    {
        static constexpr bool IS_WAIT = true;

        detail::wait_e kind;
        world_t* world = nullptr;

        bool await_ready() const noexcept { return false; }
        void await_suspend(detail::frame_t frame) { world = &detail::wait(frame, kind); }
        tick_t await_resume() const { return world->tick(); }
    };

    [[nodiscard]] inline tick_wait_t next_frame() { return {detail::wait_e::FRAME}; }
    // inside the next fixed step, before physics
    [[nodiscard]] inline tick_wait_t next_step() { return {detail::wait_e::STEP}; }

    struct time_wait_t
    {
        static constexpr bool IS_WAIT = true;

        detail::wait_e clock;
        f64 time;

        bool await_ready() const noexcept { return false; }
        void await_suspend(detail::frame_t frame) const { detail::wait_time(frame, clock, time); }
        void await_resume() const noexcept {}
    };

    // from when the last timed wait was due, not from the frame that saw it: a loop keeps its pace. Under 0.1 ms: the
    // next frame
    [[nodiscard]] inline time_wait_t seconds(f32 time) { return {detail::wait_e::TIME, static_cast<f64>(time)}; }
    // not scaled, goes on while the game is paused
    [[nodiscard]] inline time_wait_t real_seconds(f32 time)
    { return {detail::wait_e::REAL_TIME, static_cast<f64>(time)}; }

    template <typename F>
    struct until_t
    {
        static constexpr bool IS_WAIT = true;

        F condition;
        f64 limit;
        bool met = false;

        bool await_ready() const noexcept { return false; }
        void await_suspend(detail::frame_t frame) { detail::wait_poll(frame, &check, this, limit); }
        bool await_resume() const noexcept { return met; }

        static bool check(void* wait, world_t&) noexcept
        {
            until_t& w = *static_cast<until_t*>(wait);
            w.met = w.condition();
            return w.met;
        }
    };

    // checked once a frame, first in the next one
    template <typename F>
    [[nodiscard]] until_t<std::decay_t<F>> until(F&& condition)
    { return {std::forward<F>(condition), static_cast<f64>(INFINITY)}; }
    // false: time (seconds of the game) ran out first
    template <typename F>
    [[nodiscard]] until_t<std::decay_t<F>> until(F&& condition, f32 time)
    { return {std::forward<F>(condition), static_cast<f64>(time)}; }

    // pinned while it waits; false: it failed, or nothing loads it
    struct TAU_ENGINE_API asset_wait_t
    {
        static constexpr bool IS_WAIT = true;

        asset_handle_t asset;
        bool pinned = false;

        explicit asset_wait_t(asset_handle_t handle) : asset(handle) {}
        asset_wait_t(const asset_wait_t&) = delete;
        asset_wait_t& operator=(const asset_wait_t&) = delete;
        ~asset_wait_t();

        bool await_ready() const noexcept { return false; }
        bool await_suspend(detail::frame_t frame);
        bool await_resume() const;
    };

    struct TAU_ENGINE_API scene_wait_t
    {
        static constexpr bool IS_WAIT = true;

        scene_id_t scene;
        bool in = false;

        bool await_ready() const noexcept { return false; }
        bool await_suspend(detail::frame_t frame);
        bool await_resume() const noexcept { return in; }
    };

    [[nodiscard]] inline asset_wait_t loaded(asset_handle_t asset) { return asset_wait_t(asset); }
    [[nodiscard]] inline scene_wait_t loaded(scene_id_t scene) { return {scene}; }

    namespace detail
    {
        // its own block: the job may outlive a cancelled coroutine
        template <typename F>
        struct job_data_t
        {
            struct none_t
            {
            };
            using result_t = std::invoke_result_t<F&>;
            using stored_t = std::conditional_t<std::is_void_v<result_t>, none_t, result_t>;

            jobs::counter_t counter;
            F fn;
            std::optional<stored_t> result;

            void run()
            {
                if constexpr (std::is_void_v<result_t>) { fn(); }
                else
                {
                    result.emplace(fn());
                }
            }

            static void destroy(void* data)
            {
                static_cast<job_data_t*>(data)->~job_data_t();
                release(data, sizeof(job_data_t));
            }
        };

        struct job_t
        {
            jobs::counter_t* counter = nullptr;
            void* data = nullptr;
            void (*destroy)(void* data) = nullptr;
        };

        // destroyed once its job is done
        TAU_ENGINE_API void drop(scheduler_t& scheduler, const job_t& job);
    } // namespace detail

    template <typename F>
    struct job_wait_t
    {
        static constexpr bool IS_WAIT = true;
        using data_t = detail::job_data_t<F>;

        F fn;
        jobs::priority_e priority;
        data_t* data = nullptr;
        detail::scheduler_t* scheduler = nullptr;

        job_wait_t(F f, jobs::priority_e p) : fn(std::move(f)), priority(p) {}
        job_wait_t(const job_wait_t&) = delete;
        job_wait_t& operator=(const job_wait_t&) = delete;
        ~job_wait_t()
        {
            if (data) { detail::drop(*scheduler, {&data->counter, data, &data_t::destroy}); }
        }

        bool await_ready() const noexcept { return false; }
        void await_suspend(detail::frame_t frame);
        typename data_t::result_t await_resume()
        {
            if constexpr (!std::is_void_v<typename data_t::result_t>) { return std::move(*data->result); }
        }

        static bool done(void* wait, world_t&)
        { return static_cast<job_wait_t*>(wait)->data->counter.value.load(std::memory_order_acquire) == 0; }
    };

    // fn on a worker, its result back here; what it captures is copied, it never touches the world
    template <typename F>
    [[nodiscard]] job_wait_t<std::decay_t<F>> job(F&& fn, jobs::priority_e priority = jobs::priority_e::LOW)
    { return {std::forward<F>(fn), priority}; }

    struct tween_wait_t
    {
        static constexpr bool IS_WAIT = true;

        tween::handle_t tween;

        bool await_ready() const noexcept { return false; }
        bool await_suspend(detail::frame_t frame) { return detail::wait_unless_over(frame, &over, this); }
        void await_resume() const noexcept {}

        static bool over(void* wait, world_t& world)
        { return !tween::is_active(world, static_cast<tween_wait_t*>(wait)->tween); }
    };

    struct started_wait_t
    {
        static constexpr bool IS_WAIT = true;

        handle_t handle;

        bool await_ready() const noexcept { return false; }
        bool await_suspend(detail::frame_t frame) { return detail::wait_unless_over(frame, &over, this); }
        void await_resume() const noexcept {}

        static bool over(void* wait, world_t& world)
        { return !is_active(world, static_cast<started_wait_t*>(wait)->handle); }
    };

    struct child_wait_t
    {
        static constexpr bool IS_WAIT = true;

        task_t task;

        bool await_ready() const noexcept { return !task.frame; }
        detail::frame_t await_suspend(detail::frame_t parent) const noexcept;
        void await_resume() const noexcept {}
    };

    namespace detail
    {
        struct final_wait_t
        {
            bool await_ready() const noexcept { return false; }
            std::coroutine_handle<> await_suspend(frame_t frame) const noexcept { return ended(frame); }
            void await_resume() const noexcept {}
        };

        struct promise_t
        {
            scheduler_t* scheduler = nullptr;
            // the one that awaits this one
            frame_t parent;
            const char* name;
            u32 slot = 0;

            promise_t(std::source_location where = std::source_location::current()) : name(where.function_name()) {}

            static void* operator new(size_t size) { return allocate(size); }
            static void operator delete(void* memory, size_t size) { release(memory, size); }

            task_t get_return_object() { return task_t(frame_t::from_promise(*this)); }
            std::suspend_always initial_suspend() const noexcept { return {}; }
            final_wait_t final_suspend() const noexcept { return {}; }
            void return_void() const noexcept {}
            void unhandled_exception() const noexcept { threw(name); }

            // the waits above, a tween, a started coroutine, or another one run in place
            template <wait_type W>
            W&& await_transform(W&& wait) const noexcept
            { return std::forward<W>(wait); }
            tween_wait_t await_transform(tween::handle_t tween) const noexcept { return {tween}; }
            started_wait_t await_transform(handle_t handle) const noexcept { return {handle}; }
            child_wait_t await_transform(task_t task) const noexcept { return {std::move(task)}; }
        };

        // a closure is incomplete inside its own body
        template <typename T>
        inline constexpr bool is_closure = !requires { sizeof(std::remove_cvref_t<T>); };

        template <typename T>
        inline constexpr bool is_value = !std::is_reference_v<T> || std::is_same_v<T, world_t&>;
    } // namespace detail

    inline detail::frame_t child_wait_t::await_suspend(detail::frame_t parent) const noexcept
    {
        detail::promise_t& p = task.frame.promise();
        p.parent = parent;
        p.scheduler = parent.promise().scheduler;
        p.slot = parent.promise().slot;
        return task.frame;
    }

    template <typename F>
    void job_wait_t<F>::await_suspend(detail::frame_t frame)
    {
        static_assert(alignof(data_t) <= 64, "what a job captures is aligned to 64 bytes at most");
        scheduler = frame.promise().scheduler;
        data = new (detail::allocate(sizeof(data_t))) data_t{{}, std::move(fn), {}};
        jobs::kick([d = data] { d->run(); }, &data->counter, priority);
        detail::wait_poll(frame, &done, this, static_cast<f64>(INFINITY));
    }
} // namespace tau::co

template <typename... Args>
struct std::coroutine_traits<tau::co::task_t, Args...>
{
    static constexpr bool LAMBDA = (tau::co::detail::is_closure<Args> || ...);
    static_assert(!LAMBDA, "a coroutine is a free function, not a lambda: its captures are gone after the first wait");
    static_assert(LAMBDA || (tau::co::detail::is_value<Args> && ...),
                  "a coroutine's parameters are values: what a reference names may be gone after a wait (entity_ref_t "
                  "instead of a component)");

    using promise_type = tau::co::detail::promise_t;
};
