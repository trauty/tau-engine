#include "tau/coroutine.h"

#include "tau/components/enabled.h"
#include "tau/coroutine_internal.h"
#include "tau/cpu_timers.h"
#include "tau/ecs.h"
#include "tau/game.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/systems/enabled.h"
#include "tau/world_internal.h"

#include <algorithm>
#include <vector>

namespace tau::co::detail
{
    namespace
    {
        constexpr u32 NONE = 0xFFFFFFFFu;
        // waits over at once, in a row; the next takes a frame, so a loop that never waits can't hang the game
        constexpr u32 MAX_AT_ONCE = 1000;
        // one starting another, in one frame
        constexpr u32 MAX_START_ROUNDS = 100;
        // seconds; shorter ones take a frame
        constexpr f64 MIN_WAIT = 1.0e-4;
        // seconds a timed loop catches up, not the hours the machine slept
        constexpr f64 MAX_BEHIND = 1.0;

        constexpr size_t BLOCK = 64;
        constexpr size_t BLOCK_CLASSES = 64;
        constexpr size_t CHUNK = 16 * 1024;

        struct block_t
        { block_t* next; };

        block_t* g_free_blocks[BLOCK_CLASSES] = {};

        // chunks stay for the process
        void add_blocks(size_t block_class)
        {
            const size_t size = (block_class + 1) * BLOCK;
            const size_t count = CHUNK / size;
            u8* chunk = static_cast<u8*>(::operator new(count * size, std::align_val_t{BLOCK}));
            for (size_t i = count; i-- > 0;)
            {
                g_free_blocks[block_class] = new (chunk + i * size) block_t{g_free_blocks[block_class]};
            }
        }

        // ASan sees a use after free only in blocks of its own
#if __has_feature(address_sanitizer)
        constexpr bool POOLED = false;
#else
        constexpr bool POOLED = true;
#endif

        struct routine_t
        {
            frame_t root;
            // the innermost one, which waits
            frame_t leaf;
            // its queue entry carries the same, any other is stale
            u64 serial = 0;
            // when it goes on, a poll's limit; paused: the time left
            f64 due = 0.0;
            poll_fn_t poll = nullptr;
            void* wait_data = nullptr;
            ecs::entity_t owner = ecs::NULL_ENTITY;
            // the owner's others
            u32 previous = NONE;
            u32 next = NONE;
            u32 generation = 1;
            u32 poll_index = 0;
            wait_e wait = wait_e::NONE;
            bool active = false;
            bool paused = false;
            bool run_while_off = false;
        };

        struct entry_t
        {
            u64 serial;
            u32 slot;
        };

        struct timer_t
        {
            f64 due;
            u64 serial;
            u32 slot;
        };

        bool later(const timer_t& a, const timer_t& b) { return a.due != b.due ? a.due > b.due : a.serial > b.serial; }

        // a heap, the next due first
        struct timers_t
        {
            std::vector<timer_t> heap;
            // entries of cancelled and paused ones
            size_t stale = 0;
        };

        struct poll_t
        {
            // null: cancelled or paused
            poll_fn_t poll;
            void* wait_data;
            f64 limit;
            u32 slot;
        };
    } // namespace

    // by entity index: its coroutines in the order they started
    struct owner_t
    {
        ecs::entity_t entity = ecs::NULL_ENTITY;
        u32 first = NONE;
        u32 last = NONE;
    };

    struct scheduler_t
    {
        world_t* world;
        std::vector<routine_t> routines;
        std::vector<u32> free_slots;
        std::vector<owner_t> owners;
        // ended, their frames not yet destroyed
        std::vector<u32> dead;
        std::vector<job_t> dropped_jobs;

        std::vector<entry_t> starts;
        std::vector<entry_t> frames;
        std::vector<entry_t> steps;
        std::vector<entry_t> running;
        std::vector<poll_t> polls;
        timers_t game_timers;
        timers_t real_timers;

        u64 last_serial = 0;
        f64 real_now = 0.0;
        // the running one's: when its wait was over
        f64 woke = 0.0;
        f64 woke_real = 0.0;
        u32 at_once = 0;
        u32 active = 0;
        bool stopping = false;
        bool warned_loop = false;

        explicit scheduler_t(world_t& w) : world(&w)
        {
            ecs::registry_t& reg = w.registry;
            // the entity itself goes after all its components: one of their hooks may still start one on it
            reg.on_destroy<ecs::entity_t>().connect<&scheduler_t::on_owner_destroyed>(*this);
            reg.on_construct<disabled_in_hierarchy_t>().connect<&scheduler_t::on_owner_off>(*this);
            reg.on_destroy<disabled_in_hierarchy_t>().connect<&scheduler_t::on_owner_on>(*this);
        }

        ~scheduler_t()
        {
            ecs::registry_t& reg = world->registry;
            reg.on_destroy<ecs::entity_t>().disconnect(this);
            reg.on_construct<disabled_in_hierarchy_t>().disconnect(this);
            reg.on_destroy<disabled_in_hierarchy_t>().disconnect(this);
        }

        scheduler_t(const scheduler_t&) = delete;
        scheduler_t& operator=(const scheduler_t&) = delete;

        f64 now(wait_e clock) const { return clock == wait_e::REAL_TIME ? real_now : world->tick().time; }
        timers_t& timers(wait_e clock) { return clock == wait_e::REAL_TIME ? real_timers : game_timers; }

        bool stale(const entry_t& e) const { return routines[e.slot].serial != e.serial; }

        // null: it never owned one
        owner_t* find_owner(ecs::entity_t entity)
        {
            const size_t index = entt::to_entity(entity);
            return index < owners.size() && owners[index].entity == entity ? &owners[index] : nullptr;
        }

        void enqueue(u32 slot)
        {
            routine_t& r = routines[slot];
            r.serial = ++last_serial;
            switch (r.wait)
            {
            case wait_e::NONE: break;
            case wait_e::START: starts.push_back({r.serial, slot}); break;
            case wait_e::FRAME: frames.push_back({r.serial, slot}); break;
            case wait_e::STEP:
                // no step clears them while the game is paused
                if (steps.size() >= 2 * routines.size())
                {
                    std::erase_if(steps, [this](const entry_t& e) { return stale(e); });
                }
                steps.push_back({r.serial, slot});
                break;
            case wait_e::TIME:
            case wait_e::REAL_TIME:
            {
                std::vector<timer_t>& heap = timers(r.wait).heap;
                heap.push_back({r.due, r.serial, slot});
                std::push_heap(heap.begin(), heap.end(), &later);
                break;
            }
            case wait_e::POLL:
                r.poll_index = static_cast<u32>(polls.size());
                polls.push_back({r.poll, r.wait_data, r.due, slot});
                break;
            }
        }

        void dequeue(u32 slot)
        {
            routine_t& r = routines[slot];
            if (r.paused) { return; }
            if (r.wait == wait_e::POLL) { polls[r.poll_index].poll = nullptr; }
            r.serial = 0;
            if (r.wait != wait_e::TIME && r.wait != wait_e::REAL_TIME) { return; }

            timers_t& t = timers(r.wait);
            t.stale++;
            if (t.stale < 64 || t.stale * 2 < t.heap.size()) { return; }
            std::erase_if(t.heap, [this](const timer_t& e) { return routines[e.slot].serial != e.serial; });
            std::make_heap(t.heap.begin(), t.heap.end(), &later);
            t.stale = 0;
        }

        void set_paused(u32 slot, bool paused)
        {
            routine_t& r = routines[slot];
            if (r.paused == paused || r.run_while_off) { return; }
            if (paused)
            {
                dequeue(slot);
                r.due -= now(r.wait);
                r.paused = true;
                return;
            }
            r.paused = false;
            r.due += now(r.wait);
            enqueue(slot);
        }

        void suspend(frame_t frame, wait_e kind, f64 due)
        {
            const u32 slot = frame.promise().slot;
            routine_t& r = routines[slot];
            r.leaf = frame;
            // cancelled while it ran
            if (!r.active) { return; }
            r.wait = kind;
            r.due = due;
            if (r.paused) { r.due -= now(kind); }
            else
            {
                enqueue(slot);
            }
        }

        // a wait that is over already
        bool may_go_on(const promise_t& promise)
        {
            if (!routines[promise.slot].active) { return false; }
            if (++at_once <= MAX_AT_ONCE) { return true; }
            if (!std::exchange(warned_loop, true))
            {
                TAU_LOG_WARN("CO", "{} went on {} times in one frame without waiting: goes on in the next one",
                             promise.name, MAX_AT_ONCE);
            }
            return false;
        }

        void resume(u32 slot, f64 time, f64 real_time)
        {
            routines[slot].wait = wait_e::NONE;
            routines[slot].serial = 0;
            const frame_t frame = routines[slot].leaf;
            woke = time;
            woke_real = real_time;
            at_once = 0;
            {
                ZoneTransientN(zone, frame.promise().name, true);
                frame.resume();
            }
            if (routines[slot].active && routines[slot].root.done()) { end(slot); }
        }

        // its frame goes at the next flush
        void end(u32 slot)
        {
            routine_t& r = routines[slot];
            if (!r.active) { return; }
            dequeue(slot);
            if (owner_t* o = find_owner(r.owner))
            {
                (r.previous != NONE ? routines[r.previous].next : o->first) = r.next;
                (r.next != NONE ? routines[r.next].previous : o->last) = r.previous;
            }

            const u32 generation = r.generation + 1;
            r.active = false;
            r.paused = false;
            r.wait = wait_e::NONE;
            r.generation = generation != 0 ? generation : 1;
            active--;
            dead.push_back(slot);
        }

        void end_owned(ecs::entity_t entity)
        {
            const owner_t* o = find_owner(entity);
            for (u32 slot = o ? o->first : NONE; slot != NONE;)
            {
                const u32 next = routines[slot].next;
                end(slot);
                slot = next;
            }
        }

        void set_owned_paused(ecs::entity_t entity, bool paused)
        {
            const owner_t* o = find_owner(entity);
            for (u32 slot = o ? o->first : NONE; slot != NONE; slot = routines[slot].next) { set_paused(slot, paused); }
        }

        // hooks: queues only, no game code while the registry changes
        void on_owner_destroyed(ecs::registry_t&, ecs::entity_t entity) { end_owned(entity); }
        void on_owner_off(ecs::registry_t&, ecs::entity_t entity) { set_owned_paused(entity, true); }
        void on_owner_on(ecs::registry_t&, ecs::entity_t entity) { set_owned_paused(entity, false); }

        void run_timers(wait_e clock)
        {
            timers_t& t = timers(clock);
            const f64 until = now(clock);
            while (!t.heap.empty() && t.heap.front().due <= until)
            {
                std::pop_heap(t.heap.begin(), t.heap.end(), &later);
                const timer_t e = t.heap.back();
                t.heap.pop_back();
                if (routines[e.slot].serial != e.serial)
                {
                    t.stale--;
                    continue;
                }
                const f64 due = std::max(e.due, until - MAX_BEHIND);
                const bool real = clock == wait_e::REAL_TIME;
                resume(e.slot, real ? now(wait_e::TIME) : due, real ? due : real_now);
            }
        }

        // running: a list taken out of its queue, so what joins that queue now waits for the next one
        void run_taken()
        {
            for (const entry_t& e : running)
            {
                if (!stale(e)) { resume(e.slot, now(wait_e::TIME), real_now); }
            }
            running.clear();
        }

        // the first count: those added since wait for the next frame
        void run_polls(size_t count)
        {
            const f64 time = now(wait_e::TIME);
            const f64 last_time = time - static_cast<f64>(world->tick().dt);
            size_t kept = 0;
            for (size_t i = 0; i < count; i++)
            {
                const poll_t p = polls[i];
                if (!p.poll) { continue; }
                const bool met = p.poll(p.wait_data, *world);
                // ended by its own condition
                if (!polls[i].poll) { continue; }
                if (met || !(p.limit > time))
                {
                    polls[i].poll = nullptr;
                    // out of time: at its limit, no more than a frame ago
                    resume(p.slot, met ? time : std::max(last_time, p.limit), real_now);
                    continue;
                }
                if (kept != i)
                {
                    polls[kept] = p;
                    routines[p.slot].poll_index = static_cast<u32>(kept);
                }
                kept++;
            }
            if (kept == count) { return; }
            for (size_t i = count; i < polls.size(); i++)
            {
                if (!polls[i].poll) { continue; }
                polls[kept] = polls[i];
                routines[polls[kept].slot].poll_index = static_cast<u32>(kept);
                kept++;
            }
            polls.resize(kept);
        }

        bool due() const
        {
            const auto timer_due = [](const timers_t& t, f64 time)
            { return !t.heap.empty() && t.heap.front().due <= time; };
            return !starts.empty() || !frames.empty() || !polls.empty() || timer_due(game_timers, now(wait_e::TIME)) ||
                   timer_due(real_timers, real_now);
        }

        void flush()
        {
            // a destructor may end another one
            for (size_t i = 0; i < dead.size(); i++)
            {
                const u32 slot = dead[i];
                std::exchange(routines[slot].root, {}).destroy();
                free_slots.push_back(slot);
            }
            dead.clear();

            // what a job captured may drop another
            for (size_t i = 0; i < dropped_jobs.size();)
            {
                const job_t job = dropped_jobs[i];
                if (job.counter->value.load(std::memory_order_acquire) != 0)
                {
                    i++;
                    continue;
                }
                dropped_jobs[i] = dropped_jobs.back();
                dropped_jobs.pop_back();
                job.destroy(job.data);
            }
        }

        handle_t add(ecs::entity_t owner, task_t task, bool run_while_off)
        {
            u32 slot = static_cast<u32>(routines.size());
            if (free_slots.empty()) { routines.emplace_back(); }
            else
            {
                slot = free_slots.back();
                free_slots.pop_back();
            }

            routine_t& r = routines[slot];
            r.root = std::exchange(task.frame, {});
            r.root.promise().scheduler = this;
            r.root.promise().slot = slot;
            r.leaf = r.root;
            r.due = 0.0;
            r.owner = owner;
            r.previous = NONE;
            r.next = NONE;
            r.wait = wait_e::START;
            r.active = true;
            r.run_while_off = run_while_off;
            r.paused = false;
            active++;

            if (owner != ecs::NULL_ENTITY)
            {
                const size_t index = entt::to_entity(owner);
                if (index >= owners.size()) { owners.resize(index + 1); }
                owner_t& o = owners[index];
                if (o.entity != owner) { o = {.entity = owner}; }
                r.previous = std::exchange(o.last, slot);
                (r.previous != NONE ? routines[r.previous].next : o.first) = slot;
                r.paused = !run_while_off && enabled_system::inactive(world->registry, owner);
            }
            if (!r.paused) { enqueue(slot); }
            return {slot, r.generation};
        }
    };

    void* allocate(size_t size)
    {
        const size_t block_class = (size - 1) / BLOCK;
        if (!POOLED || block_class >= BLOCK_CLASSES) { return ::operator new(size, std::align_val_t{BLOCK}); }
        if (!g_free_blocks[block_class]) { add_blocks(block_class); }
        return std::exchange(g_free_blocks[block_class], g_free_blocks[block_class]->next);
    }

    void release(void* memory, size_t size)
    {
        const size_t block_class = (size - 1) / BLOCK;
        if (!POOLED || block_class >= BLOCK_CLASSES)
        {
            ::operator delete(memory, std::align_val_t{BLOCK});
            return;
        }
        g_free_blocks[block_class] = new (memory) block_t{g_free_blocks[block_class]};
    }

    world_t& wait(frame_t frame, wait_e kind)
    {
        scheduler_t& s = *frame.promise().scheduler;
        s.suspend(frame, kind, 0.0);
        return *s.world;
    }

    void wait_time(frame_t frame, wait_e clock, f64 seconds)
    {
        scheduler_t& s = *frame.promise().scheduler;
        // NaN too
        if (!(seconds >= MIN_WAIT)) { s.suspend(frame, wait_e::FRAME, 0.0); }
        else
        {
            s.suspend(frame, clock, (clock == wait_e::REAL_TIME ? s.woke_real : s.woke) + seconds);
        }
    }

    void wait_poll(frame_t frame, poll_fn_t poll, void* wait, f64 limit)
    {
        scheduler_t& s = *frame.promise().scheduler;
        routine_t& r = s.routines[frame.promise().slot];
        r.poll = poll;
        r.wait_data = wait;
        s.suspend(frame, wait_e::POLL, s.woke + limit);
    }

    bool wait_unless_over(frame_t frame, poll_fn_t poll, void* wait)
    {
        scheduler_t& s = *frame.promise().scheduler;
        if (poll(wait, *s.world) && s.may_go_on(frame.promise())) { return false; }
        wait_poll(frame, poll, wait, static_cast<f64>(INFINITY));
        return true;
    }

    std::coroutine_handle<> ended(frame_t frame) noexcept
    {
        const promise_t& p = frame.promise();
        if (!p.parent) { return std::noop_coroutine(); }
        if (p.scheduler->may_go_on(p)) { return p.parent; }
        p.scheduler->suspend(p.parent, wait_e::FRAME, 0.0);
        return std::noop_coroutine();
    }

    void threw(const char* name) noexcept
    {
        TAU_LOG_FATAL("CO", "An exception left {}", name);
        std::terminate();
    }

    void drop(scheduler_t& scheduler, const job_t& job)
    {
        if (job.counter->value.load(std::memory_order_acquire) == 0) { job.destroy(job.data); }
        else
        {
            scheduler.dropped_jobs.push_back(job);
        }
    }

    bool run_frame(scheduler_t& s)
    {
        s.real_now += static_cast<f64>(s.world->tick().real_dt);
        if (!s.due()) { return false; }

        const u64 begin = cpu_timers::now_ns();
        // taken before the first goes on: one that waits for the next frame gets the next one
        const size_t poll_count = s.polls.size();
        s.running.swap(s.frames);
        s.run_timers(wait_e::TIME);
        s.run_timers(wait_e::REAL_TIME);
        s.run_taken();
        s.run_polls(poll_count);
        // what those started; one that starts itself again: the next frame
        for (u32 round = 0; !s.starts.empty() && round < MAX_START_ROUNDS; round++)
        {
            s.running.swap(s.starts);
            s.run_taken();
        }
        cpu_timers::add_system("coroutines", static_cast<u8>(game::stage_e::UPDATE), cpu_timers::now_ns() - begin);
        return true;
    }

    bool run_step(scheduler_t& s)
    {
        if (s.steps.empty()) { return false; }
        const u64 begin = cpu_timers::now_ns();
        s.running.swap(s.steps);
        s.run_taken();
        cpu_timers::add_system("coroutines", static_cast<u8>(game::stage_e::FIXED), cpu_timers::now_ns() - begin);
        return true;
    }

    void flush(scheduler_t& s)
    {
        if (!s.dead.empty() || !s.dropped_jobs.empty()) { s.flush(); }
    }

    void stop(scheduler_t& s)
    {
        s.stopping = true;
        for (u32 slot = 0; slot < s.routines.size(); slot++) { s.end(slot); }
        for (const job_t& job : s.dropped_jobs) { jobs::wait(job.counter); }
        s.flush();
        // dropped by what the flush destroyed
        for (const job_t& job : s.dropped_jobs) { jobs::wait(job.counter); }
        s.flush();

        s.starts.clear();
        s.frames.clear();
        s.steps.clear();
        s.polls.clear();
        s.game_timers = {};
        s.real_timers = {};
        s.real_now = 0.0;
        s.warned_loop = false;
        s.stopping = false;
    }

    void destroy(scheduler_t* scheduler) { delete scheduler; }
} // namespace tau::co::detail

namespace tau::co
{
    namespace
    {
        using detail::scheduler_t;

        handle_t add(world_t& world, ecs::entity_t owner, task_t task, bool run_while_off)
        {
            if (!task.frame) { return {}; }
            if (!world.simulating())
            {
                TAU_LOG_ERROR("CO", "{} does not run: coroutines start during Play", task.frame.promise().name);
                return {};
            }
            scheduler_t*& scheduler = world_access_t::coroutines(world);
            if (!scheduler) { scheduler = new scheduler_t(world); }
            if (scheduler->stopping) { return {}; }
            return scheduler->add(owner, std::move(task), run_while_off);
        }

        // null: not active
        scheduler_t* scheduler_with(const world_t& world, handle_t handle)
        {
            scheduler_t* s = world_access_t::coroutines(world);
            if (!s || handle.index >= s->routines.size()) { return nullptr; }
            const auto& r = s->routines[handle.index];
            return r.active && r.generation == handle.generation ? s : nullptr;
        }
    } // namespace

    handle_t start(entity_ref_t owner, task_t task, const start_desc_t& desc)
    {
        if (!owner.valid())
        {
            TAU_LOG_ERROR("CO", "{} does not run: its owner is gone",
                          task.frame ? task.frame.promise().name : "a coroutine");
            return {};
        }
        return add(*owner.world, owner.id, std::move(task), desc.run_while_off);
    }

    handle_t start(world_t& world, task_t task) { return add(world, ecs::NULL_ENTITY, std::move(task), true); }

    bool is_active(const world_t& world, handle_t handle) { return scheduler_with(world, handle) != nullptr; }

    void cancel(world_t& world, handle_t handle)
    {
        if (scheduler_t* s = scheduler_with(world, handle)) { s->end(handle.index); }
    }

    void cancel_all(entity_ref_t owner)
    {
        if (!owner.valid()) { return; }
        if (scheduler_t* s = world_access_t::coroutines(*owner.world)) { s->end_owned(owner.id); }
    }

    u32 active_count(const world_t& world)
    {
        const scheduler_t* s = world_access_t::coroutines(world);
        return s ? s->active : 0;
    }

    asset_wait_t::~asset_wait_t()
    {
        if (pinned) { assets::unpin(asset); }
    }

    bool asset_wait_t::await_suspend(detail::frame_t frame)
    {
        const auto over = [](void* wait, world_t&)
        {
            const asset_state_e state = assets::state(static_cast<asset_wait_t*>(wait)->asset);
            return state != asset_state_e::QUEUED && state != asset_state_e::LOADING;
        };
        if (!detail::wait_unless_over(frame, over, this)) { return false; }
        assets::pin(asset);
        pinned = true;
        return true;
    }

    bool asset_wait_t::await_resume() const { return assets::state(asset) == asset_state_e::READY; }

    bool scene_wait_t::await_suspend(detail::frame_t frame)
    {
        const auto over = [](void* wait, world_t& world)
        {
            scene_wait_t& w = *static_cast<scene_wait_t*>(wait);
            const scene_state_e state = scene::progress(world, w.scene).state;
            w.in = state == scene_state_e::LOADED;
            return state != scene_state_e::LOADING && state != scene_state_e::WAITING_FOR_ASSETS;
        };
        return detail::wait_unless_over(frame, over, this);
    }
} // namespace tau::co
