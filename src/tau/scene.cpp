#include "scene.h"

#include "tau/asset.h"
#include "tau/assets/scene.h"
#include "tau/components/transform.h"
#include "tau/entity.h"
#include "tau/game.h"
#include "tau/instantiate.h"
#include "tau/jobs.h"
#include "tau/log.h"
#include "tau/modules.h"
#include "tau/profiling.h"
#include "tau/project.h"
#include "tau/scene_internal.h"
#include "tau/systems/transform.h"
#include "tau/vfs.h"
#include "tau/world.h"
#include "tau/world_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tau::scene::detail
{
    // a load's decode: the job writes, the world's thread reads once the counter is 0
    struct job_t
    {
        std::string path;
        std::string cooked;
        const reflection::ctx_t* ctx = nullptr;
        std::atomic<bool> cancel = false;
        jobs::counter_t counter;
        bool ok = false;
        instantiate::prepared_t prepared;
        // what the decode loaded, pinned until the world holds it
        std::vector<asset_handle_t> refs;
    };

    struct slot_t
    {
        scene_id_t id = scene_id_t::NONE;
        std::string path;
        scene_state_e state = scene_state_e::NONE;
        scene_load_desc_t desc;
        std::unique_ptr<job_t> job;
        assets::settled_t settled;
        f32 fraction = 0.0f;
        // LOADED ran: its UNLOADING is owed
        bool hooked = false;
        std::chrono::steady_clock::time_point started;
    };

    struct state_t
    {
        // load order, the persistent scene first
        std::vector<slot_t> slots;
        scene_id_t active = scene_id_t::NONE;
        u32_t next_id = static_cast<u32_t>(scene_id_t::PERSISTENT) + 1;
        bool switched = false;
        bool collect = false;

        // scratch
        std::vector<ecs::entity_t> roots;
        std::vector<u64_t> guids;
        std::vector<ecs::entity_t> created;
    };

    // a child whose transform went, and its root's scene (registry ctx)
    struct members_due_t
    { std::vector<std::pair<ecs::entity_t, scene_id_t>> entries; };
} // namespace tau::scene::detail

namespace tau::scene
{
    using detail::slot_t;
    using detail::state_t;

    namespace
    {
        std::vector<state_t*> g_states;

        state_t& state_of(world_t& world) { return *world_access_t::scene_state(world); }
        const state_t& state_of(const world_t& world) { return *world_access_t::scene_state(world); }

        template <typename S>
        auto* find(S& s, scene_id_t id)
        {
            const auto it =
                std::find_if(s.slots.begin(), s.slots.end(), [id](const slot_t& slot) { return slot.id == id; });
            return it != s.slots.end() ? &*it : nullptr;
        }

        bool pending(const slot_t& slot)
        { return slot.state == scene_state_e::LOADING || slot.state == scene_state_e::WAITING_FOR_ASSETS; }

        slot_t& add_slot(state_t& s, std::string path, scene_state_e state)
        {
            slot_t& slot = s.slots.emplace_back();
            slot.id = static_cast<scene_id_t>(s.next_id++);
            slot.path = std::move(path);
            slot.state = state;
            slot.started = std::chrono::steady_clock::now();
            return slot;
        }

        // its job stops (the decode checks between entities) and what it loaded is let go
        void cancel(slot_t& slot)
        {
            if (!slot.job) { return; }
            slot.job->cancel.store(true, std::memory_order_relaxed);
            jobs::wait(&slot.job->counter);
            assets::unpin(slot.job->refs);
            slot.job.reset();
        }

        void run_job(detail::job_t* job)
        {
            ZoneScopedN("Scene decode");
            ZoneText(job->path.data(), job->path.size());
            if (job->cancel.load(std::memory_order_relaxed)) { return; }

            const std::optional<std::vector<u8_t>> bytes = vfs::read_bytes(job->cooked);
            if (!bytes)
            {
                TAU_LOG_ERROR("SCENE", "Scene not found: {} ({})", job->path, job->cooked);
                return;
            }
            const std::optional<scene_t> scene = asset_loader_t<scene_t>::load(job->path, *bytes);
            if (!scene) { return; }

            {
                const assets::pin_scope_t pins(job->refs);
                job->prepared = instantiate::prepare(*job->ctx, *scene, job->path, &job->cancel);
            }
            job->ok = !job->cancel.load(std::memory_order_relaxed);
        }

        void flush_members(world_t& world)
        {
            ecs::registry_t& reg = world.registry;
            detail::members_due_t* due = reg.ctx().find<detail::members_due_t>();
            if (!due || due->entries.empty()) { return; }
            for (const auto& [entity, scene] : due->entries)
            {
                if (reg.valid(entity) && !reg.all_of<transform_t>(entity) && !reg.all_of<scene_member_t>(entity))
                {
                    reg.emplace<scene_member_t>(entity, scene);
                }
            }
            due->entries.clear();
        }

        scene_id_t root_scene(const world_t& world, const state_t& s, ecs::entity_t root)
        {
            if (const scene_member_t* member = world.registry.try_get<scene_member_t>(root)) { return member->scene; }
            if (const detail::members_due_t* due = world.registry.ctx().find<detail::members_due_t>())
            {
                for (const auto& [entity, scene] : due->entries)
                {
                    if (entity == root && !world.registry.all_of<transform_t>(root)) { return scene; }
                }
            }
            return s.active;
        }

        // every entity without a parent whose scene passes
        template <typename F>
        void collect_roots(const world_t& world, const state_t& s, F&& goes, std::vector<ecs::entity_t>& out)
        {
            out.clear();
            const ecs::registry_t& reg = world.registry;
            for (ecs::entity_t e = transform_system::first_root(reg); e != ecs::NULL_ENTITY;
                 e = transform_system::next_sibling(reg, e))
            {
                if (goes(root_scene(world, s, e))) { out.push_back(e); }
            }
            for (const ecs::entity_t e : reg.view<ecs::entity_t>(entt::exclude<transform_t>))
            {
                if (goes(root_scene(world, s, e))) { out.push_back(e); }
            }
        }

        // untagged roots keep the active scene they were made in
        void stamp(world_t& world, state_t& s)
        {
            ecs::registry_t& reg = world.registry;
            collect_roots(world, s, [&](scene_id_t scene) { return scene == s.active; }, s.roots);
            for (const ecs::entity_t e : s.roots)
            {
                if (!reg.all_of<scene_member_t>(e)) { reg.emplace<scene_member_t>(e, s.active); }
            }
        }

        // the newest loaded scene, else a new empty one
        void replace_active(state_t& s)
        {
            for (auto it = s.slots.rbegin(); it != s.slots.rend(); ++it)
            {
                if (it->id != scene_id_t::PERSISTENT && it->state == scene_state_e::LOADED)
                {
                    s.active = it->id;
                    return;
                }
            }
            s.active = add_slot(s, {}, scene_state_e::LOADED).id;
        }

        void run_unloading(world_t& world, state_t& s, std::span<const scene_id_t> ids)
        {
            for (auto it = ids.rbegin(); it != ids.rend(); ++it)
            {
                slot_t* slot = find(s, *it);
                if (!slot || !slot->hooked) { continue; }
                slot->hooked = false;
                if (world.simulating()) { game::run_scene_hooks(game::scene_hook_e::UNLOADING, world, *it); }
            }
        }

        // every scene but the persistent one and those loading after keep; now: at once (a frame's start), else at
        // the running stage's end
        void unload_others(world_t& world, state_t& s, scene_id_t keep, bool now)
        {
            std::vector<scene_id_t> going;
            for (const slot_t& slot : s.slots)
            {
                if (slot.id != scene_id_t::PERSISTENT && slot.id < keep) { going.push_back(slot.id); }
            }
            run_unloading(world, s, going);

            // a scene's roots, or roots of one gone before (a stale tag)
            const auto stays = [&](scene_id_t scene)
            { return scene == scene_id_t::PERSISTENT || (scene >= keep && find(s, scene) != nullptr); };
            collect_roots(world, s, [&](scene_id_t scene) { return !stays(scene); }, s.roots);
            if (now) { entity::destroy_now(world, s.roots); }
            else
            {
                entity::destroy(world, s.roots);
            }

            for (const scene_id_t id : going)
            {
                if (slot_t* slot = find(s, id)) { cancel(*slot); }
            }
            std::erase_if(s.slots, [&](const slot_t& slot)
                          { return std::find(going.begin(), going.end(), slot.id) != going.end(); });
            s.collect = true;
        }

        void commit(world_t& world, state_t& s, scene_id_t id)
        {
            ZoneScopedN("Scene commit");
            slot_t* slot = find(s, id);
            const bool single = !slot->desc.additive;
            if (single)
            {
                // the old scenes' entities first: the same level again keeps its guids
                unload_others(world, s, id, true);
                s.active = id;
                s.switched = true;
                world.announce(content_e::LOAD);
                slot = find(s, id);
            }
            else if (slot->desc.set_active && s.active != id)
            {
                stamp(world, s);
                s.active = id;
            }

            const std::unique_ptr<detail::job_t> job = std::move(slot->job);
            instantiate::scene_guids(world, job->prepared, s.guids);
            instantiate::commit(world, job->prepared, {}, s.guids, s.created);
            detail::assign(world, s.created, id);
            // the components hold them now
            assets::unpin(job->refs);

            // construct hooks may have loaded
            slot = find(s, id);
            slot->state = scene_state_e::LOADED;
            slot->fraction = 1.0f;
            const f64 ms =
                std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - slot->started).count();
            TAU_LOG_INFO("SCENE", "Loaded {} ({} entities) in {:.1f} ms", slot->path, s.created.size(), ms);

            if (world.simulating())
            {
                slot->hooked = true;
                game::run_scene_hooks(game::scene_hook_e::LOADED, world, id);
            }
        }

        // the values hold a game library's types: gone before its code is
        u32_t drop_loads(void*)
        {
            u32_t count = 0;
            for (state_t* s : g_states)
            {
                for (slot_t& slot : s->slots)
                {
                    if (!slot.job) { continue; }
                    cancel(slot);
                    slot.state = scene_state_e::NONE;
                    count++;
                }
                std::erase_if(s->slots, [](const slot_t& slot) { return slot.state == scene_state_e::NONE; });
                // an unload_first load was active
                if (!find(*s, s->active)) { replace_active(*s); }
            }
            return count;
        }

        const modules::unload_hook_registrar_t g_unload({"pending scene load(s)", &drop_loads});
    } // namespace

    scene_id_t load(world_t& world, std::string_view path, const scene_load_desc_t& desc)
    {
        state_t& s = state_of(world);
        slot_t& slot = add_slot(s, project::scene_path(path), scene_state_e::LOADING);
        slot.desc = desc;
        const scene_id_t id = slot.id;

        auto job = std::make_unique<detail::job_t>();
        job->path = slot.path;
        job->cooked = assets::cooked_path(get_type_id<scene_t>(), slot.path);
        job->ctx = world.reflection_ctx;
        if (job->cooked.empty())
        {
            TAU_LOG_ERROR("SCENE", "Scene {} is not in the guid map (not cooked?)", slot.path);
            slot.state = scene_state_e::FAILED;
            return id;
        }

        detail::job_t* raw = job.get();
        slot.job = std::move(job);
        jobs::kick([raw]() { run_job(raw); }, &raw->counter, jobs::priority_e::LOW);

        if (!desc.additive && desc.unload_first)
        {
            unload_others(world, s, id, false);
            s.active = id;
            s.switched = true;
            world.announce(content_e::LOAD);
        }
        return id;
    }

    void unload(world_t& world, scene_id_t scene)
    {
        state_t& s = state_of(world);
        slot_t* slot = find(s, scene);
        if (!slot) { return; }
        flush_members(world);

        if (pending(*slot) || slot->state == scene_state_e::FAILED)
        {
            cancel(*slot);
            std::erase_if(s.slots, [scene](const slot_t& other) { return other.id == scene; });
            if (s.active == scene) { replace_active(s); }
            return;
        }

        run_unloading(world, s, {&scene, 1});
        collect_roots(world, s, [scene](scene_id_t of) { return of == scene; }, s.roots);
        entity::destroy(world, s.roots);
        s.collect = true;

        if (scene == scene_id_t::PERSISTENT) { return; }
        std::erase_if(s.slots, [scene](const slot_t& other) { return other.id == scene; });
        if (s.active == scene) { replace_active(s); }
    }

    scene_id_t active(const world_t& world) { return state_of(world).active; }

    bool set_active(world_t& world, scene_id_t scene)
    {
        state_t& s = state_of(world);
        const slot_t* slot = find(s, scene);
        if (!slot || scene == scene_id_t::PERSISTENT || slot->state != scene_state_e::LOADED) { return false; }
        if (s.active == scene) { return true; }

        flush_members(world);
        stamp(world, s);
        s.active = scene;
        return true;
    }

    scene_progress_t progress(const world_t& world, scene_id_t scene)
    {
        const slot_t* slot = find(state_of(world), scene);
        if (!slot) { return {}; }
        return {slot->state, slot->settled.done, slot->settled.total, slot->fraction};
    }

    std::string_view path(const world_t& world, scene_id_t scene)
    {
        const slot_t* slot = find(state_of(world), scene);
        return slot ? std::string_view(slot->path) : std::string_view();
    }

    std::vector<scene_id_t> scenes(const world_t& world)
    {
        std::vector<scene_id_t> out;
        for (const slot_t& slot : state_of(world).slots) { out.push_back(slot.id); }
        return out;
    }

    scene_id_t of(const world_t& world, ecs::entity_t entity)
    {
        const ecs::registry_t& reg = world.registry;
        if (!reg.valid(entity)) { return scene_id_t::NONE; }
        ecs::entity_t root = entity;
        for (ecs::entity_t up = transform_system::parent(reg, root); up != ecs::NULL_ENTITY;
             up = transform_system::parent(reg, root))
        {
            root = up;
        }
        return root_scene(world, state_of(world), root);
    }
} // namespace tau::scene

namespace tau::entity
{
    void set_scene(world_t& world, std::span<const ecs::entity_t> entities, scene_id_t scene)
    {
        const scene::state_t& s = scene::state_of(world);
        const scene::slot_t* slot = scene::find(s, scene);
        if (!slot || (scene != scene_id_t::PERSISTENT && slot->state != scene_state_e::LOADED))
        {
            TAU_LOG_WARN("SCENE", "set_scene: scene {} is not loaded", static_cast<u32_t>(scene));
            return;
        }
        for (const ecs::entity_t entity : entities)
        {
            if (world.registry.valid(entity) && transform_system::parent(world.registry, entity) != ecs::NULL_ENTITY)
            {
                TAU_LOG_WARN("SCENE", "set_scene: entity {} has a parent, it stays with its root",
                             entt::to_integral(entity));
            }
        }
        scene::detail::assign(world, entities, scene);
    }
} // namespace tau::entity

namespace tau::scene::detail
{
    void create(world_t& world)
    {
        auto* s = new state_t();
        slot_t& persistent = s->slots.emplace_back();
        persistent.id = scene_id_t::PERSISTENT;
        persistent.state = scene_state_e::LOADED;
        s->active = add_slot(*s, {}, scene_state_e::LOADED).id;
        world_access_t::scene_state(world) = s;
        g_states.push_back(s);
    }

    void destroy(world_t& world)
    {
        state_t* s = world_access_t::scene_state(world);
        if (!s) { return; }
        for (slot_t& slot : s->slots) { cancel(slot); }
        std::erase(g_states, s);
        delete s;
        world_access_t::scene_state(world) = nullptr;
    }

    void update(world_t& world)
    {
        state_t& s = state_of(world);
        flush_members(world);

        std::vector<scene_id_t> ready;
        for (slot_t& slot : s.slots)
        {
            if (slot.state == scene_state_e::LOADING && slot.job &&
                slot.job->counter.value.load(std::memory_order_acquire) == 0)
            {
                if (slot.job->ok) { slot.state = scene_state_e::WAITING_FOR_ASSETS; }
                else
                {
                    TAU_LOG_ERROR("SCENE", "Failed to load scene {}", slot.path);
                    cancel(slot);
                    slot.state = scene_state_e::FAILED;
                }
            }
            if (slot.state != scene_state_e::WAITING_FOR_ASSETS) { continue; }

            slot.settled = assets::settled(slot.job->refs);
            const f32 share = slot.settled.total > 0
                                  ? static_cast<f32>(slot.settled.done) / static_cast<f32>(slot.settled.total)
                                  : 1.0f;
            slot.fraction = std::max(slot.fraction, std::min(share, 0.99f));
            if (!slot.desc.wait_for_assets || slot.settled.done == slot.settled.total) { ready.push_back(slot.id); }
        }

        // in load order; a single load's commit takes the older ones with it
        for (const scene_id_t id : ready)
        {
            const slot_t* slot = find(s, id);
            if (slot && slot->state == scene_state_e::WAITING_FOR_ASSETS) { commit(world, s, id); }
        }

        if (s.collect)
        {
            s.collect = false;
            assets::collect();
        }
    }

    bool complete(world_t& world, u32_t timeout_ms)
    {
        state_t& s = state_of(world);
        std::vector<scene_id_t> waiting;
        for (const slot_t& slot : s.slots)
        {
            if (pending(slot)) { waiting.push_back(slot.id); }
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;)
        {
            assets::update();
            update(world);
            if (std::none_of(s.slots.begin(), s.slots.end(), pending)) { break; }
            if (std::chrono::steady_clock::now() >= deadline)
            {
                TAU_LOG_ERROR("SCENE", "Scene loads still pending after {} ms", timeout_ms);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        return std::all_of(waiting.begin(), waiting.end(),
                           [&](scene_id_t id)
                           {
                               const slot_t* slot = find(s, id);
                               return !slot || slot->state == scene_state_e::LOADED;
                           });
    }

    void reset(world_t& world)
    {
        state_t& s = state_of(world);
        for (slot_t& slot : s.slots) { cancel(slot); }
        std::erase_if(s.slots, [](const slot_t& slot) { return slot.id != scene_id_t::PERSISTENT; });
        s.active = add_slot(s, {}, scene_state_e::LOADED).id;
        s.switched = false;
        s.collect = false;
        if (members_due_t* due = world.registry.ctx().find<members_due_t>()) { due->entries.clear(); }
    }

    void begin_play(world_t& world)
    {
        state_t& s = state_of(world);
        std::vector<scene_id_t> ids;
        for (const slot_t& slot : s.slots)
        {
            if (slot.id != scene_id_t::PERSISTENT && slot.state == scene_state_e::LOADED) { ids.push_back(slot.id); }
        }
        for (const scene_id_t id : ids)
        {
            slot_t* slot = find(s, id);
            if (!slot || slot->hooked) { continue; }
            slot->hooked = true;
            game::run_scene_hooks(game::scene_hook_e::LOADED, world, id);
        }
    }

    void end_play(world_t& world)
    {
        state_t& s = state_of(world);
        std::vector<scene_id_t> ids;
        for (const slot_t& slot : s.slots)
        {
            if (slot.hooked) { ids.push_back(slot.id); }
        }
        run_unloading(world, s, ids);
    }

    void set_path(world_t& world, scene_id_t scene, std::string_view path)
    {
        if (slot_t* slot = find(state_of(world), scene)) { slot->path = std::string(path); }
    }

    bool switched(const world_t& world) { return state_of(world).switched; }

    void assign(world_t& world, std::span<const ecs::entity_t> entities, scene_id_t scene)
    {
        ecs::registry_t& reg = world.registry;
        const bool active = scene == state_of(world).active;
        // new entities of the active scene: nothing to do
        if (active && reg.storage<scene_member_t>().empty()) { return; }

        for (const ecs::entity_t entity : entities)
        {
            if (!reg.valid(entity) || transform_system::parent(reg, entity) != ecs::NULL_ENTITY) { continue; }
            if (active) { reg.remove<scene_member_t>(entity); }
            else
            {
                reg.emplace_or_replace<scene_member_t>(entity, scene);
            }
        }
    }

    void defer_member(ecs::registry_t& reg, ecs::entity_t entity, scene_id_t scene)
    {
        members_due_t* due = reg.ctx().find<members_due_t>();
        if (!due) { due = &reg.ctx().emplace<members_due_t>(); }
        due->entries.emplace_back(entity, scene);
    }
} // namespace tau::scene::detail
