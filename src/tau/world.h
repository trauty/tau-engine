#pragma once

#include "tau/ecs.h"
#include "tau/reflection_fwd.h"

#include <string>
#include <vector>

namespace tau
{
    namespace physics::detail { struct state_t; }
    namespace renderer { struct render_scene_t; }

    // what replaced a world's content, announced before or right after the change
    enum class content_e : u8_t
    {
        NONE,
        // scene open, reset_world, the prefab stage: histories and the GI start over
        LOAD,
        // Play / Stop, hot reload: the same content again, diffed by guid, the GI keeps running
        REPLACED,
    };

    struct world_t;

    using system_func_t = void (*)(world_t&);

    struct TAU_ENGINE_API world_t
    {
        std::string name;
        ecs::registry_t registry;
        reflection::ctx_t* reflection_ctx = nullptr;
        physics::detail::state_t* physics_state = nullptr;
        // made by the first render sync
        renderer::render_scene_t* render_scene = nullptr;
        content_e pending_content = content_e::NONE;

        std::vector<system_func_t> init_systems;
        std::vector<system_func_t> update_systems;
        std::vector<system_func_t> fixed_update_systems;
        std::vector<system_func_t> shutdown_systems;

        bool is_simulating = false;

        world_t();
        world_t(const world_t&) = delete;
        world_t& operator=(const world_t&) = delete;
        ~world_t();

        // run init/shutdown systems and TAU_ON_PLAY/TAU_ON_STOP, game systems and tweens in between
        void begin_play();
        void end_play();
        void update();
        void fixed_update();
        // a load wins over a replacement announced in the same frame
        void announce(content_e content);

        // register from TAU_ON_LOAD, a reload builds a new world
        void register_init_system(system_func_t system);
        void register_update_system(system_func_t system);
        void register_fixed_update_system(system_func_t system);
        void register_shutdown_system(system_func_t system);
    };
} // namespace tau
