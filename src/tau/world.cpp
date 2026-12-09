#include "world.h"

#include "tau/asset.h"
#include "tau/cpu_timers.h"
#include "tau/ecs_fwd.h"
#include "tau/game.h"
#include "tau/physics/physics_internal.h"
#include "tau/profiling.h"
#include "tau/reflection.h"
#include "tau/render/scene.h"
#include "tau/serialization.h"
#include "tau/systems/animation.h"
#include "tau/systems/camera.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/time.h"
#include "tau/tween.h"

#include <algorithm>
#include <vector>

namespace tau
{
    namespace
    {
        std::vector<world_t*> g_live_worlds;

        void asset_roots(std::vector<asset_handle_t>& out)
        {
            for (world_t* world : g_live_worlds) { serialization::collect_asset_refs(*world, out); }
        }
    } // namespace

    world_t::world_t() : reflection_ctx(&reflection::get_engine_context())
    {
        transform_system::connect(registry);
        guid_system::connect(registry);

        physics::detail::create(*this);

        g_live_worlds.push_back(this);
        assets::add_roots(&asset_roots);
    }

    world_t::~world_t()
    {
        std::erase(g_live_worlds, this);

        if (is_simulating) { end_play(); }

        physics::detail::destroy(*this);
        renderer::scene::destroy(*this);

        registry.clear();
        registry.ctx().clear();
    }

    void world_t::begin_play()
    {
        is_simulating = true;
        for (system_func_t system : init_systems) { system(*this); }
        game::run_hooks(game::hook_e::PLAY, *this);
    }

    void world_t::end_play()
    {
        game::run_hooks(game::hook_e::STOP, *this);
        for (system_func_t system : shutdown_systems) { system(*this); }
        is_simulating = false;
        physics::detail::stop(*this);
        tween::cancel_all(*this);
    }

    void world_t::update()
    {
        ZoneScoped;
        const cpu_timers::scope_t stage(cpu_timers::stage_e::SYSTEMS);
        if (is_simulating)
        {
            tween::update(*this, static_cast<f32>(time::get_dt()));
            for (system_func_t system : update_systems) { system(*this); }
            animation_system::play(registry, static_cast<f32>(time::get_dt()));
            physics::detail::interpolate(*this);
            physics::detail::end_frame(*this);
        }

        cpu_timers::set(cpu_timers::stage_e::TRANSFORMS);
        animation_system::before_transforms(registry);
        transform_system::update(registry);
        animation_system::after_transforms(registry);
        camera_system::update(registry);

        cpu_timers::set(cpu_timers::stage_e::SCENE_SYNC);
        renderer::scene::sync(*this);
    }

    void world_t::announce(content_e content)
    {
        if (content == content_e::LOAD || pending_content == content_e::NONE) { pending_content = content; }
    }

    void world_t::fixed_update()
    {
        ZoneScoped;
        if (!is_simulating) { return; }

        physics::detail::begin_step(*this);
        for (system_func_t system : fixed_update_systems) { system(*this); }
        physics::detail::step(*this, static_cast<f32>(time::fixed_dt));
    }

    void world_t::register_init_system(system_func_t system) { init_systems.push_back(system); }
    void world_t::register_update_system(system_func_t system) { update_systems.push_back(system); }
    void world_t::register_fixed_update_system(system_func_t system) { fixed_update_systems.push_back(system); }
    void world_t::register_shutdown_system(system_func_t system) { shutdown_systems.push_back(system); }
} // namespace tau
