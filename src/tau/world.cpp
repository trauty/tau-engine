#include "world.h"

#include "tau/asset.h"
#include "tau/audio/audio_internal.h"
#include "tau/coroutine_internal.h"
#include "tau/cpu_timers.h"
#include "tau/ecs_fwd.h"
#include "tau/game.h"
#include "tau/input.h"
#include "tau/particles/particles_internal.h"
#include "tau/physics/physics_internal.h"
#include "tau/prefab.h"
#include "tau/profiling.h"
#include "tau/project.h"
#include "tau/render/scene.h"
#include "tau/scene_internal.h"
#include "tau/serialization.h"
#include "tau/systems/animation.h"
#include "tau/systems/camera.h"
#include "tau/systems/enabled.h"
#include "tau/systems/force_field.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/time.h"
#include "tau/tween.h"
#include "tau/ui/ui_internal.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace tau
{
    namespace
    {
        std::vector<world_t*> g_live_worlds;

        f64 project_fixed_dt() { return 1.0 / static_cast<f64>(project::settings().fixed_update_hz); }

        void asset_roots(std::vector<asset_handle_t>& out)
        {
            for (world_t* world : g_live_worlds) { serialization::collect_asset_refs(*world, out); }
        }

        void run_stage(world_t& world, game::stage_e stage, const tick_t& tick)
        {
            for (const game::system_t& system : game::systems(stage))
            {
                // a zone per system name: Tracy's statistics keep them apart
                ZoneTransientN(zone, system.name, true);
                const u64 start = cpu_timers::now_ns();
                system.fn(world, tick);
                cpu_timers::add_system(system.name, static_cast<u8>(stage), cpu_timers::now_ns() - start);
            }
        }
    } // namespace

    world_t::world_t()
    {
        // before the transforms' pool: a destroy removes pools last first, so the transform hook still reads a root's
        // scene for the children it moves up
        registry.storage<scene_member_t>();
        transform_system::connect(registry);
        guid_system::connect(registry);
        enabled_system::connect(registry);

        physics::detail::create(*this);
        scene::detail::create(*this);
        fixed_step = project_fixed_dt();

        g_live_worlds.push_back(this);
        assets::add_roots(&asset_roots);
    }

    world_t::~world_t()
    {
        std::erase(g_live_worlds, this);

        if (is_simulating) { end_play(); }

        physics::detail::destroy(*this);
        particles::detail::clear(*this);
        renderer::scene::destroy(*this);

        clear();
        co::detail::destroy(std::exchange(coroutines, nullptr));
        scene::detail::destroy(*this);
        registry.ctx().clear();
    }

    void world_t::set_time_scale(f32 scale) { clock_scale = std::max(scale, 0.0f); }

    void world_t::begin_play()
    {
        is_simulating = true;
        frame_tick = {};
        step_tick = {};
        fixed_step = project_fixed_dt();
        accumulator = 0.0;
        frames = 0;
        // game state: a Play starts at normal speed
        clock_scale = 1.0f;
        // an editor's preview
        particles::detail::clear(*this);
        input::detail::begin_play();
        audio::detail::begin_play();
        physics::detail::begin_play(*this);
        game::run_hooks(game::hook_e::PLAY, *this);
        scene::detail::begin_play(*this);
    }

    void world_t::end_play()
    {
        scene::detail::end_play(*this);
        game::run_hooks(game::hook_e::STOP, *this);
        if (coroutines) { co::detail::stop(*coroutines); }
        input::detail::end_play();
        audio::detail::end_play();
        ui::detail::end_play();
        is_simulating = false;
        frame_tick = {};
        step_tick = {};
        physics::detail::stop(*this);
        particles::detail::clear(*this);
        tween::cancel_all(*this);
    }

    void world_t::advance(f64 real_dt)
    {
        if (!is_simulating) { return; }
        apply_pending();
        scene::detail::update(*this);

        const f64 dt = std::min(real_dt, MAX_FRAME_DT) * static_cast<f64>(clock_scale);
        accumulator += dt;

        // no step will see what happens while time stands still
        if (clock_scale == 0.0f) { input::detail::end_step(); }

        // FIXED: the step's time from its index, repeatable
        step_tick.dt = static_cast<f32>(fixed_step);
        step_tick.real_dt = static_cast<f32>(fixed_step / static_cast<f64>(clock_scale));
        step_tick.fixed_alpha = 0.0f;
        while (accumulator >= fixed_step)
        {
            ZoneScopedN("Fixed step");
            step_tick.time = static_cast<f64>(step_tick.step) * fixed_step;
            in_fixed_step = true;
            physics::detail::begin_step(*this);
            run_stage(*this, game::stage_e::FIXED, step_tick);
            apply_pending();
            if (coroutines && co::detail::run_step(*coroutines)) { apply_pending(); }
            // the step's systems saw what happened since the last step
            input::detail::end_step();
            physics::detail::step(*this, static_cast<f32>(fixed_step));
            in_fixed_step = false;

            step_tick.step++;
            accumulator -= fixed_step;
        }

        start_frame(dt, real_dt);
    }

    void world_t::start_frame(f64 dt, f64 real_dt)
    {
        frame_tick.frame = frames++;
        frame_tick.dt = static_cast<f32>(dt);
        frame_tick.real_dt = static_cast<f32>(real_dt);
        frame_tick.step = step_tick.step;
        frame_tick.time = static_cast<f64>(step_tick.step) * fixed_step + accumulator;
        frame_tick.fixed_alpha = static_cast<f32>(accumulator / fixed_step);
        step_tick.frame = frame_tick.frame;
        frame_started = true;
    }

    void world_t::update()
    {
        const cpu_timers::scope_t stage(cpu_timers::stage_e::SYSTEMS);
        // Play began after this frame's advance (the editor's UI): a frame of its own, no time passed
        if (is_simulating && !frame_started) { start_frame(0.0, 0.0); }
        frame_started = false;
        apply_pending();
        if (is_simulating)
        {
            tween::update(*this, frame_tick.dt);
            run_stage(*this, game::stage_e::UPDATE, frame_tick);
            apply_pending();
            if (coroutines && co::detail::run_frame(*coroutines)) { apply_pending(); }
            animation_system::play(registry, frame_tick.dt);
            physics::detail::interpolate(*this);
        }

        cpu_timers::set(cpu_timers::stage_e::TRANSFORMS);
        animation_system::before_transforms(registry);
        transform_system::update(registry);

        // what LATE moved shows this frame: a second update, its changes added to the first's
        if (is_simulating && !game::systems(game::stage_e::LATE).empty())
        {
            cpu_timers::set(cpu_timers::stage_e::SYSTEMS);
            run_stage(*this, game::stage_e::LATE, frame_tick);
            apply_pending();
            cpu_timers::set(cpu_timers::stage_e::TRANSFORMS);
            transform_system::update(registry, true);
        }
        if (is_simulating) { physics::detail::end_frame(*this); }

        animation_system::after_transforms(registry);
        camera_system::update(registry);
        force_field_system::update(registry, is_simulating ? frame_tick.dt : static_cast<f32>(time::get_dt()));
        particles::detail::update(*this);

        cpu_timers::set(cpu_timers::stage_e::SCENE_SYNC);
        renderer::scene::sync(*this);
    }

    void world_t::announce(content_e content)
    {
        if (content == content_e::LOAD || pending_content == content_e::NONE) { pending_content = content; }
    }

    void world_t::clear()
    {
        particles::detail::clear(*this);
        scene::detail::reset(*this);
        doomed.clear();
        doomed_lifting.clear();
        transform_system::destroy_all(registry);
        // the clear's destroy hooks queued what is gone
        enabled_system::clear(registry);
    }

    void world_t::apply_pending()
    {
        // a destroy hook may queue more; the destroys first, the on / off requests skip what they took
        do
        {
            while (!doomed.empty() || !doomed_lifting.empty())
            {
                // an instance's parts without a transform go with its subtree, not when its children are kept
                prefab::append_loose_parts(*this, doomed, doomed);
                for (const ecs::entity_t entity : doomed_lifting) { transform_system::lift_children(registry, entity); }
                doomed.insert(doomed.end(), doomed_lifting.begin(), doomed_lifting.end());
                doomed_lifting.clear();

                applying.swap(doomed);
                transform_system::destroy(registry, applying);
                applying.clear();
            }
            enabled_system::apply(*this);
            if (coroutines) { co::detail::flush(*coroutines); }
        } while (!doomed.empty() || !doomed_lifting.empty());
    }
} // namespace tau
