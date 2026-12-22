#pragma once

#include "tau/ecs.h"

#include <string>
#include <vector>

namespace tau
{
    namespace co::detail { struct scheduler_t; }
    namespace particles::detail { struct state_t; }
    namespace physics::detail { struct state_t; }
    namespace renderer { struct render_scene_t; }
    namespace scene::detail { struct state_t; }

    // what replaced a world's content, announced before or right after the change
    enum class content_e : u8
    {
        NONE,
        // scene open, reset_world, the prefab stage: histories and the GI start over
        LOAD,
        // Play / Stop, hot reload: the same content again, diffed by guid, the GI keeps running
        REPLACED,
    };

    // a world's game clock as a system sees it
    struct tick_t
    {
        // game seconds: the frame's wall clock delta, clamped to world_t::MAX_FRAME_DT, times the time scale;
        // FIXED: the fixed step
        f32 dt = 0.0f;
        // the frame's wall clock delta, unscaled and unclamped; FIXED: the fixed step over the time scale
        f32 real_dt = 0.0f;
        // game seconds since Play; FIXED: at the step's start
        f64 time = 0.0;
        // where the shown poses are between the last fixed step and the next; FIXED: 0
        f32 fixed_alpha = 0.0f;
        // frames since Play, the first is 0
        u64 frame = 0;
        // fixed steps since Play; FIXED: this step's index
        u64 step = 0;
    };

    struct world_access_t;

    struct TAU_ENGINE_API world_t
    {
        // a frame counts for at most this much game time (a hitch, a load)
        static constexpr f64 MAX_FRAME_DT = 0.25;

        std::string name;
        ecs::registry_t registry;

        world_t();
        world_t(const world_t&) = delete;
        world_t& operator=(const world_t&) = delete;
        ~world_t();

        bool simulating() const { return is_simulating; }
        // game seconds per fixed step: the project's rate, taken at construction and at each Play
        f64 fixed_dt() const { return fixed_step; }
        // the running stage's: in FIXED the step's, else the frame's
        const tick_t& tick() const { return in_fixed_step ? step_tick : frame_tick; }

        // game time per wall clock time from the next frame; 0 pauses: no fixed steps, systems run with dt 0; every
        // Play starts at 1
        void set_time_scale(f32 scale);
        f32 time_scale() const { return clock_scale; }

        // TAU_ON_PLAY, then each scene's TAU_ON_SCENE_LOADED / each scene's TAU_ON_SCENE_UNLOADING, then
        // TAU_ON_STOP; game time starts at 0
        void begin_play();
        void end_play();
        // a frame's start: scene loads that are ready come in, the clock moves by real_dt, the fixed steps it covers
        // run
        void advance(f64 real_dt);
        // UPDATE and LATE systems with the engine's steps between them, then the render scene sync
        void update();
        // a load wins over a replacement announced in the same frame
        void announce(content_e content);
        // every entity and scene at once, queued destroys, on / off requests and scene loads dropped (scene open,
        // Stop, the prefab stage): no hierarchy or scene hooks, a new empty active scene
        void clear();

      private:
        friend struct world_access_t;

        physics::detail::state_t* physics_state = nullptr;
        // made by the first source or burst
        particles::detail::state_t* particles_state = nullptr;
        scene::detail::state_t* scene_state = nullptr;
        // made by the first co::start
        co::detail::scheduler_t* coroutines = nullptr;
        // made by the first render sync
        renderer::render_scene_t* render_scene = nullptr;
        content_e pending_content = content_e::NONE;
        bool is_simulating = false;

        tick_t frame_tick;
        tick_t step_tick;
        f64 fixed_step = 1.0 / 60.0;
        f64 accumulator = 0.0;
        u64 frames = 0;
        f32 clock_scale = 1.0f;
        bool in_fixed_step = false;
        // advance ran this frame
        bool frame_started = false;

        // entity::destroy's queue, applied with the on / off requests at every stage's end and at the frame's start
        std::vector<ecs::entity_t> doomed;
        // with keep_children
        std::vector<ecs::entity_t> doomed_lifting;
        std::vector<ecs::entity_t> applying;

        void start_frame(f64 dt, f64 real_dt);
        void apply_pending();
    };
} // namespace tau
