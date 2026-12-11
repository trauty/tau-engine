// The smallest game the engine runs. One component of its own, so opening the sample exercises
// game code, reflection, the inspector and hot reload, not only the renderer: edit bob_t's
// update, press Recompile, and the sphere moves differently without restarting.
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/game.h"
#include "tau/input.h"
#include "tau/reflection.h"
#include "tau/world.h"

#include <cmath>

using namespace tau;

struct bob_t
{
    f32 height = 0.5f;
    f32 speed = 1.5f;
    f32 base_y = 1.0f;
};

// labels from the member names; metadata calls apply to the field before them
TAU_REFLECT()
{
    reflection::component<bob_t>(ctx)
        .tooltip("Moves an entity up and down around a height")
        .field<&bob_t::height>()
        .min(0.0)
        .unit(units::METRES)
        .tooltip("How far above and below the base it goes")
        .field<&bob_t::speed>()
        .unit(units::PER_SECOND)
        .tooltip("Radians of the bob's sine per second")
        .field<&bob_t::base_y>()
        .step(0.1)
        .unit(units::METRES);
}

// Space pauses the game clock: systems keep running with dt 0, so this one still sees the next press
TAU_ACTION(pause, BUTTON, .bindings = {input::key_e::SPACE});

static void update_bob(world_t& world, const tick_t& tick)
{
    const f32 t = static_cast<f32>(tick.time);

    for (auto [entity, bob, transform] : world.registry.view<bob_t, transform_t>().each())
    {
        transform.local_position.y = bob.base_y + bob.height * std::sin(t * bob.speed);
    }
}
TAU_SYSTEM(update_bob, UPDATE);

static void toggle_pause(world_t& world, const tick_t&)
{
    if (input::pressed(world, pause)) { world.set_time_scale(world.time_scale() == 0.0f ? 1.0f : 0.0f); }
}
TAU_SYSTEM(toggle_pause, UPDATE);
