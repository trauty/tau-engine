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

// moves an entity up and down around the height it was placed at
struct bob_t
{
    f32 height = 0.5f;
    f32 speed = 1.5f;
    f32 base_y = 1.0f;
};

TAU_REFLECT()
{
    reflection::component<bob_t>(ctx, "Bob")
        .field<&bob_t::height>("Height")
        .field<&bob_t::speed>("Speed")
        .field<&bob_t::base_y>("Base Y");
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
