#pragma once

#include "tau/defines.h"
#include "tau/scene.h"
#include "tau/world.h"

#include <span>

// a game: TAU_REFLECT types, TAU_SYSTEM systems, TAU_ACTION input actions, the Play / Stop and scene hooks below; what
// a library registers is declared (TAU_RENDER_FEATURE, TAU_ASSET_ROOTS too), applied by the engine and removed at its
// unload
namespace tau::game
{
    // where a system runs in a frame; the engine's steps sit between the stages in a fixed order
    enum class stage_e : u8
    {
        // every fixed step, before the physics step: forces, velocities, the last step's contacts
        FIXED,
        // every frame, after tweens, before clip players and the transform update
        UPDATE,
        // every frame, after the transform update: camera rigs, attachments, IK; a second update follows
        LATE,
        COUNT,
    };

    using system_fn = void (*)(tau::world_t& world, const tau::tick_t& tick);

    constexpr u32 MAX_SYSTEM_LINKS = 4;

    // TAU_SYSTEM's options, in this order: TAU_SYSTEM(rig, LATE, .after = {&follow})
    struct system_desc_t
    {
        stage_e stage = stage_e::UPDATE;
        // systems of the same stage this one runs after / before; unconstrained ones keep registration order
        system_fn after[MAX_SYSTEM_LINKS] = {};
        system_fn before[MAX_SYSTEM_LINKS] = {};
    };

    // TAU_SYSTEM's registrar, or at run time (applies from the next stage); again for the same fn: ignored
    // a game library's systems go at its unload
    TAU_ENGINE_API void add_system(system_fn fn, const char* name, const system_desc_t& desc);
    TAU_ENGINE_API void remove_system(system_fn fn);

    struct system_registrar_t
    {
        system_registrar_t(system_fn fn, const char* name, const system_desc_t& desc) { add_system(fn, name, desc); }
    };

    enum class hook_e : u8
    {
        // the world starts simulating: game state, per-world setup (physics layers)
        PLAY,
        STOP,
    };

    using hook_fn = void (*)(tau::world_t& world);

    TAU_ENGINE_API void add_hook(hook_e when, hook_fn fn);
    TAU_ENGINE_API void run_hooks(hook_e when, tau::world_t& world);

    struct hook_registrar_t
    {
        hook_registrar_t(hook_e when, hook_fn fn) { add_hook(when, fn); }
    };

    // paired per scene while the world simulates: every LOADED is followed by its UNLOADING
    enum class scene_hook_e : u8
    {
        // the scene is in: its load committed, or Play began with it there (after PLAY)
        LOADED,
        // the scene goes, its entities still there: its unload, a single load replacing it, Stop (before STOP)
        UNLOADING,
    };

    using scene_hook_fn = void (*)(tau::world_t& world, tau::scene_id_t scene);

    TAU_ENGINE_API void add_scene_hook(scene_hook_e when, scene_hook_fn fn);
    TAU_ENGINE_API void run_scene_hooks(scene_hook_e when, tau::world_t& world, tau::scene_id_t scene);

    struct scene_hook_registrar_t
    {
        scene_hook_registrar_t(scene_hook_e when, scene_hook_fn fn) { add_scene_hook(when, fn); }
    };

    struct system_t
    {
        system_fn fn = nullptr;
        const char* name = "";
    };

    // a stage's systems in run order; valid until the next add / remove
    TAU_ENGINE_API std::span<const system_t> systems(stage_e stage);

    // from a menu: after this frame's systems a build ends, the editor stops Play
    TAU_ENGINE_API void quit();

    namespace detail
    {
        // it was asked for since the last call
        bool take_quit();
    } // namespace detail
} // namespace tau::game

#define TAU_GAME_HOOK(when, id)                                                                                        \
    static void TAU_CAT(tau_game_hook_, id)(tau::world_t & world);                                                     \
    static const tau::game::hook_registrar_t TAU_CAT(tau_game_hook_reg_, id)(tau::game::hook_e::when,                  \
                                                                             &TAU_CAT(tau_game_hook_, id));            \
    static void TAU_CAT(tau_game_hook_, id)([[maybe_unused]] tau::world_t & world)

#define TAU_ON_PLAY() TAU_GAME_HOOK(PLAY, __COUNTER__)
#define TAU_ON_STOP() TAU_GAME_HOOK(STOP, __COUNTER__)

#define TAU_SCENE_HOOK(when, id)                                                                                       \
    static void TAU_CAT(tau_scene_hook_, id)(tau::world_t & world, tau::scene_id_t scene);                             \
    static const tau::game::scene_hook_registrar_t TAU_CAT(tau_scene_hook_reg_, id)(tau::game::scene_hook_e::when,     \
                                                                                    &TAU_CAT(tau_scene_hook_, id));    \
    static void TAU_CAT(tau_scene_hook_, id)([[maybe_unused]] tau::world_t & world,                                    \
                                             [[maybe_unused]] tau::scene_id_t scene)

// TAU_ON_SCENE_LOADED() { ... } with `world` and `scene` (scene::path tells which)
#define TAU_ON_SCENE_LOADED() TAU_SCENE_HOOK(LOADED, __COUNTER__)
#define TAU_ON_SCENE_UNLOADING() TAU_SCENE_HOOK(UNLOADING, __COUNTER__)

// after `void fn(tau::world_t&, const tau::tick_t&)`: TAU_SYSTEM(follow, UPDATE), TAU_SYSTEM(rig, LATE, .after =
// {&follow}) runs while the world simulates
#define TAU_SYSTEM(fn, stage_name, ...)                                                                                \
    static const tau::game::system_registrar_t TAU_CAT(tau_system_reg_, __COUNTER__)(                                  \
        &fn, #fn, tau::game::system_desc_t{.stage = tau::game::stage_e::stage_name __VA_OPT__(, ) __VA_ARGS__})
