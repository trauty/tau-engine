#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"

#include <string_view>
#include <vector>

namespace tau
{
    struct world_t;

    // a scene of a world: every entity without a parent belongs to one, the rest follow their root; ids are never
    // reused within a world
    enum class scene_id_t : u32_t
    {
        NONE = 0,
        // always there, never unloaded by a single load: what lives across levels (the player, game state, a load
        // screen); entity::set_scene moves entities into it
        PERSISTENT = 1,
    };

    struct scene_load_desc_t
    {
        // false: once it is in, every other scene goes but the persistent one, and it becomes the active scene
        bool additive = false;
        // a single load's other scenes go at once instead of when it is in: a lower peak in memory, only the
        // persistent scene shows meanwhile
        bool unload_first = false;
        // it comes in once its assets and theirs have loaded (no pop-in), the old scenes run until then; false: as
        // soon as it is decoded
        bool wait_for_assets = true;
        // an additive load becomes the active scene once it is in
        bool set_active = false;
    };

    enum class scene_state_e : u8_t
    {
        // unknown, unloaded or cancelled
        NONE,
        // its file read and decoded on a job
        LOADING,
        // decoded, its assets loading
        WAITING_FOR_ASSETS,
        LOADED,
        // its file missing or unreadable (logged): nothing came in, the other scenes stay
        FAILED,
    };

    struct scene_progress_t
    {
        scene_state_e state = scene_state_e::NONE;
        // the assets it waits for and theirs, each once; the total grows as they load and name their own
        u32_t assets_done = 0;
        u32_t assets_total = 0;
        // 0 while decoding, then the assets' share, 1 once in; never goes back
        f32 fraction = 0.0f;
    };
} // namespace tau

// a world's scenes: loads come in at a simulated frame's start (before FIXED) as one batch, so nothing is half there in
// a stage.
// While the world simulates, each scene gets TAU_ON_SCENE_LOADED once it is in (at Play for those already there) and
// TAU_ON_SCENE_UNLOADING before it goes (at Stop for those still there); the persistent scene gets neither
namespace tau::scene
{
    // path: a scene asset ("game://scenes/level.scene"; a project path or a guid as the startup scene takes them).
    // Read and decoded on a job, its entities come in at the frame start after its assets loaded; the world's thread
    TAU_ENGINE_API scene_id_t load(world_t& world, std::string_view path, const scene_load_desc_t& desc = {});
    // its UNLOADING hooks now, its entities at the end of the running stage like entity::destroy; a scene still
    // loading stops. The persistent scene only empties. Unloading the active scene makes the newest loaded one
    // active, else a new empty scene
    TAU_ENGINE_API void unload(world_t& world, scene_id_t scene);

    // where entities without a parent go when nothing names a scene: entity::create, a spawn without a parent
    TAU_ENGINE_API scene_id_t active(const world_t& world);
    // a loaded scene, not the persistent one; false: it is not
    TAU_ENGINE_API bool set_active(world_t& world, scene_id_t scene);

    TAU_ENGINE_API scene_progress_t progress(const world_t& world, scene_id_t scene);
    // as loaded; empty for a scene made in place (a new world, an editor's unsaved scene)
    TAU_ENGINE_API std::string_view path(const world_t& world, scene_id_t scene);
    // loaded and loading, in load order, the persistent one first
    TAU_ENGINE_API std::vector<scene_id_t> scenes(const world_t& world);

    // the scene of the entity's root; NONE when invalid
    TAU_ENGINE_API scene_id_t of(const world_t& world, ecs::entity_t entity);
} // namespace tau::scene
