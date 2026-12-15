#pragma once

#include "tau/asset.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/world.h"

#include <memory>
#include <string>

namespace tau
{
    struct editor_context_t;
    struct texture_t;
} // namespace tau

// a world showing one asset at a time under a fixed rig: a constant sky, a key directional light fixed in the world,
// a camera at the top priority with manual exposure. The inspector's live preview and the thumbnails each own one
namespace tau::editor::preview
{
    // the subject's sphere: material previews
    constexpr std::string_view SPHERE_MESH = "engine://assets/models/sphere.glb/sphere.mesh";

    enum class state_e : u8
    {
        EMPTY,
        // the asset and its deps load
        LOADING,
        // in the world, waiting for its renderers and BLASes
        SPAWNED,
        READY,
        // no preview: a type without one, failed, nothing to show, timed out
        NONE,
    };

    // what asset_editor_t::subject gives: `asset` loads (async) and is held while shown; once it and its deps settled
    // a world subject spawns below `root` at the origin (false: nothing to show), an image subject gives its texture
    // (null while not ready)
    struct subject_t
    {
        asset_handle_t asset;
        bool (*spawn)(world_t& world, ecs::entity_t root, asset_handle_t asset) = nullptr;
        const texture_t* (*image)(asset_handle_t asset) = nullptr;
    };

    struct stage_t
    {
        std::unique_ptr<world_t> world;
        // the subject's parent, below it everything spawned
        ecs::entity_t root = ecs::NULL_ENTITY;
        std::string vfs;
        subject_t subject;
        state_e state = state_e::EMPTY;
        // when it started loading or spawned (time::get_time)
        f64 since = 0.0;
        // the subject's bounding sphere once READY
        vec3 center;
        f32 radius = 0.5f;
        // a part draws with a transparent material (no depth written)
        bool transparent = false;
    };

    // the camera around the subject: radians, zoom scales the framed distance
    struct orbit_t
    {
        f32 yaw = 0.0f;
        f32 pitch = 0.0f;
        f32 zoom = 1.0f;
    };
    // thumbnails and the live preview's start
    orbit_t default_orbit();

    // after asset_editors: the sphere pinned
    void init();
    void shutdown();

    // vfs empty: clears; the same path again keeps it
    void show(stage_t& stage, const std::string& vfs);
    // the subject goes, the world stays
    void clear(stage_t& stage);
    // the world too (a game library's types go, another project opens)
    void reset(stage_t& stage);
    // once a frame after the UI: settles, spawns, updates the world (the render sync), READY once its renderers and
    // BLASes are; a reload of the subject or a dep of it spawns it again
    void update(stage_t& stage);

    // a view of the READY subject in the stage's world (the output's aspect); label: its row in the profiler
    renderer::frame::view_desc_t view(const stage_t& stage, const orbit_t& orbit, f32 aspect, const char* label);

    // world subjects: the type's entries in asset_editors
    bool spawn_mesh(world_t& world, ecs::entity_t root, asset_handle_t asset);
    bool spawn_material(world_t& world, ecs::entity_t root, asset_handle_t asset);
    bool spawn_prefab(world_t& world, ecs::entity_t root, asset_handle_t asset);

    // the inspector's live preview under an asset with a world subject: drag orbits, the wheel zooms, a double click
    // resets; drawn and rendered only while shown
    void draw_live(const std::string& vfs);
    // once a frame after the UI: the live preview's view, its subject dropped when it was not drawn
    void update_live(const editor_context_t& ctx);
} // namespace tau::editor::preview
