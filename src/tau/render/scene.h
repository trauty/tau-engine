#pragma once

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/math.h"
#include "tau/render/table.h"
#include "tau/render/tlas.h"
#include "tau/render/view_profile.h"
#include "tau/rhi/graph.h"

#include <unordered_map>
#include <vector>

namespace tau
{
    struct world_t;
    struct material_t;
    struct profile_volume_t;
} // namespace tau

// a world's GPU content: instances and lights by slot, the active camera, the profile volumes; filled by the sync
// after the transform update, never by the renderer reading components (constraint 3)
namespace tau::renderer
{
    struct scene_camera_t
    {
        bool valid = false;
        mat4 view;
        mat4 projection;
        mat4 view_proj;
        vec3 position;
        f32 fov_deg = 45.0f;
        f32 near_plane = 0.1f;
        f32 far_plane = 1000.0f;
        view_profile_t profile;
        std::vector<asset_t<material_t>> effects;
    };

    struct scene_volume_t
    {
        data_ref_t<view_profile_t> profile;
        std::vector<asset_t<material_t>> effect_overrides;
        bool is_global = false;
        vec3 extents;
        f32 blend_distance = 0.0f;
        f32 weight = 1.0f;
        i32_t priority = 0;
        vec3 position;
    };

    // the first sun light; Part 6 shades it
    struct scene_sun_t
    {
        bool valid = false;
        vec3 direction; // towards the sun
        vec3 color;     // colour x illuminance (lux)
        bool shadows = true;
    };

    struct render_scene_t
    {
        table::table_t instances; // gpu::Instance, VkAccelerationStructureInstanceKHR (derived at build)
        table::table_t lights;    // gpu::Light, gpu::LightShape
        tlas::tlas_t tlas;
        // what the TLAS rows were derived against: a change re-derives every row
        u64_t tlas_blas_changes = ~0ull;
        u64_t tlas_material_changes = ~0ull;

        // an entity's instances: one per part of its mesh, contiguous
        struct renderer_t
        {
            u64_t guid = 0;
            u32_t first = table::NO_SLOT;
            u32_t count = 0;
            // the component as last synced
            asset_handle_t mesh;
            std::vector<asset_handle_t> materials;
            bool active = true;
            bool casts_shadow = true;
            // per part: the material it resolved to (reloads re-resolve)
            std::vector<asset_handle_t> part_materials;
            // the mesh, or a part's material, was not loaded: tried again each frame
            bool pending = true;
        };
        std::unordered_map<ecs::entity_t, renderer_t> renderers;

        struct light_state_t
        {
            u64_t guid = 0;
            u32_t slot = table::NO_SLOT;
            // what the record was built from
            u64_t built_hash = 0;
        };
        std::unordered_map<ecs::entity_t, light_state_t> light_states;

        // destroyed since the last sync, by guid: a recreated entity (Play / Stop, hot reload) takes its slots back
        std::unordered_map<u64_t, renderer_t> renderer_orphans;
        std::unordered_map<u64_t, light_state_t> light_orphans;
        std::vector<ecs::entity_t> added_renderers;
        std::vector<ecs::entity_t> added_lights;
        std::vector<ecs::entity_t> teleported;

        // slots carrying TAU_INSTANCE_MOVING, with the frames it has left
        std::vector<std::pair<u32_t, u32_t>> moving;

        scene_camera_t camera;
        std::vector<scene_volume_t> volumes;
        scene_sun_t sun;

        // loads since the scene was made: the GI resets on a change (Part 7)
        u32_t loads = 0;
        // the registry the signals are connected to
        ecs::registry_t* registry = nullptr;
        bool rescan = true;
    };

    namespace scene
    {
        // after the transform and camera updates; makes the world's scene on first use
        void sync(world_t& world);
        void destroy(world_t& world);
        // hot reload: the scene leaves the old world and the fresh one takes it over, its entities matched by guid
        render_scene_t* detach(world_t& world);
        void attach(world_t& world, render_scene_t* scene);

        // the entity's next sync sets previous = current: no motion vectors for this jump
        TAU_ENGINE_API void teleport(world_t& world, ecs::entity_t entity);

        // the frame builds the world's tables before its passes
        void build(render_scene_t& scene, graph::graph_t& g);
        TAU_ENGINE_API graph::buffer_h instances(const render_scene_t& scene);
        TAU_ENGINE_API graph::buffer_h lights(const render_scene_t& scene);
        // 0 until built, or without ray queries
        TAU_ENGINE_API VkDeviceAddress tlas_address(const render_scene_t& scene);

        // the entity whose mesh renderer holds an instance slot, and which of its parts; NULL_ENTITY when none does
        struct owner_t
        {
            ecs::entity_t entity = ecs::NULL_ENTITY;
            u64_t guid = 0;
            u32_t part = 0;
        };
        // a scan over the renderers: for clicks, not per frame
        TAU_ENGINE_API owner_t instance_owner(const world_t& world, u32_t slot);

        struct stats_t
        {
            u32_t instances = 0;
            u32_t instance_capacity = 0;
            u32_t entities = 0;
            u32_t pending = 0;
            u32_t lights = 0;
            u32_t moving = 0;
            u64_t tlas_rebuilds = 0;
            u64_t tlas_refits = 0;
        };
        TAU_ENGINE_API stats_t stats(const world_t& world);
    } // namespace scene
} // namespace tau::renderer
