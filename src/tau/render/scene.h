#pragma once

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/math.h"
#include "tau/render/flicker.h"
#include "tau/render/skinning.h"
#include "tau/render/sway.h"
#include "tau/render/table.h"
#include "tau/render/tlas.h"
#include "tau/render/view_profile.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/shader_shared.h"

#include <span>
#include <unordered_map>
#include <vector>

namespace tau
{
    struct world_t;
    struct material_t;
    struct profile_volume_t;
    struct texture_t;
} // namespace tau

namespace tau::renderer { struct view_settings_t; }

// a world's GPU content: instances and lights by slot, the active camera, the profile volumes; filled by the sync
// after the transform update, never by the renderer reading components (constraint 3)
namespace tau::renderer
{
    struct scene_camera_t
    {
        bool valid = false;
        // the camera's pose and lens: the renderer builds its matrices (frame::view_desc_t)
        vec3 position;
        vec3 forward;
        vec3 up;
        f32 fov_deg = 45.0f;
        f32 near_plane = 0.1f;
        view_profile_t profile;
        std::vector<asset_t<material_t>> effects;
        // the camera entity's id + 1 (history: another camera is a cut)
        u64 entity_key = 0;
        // teleported this sync (entity::teleport): carried by carry (the main view rebased), else cut
        bool carried = false;
        bool cut = false;
        mat4 carry;
    };

    struct scene_profile_volume_t
    {
        data_ref_t<view_profile_t> profile;
        std::vector<asset_t<material_t>> effect_overrides;
        bool is_global = false;
        // world to the box's [-1, 1]^3 (rows); metres per box unit along each axis
        vec4 world_to_box[3];
        vec3 half_size;
        f32 blend_distance = 0.0f;
        f32 weight = 1.0f;
        i32 priority = 0;
    };

    // the environment's directional light, else the brightest
    struct scene_dir_light_t
    {
        bool valid = false;
        vec3 direction; // towards the directional light
        vec3 color;     // colour x illuminance (lux)
        bool shadows = true;
        f32 cos_radius = 1.0f; // cos of its angular radius
        f32 volumetric = 1.0f; // its scattering in fog x this
    };

    // the first environment_t, else its defaults
    struct scene_environment_t
    {
        vec3 sky_radiance; // nits: the constant sky, or the scale of the HDRI's normalised cube
        // none: the constant sky
        asset_t<texture_t> sky_texture;
        f32 sky_rotation = 0.0f; // radians about +Y
        // the directional light cascades' reach before the preset's scale
        f32 shadow_distance = 150.0f;
        // the GI's finest probe spacing before the preset's scale
        f32 probe_spacing = 1.0f;
        // the height fog (environment_t's, emission x its colour); density 0: none
        f32 fog_density = 0.0f;
        f32 fog_falloff = 0.2f;
        f32 fog_base_height = 0.0f;
        vec3 fog_albedo = {0.9f, 0.9f, 0.9f};
        f32 fog_anisotropy = 0.5f;
        vec3 fog_emission = {};
        // the froxels' far end before the preset's scale
        f32 fog_distance = 128.0f;
    };

    // an enabled view_link_t with a mesh (regions.h): its instances show the world through the link
    struct scene_view_link_t
    {
        // the entity's guid (else its id with the top bit)
        u64 key = 0;
        // a point seen through the surface's front to where it lies on the far side (rigid); last frame's for the
        // motion (this frame's on its first)
        mat4 through;
        mat4 prev_through;
        // the surface's plane (normal +Z, the side it shows) and its mesh's extent in it, world
        vec3 center;
        vec3 normal;
        vec3 corners[4];
        // its renderer's instance slots
        u32 first_slot = 0;
        u32 slot_count = 0;
    };

    struct render_scene_t
    {
        // gpu::Instance; VkAccelerationStructureInstanceKHR and gpu::CullRecord derived at build
        table::table_t instances;
        // gpu::Light, gpu::LightShape, gpu::Light again at its average (flicker_t: what the GI and the probes keep)
        table::table_t lights;
        // gpu::DecalRecord, bounds (float4 lo, hi): dense in draw order from decal_first, rewritten when one changes
        table::table_t decals;
        u32 decal_first = table::NO_SLOT;
        u32 decal_reserved = 0;
        u32 decal_count = 0;
        // as written last
        std::vector<gpu::DecalRecord> decal_rows;
        std::vector<vec4> decal_bounds;
        // the local irradiance volumes this frame (irradiance_volume_t; the GI's slots follow them by key)
        struct gi_volume_t
        {
            // the entity's guid (else its id with the top bit)
            u64 key = 0;
            // the unit cube to world
            mat4 world;
            u32 dims[3] = {};
        };
        std::vector<gi_volume_t> gi_volumes;
        // the reflection probes this frame (reflection_probe_t; reflection_probes.h keeps their cubes by key)
        struct refl_probe_t
        {
            // the entity's guid (else its id with the top bit)
            u64 key = 0;
            // [-1, 1]^3 to world: the box
            mat4 box_to_world;
            vec3 capture;
            f32 fade = 0.0f;
        };
        std::vector<refl_probe_t> refl_probes;
        // the analytic fog volumes this frame (fog_volume_t), as the shaders read them
        std::vector<gpu::FogVolume> fog_volumes;
        // fog_volume_t, mode SIMULATED (render/fog_sim.h)
        struct fog_simulation_t
        {
            bool on = false;
            f32 cell = 0.25f;
            f32 weight = 0.0f;
            f32 friction = 0.0f;
            f32 drag = 0.0f;
            f32 fade = 0.0f;
            f32 prewarm = 0.0f;
        };
        // the dense and simulated fog volumes this frame (fog_volume_t): volumetrics.h bakes them by key
        struct dense_volume_t
        {
            // the entity's guid (else its id with the top bit)
            u64 key = 0;
            // as the shaders read it, the texture ids left to volumetrics.h
            gpu::FogDenseVolume gpu = {};
            // [-1, 1]^3 to world: the box
            mat4 box_to_world;
            u32 dims[3] = {};
            // the bake's inputs
            u32 shape = 0;
            f32 edge = 0.0f;
            f32 frequency = 0.0f;
            f32 amount = 0.0f;
            f32 coverage = 0.0f;
            f32 detail = 0.0f;
            f32 height_gradient = 0.0f;
            u32 octaves = 1;
            vec3 wind = {};
            f32 evolution = 0.0f;
            fog_simulation_t simulation;
            // what the bake reads but the time: the box, the voxels, the noise's fields
            u64 hash = 0;
        };
        std::vector<dense_volume_t> dense_volumes;
        std::vector<gpu::FogSource> fog_sources;
        // the simulated volumes' clock: the world's time in Play, the editor's in Edit; another run: they start over
        f64 fog_time = 0.0;
        u64 fog_run = 0;
        // the view links this frame, in the component pool's order
        std::vector<scene_view_link_t> view_links;
        tlas::tlas_t tlas;
        // change log cursors of the ray structures and material rows the TLAS rows were derived against
        u64 tlas_blas_cursor = ~0ull;
        u64 tlas_material_cursor = ~0ull;
        // software rays, per instance slot: its world box as the top level sees it
        std::vector<bvh::box_t> trace_boxes;

        // the component as last synced: what the per-frame compare reads, small
        struct renderer_hot_t
        {
            u64 mesh = 0;
            // a hash of the material handles
            u64 materials = 0;
            u32 material_count = 0;
            bool casts_shadow = true;
            bool contributes_gi = true;
            // the mesh, or a part's material, was not loaded: tried again when something finished loading
            bool pending = true;
        };
        // an entity's instances: one per part of its mesh, contiguous
        struct renderer_t
        {
            u64 guid = 0;
            u32 first = table::NO_SLOT;
            u32 count = 0;
            // per part: the material it resolved to (reloads re-resolve)
            std::vector<asset_handle_t> part_materials;

            skinning::copy_t copy;
            // moved while simulating: TAU_INSTANCE_DYNAMIC until simulation stops
            bool dynamic = false;
        };
        // one per mesh renderer, dense; the sync keeps them in the component pool's order and walks both in step
        std::vector<ecs::entity_t> renderer_entities;
        std::vector<renderer_hot_t> renderer_hot;
        std::vector<renderer_t> renderers;
        // by entity index: the position in renderers, NO_SLOT for none
        std::vector<u32> renderer_index;

        // what an instance slot references: the TLAS rows a BLAS or material row change touches
        struct link_t
        {
            u32 part = table::NO_SLOT;
            u32 material = table::NO_SLOT;
            // positions in by_part / by_material
            u32 part_at = 0;
            u32 material_at = 0;
        };
        std::vector<link_t> links;
        // per instance slot: the entity whose renderer holds it (NULL_ENTITY: none); the part is slot - first
        std::vector<ecs::entity_t> slot_owner;
        std::vector<std::vector<u32>> by_part;
        std::vector<std::vector<u32>> by_material;

        struct light_state_t
        {
            u64 guid = 0;
            u32 slot = table::NO_SLOT;
            // what the record was built from
            u64 built_hash = 0;
            // what a flicker_t leaves of it, now and on the average; the level its record shows
            f32 level = 1.0f;
            f32 steady = 1.0f;
            f32 shown = 1.0f;
            // the record's at its brightest
            vec3 color;
        };
        std::unordered_map<ecs::entity_t, light_state_t> light_states;
        // rect/tube lights and emissive decal lights among the slots
        u32 area_lights = 0;
        // emissive decals' area lights, by the decal's guid (its entity | 1 << 63 without one)
        struct decal_light_t
        {
            u32 slot = table::NO_SLOT;
            u64 built_hash = 0;
            bool seen = false;
        };
        std::unordered_map<u64, decal_light_t> decal_lights;

        // destroyed since the last sync, by guid: a recreated entity (Play / Stop, hot reload) takes its slots back
        struct orphan_t
        {
            renderer_t renderer;
            renderer_hot_t hot;
        };
        std::unordered_map<u64, orphan_t> renderer_orphans;
        std::unordered_map<u64, light_state_t> light_orphans;
        std::vector<ecs::entity_t> added_renderers;
        std::vector<ecs::entity_t> added_lights;
        // scene::teleport's since the last sync
        struct teleport_t
        {
            ecs::entity_t entity = ecs::NULL_ENTITY;
            bool carried = false;
            mat4 carry;
        };
        std::vector<teleport_t> teleported;
        std::vector<ecs::entity_t> reskinned;

        // slots carrying TAU_INSTANCE_MOVING, and per slot the frames it has left
        std::vector<u32> moving;
        std::vector<u8> moving_left;
        // the slots drawn by transparency.h (transparent material, shown, a part with meshlets), any order; per slot
        // whether it is listed
        std::vector<u32> transparent;
        std::vector<u8> transparent_at;
        // the slots clip_plane_t clipped at the last sync (TAU_INSTANCE_CLIPPED, the plane in the instances' column
        // 3), sorted; per slot the plane its culling side was derived with (a moved plane redraws the shadow maps)
        std::vector<u32> clipped;
        std::vector<vec4> clip_derived;
        // what bends in the wind (sway_t)
        sway::plants_t sways;
        // what flickers (flicker_t)
        flicker::lamps_t lamps;
        // per instance slot: a key of its material's alpha test at the last derive (0: none); another one redraws the
        // shadow maps around it
        std::vector<u64> cutouts;
        // level-0 meshlets (the most of any level) of the instances in each cull bucket, and their batches
        u32 cull_meshlets[TAU_CULL_BUCKETS] = {};
        u64 cull_batches = 0;
        // every culled instance's world box (the directional light cascades' caster range), when one changed;
        // empty: lo > hi
        vec3 bounds_min = {1e30f, 1e30f, 1e30f};
        vec3 bounds_max = {-1e30f, -1e30f, -1e30f};
        // bumped when a build changes a culling or TLAS row (moved, added, removed, re-materialed) or refits a BLAS
        u64 casters_version = 0;
        // the slots whose culling or TLAS row, or whose alpha test derive changed this frame (may repeat); moved: its
        // box or transform changed, or it was deformed again (else: material, mask, structure)
        struct caster_change_t
        {
            u32 slot = 0;
            bool moved = false;
        };
        std::vector<caster_change_t> caster_changes;
        // the world boxes this derive changed what shadows see in (old and new), for the cached cascades; derives
        // counts them, so a view that missed one knows
        struct caster_box_t
        {
            vec3 lo;
            vec3 hi;
        };
        std::vector<caster_box_t> caster_boxes;
        u64 derives = 0;

        // this frame's world boxes the GI's world data no longer matches (gi.h): what an instance shows to probe rays
        // (came, went, re-materialed, another mesh, a material or mesh edited), decal and local light edits (old and
        // new box), a mover once it settles (size: its own box's largest side, the GI skips small ones; 0 otherwise)
        // light: the box is a light's reach. power: a glowing instance's, its brightest channel (nits) x its largest
        // face (m^2): what it lights changed too, as far as the exposure shows it (gi::emitter_reach)
        struct gi_change_t
        {
            vec3 lo;
            vec3 hi;
            f32 size = 0.0f;
            f32 power = 0.0f;
            bool light = false;
        };
        std::vector<gi_change_t> gi_changes;
        // per instance slot: what probe rays saw of it at the last derive (0: nothing); its mesh or a material was
        // reloaded (the derive takes it as edited)
        std::vector<u64> gi_keys;
        // per instance slot: the power per channel (gi_change_t) the GI was last told of
        std::vector<vec3> gi_power;
        std::vector<u8> gi_reloaded;
        // per instance slot while it moves: its box at the start of the move's last window (a settle region spans
        // that box and where it stopped)
        struct move_anchor_t
        {
            vec3 lo;
            vec3 hi;
            u64 frame = 0;
            bool active = false;
        };
        std::vector<move_anchor_t> move_anchors;
        // syncs since the scene was made
        u64 syncs = 0;

        // this frame's slots for the TLAS rows, reused
        std::vector<u32> derive_slots;
        std::vector<u32> derive_ids;

        scene_camera_t camera;
        std::vector<scene_profile_volume_t> profile_volumes;
        scene_dir_light_t dir_light;
        scene_environment_t environment;

        // process-wide, new when the scene is made and at every load: what per-scene state keys on (an address and
        // a load count could repeat in the next world)
        u64 generation = 0;
        // a load's assets still stream (bounded by LOAD_STREAM_SECONDS): every view's exposure restarts each frame,
        // and once more on the complete content
        bool load_streaming = false;
        bool exposure_restart = false;
        f64 load_time = 0.0;
        // the world simulates: moves make instances dynamic
        bool simulating = false;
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
        // the world's, null before its first sync
        TAU_ENGINE_API render_scene_t* of(const world_t& world);

        // entity::teleport's: the entity and everything under it jumped since the last sync: the next sync sets their
        // renderers' previous transforms to the current (no motion vectors for the jump) and cuts the main view's
        // history when the active camera is among them
        void teleport(world_t& world, ecs::entity_t entity);
        // the same carried by a rigid transform (through a view link: its through): their previous transforms
        // carried along (motion vectors continue), the main view rebased when the active camera is among them
        // (frame::rebase_view)
        void teleport(world_t& world, ecs::entity_t entity, const mat4& carry);

        // the decal sync's area lights this frame (keys as render_scene_t::decal_lights): a slot each, rewritten when
        // its record changes; the others give theirs back
        struct decal_light_desc_t
        {
            u64 key = 0;
            gpu::Light light;
            gpu::LightShape shape;
        };
        void sync_decal_lights(render_scene_t& scene, std::span<const decal_light_desc_t> lights);

        // the culling and TLAS rows of what changed (caster_changes); before build, the light shadows between them
        void derive(render_scene_t& scene, const view_settings_t& set);
        // the world graph: the tables; then, after the plants' step (sway::build), the TLAS
        void build(render_scene_t& scene, graph::graph_t& g);
        void build_trace(render_scene_t& scene, graph::graph_t& g);
        // an instance's row for rays (TAU_INSTANCE_RAYS_ONLY) in the slot twin of the instance table, written like it
        void write_ray_twin(render_scene_t& scene, const table::locked_t<table::table_t>& rows, u32 slot, u32 twin);
        // at_once: a load, no frame in flight names it later
        void drop_ray_twin(render_scene_t& scene, u32 twin, bool at_once);
        // after the world graph executed: the tables and TLAS settle (work that did not run is redone)
        void commit(render_scene_t& scene, const graph::graph_t& world);
        // the tables into the view graph
        void import(render_scene_t& scene, graph::graph_t& view);
        TAU_ENGINE_API graph::buffer_h instances(const render_scene_t& scene);
        TAU_ENGINE_API graph::buffer_h lights(const render_scene_t& scene);
        TAU_ENGINE_API graph::buffer_h light_shapes(const render_scene_t& scene);
        TAU_ENGINE_API graph::buffer_h steady_lights(const render_scene_t& scene);
        // rect / tube and emissive decal lights: the area light shading runs only when some exist
        TAU_ENGINE_API u32 area_lights(const render_scene_t& scene);
        TAU_ENGINE_API u32 light_slots(const render_scene_t& scene);
        TAU_ENGINE_API graph::buffer_h cull_records(const render_scene_t& scene);
        // vec4 per instance slot: a TAU_INSTANCE_CLIPPED instance's world plane (kept where dot(xyz, p) + w >= 0)
        TAU_ENGINE_API graph::buffer_h clip_planes(const render_scene_t& scene);
        // a TAU_INSTANCE_CLIPPED slot's plane as last synced
        TAU_ENGINE_API vec4 clip_plane(const render_scene_t& scene, u32 slot);
        // DecalRecord rows from the scene's decal_first, bounds beside them
        TAU_ENGINE_API graph::buffer_h decal_records(const render_scene_t& scene);
        TAU_ENGINE_API graph::buffer_h decal_bounds(const render_scene_t& scene);
        // the top level the trace functions walk: the TLAS, or the software one without ray queries; 0 until built
        TAU_ENGINE_API VkDeviceAddress trace_root(const render_scene_t& scene);
        // the trace functions have a top level to walk
        TAU_ENGINE_API bool traceable(const render_scene_t& scene);

        // the world's simulated fog volumes (fog_volume_t) start over, as with Play and a load
        TAU_ENGINE_API void restart_fog(world_t& world);

        // the entity whose mesh renderer holds an instance slot, and which of its parts; NULL_ENTITY when none does
        struct owner_t
        {
            ecs::entity_t entity = ecs::NULL_ENTITY;
            u64 guid = 0;
            u32 part = 0;
        };
        // through the per-slot owner array: per frame is fine (hover)
        TAU_ENGINE_API owner_t instance_owner(const world_t& world, u32 slot);
        // the entity's synced renderer
        struct renderer_info_t
        {
            bool found = false;
            bool pending = true;
            u32 first = table::NO_SLOT;
            u32 count = 0;
        };
        TAU_ENGINE_API renderer_info_t renderer_info(const render_scene_t& scene, ecs::entity_t e);

        struct stats_t
        {
            u32 instances = 0;
            u32 instance_capacity = 0;
            u32 entities = 0;
            u32 pending = 0;
            u32 lights = 0;
            u32 decals = 0;
            u32 moving = 0;
            u64 tlas_rebuilds = 0;
            u64 tlas_refits = 0;
        };
        TAU_ENGINE_API stats_t stats(const world_t& world);
        // every renderer resolved (meshes and materials loaded) and every instance's BLAS built, as of the last sync: a
        // view of the world now shows its content complete, shadow rays included; false before the first sync
        TAU_ENGINE_API bool ready(const world_t& world);
    } // namespace scene
} // namespace tau::renderer
