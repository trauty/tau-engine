#pragma once

// GPU records for C++ and Slang
// Slang: included only by tau_gpu.slang (a second include = distinct types)
// scalar layout: equal sizes on both sides pin the offsets
// row-major, shaders write mul(M, v)
// arrays sized by the shared defines

#include "tau/rhi/shader_shared.h"

#ifdef __cplusplus
    #include "tau/math.h"

    #include <cstdint>

namespace tau::gpu
{
    using uint = u32;
    using float2 = vec2;
    struct uint2
    {
        u32 x = 0;
        u32 y = 0;
    };
    using float3 = vec3;
    using float4 = vec4;
    struct int3
    {
        int32_t x = 0;
        int32_t y = 0;
        int32_t z = 0;
    };
    struct uint3
    {
        u32 x = 0;
        u32 y = 0;
        u32 z = 0;
    };
    struct int4
    {
        int32_t x = 0;
        int32_t y = 0;
        int32_t z = 0;
        int32_t w = 0;
    };
    using float3x4 = mat3x4;

    struct alignas(16) float4x4
    {
        vec4 rows[4];

        float4x4() = default;
        float4x4(const mat4& m)
        {
            for (i32 r = 0; r < 4; r++) { rows[r] = {m[0][r], m[1][r], m[2][r], m[3][r]}; }
        }
    };
#endif

    struct PushConstants
    {
        uint64_t object_buffer;
        uint64_t material_buffer;
        uint custom_data;
        uint texture_id;
    };

    struct GlobalData
    {
        float4x4 view;
        float4x4 projection;
        float4x4 view_proj;
        // last frame's view_proj of the same view (this frame's on its first)
        float4x4 prev_view_proj;
        float4 camera_pos;
        // camera relative: world position = camera_pos + mul(inv_view_proj_rel, clip) projected, precision kept
        // far from the world origin
        float4x4 inv_view_proj_rel;

        // the world's scene, 0 when none (trace_root: nothing built; the TLAS or the software top level)
        uint64_t trace_root;
        uint64_t instances;     // Instance per instance slot
        uint64_t mesh_parts;    // MeshPart per part slot
        uint64_t material_rows; // MaterialRow per row
        uint64_t material_heap; // parameter blocks, MaterialRow.data bytes in

        float time;
        uint flags; // TAU_GLOBAL_*
        // subpixel offsets in pixels, zero without TAA
        float2 jitter;
        float2 prev_jitter;
        uint2 render_size;
        float2 inv_render_size;

        // every lit target holds radiance x exposure; frame N shades with N-1's (previous: history rescale)
        float exposure;
        float prev_exposure;
        // the ambient (diffuse and specular) with the GI off: the sky x ambient_scale
        float ambient_scale;
        uint dir_light_flags;         // TAU_DIR_LIGHT_*
        float4 sky_radiance;          // nits: the constant sky, or the scale of the HDRI's normalised cube
        float4 dir_light_direction;   // towards the directional light
        float4 dir_light_illuminance; // colour x lux at normal incidence

        uint ltc_lut; // sampled texture id (TAU_LTC_SIZE)
        // traced reflections below this roughness (0: none), a metal's below the other, fading in over the top
        // refl_fade of the range (traced_weight)
        float refl_rough_max;
        float refl_metal_rough_max;
        float refl_fade;
        uint _pad_refl;
        // the HDRI sky (tau_sky.slang); sampled cube ids, sky_cube 0: the constant sky_radiance
        uint sky_cube;         // its radiance x sky_radiance
        uint sky_specular;     // GGX-prefiltered, roughness mip / (TAU_SKY_SPECULAR_MIPS - 1)
        float sky_texel_angle; // radians across one of sky_cube's level-0 texels (a face centre's)
        float2 sky_rotation;   // cos, sin of its yaw about +Y
        uint64_t sky_sh;       // SkySH

        // the directional light cascades (dir_light_shadows.slang); dir_light_flags & TAU_DIR_LIGHT_MAPS says whether
        // they are used
        uint64_t dir_light_cascades; // DirLightCascades
        uint dir_light_atlas;        // sampled id, depth
        uint dir_light_shadow_res;   // a cascade's side in texels, the atlas is twice that
        float dir_light_cos;         // the directional light's disc: cos and tan of its angular radius
        float dir_light_tan;

        // screen noise (tau_noise.slang)
        uint noise_frame;  // follows the frames, restarts with measure::start
        uint blue_noise;   // sampled id: TAU_BLUE_NOISE_SIZE^2, two independent channels
        uint noise_offset; // the seed's offset in time (measure's noise_seed), the noise only: picks follow the frame

        // the local lights' shadow atlas (light_shadows.slang), read for a light whose shadow_tile is set
        uint light_shadow_atlas;   // sampled id, depth; 0: none
        uint light_shadow_tile;    // a face's side in texels
        uint light_shadow_tiles_x; // faces per atlas row
        float light_shadow_scale;  // a cube face covers tan in [-scale, scale]: 90 degrees + TAU_LIGHT_SHADOW_BORDER
        uint light_shadow_minmax;  // sampled id: (min, max) per TAU_LIGHT_SHADOW_MINMAX_CELL^2 texels; 0: no early-out

        uint64_t gi;          // GiData, 0: no GI this frame
        uint64_t refl_probes; // ReflProbeData, 0: no probe ready this frame
        uint64_t fog;         // FogData, 0: no fog this frame
        // the pixel grid the surfaces' derivatives step over (texture levels, decals, specular AA): render_size, finer
        // where the anti-aliasing accumulates or upscales (aa::lod_extent)
        uint2 lod_size;
        // last frame's camera position relative to this frame's (this frame's on its first)
        float3 prev_camera_rel;
        // metres per pixel at 1 m along the view axis
        float pixel_spread;
        // the view's regions (regions.h, tau_regions.slang): ViewRegion per region id - 1, the R8_UINT region id per
        // pixel (storage, 0: none); set only when it has some. Last frame's region ids (storage, 0: none)
        uint64_t regions;
        uint region_ids;
        uint prev_region_ids;
        // RegionDirLight per region id - 1 (TAU_DIR_LIGHT_REGION_MAPS)
        uint64_t region_dir_lights;
        // RegionGrids per region id - 1, 0: every region reads the view's grids
        uint64_t region_grids;
        uint64_t sways; // Sway per TAU_INSTANCE_SWAYS instance's deform
    };

    // a view region's own world grids around its camera (regions.h region_t::grids); 0: it reads the view's
    struct RegionGrids
    {
        uint64_t lights; // the light grid's cells (LightRefs.grid)
        uint64_t decals; // the decal grid's cells (DecalRefs.grid)
        uint64_t probes; // ReflProbeData over its own grid
        float3 center;   // the cascades' centre: its camera
        uint _pad;
    };

    // a view region's own directional light cascades (dir_light_shadows.h, TAU_DIR_LIGHT_REGION_MAPS)
    struct RegionDirLight
    {
        uint64_t cascades; // DirLightCascades, 0: none (a ray)
        uint atlas;        // sampled id, depth
        uint minmax;       // sampled id (PCSS), 0: none
    };

    // a view region (regions.h): its pixels' G-buffer holds the far side as the view's camera sees it through the
    // links (depth, normals, motion); these carry such a point to the world and back
    struct ViewRegion
    {
        float3x4 to_world; // rows
        float3x4 to_view;  // rows
        // its camera (its globals'): what rebuilds a surface from the visibility buffer
        float4x4 view_proj;
        float4x4 prev_view_proj;
        float4 camera_pos;
        // the id its pixels had in last frame's region image (TAU_REGION_NEW: none)
        uint prev_id;
        // the region it is seen through (0: the view itself), its level (1: seen from the view)
        uint parent;
        uint level;
        uint _pad;
        // its link's surface in the view's camera space as the G-buffer holds it, the camera's side >= 0: where the
        // view's ray enters the region's world
        float4 plane;
        // to_view as it was last frame (its links moved since)
        float3x4 prev_to_view; // rows
    };

    // regions.slang: a surface whose pixels in the parent region (0: the view's own) become the region
    struct RegionLink
    {
        uint parent;
        uint first_slot; // its instances
        uint slot_count;
        uint region;
    };

    // regions.slang: a region's pixels, their rectangle, its classify's dispatch
    struct RegionCount
    {
        uint count;
        uint min_x;
        uint min_y;
        uint max_x;
        uint max_y;
        uint args[3];
    };

    // regions.slang's parameters
    struct RegionParams
    {
        uint64_t links;    // RegionLink
        uint64_t clusters; // the visible clusters
        uint64_t counts;   // RegionCount per region id - 1
        uint64_t regions;  // ViewRegion per region id - 1
        uint vis;          // storage ids
        uint ids;
        uint normal;
        uint link_count;
        // the region ids a reset empties: [first, last]; a region's depth: first (0: the view's own pixels)
        uint first;
        uint last;
        uint region_count;
        uint depth; // sampled id: the scene depth (a region's depth)
    };

    // rebase.slang's parameters: a rebased view's last-frame image carried into this frame's world (rebase.h)
    struct RebaseParams
    {
        float4 turn[3]; // the carry's rotation, rows
        uint image;     // storage id
        uint _pad;
        uint width;
        uint height;
        uint lut[8]; // a region id image's new ids, a byte per id (4 per word)
    };

    // a draw's instances at pc.object_buffer; lines at pc.material_buffer with the width's bits in pc.custom_data,
    // a mesh's part slot in pc.custom_data
    struct OverlayInstance
    {
        float4x4 model;
        float4 color;
    };

    struct OverlayLine
    {
        float4 a;
        float4 b;
        float4 color;
    };

    // one level of a part's chain: a run of its meshlets; level 0 is what rays see
    struct MeshLod
    {
        uint first_meshlet;
        uint meshlet_count;
        uint triangle_count;
        float error; // simplification error in mesh units
    };

    // up to 64 vertices and 124 triangles (mesh_format.h mesh_meshlet_t)
    struct Meshlet
    {
        float3 center; // bounding sphere, part space
        float radius;
        uint cone;            // s8 axis xyz, s8 cutoff
        uint vertex_offset;   // into the part's meshlet vertices
        uint triangle_offset; // bytes into the part's meshlet triangles (/ 3: its first triangle)
        uint counts;          // vertex count | triangle count << 8
    };

    // a mesh part (a submesh or a chunk of one), indexed by part slot; addresses into its mesh's buffer
    struct MeshPart
    {
        uint64_t positions;          // f32 x3 per vertex
        uint64_t normals;            // f32 x3
        uint64_t uvs;                // f32 x2
        uint64_t tangents;           // f32 x4, zero: none
        uint64_t meshlets;           // Meshlet, every level's run in lods
        uint64_t meshlet_vertices;   // u32 part-local vertex
        uint64_t meshlet_triangles;  // u8 x3 per triangle
        uint64_t primitive_meshlets; // u16 per level-0 triangle (BLAS primitive): its meshlet
        uint vertex_count;
        uint lod_count;
        MeshLod lods[TAU_MESH_MAX_LODS];
        float3 aabb_min;
        float _pad0;
        float3 aabb_max;
        float _pad1;
        float2 _pad2;
        float4 bounds; // xyz local centre, w radius
    };

    // a mesh part of an entity, indexed by instance slot (the TLAS's custom index)
    struct Instance
    {
        float3x4 world;      // object -> world, rows
        float3x4 normal;     // inverse transpose of world, rows
        float3x4 prev_world; // last frame's world (motion vectors)
        uint part;           // mesh part slot
        uint material;       // material row
        uint flags;          // TAU_INSTANCE_*
        uint deform;         // DEFORMED: from a vertex to its previous pose; SWAYS: its row in GlobalData.sways
    };

    // a point / spot / area light, indexed by light slot; the directional light is not one
    struct Light
    {
        float3 position;
        float range;
        float3 color;     // colour x intensity (candela for point / spot, face-on candela for area lights)
        uint flags;       // TAU_LIGHT_*
        float3 direction; // spot axis, rect normal (its emitting side), tube axis
        float spot_scale; // spot: saturate(cos * scale + offset)^2; area lights: the emitting area (m^2)
        float spot_offset;
        float radius;      // the emitting sphere (area lights: of the same area): shadow penumbrae
        uint shadow_tile;  // its first atlas tile (a spot's only one), TAU_LIGHT_SHADOW_NONE: no maps
        float shadow_fade; // the share of its visibility its faces test; the rest a ray or the tested lights' ratio
    };

    // an atlas face drawn this frame (light_shadows.slang)
    struct LightFace
    {
        uint light; // the light's slot
        uint face;  // cube face (0 for a spot)
        uint tile;
        uint _pad;
    };

    // light_shadows.slang's draws: geometry_cull's light-face clusters into the atlas
    struct LightShadowDrawParams
    {
        uint64_t clusters;
        uint64_t counters;
        uint64_t buckets;
        uint64_t faces;  // LightFace
        uint64_t lights; // Light per slot
        uint mesh_groups_x;
        uint _pad;
    };

    // light_shadows.slang's TAU_DEBUG_VIEW_LOCAL_SHADOWS: the atlas over the view, a state per tile
    struct LocalShadowViewParams
    {
        uint64_t states; // uint per tile: TAU_LOCAL_TILE_*
        uint color;      // storage id
        uint tiles;      // per row
        uint _pad[2];
    };

    // an area light's extent, beside its Light at the same slot
    struct LightShape
    {
        float3 axis;       // rect: half the width along an edge; tube: half the length
        float half_height; // rect: half the height; tube: its radius
        float volumetric;  // its scattering in fog x this
        uint _pad[3];
    };

    // the local lights and their grid (tau_lighting.slang), centred on the main view: every view reads the same cells
    struct LightRefs
    {
        uint64_t lights; // Light per slot
        uint64_t shapes; // LightShape per slot
        uint64_t grid;   // TAU_LIGHT_GRID_* cells
        float3 center;
        uint count; // slots, 0: no local lights
        uint flags; // TAU_LIGHT_REFS_*
        // the screen's untested shares tested by a ray per pixel, the brightest (shadows.untested_rays)
        uint untested_rays;
        // float per slot: the distance from the light's centre to the nearest geometry; a point / spot light's sphere
        // is capped at 0.9 x it (no sphere overlaps a surface)
        uint64_t clearance;
    };

    // light_grid.slang's cs_light_clearance
    struct LightClearanceParams
    {
        uint64_t lights; // Light per slot
        uint64_t out;    // float per slot
        uint count;
        uint _pad;
    };

    // light_grid.slang's cs_light_grid and cs_light_grid_crowded
    struct LightGridParams
    {
        LightRefs lights;
        uint64_t counters; // TAU_WORLD_GRID_STAT_WORDS uint
        uint64_t crowded;  // a list (tau_lists.slang) of blocks, a group per cell; 0: no more lights than a cell holds
        uint flags;        // TAU_LIGHT_GRID_*
        uint _pad;
    };

    // light_grid.slang's cs_light_tiles
    struct LightTilesParams
    {
        LightRefs lights;
        uint64_t out;    // TAU_LIGHT_TILE_WORDS uint per tile
        uint64_t rays;   // DirectLightParams.ray_tiles; 0: not listed
        uint64_t picked; // cs_light_tiles_pick's tiles, a list (tau_lists.slang)
        uint depth;      // sampled id
        uint normal;     // storage id
        uint flags;      // TAU_LIGHT_TILES_*
        uint _pad;
    };

    // a material asset's row
    struct MaterialRow
    {
        uint flags;          // TAU_MATERIAL_DOMAIN_*
        uint material_class; // index in the project's class list
        uint data;           // the parameter block, bytes into GlobalData.material_heap
        uint _pad;
        // the masked domain's test on rays, from the class's [RayAlpha] fields: alpha_tex's alpha (1 without one) x
        // alpha_scale against alpha_cutoff (the raster tests the class's alpha() against it)
        uint alpha_tex;
        uint alpha_sampler;
        float alpha_scale;
        float alpha_cutoff;
    };

    // a decal (tau_decals.slang): the box maps to [0, 1]^3, xy the image (v down), z out of the surface it sticks to
    struct DecalRecord
    {
        float4 to_decal[3]; // world -> decal space, rows of a 3x4
        float opacity;
        float angle_fade; // cosine between the surface normal and the box's z axis where the decal is gone
        float end_fade;   // opacity x saturate(end_fade x (1 - |2z - 1|)): fades towards the box's ends
        uint flags;       // TAU_DECAL_*
        uint parent_first;
        uint parent_count;
        uint material; // material row of a Decal-class material
        uint _pad;
    };

    // the decals a context blends, sorted by draw order; count 0: none
    struct DecalRefs
    {
        uint64_t decals; // DecalRecord per decal
        uint64_t grid;   // TAU_DECAL_GRID_* cells
        float3 center;   // the grid's cascades' (the main view's camera, a probe capture's point)
        uint count;
    };

    // decal_grid.slang's parameters
    struct DecalGridParams
    {
        DecalRefs decals;
        uint64_t bounds;   // float4 lo, float4 hi per decal: its world box
        uint64_t counters; // TAU_WORLD_GRID_STAT_WORDS uint
    };

    // ray_view.slang's parameters, by address in PushConstants.object_buffer
    struct RayViewParams
    {
        uint color; // storage image the view draws into
        uint view;  // TAU_DEBUG_VIEW_RAY_*
    };

    // path_trace.slang's parameters; storage ids
    struct PathTraceParams
    {
        LightRefs lights;
        DecalRefs decals;
        uint accum;       // radiance sum, the sample count in a
        uint out;         // the mean x exposure: the lit HDR
        uint reset;       // the sum starts over with this sample
        uint trace;       // 0: the cap is reached, only the mean is written
        uint max_samples; // a pixel's own count stops there
        uint seed;        // another seed: an independent image
        uint max_bounces;
        uint mode; // TAU_PT_MODE_*
        // bounces leave light-backed decal emission out (their area lights carry it)
        uint decal_gi;
        uint flags; // TAU_PT_*
        // the 8x8 tiles whose hash lies in [window_start, window_start + window_width) trace (wrapping); width 0: all
        uint window_start;
        uint window_width;
    };

    // a probe cascade (tau_probes.slang)
    struct GiCascade
    {
        int3 origin; // the window's first probe, in probe coordinates
        float spacing;
        uint first_ray; // its last update's place in the ray directions' sequence (probe_ray_dir)
        uint _pad[3];
    };

    // the GI's world side this frame (gi.h), by address in GlobalData.gi
    struct GiData
    {
        GiCascade cascades[TAU_GI_CASCADES];
        int4 prev_origin[TAU_GI_CASCADES]; // last frame's windows: probes outside them start over
        uint64_t probe_state;              // uint per probe, cascade-major (TAU_GI_PROBE_*)
        uint64_t hits;                     // uint4 hit record per ray traced this frame
        uint64_t cache;                    // uint4 per entry, TAU_GI_CACHE_ENTRIES
        uint64_t counters;                 // TAU_GI_COUNTER_WORDS
        uint64_t jobs;                     // uint2 (entry, job word) per shading job
        uint64_t job_bin;                  // bin << 24 | index in the bin, per job
        uint64_t job_order;                // jobs grouped by bin
        // the world data holds radiance x this: a power of two near the main view's exposure (gi.h)
        float world_exposure;
        uint cascade_count; // the cascades updated and read (the finest)
        LightRefs lights;
        DecalRefs decals;
        uint anchor_count;   // anchors
        uint frame;          // frames since the GI started, + 1 in the cache's frame words
        uint bounce_rays;    // per cache shade (gi.bounce_rays), 0: the probes' irradiance at the cell
        uint anchor_regions; // byte i: the view region anchor i's view is (0: the main view's own)
        uint cache_budget;
        uint shadowed_lights; // the shading's lights with a shadow test at most (the brightest)
        uint flags;           // TAU_GI_BOUNCE
        uint rays;            // per probe this frame: the hit records' stride
        uint trace_sets[TAU_GI_TRACE_SETS];
        uint trace_count;
        uint class_bins; // a bit per class whose jobs go to its own kernel (the rest to the plain bin)
        uint decal_gi;   // light-backed decal emission left out (their area lights carry it)
        // the probe atlas (TAU_GI_ATLAS_*): bindless ids
        uint irr_sampled;
        uint irr_storage;
        uint vis_sampled;
        float cache_blend; // this frame's: a boost eases it from 1 back to TAU_GI_CACHE_BLEND
        uint region_count;
        // TAU_GI_REGIONS boxes: lo.w the weight (1 at the change, 0 at its life's end), hi.w the cache frame of
        // the change (asfloat)
        float4 region_lo[TAU_GI_REGIONS];
        float4 region_hi[TAU_GI_REGIONS];
        // the views the cache's cells follow (anchor_count of them): xyz a position, w its distance scale (> 1: finer
        // cells); the cascades follow the main view
        float4 anchors[TAU_GI_ANCHORS];
        uint64_t volumes; // GiVolume per local irradiance volume
        uint volume_count;
        uint volume_traced; // the volume traced this frame (trace set trace_count), ~0u: none
        uint64_t claims;    // uint per entry, this frame's (TAU_GI_CLAIM_*)
        uint64_t requests;  // the entries claimed this frame, one each
        uint64_t bounce;    // RGB9E5 per job: its traced bounce (bounce_rays > 0)
        // the main view's gather rays whose cell was missing or old, traced again next frame: uint4 per gather tile
        // (origin, direction as oct snorm16 x 2, 0: none); this frame's hits: a hit record each, then the directions
        uint64_t wanted;
        uint64_t wanted_hits;
        uint wanted_count;
        uint wanted_age; // frames since shaded that make a cell old
    };

    // a local irradiance volume (gi.h), GiData.volumes
    struct GiVolume
    {
        float4 world_to_grid[3]; // rows; the box is grid [0, dims]
        float4 grid_to_world[3];
        uint3 dims;
        float spacing;  // the largest grid step in metres: bias, visibility range, regions
        uint64_t state; // uint per probe (TAU_GI_PROBE_*)
        // its atlas (TAU_GI_VOLUME_TILES_X tiles across): bindless ids
        uint irr_sampled;
        uint irr_storage;
        uint vis_sampled;
        uint first_ray; // as GiCascade's
        uint _pad[2];
    };

    // gi_probes.slang's trace and update of one traced set: a cascade, or the traced volume
    struct GiProbeSetParams
    {
        float4 grid_to_world[3]; // the volume's
        int3 origin;             // the cascade's window
        float spacing;
        uint3 dims;     // the volume's
        uint cascade;   // ~0u: the volume
        uint64_t state; // the set's first probe
        uint64_t hits;
        uint set;
        uint probes;
        uint rays;      // per probe: the hit records' stride
        uint first_ray; // GiCascade.first_ray
        uint update_interval; // frames between its updates
        float follow;         // this update follows a volume's move at least this much (0..1, as a change region)
        // the atlas, storage ids
        uint irradiance;
        uint visibility;
        float hysteresis;
        float world_exposure;
        uint region_count;
        uint frame;
    };

    // gi_cache.slang's debug views; storage ids
    struct GiViewParams
    {
        uint color;
        uint normal; // the G-buffer's, geometric in zw
        uint depth;  // sampled id
        uint view;   // TAU_DEBUG_VIEW_GI_*
    };

    // gi_gather.slang's cs_gi_gather; storage ids unless noted
    struct GiGatherParams
    {
        uint64_t clusters; // the visibility buffer's clusters: rays leave the drawn level
        uint depth;        // sampled id
        uint normal;       // the G-buffer's, geometric in zw
        uint albedo;       // sampled id; its alpha marks a light-backed decal's glow
        uint motion;       // this pixel's position last frame - this frame's, in uv
        uint vis;          // the visibility buffer
        uint prev_color;   // sampled id: last frame's lit HDR at its exposure, 0: none (a cut, the first frame)
        uint gather;       // RGBA32_UINT, tau_gi_screen.slang GatherTexel
        uint aux;          // R32_UINT: f16 hit distance | TAU_GI_SRC_* << 16 | age << 24
        uint scale;        // a gather texel is a scale^2 pixel block
        // the history, 0: none: last frame's denoised gather and its full-res GI (alpha: frame count)
        uint prev_gather;
        uint prev_gi;
        float n_max;
        float n_dyn;
        float limit;       // a ray's luminance on a fresh texel at most, nits (0: none)
        // the directional occlusion the rays' light is divided by (ScreenAmbientRefs), 0: none
        uint occlusion;
        uint occlusion_guide;
        uint occlusion_scale;
        uint light; // RG32_UINT, tau_gi_screen.slang GiLight
        uint prev_light;
        float light_max;    // frames in its mean at most
        float prior;        // frames the probes' light counts for on a new texel
        float light_weight; // frames its old mean counts for at most: few after a lighting change
    };

    // compat: gi_gather.slang's split gather (cs_gi_gather_rays ... _shade)
    struct GiGatherSplitParams
    {
        GiGatherParams gather;
        uint64_t rays; // the records and the bins
    };

    // gi_upscale.slang's cs_gi_upscale / cs_gi_upscale_fixup; storage ids unless noted
    struct GiUpscaleParams
    {
        uint64_t fixup; // TAU_LIST_HEAD words (indirect args, count), then the listed pixels
        uint gather;    // the denoised gather
        uint aux;
        uint depth;    // sampled id
        uint normal;   // the G-buffer's
        uint material; // the G-buffer's: roughness in r
        uint motion;
        uint prev_depth; // sampled id
        uint prev_normal;
        uint gi_in; // RGBA16F E / pi (pre-exposed at prev_exposure) | frame count; 0: no history
        uint gi_out;
        uint side_in; // R32_UINT spec ratio f16 | obscurance unorm8 | moving share unorm8
        uint side_out;
        uint scale;
        float n_max;
        float n_dyn;
        uint _pad;
    };

    // gi_denoise.slang's cs_gi_denoise, one axis; storage ids at gather resolution
    struct GiDenoiseParams
    {
        uint gather_in;
        uint gather_out;
        uint aux;
        uint axis; // 0: along x, 1: along y
        uint radius;
        uint young_radius; // a texel's without history
        uint scale;
        float settled; // the world width's share for a texel with history (gi.denoise_settled)
        uint light;
        uint _pad;
    };

    // gi_gather.slang's cs_gi_screen_view: the nearest gather texel at each pixel; storage ids
    struct GiScreenViewParams
    {
        uint gather; // TAU_DEBUG_VIEW_GI_GATHER: the raw gather
        uint aux; // TAU_DEBUG_VIEW_GI_GATHER_SOURCE
        uint scale;
        uint color;
        uint normal;
        uint depth; // sampled id
        uint view;
        uint gi; // TAU_DEBUG_VIEW_GI_ONLY: the screen GI (E / pi pre-exposed)
        // the directional occlusion (DirectLightParams), 0: none
        uint occlusion;
        uint occlusion_guide;
        uint occlusion_scale;
        uint _pad;
    };

    // gi_occlusion.slang's passes; storage ids unless noted, at 1 / scale resolution unless noted
    struct GiOcclusionParams
    {
        uint depth;      // sampled id, full res
        uint normal;     // the G-buffer's
        uint motion;     // the G-buffer's
        uint raw;        // RG16F the share of the light left | the open arc
        uint guide;      // R32_UINT guide_pack (depth | geometric normal), 0: sky
        uint prev_guide; // last frame's; 0: no history
        uint hist_in;    // RG16F visibility | frame count; 0: no history
        uint hist_out;   // the visibility the lighting reads, 1: open
        uint prev_color; // sampled id: last frame's lit HDR at its exposure, 0: none (a cut, the first frame)
        uint prev_gi;    // last frame's full-res GI (GiUpscaleParams.gi_out), 0: none
        uint scale;
        uint slices;
        float n_max;
        uint _pad[3];
    };

    // the ambient's light at a screen pixel (tau_screen_ambient.slang); storage ids
    struct ScreenAmbientRefs
    {
        // the screen GI's raw gather (gi_screen.h) as the ambient's light, nearest texel (its view)
        uint gather;
        uint gather_scale;
        uint _pad;
        // the screen GI: RGBA16F E / pi pre-exposed, R32_UINT its side word (GiUpscaleParams); 0 (and no gather):
        // the volumes
        uint gi;
        uint gi_side;
        // the directional occlusion (gi_occlusion.h): RG16F visibility (r), R32_UINT its guide, at 1 / occlusion_scale;
        // 0: none (the reflection probes' occlusion from the side word's obscurance)
        uint occlusion;
        uint occlusion_guide;
        uint occlusion_scale;
    };

    // the reflect_*.slang passes'; storage ids unless noted
    struct ReflectParams
    {
        uint64_t clusters; // the visibility buffer's clusters: rays leave the drawn level
        LightRefs lights;  // the hits' local lights
        DecalRefs decals;  // the hits' decals
        uint depth;        // sampled id
        uint normal;       // the G-buffer's, geometric in zw
        uint material;
        uint motion;
        uint vis;         // the visibility buffer
        uint prev_color;  // sampled id: last frame's lit HDR at its exposure, 0: none (a cut, the first frame)
        uint prev_depth;  // sampled id
        uint prev_normal; // last frame's G-buffer normal
        // RGBA16F at 1 / scale: the ray's radiance (pre-exposed) | TAU_REFL_SRC_* x 2 + moving + 16 x the lobe's
        // roughness (tau_reflect_rays.slang)
        uint ray_a;
        // RGBA16F at 1 / scale: how far its hit came since last frame | hit distance (< 0: no ray, TAU_REFL_MISS_T:
        // the sky)
        uint ray_b;
        // at 1 / scale, 0: no such pass. R32_UINT: the albedo (RGB9E5, pre-exposed) the irradiance cs_reflect_gather
        // finds is x, 0: none to come; RGBA32_UINT: where, the geometric normal there (octahedral, snorm2x16)
        uint gather;
        uint gather_at;
        // R32_UINT, TAU_REFL_GUIDES: where the gather's rays found light far brighter than around, last frame's (0:
        // none) and this frame's
        uint guides_in;
        uint guides_out;
        // RGBA16F: radiance (pre-exposed) | frame count (0: none); last frame's (0: no history) and this frame's
        uint hist_in;
        uint hist_out;
        uint scale; // a ray per scale^2 pixel block
        uint flags; // TAU_REFL_*
        float n_max;          // the history's frame count cap
        float n_still;        // the same while the view stands still and nothing changes in the mirror
        uint shadowed_lights; // a hit's local lights with a shadow test at most (the brightest)
        uint view;            // cs_reflect_view: the debug view
        uint out;             // cs_reflect_view, cs_reflect_spread (the rays it widened, read by the resolve): RGBA16F
        // SSR: the closest-depth pyramid (sampled id, every mip; its first level half the depth's size) and its
        // levels, the surface thickness (x the depth at the hit, + 5 cm)
        uint hiz;
        uint hiz_mips;
        float ssr_thickness;
        // R32_UINT per 8 x 8 pixels: whether hist_out holds something there, whether last frame's does (bits 0, 1);
        // last frame's (0: not known) and this frame's
        uint tiles_in;
        uint tiles_out;
        float changing; // how much the sun and the sky changed lately, 0..1
        uint _pad;
        uint64_t lists; // what cs_reflect_lists found to do (LIST_* in the kernel)
        // SSR's fallback: the ambient's specular light at the ray's pixel
        ScreenAmbientRefs ambient;
    };

    // a ready reflection probe (tau_refl_probes.slang), in blend order: the smallest box first
    struct ReflProbe
    {
        float4 world_to_box[3]; // rows: world to the box's [-1, 1]^3
        float3 capture_pos;
        float fade;         // metres outside the box over which its weight falls to 0
        float3 half_size;   // the box's half extents (m)
        float inv_exposure; // 1 / the exposure its cube holds radiance x
        float3 aabb_lo;     // the box and its fade band, world axes: the grid's test
        uint cube;          // sampled id: RGB9E5, TAU_REFL_PROBE_MIPS levels
        float3 aabb_hi;
        uint _pad;
        uint64_t sh; // float4 per channel (r, g, b): L1 SH of its radiance (raw), the refit's irradiance
        uint64_t _pad1;
    };

    // GlobalData.refl_probes
    struct ReflProbeData
    {
        uint64_t probes; // ReflProbe in blend order
        uint64_t grid;   // TAU_REFL_PROBE_GRID_* cells around center (the light grid's cascades)
        float3 center;
        uint count;
        uint flags; // TAU_REFL_PROBE_*
        float refit_max;
        float rough_max;
        uint _pad;
    };

    // a fog volume (fog_volume_t, tau_fog.slang): the medium inside its shape, [-1, 1]^3 in its local frame
    struct FogVolume
    {
        float4 world_to_local[3]; // rows
        float3 albedo;
        float density;   // extinction per metre inside, before the edge fade and the noise
        float3 emission; // radiance per metre at density (raw)
        float anisotropy;
        float3 aabb_lo; // world bounds
        float edge;     // the fade's share of the shape's radius, 0: a hard edge
        float3 aabb_hi;
        uint shape; // TAU_FOG_SHAPE_*
        float noise_freq;
        float noise_amount;
        uint _pad[2];
    };

    // GlobalData.fog: the medium (the environment's height fog and the volumes) and the froxel grid around the main
    // view (volumetrics.h)
    struct FogData
    {
        float3 albedo;   // the height fog's
        float density;   // the height fog's extinction per metre at and below base_height
        float3 emission; // radiance per metre at density (raw)
        float falloff;   // per metre above base_height
        float base_height;
        float anisotropy;
        uint volume_count;
        uint flags;                 // TAU_FOG_*
        uint64_t volumes;           // FogVolume
        float dir_light_volumetric; // the directional light's scattering x this
        float far;                  // view depth of the grid's last slice boundary
        uint3 dims;                 // the grid's cells (flags & TAU_FOG_GRID)
        float near;
        uint integrated; // sampled ids (3D): (in-scatter x exposure, transmittance) to each slice's far boundary,
                         // 0: none lit (no medium of the grid's in view)
        uint source;     // the isotropic source function x the exposure it was written at (FROXEL_GI_DIV coarser)
        uint gi_sh[3];   // radiance SH x exposure per channel (L0, L1 xyz), FROXEL_GI_DIV coarser
        uint dense_count;
        // uint per light slot: the volumes its range reaches (bit i < 31: volume i, bit 31: the volumes from 31 on); 0
        // without volumes
        uint64_t light_media;
        // the per-pixel lights (flags & TAU_FOG_PIXEL_LIGHTS), sampled ids at 1 / lights_scale resolution: (in-scatter
        // x exposure from the camera to the block's surface, its view depth, 0: the sky) and the in-scatter's mean view
        // depth and spread along the ray (0, 0: none)
        uint lights_inscatter;
        uint lights_depth;
        uint lights_scale;
        // the march's (flags & TAU_FOG_DENSE_MARCH) pixels per texel
        uint dense_scale;
        // FogDenseVolume, dense_count of them (at most TAU_FOG_DENSE_MAX)
        uint64_t dense;
        // uint per light slot: the dense volumes its range reaches (bit i: dense volume i); 0 without dense volumes
        uint64_t light_dense;
        // the march (flags & TAU_FOG_DENSE_MARCH), sampled ids at 1 / dense_scale resolution: (the dense volumes'
        // in-scatter x exposure less the grid's in-scatter they hide, their transmittance) from the camera to the
        // block's surface, and (the block's view depth (0: the sky), the dense extinction's mean view depth and spread
        // along the ray (0, 0: none), its region with view regions (0: the view's own))
        uint dense_scatter;
        uint dense_depth;
        // with view regions (an R8_UINT storage id at the per-pixel lights' resolution, 0: none): each texel's region,
        // its block's nearest pixel's (fog_apply takes a pixel's own region's texels only; the march's beside its
        // guide in dense_depth's alpha)
        uint lights_region;
        // last frame's virtual grid's source (sampled id, 3D, the source's dims; alpha the region whose world each cell
        // was lit in then), for the GI's world passes serving a far side (GiData.anchor_regions); 0: none
        uint region_source;
        // the local lights as the GI's rays through the fog off the grid find them (tau_lighting's fog_source)
        LightRefs lights;
    };

    // a dense fog volume (fog_volume_t, mode DENSE; tau_fog.slang, fog_dense.slang): the density baked into a texture
    // over its box, [-1, 1]^3 in its local frame (voxel centres at (i + 0.5) / dims); the light reaching into it
    // through it in grids of its own
    struct FogDenseVolume
    {
        float4 world_to_local[3]; // rows
        float3 albedo;
        float density;   // extinction per metre where the texture holds 1
        float3 emission; // radiance per metre at density (raw)
        float anisotropy;
        float3 aabb_lo;   // world bounds
        uint density_tex; // sampled id (3D): the share of density at the voxel centres
        float3 aabb_hi;
        uint bricks; // sampled id (3D): the largest share among each brick's voxels and their neighbours
        uint3 dims;  // voxels
        // sampled id (3D): each texel's transmittance towards the directional light through this volume, 0: none
        uint dir_light_t;
        // the local lights with a grid of their own (~0u: none) and its sampled id: each texel's mean extinction along
        // the segment towards the light inside this volume (smooth up to a light inside it)
        uint light_slots[TAU_FOG_DENSE_LIGHT_GRIDS];
        uint light_t[TAU_FOG_DENSE_LIGHT_GRIDS];
        float voxel; // the voxels' largest edge in metres
        uint _pad[3];
    };

    // fog_sim.slang: what gives fog to the simulated volumes or takes it away (fog_source_t)
    struct FogSource
    {
        float4 world_to_local[3]; // rows: [-1, 1]^3
        float rate;               // shares of a full cell per second, < 0: takes them
        float inv_edge;
        uint shape; // TAU_FOG_SHAPE_*
        uint _pad;
    };

    // fog_sim.slang, a simulated fog volume's step; storage ids unless noted
    struct FogSimParams
    {
        float4 local_to_world[3]; // rows: [-1, 1]^3 to world
        float4 axes[3];           // the box's, unit, in the world
        float3 cell;              // metres
        float dt;
        uint3 dims;        // cells
        uint first;        // walls: the first layer along z; pressure: the colour
        uint count;        // walls: layers
        uint axis;         // move
        uint last;         // move: the step's last axis (sources, fading)
        float weight;      // m/s^2 of a full cell in air
        float damp;        // the share of its speed left after a step
        float keep;        // the share of the fog left after a step
        uint source_count; // FogSource
        uint field_count;  // ForceField
        uint64_t sources;
        uint64_t fields;
        uint density_in;
        uint density_out;
        uint velocity_in; // sampled id
        uint velocity;
        uint velocity_out;
        uint pressure;
        uint divergence;
        uint walls;
        float drag; // how much of the force fields' air it takes on per metre that passes it
        uint _pad[3];
    };

    // fog_dense.slang: the bake (density, bricks) and the light's transmittance grids
    struct FogDenseBakeParams
    {
        float4 local_to_world[3]; // rows: [-1, 1]^3 to world
        float3 wind_offset;       // the noise's offset in metres: wind x time
        float frequency;          // cycles per metre, 0: no noise
        float3 detail_offset;     // the fine noise's
        float amount;
        uint3 dims; // voxels
        uint shape; // TAU_FOG_SHAPE_*
        float edge;
        float coverage;
        float detail;
        float height_gradient;
        uint octaves;
        uint out;         // storage id
        uint density;     // sampled id: the density (bricks), the simulation's (a simulated volume's bake)
        uint volume;      // grids: the volume's index in FogData.dense
        float3 light_pos; // grids: the local light's position
        uint light;       // grids: ~0u the directional light, else the local light's slot
        uint3 out_dims;
        float light_radius; // grids: the local light's emitting sphere (the segments end on it)
        uint3 cells;        // a simulated volume's bake: the simulation's cells and (sampled id) its walls
        uint walls;
    };

    // fog_dense.slang's march; storage ids unless noted
    struct FogDenseParams
    {
        LightRefs lights;
        uint depth;         // sampled id: the scene depth
        uint hist_in;       // sampled id of last frame's FogData.dense_scatter, 0: none
        uint hist_depth_in; // sampled id of last frame's FogData.dense_depth (with hist_in)
        uint out;           // this frame's FogData.dense_scatter
        uint depth_out;     // this frame's FogData.dense_depth
        uint scale;         // pixels per texel along each axis
        uint steps;         // per ray at most
        float blend;        // into the history (rescaled to this frame's exposure): 1 replaces
        uint2 size;         // texels
        uint flags;         // TAU_FROXEL_*: what scatters
        uint raw;           // the march's texels before the history
        uint raw_depth;
        uint light; // sampled id (3D): the local lights and the GI in the view's own world (cs_froxel_dense)
        float light_far; // the view depth its slices end at
        uint _pad[3];
    };

    // froxels.slang; storage ids unless noted
    struct FroxelParams
    {
        LightRefs lights;
        uint hist_in;    // sampled id of last frame's lit froxels, 0: none
        uint hist_out;   // this frame's lit froxels: (in-scatter x exposure, extinction)
        uint integrated; // FogData.integrated's storage view
        uint sh_out[3];
        uint source_out;
        float blend; // into the history (rescaled to this frame's exposure): 1 replaces
        uint flags;  // TAU_FROXEL_*
        uint depth;  // sampled id of the view's depth (the GI pass), 0: none
        // cs_froxel_dense: the view depth its slices end at, this frame's and last frame's
        float dense_far;
        float dense_far_prev;
        uint _pad[2];
    };

    // fog_lights.slang
    struct FogLightsParams
    {
        uint64_t lights;    // Light per slot
        uint64_t shapes;    // LightShape per slot
        uint64_t list;      // uint: the slots of the lights it takes
        uint count;         // listed
        uint depth;         // sampled id: the scene depth
        uint hist_in;       // sampled id of last frame's FogData.lights_inscatter, 0: none
        uint hist_depth_in; // sampled id of last frame's FogData.lights_depth (with hist_in)
        uint out;           // storage id: this frame's
        uint depth_out;     // storage id: FogData.lights_depth
        uint scale;         // pixels per texel along each axis
        uint samples;       // per light and texel
        float blend;        // into the history (rescaled to this frame's exposure): 1 replaces
        uint2 size;         // texels
        uint region_out;    // storage id: FogData.lights_region (the regions kernel)
        uint raw;           // storage ids: the texels before the history
        uint raw_depth;
    };

    // froxels.slang's virtual grid (volumetrics.h; storage ids, sampled where noted), at pc.material_buffer of its
    // froxel passes and pc.object_buffer of the column passes
    struct FroxelRegionParams
    {
        uint columns;      // R8_UINT, the grid's x by y: the region whose chain a column follows, 0: none
        uint prev_columns; // last frame's (0: none)
        uint raw;          // the columns before the dilation
        uint main_lit;     // the main grid's lit froxels: a froxel before its column's first surface copies them
        uint main_sh[3];   // the main grid's GI SH, alike
        uint sh[3];        // sampled: the virtual grid's GI SH (the light pass)
        uint _pad[2];
    };

    // fog_apply.slang
    struct FogApplyParams
    {
        uint in_color;  // storage id: the lit HDR
        uint out_color; // storage id
        uint depth;     // sampled id
        uint view;      // 0: the fogged image, else the debug view's
    };

    // tau_post.slang: what an effect reads, at PushConstants.object_buffer
    struct PostEffectInput
    {
        uint input; // sampled id: the stage's image so far
        uint depth; // sampled id: the scene's depth
        uint2 size;
        uint motion; // sampled id: the G-buffer's motion (last frame's uv = uv + motion), none without
        uint _pad;
        // the depth's and motion's: the render size, smaller than size where the anti-aliasing upscaled
        uint2 scene_size;
    };

    // final_pass.slang: the HDR graded, tonemapped and encoded into the display image
    struct FinalPassParams
    {
        float3x4 white_balance; // linear sRGB adaptation, rows (w unused)
        float4 lift;            // xyz, on the encoded signal
        float4 inv_gamma;       // xyz: 1 / gamma
        float4 gain;            // xyz
        uint hdr;               // sampled id: the lit HDR, pre-exposed
        uint display;           // storage id: RGB10A2, sRGB-encoded
        uint flags;             // TAU_FINAL_*
        uint tonemap;           // TAU_TONEMAP_*
        float contrast;
        float saturation;
        float vignette;
        float vignette_radius;
        uint lut[2];         // sampled 3D ids: the crossfaded LUTs (profile_blend::lut_mix_t)
        float lut_amount[2]; // 0: unused
        float lut_size[2];   // texels per side
        uint bloom;          // sampled id (bloom.h)
        float bloom_strength;
        float2 bloom_scale; // its uv per pixel
        float2 bloom_max;   // the uv of its last texel in use
    };

    // final_pass.slang's output pass: the display image into the final output
    struct OutputPassParams
    {
        uint display; // sampled id
        uint flags;   // TAU_OUTPUT_*
        float grain;
        uint _pad;
    };

    // smaa.slang / smaa_t2x.slang (render/post/smaa.h); sampled ids unless noted
    struct SmaaParams
    {
        float4 rt_metrics; // 1 / width, 1 / height, width, height
        float4 subsample;  // SMAA's subsample indices: T2x (1, 1, 1, 0) / (2, 2, 2, 0), 1x zero
        uint color;        // the display image (sRGB-encoded RGB10A2)
        uint edges;        // RG8 (the edges pass: storage)
        uint weights;      // RGBA8 (the weights pass: storage)
        uint area;         // AreaTex, RG8
        uint search;       // SearchTex, R8
        uint out;      // storage: RGB10A2, the blended image (T2x: RGBA8 kept for next frame, sqrt(5 |velocity|) in a)
        uint motion;   // the G-buffer's uv offset to last frame
        uint prev;     // T2x: last frame's out; none: nothing to resolve with
        uint resolved; // T2x storage: RGB10A2, out resolved with prev
        uint coverage; // T2x: the HDR with the share particles left uncovered in a; none: none drew
        uint _pad[2];
    };

    // taa.slang
    struct TaaParams
    {
        uint color;      // sampled: this frame's HDR (pre-exposed)
        uint depth;      // sampled: reverse Z
        uint motion;     // sampled: the G-buffer's uv offset to last frame (jitter-free)
        uint prev_depth; // sampled: last frame's depth
        uint history;    // sampled: last frame's out; none: nothing to reproject
        uint out;        // storage: RGBA16F the resolved HDR, the sample count in a (next frame's history)
        uint covered;    // 1: particles drew, color's a is the share they left uncovered
        uint _pad;
    };

    // fsr3/*.slang (render/post/fsr3.h): FSR 3.1's constants (cbFSR3Upscaler's order), SPD's, then every resource of
    // the frame's passes: sampled ids s_, storage ids u_
    struct Fsr3Params
    {
        uint2 render_size;
        uint2 prev_render_size;
        uint2 upscale_size;
        uint2 prev_upscale_size;
        uint2 max_render_size;
        uint2 max_upscale_size;
        float4 device_to_view_depth;
        float2 jitter;
        float2 prev_jitter;
        float2 motion_vector_scale;
        float2 downscale_factor;
        float2 motion_vector_jitter_cancellation;
        float tan_half_fov;
        float jitter_sequence_length;
        float delta_time;
        float view_space_to_meters;
        float frame_index;
        float velocity_factor;
        float reactiveness_scale;
        float shading_change_scale;
        float accumulation_added_per_frame;
        float min_disocclusion_accumulation;
        // the pyramids' single pass downsampler
        uint spd_mips;
        uint spd_work_groups;
        uint2 spd_work_group_offset;
        // tau's inputs: the pre-exposed HDR, reverse Z, the G-buffer's uv offset to last frame (jitter-free); masks:
        // TAU_BINDLESS_NONE reads 0
        uint s_color;
        uint s_depth;
        uint s_motion;
        uint s_reactive;
        uint s_transparency;
        uint u_output; // RGBA16F
        // FSR's own
        uint s_dilated_depth;
        uint u_dilated_depth;
        uint s_dilated_motion;
        uint u_dilated_motion;
        uint u_prev_nearest_depth; // R32_UINT, storage both ways
        uint s_farthest_depth;
        uint u_farthest_depth;
        uint s_farthest_depth_mip1;
        uint u_farthest_depth_mip1;
        uint s_current_luma;
        uint u_current_luma;
        uint s_previous_luma;
        uint s_luma_instability;
        uint u_luma_instability;
        uint u_spd_atomic; // R32_UINT
        uint s_frame_info;
        uint u_frame_info;
        uint s_spd_mips;
        uint u_spd_mip0;
        uint u_spd_mip1;
        uint u_spd_mip2;
        uint u_spd_mip3;
        uint u_spd_mip4;
        uint u_spd_mip5;
        uint s_shading_change;
        uint u_shading_change;
        uint s_dilated_reactive;
        uint u_dilated_reactive;
        uint u_new_locks;
        uint s_accumulation; // last frame's
        uint u_accumulation;
        uint s_luma_history; // last frame's
        uint u_luma_history;
        uint s_history; // last frame's upscaled colour | lock
        uint u_history;
        // cs_fsr3_reactive (AMD's generated reactive mask): the HDR before transparent surfaces drew (s_color the
        // composite), the R8 mask (s_reactive), the tonemapped change from which a pixel is reactive and its value
        uint s_opaque;
        uint u_reactive;
        float reactive_threshold;
        float reactive_value;
        // cs_fsr3_rcas: this frame's upscaled colour | lock, FsrRcasCon's linear sharpness (exp2 of minus the stops)
        uint s_rcas_input;
        float rcas_sharpness;
        uint covered; // 1: particles drew, s_color's a is the share they left uncovered
    };

    // refl_probe.slang; storage ids unless noted
    struct ReflProbeParams
    {
        LightRefs lights; // the hits' local lights
        DecalRefs decals; // the hits' decals
        uint64_t sh;      // the captured probe's SH (float4 x 3)
        float3 capture_pos;
        float exposure; // the capture's: radiance x it into the staging cube
        uint face;      // cs_probe_capture: the first face (z adds)
        uint mip;       // the level written
        uint src;       // downsample: the level read; prefilter: the staging cube's sampled id
        uint dst;       // the level written: staging (float4 array) or the probe's cube (uint array, RGB9E5)
        float blend;    // into what the level holds: 1 replaces
        float rescale;  // the old content x it: the new exposure over the old
        uint samples;
        uint shadowed_lights;
        uint view;   // cs_refl_probe_view: the debug view
        uint out;    // cs_refl_probe_view: RGBA16F
        uint depth;  // cs_refl_probe_view: sampled id
        uint normal; // cs_refl_probe_view: the G-buffer's
        uint material;
        uint _pad;
        ScreenAmbientRefs ambient; // cs_refl_probe_view: the refit's diffuse ambient
    };

    // refl_probe.slang's cs_probe_grid
    struct ReflProbeGridParams
    {
        uint64_t counters; // TAU_WORLD_GRID_STAT_WORDS uint
        uint64_t _pad;
    };

    // blas_input.slang's parameters: one part's level-0 meshlets expanded into a BLAS's u32 index input, in meshlet
    // order
    struct BlasInputParams
    {
        uint64_t part;    // its MeshPart record
        uint64_t indices; // 3 x u32 per level-0 triangle
    };

    // bvh_refit.slang: a deformed part's software BVH (bvh.h), refit after the skin pass
    struct BvhRefitItem
    {
        uint64_t blob;   // its nodes, then its triangles
        uint64_t boxes;  // float4 lo, float4 hi per node
        uint64_t part;   // its MeshPart record (the deformed positions)
        uint64_t depths; // uint per depth: its first node, then the node count
        uint depth_count;
        uint triangles;
        uint triangle_block; // the first triangle's 16-byte block in the blob
        uint _pad;
    };

    struct BvhRefitParams
    {
        uint64_t items; // BvhRefitItem, one per dispatch row
        uint level;     // refit_nodes: the depth counted from the deepest
        uint _pad;
    };

    // skin.slang's parameters for one deformed copy, by address in PushConstants.object_buffer; one thread per vertex
    struct SkinParams
    {
        uint64_t positions; // the mesh's rest pose, f32 x3 per vertex
        uint64_t normals;   // f32 x3
        uint64_t tangents;  // f32 x4, w = 0: none
        uint64_t skin;      // joints u16 x4 + weights unorm16 x4 per vertex, 0: morph targets only
        uint64_t morphs;    // per target: position deltas f32 x3 per vertex, then normal deltas; 0: none
        uint64_t weights;   // f32 per morph target
        uint64_t palette;   // float4 rows x3 per joint: mesh space joint matrices
        uint64_t copy;      // positions, previous positions, normals (f32 x3 each), tangents (f32 x4) at tangents_at
        uint vertex_count;
        uint target_count;
        uint flags;       // TAU_SKIN_*
        uint tangents_at; // bytes into the copy, 16 aligned
    };

    // per instance slot beside Instance, derived on the CPU with the TLAS row
    struct CullRecord
    {
        float3 aabb_min; // world
        uint bucket;     // TAU_CULL_BUCKET_NONE: not in the visibility buffer
        float3 aabb_max;
        uint flags;    // TAU_CULL_*
        float scale;   // largest axis scale of world
        uint meshlets; // the most meshlets of any level
        uint2 _pad;
    };

    // a bucket's range in the visible cluster array
    struct CullBucket
    {
        uint offset;
        uint capacity;
        // TAU_CULL_ORDERED: the bucket's counter in the order status (the buckets with a range), else ~0u
        uint lane;
        uint _pad;
    };

    // geometry_cull.slang's parameters, by address in PushConstants.object_buffer
    struct CullParams
    {
        // the cull camera (frozen culling keeps an old one), and its last frame's for the Hi-Z of phase 0
        float4x4 view_proj;
        float4x4 prev_view_proj;
        float4 frustum[6];
        float4 camera;               // xyz position, w: LOD error allowed per metre of distance at scale 1
        uint64_t cull;               // CullRecord per slot
        uint64_t counters;           // TAU_CC_* words
        uint64_t batches;            // uint4 (instance, lod, first, count) per batch, phase 1's from batch_capacity
        uint64_t occluded_instances; // uint per instance
        uint64_t occluded_clusters;  // uint2 like a visible cluster
        uint64_t clusters;           // uint2 per visible cluster
        uint64_t buckets;            // CullBucket per bucket
        uint64_t lods;               // uint per slot: the level selected last
        uint slot_count;
        uint batch_capacity;
        uint cluster_capacity;
        uint phase;
        uint flags; // TAU_CULL_*
        uint hiz;   // sampled id, every mip
        uint hiz_mips;
        int forced_lod; // < 0: by error
        uint2 _pad0;
        float2 render_size;
        uint max_dispatch;    // compute groups per dimension
        uint max_mesh_groups; // mesh task groups per dimension
        // TAU_CULL_CASCADE: the cascade (GlobalData.dir_light_cascades) and the LOD error allowed in its texels
        uint cascade;
        float lod_texels;
        // TAU_CULL_LIGHT_FACES: slot_count (instance | face << TAU_LIGHT_FACE_SHIFT) pairs, the faces they index and
        // the lights those name
        uint64_t pairs;
        uint64_t faces;  // LightFace
        uint64_t lights; // Light per slot
        // TAU_CULL_ORDERED: the status words of the ordered appends (zero at the frame's start), a region per
        // dispatch at these word offsets (this phase's instances and clusters, phase 1's waiting clusters), a
        // workgroup's counters at ticket x lanes; lanes: the buckets with a range + the waiting clusters' list
        uint64_t order;
        uint order_instances;
        uint order_clusters;
        uint order_waiting;
        uint order_lanes;
    };

    // bloom.slang: one level of the chain from another
    struct BloomParams
    {
        uint2 src_size; // the levels' sizes, without their image's padding
        uint2 dst_size;
        uint src;      // storage id (cs_bloom_first: the HDR's sampled id)
        uint dst;      // storage id
        float coarser; // cs_bloom_up: src's share of the mix
        uint _pad;
    };

    // up to TAU_HIZ_PASS_MIPS Hi-Z levels from the one above them (or the depth), one dispatch
    struct HizParams
    {
        uint src; // from_depth: the depth's sampled id, else a storage id
        uint from_depth;
        uint2 src_size;
        uint count;   // levels written
        uint closest; // 1: the closest depth (max), 0: the farthest (min)
        uint dst[6];  // storage ids, TAU_HIZ_PASS_MIPS used (6 keeps dst_size 8-byte aligned)
        uint2 dst_size[6];
    };

    // thumbnail.slang: one tile of the editor's thumbnail atlas
    struct ThumbnailParams
    {
        uint src;   // sampled id: the view's output, a 2D texture or a cube
        uint depth; // TAU_THUMB_VIEW: the view's depth, alpha where something was drawn; BINDLESS_NONE: opaque
        uint dst;   // the atlas' storage id (8-bit UNORM, written sRGB-encoded)
        uint mode;  // TAU_THUMB_*
        uint2 dst_offset;
        uint2 src_size; // texels; a cube's face
        uint tile;      // texels per side
        float lod;      // textures: the level sampled
        float scale;    // textures: the colour's scale before the encode
        uint tonemap;   // textures: x / (1 + x) after the scale (HDR)
    };

    // vis_prepass.slang's parameters; PushConstants.custom_data = bucket | phase << 8
    struct VisParams
    {
        uint64_t clusters;
        uint64_t counters;
        uint64_t buckets;
        uint mesh_groups_x; // the indirect args' x split
        uint cascade;       // dir_light_shadows.slang: the cascade drawn
        // a region's prepass (regions.h): kept where dot(clip.xyz, world) + clip.w >= 0 and the pixel is the region's
        float4 clip;
        uint region;
        uint region_ids; // storage id, R8_UINT
        uint _pad[2];
    };

    // vis_view.slang: a debug view of the visibility buffer
    struct VisViewParams
    {
        uint64_t clusters;
        uint vis;   // storage id
        uint depth; // sampled id
        uint color; // storage id
        uint view;  // TAU_DEBUG_VIEW_VIS_*
    };

    // vis_resolve.slang's parameters; storage ids of the visibility buffer and the G-buffer
    struct VisResolveParams
    {
        uint64_t clusters;
        uint64_t tiles; // TAU_VIS_TILES_* words
        uint vis;
        uint albedo;
        uint normal;
        uint material;
        uint emissive;
        uint motion;
        uint max_tiles;
        uint list;       // the class list a resolve dispatch runs
        uint plain_list; // = the class count: surfaces without a class
        uint max_dispatch;
        uint depth;     // sampled id (classify: the decal test)
        uint tile_list; // the tile list it reads: list + its set x (plain_list + 1)
        DecalRefs decals;
        // the clusters resolved: [lo, hi) (the view's own, a region's); a region's classify covers its rectangle
        // (RegionCount, 0: the screen) and leaves the empty pixels alone
        uint cluster_lo;
        uint cluster_hi;
        uint64_t region;
        uint sways; // the world has something that sways: the sets for it are there
        uint _pad;
    };

    // vis_view.slang's cs_vis_pick: the surface under a pixel (TAU_VIS_PICK_WORDS); the nearest transparent instance in
    // front of the drawn one wins
    struct VisPickParams
    {
        uint64_t clusters;
        uint vis;
        uint result; // storage id, R32_UINT, TAU_VIS_PICK_WORDS x 1
        uint x;
        uint y;
        uint depth;       // sampled id
        uint transparent; // 1: a ray for the transparent instances (a scene with some and a TLAS)
        // VisPickRegion per region id - 1 (0: no view regions): a pixel there picks the view's own surface
        uint64_t regions;
        // float4 per instance slot (scene::clip_planes): a TAU_INSTANCE_CLIPPED hit on its cut side is passed
        uint64_t planes;
        uint normal; // storage id, the G-buffer's
        uint _pad;
    };

    // a view region's level-1 ancestor: the link surface in the view's own world it shows through
    struct VisPickRegion
    {
        float4 plane; // world, the camera's side >= 0
        uint slot;    // one of the surface's instance slots
        uint _pad[3];
    };

    // direct_light.slang's cs_direct_light; storage ids
    struct DirectLightParams
    {
        uint albedo; // sampled id (decodes sRGB)
        uint normal;
        uint material;
        uint emissive;
        uint depth; // sampled id
        uint out_hdr;
        uint dir_light_vis; // the directional light's filtered visibility (dir_light_shadow_filter.h), x; 0: the
                            // cascades' inline filter
        uint skip_shaded;   // 1: pixels of a shaded class (albedo alpha 0) are cs_direct_shade's
        LightRefs lights;
        // cs_direct_shade: the resolve's tile lists (VisResolveParams) and the visibility buffer
        uint64_t tiles;
        uint64_t clusters;
        uint vis;
        uint max_tiles;
        uint max_dispatch;
        uint list;      // the shaded class
        uint tile_list; // list, + plain_list + 1 for the tiles a decal touches
        ScreenAmbientRefs ambient;
        // the traced reflections (reflections.h): RGBA16F radiance pre-exposed | frame count; 0: none
        uint refl;
        // cs_light_tiles' lights per tile; 0: every light of a pixel's cell
        uint64_t light_tiles;
        // the shadow rays in passes of their own, 0: none. The local lights': the light tiles that may take one, a list
        // (tau_lists.slang), and 64 bits a pixel, bit k the ray to its light cell's light k
        uint64_t ray_tiles;
        uint64_t ray_mask;
        // the directional light's: a list of light tiles, then 3 words for each tile of the screen: whether it is
        // listed, a bit per pixel
        uint64_t dir_rays;
    };

    // transparent.slang's parameters (transparency.h); pc.custom_data: the drawn instance slot
    struct TransparentParams
    {
        LightRefs lights;
        uint fog; // 1: the fog was applied over the image this frame, surfaces take it at their own depth
        uint _pad;
        uint64_t light; // TransparentVertexLight (TransparentEntry.light), 0: none
        uint64_t _pad2;
        // world, kept where dot(xyz, p) + w >= 0: a view region's exit (the view's own: 0, 0, 0, 1)
        float4 clip;
        // the same for the drawn instance: its clip_plane_t (TAU_INSTANCE_CLIPPED), else 0, 0, 0, 1
        float4 object_clip;
    };

    // a meshlet the transparent pass draws
    struct TransparentEntry
    {
        uint meshlet; // of level 0, | TAU_TRANSPARENT_BACK: its back faces
        uint light;   // its vertices' light: TAU_MESHLET_MAX_VERTICES from light x that on; ~0: none
    };

    // the GI at a transparent mesh's vertex, kept across frames (transparent_light.slang)
    struct TransparentVertexLight
    {
        float4 sh[3]; // radiance SH per channel (L0, L1 xyz), raw
    };

    struct TransparentLightEntry
    {
        uint instance;
        uint meshlet; // of level 0
        uint light;   // TransparentEntry.light
        uint fresh;   // 1: nothing kept
    };

    struct TransparentLightParams
    {
        uint64_t entries; // TransparentLightEntry, a workgroup each
        uint64_t light;   // TransparentVertexLight
        float blend;      // into what is kept
        uint _pad;
    };

    // a force field (force_field_t, tau_force_field.slang): how the air moves in its shape, [-1, 1]^3 in its local
    // frame
    struct ForceField
    {
        float4 world_to_local[3]; // rows
        // of the air at a point: rows by the way from the center, w: at the center (the wind, the field's own motion)
        float4 velocity[3];
        float3 center;
        float pull; // towards the center, m/s
        float3 up;
        float whirl;    // about up, m/s
        float core;     // metres: from there to the middle whirl and pull go to 0
        float inv_edge; // 1 / the share of the shape it fades in over
        uint shape;     // TAU_FORCE_SHAPE_*
        // its speed comes and goes by this share, in a noise that travels with its wind: where that starts (world),
        // 1 / the size of its cells
        float gusts;
        float3 gust_from;
        float inv_gust_size;
        float solid; // a body plants are pressed out of: the radius of a sphere around its shape; 0: air alone
        float3 _pad;
    };

    // how a plant bends (tau_sway.slang), world
    struct SwayPose
    {
        float3 root;
        float curve; // radians its stem turns towards dir per metre along up; 0: straight
        float3 up;
        float inv_reach_sq; // 1 / the squared distance from the root to its furthest point
        float3 dir;
        float flutter; // metres its furthest points tremble
        float2 phase;  // of the trembling
        float2 shear;  // the way along dir and along up, per metre of height, that comes closest to the bend: rays
    };

    // a sway_t's, written by sway.slang
    struct Sway
    {
        SwayPose now;
        SwayPose last; // last frame's
        // the spring: how far it leans (radians, along the lean) and how fast
        float3 lean;
        float air; // metres per second around it, smoothed
        float3 speed;
        uint started; // SwayPlant.start it last started over for
    };

    // a sway_t as the CPU describes it, in its instance's object space
    struct SwayPlant
    {
        float3 root; // where its stem starts
        uint instance;
        float3 top;      // from there along the stem to its height
        float reach;     // from the root to its furthest point, in heights
        float bend;      // radians in a wind of 1 m/s
        float frequency; // swings a second, 0: by its height
        float flutter;   // metres in a wind of 1 m/s
        uint start;      // another value: at rest in the air of that moment
    };

    struct SwayParams
    {
        uint64_t plants; // SwayPlant
        uint64_t before; // Sway, last frame's
        uint64_t sways;  // Sway, written
        uint64_t fields; // ForceField
        uint64_t instances;
        uint field_count;
        uint count;
        float dt;
        uint kept; // rows before holds, the others start over
    };

    // cs_sway_rays: an instance of a plant and its row for rays (TAU_INSTANCE_RAYS_ONLY), by address in
    // PushConstants.object_buffer
    struct SwayTwin
    {
        uint instance;
        uint twin;
        uint sway;
        uint _pad;
    };

    struct SwayRayParams
    {
        uint64_t twins; // SwayTwin
        uint64_t sways;
        uint64_t instances;
        uint64_t tlas_rows; // VkAccelerationStructureInstanceKHR per instance slot
        uint count;
        uint _pad;
    };

    // a particle in its ring's slot (render/particles.h), dead at age >= lifetime; what an emitter's steps see
    // position and velocity in the emitter's space: the world's, or the source's for a local one
    struct Particle
    {
        float3 position;
        float age; // seconds
        float3 velocity;
        float lifetime; // below 0: started by another one, its steps of Spawn are still to run
        // of its look's size; starts as the source's scale
        float scale;
        float rotation; // radians
        // the steps' own (Set Number)
        float custom;
        uint seed;
        uint surface; // TAU_PARTICLE_CONTACT_*, only with a step that looks for surfaces
    };

    // a ring of slots as this frame simulates and draws it
    struct ParticleEmitterData
    {
        // its particles' space to the world, now and when they last moved (a local emitter's goes with its source)
        float3x4 to_world;
        float3x4 prev_to_world;
        float3 down; // the world's down in its particles' space
        uint flags;  // TAU_PARTICLE_*
        uint64_t params;
        uint64_t slots;        // Particle
        uint64_t pixel_params; // of its steps of Pixel (TAU_PARTICLE_PIXEL)
        uint pixel;            // their code's place in the draw shader (particles/pixels.h)
        uint field_count;
        uint64_t fields; // ForceField
        float inv_dt;    // 1 / the seconds since they last moved, 0: none passed
        uint start_count;
        uint64_t starts; // ParticleStarted
        // of those that others' particles start (Particle.lifetime < 0: not born yet)
        float lifetime;
        float lifetime_random;
    };

    // an emitter whose particles another one's start
    struct ParticleStarted
    {
        uint emitter;
        uint step; // of the other's Start Others
        uint on;   // TAU_PARTICLE_ON_HIT ..
        uint capacity;
        float burst;   // at a hit or an end
        float rate;    // a second from each living one
        uint64_t head; // uint: how many were started so far, number n in slot n % capacity
        uint hits;     // the first so many of a particle count
        uint _pad;
    };

    // particles born since the last frame, in consecutive slots of a ring (wrapping)
    struct ParticleSpawn
    {
        // the source's frame to the particles' space
        float3x4 to_space;
        float3 velocity; // the source's, in the particles' space
        float scale;
        float3 start; // what they are given on top of their steps' speed
        uint seed;
        uint index; // the first one's, since the ring's start
        uint slot;  // the first one's
        uint capacity;
        // the first one's age at this frame, each later one is age_step younger
        float age;
        float age_step;
        float lifetime;
        float lifetime_random;
        uint _pad;
    };

    // up to TAU_PARTICLE_BLOCK slots of one ring: a workgroup
    struct ParticleGroup
    {
        uint emitter;
        uint first; // the block's first slot
        uint lanes; // TAU_PARTICLE_LANE_BITS
        uint spawn; // ParticleSpawn, TAU_PARTICLE_SPAWN_NONE: they live already
    };

    // tau_particle_sim.slang's; pc.custom_data: a kernel's first group
    struct ParticleParams
    {
        uint64_t emitters; // ParticleEmitterData
        uint64_t groups;   // ParticleGroup
        uint64_t spawns;   // ParticleSpawn
        // cs_particle_look: ParticleSprite and (key, sprite) per slot of a group
        uint64_t sprites;
        uint64_t keys;
        uint64_t counters; // ParticleCounters
        uint64_t surfaces; // ParticleSurface, far to near
        uint surface_count;
        uint piece_bits;                    // of the sort key
        float4 planes[TAU_PARTICLE_PLANES]; // inside >= 0
        float dt;
        float time; // seconds of the world's particles
        uint plane_count;
        uint layered;  // bit k: piece k has a half-resolution layer
        float3 camera; // the update's: the world's main view's
        uint _pad;
    };

    // a glass surface the particles are sorted against (transparency.cpp), several where there are too many
    struct ParticleSurface
    {
        float3 center;  // its sphere, world
        float radius;   // 0: sorted by the distance alone
        float3 normal;  // a flat one's, else 0
        float distance; // from the camera, as the glass is sorted
    };

    // the sprites seen, then what sorts, lights and draws them (indirect)
    struct ParticleCounters
    {
        uint visible;
        uint light_groups[3];
        // the sort's passes after the first
        uint sort_tiles[3];
        uint sort_blocks[3];
        // sprites a range: a piece's in its layer, then its others
        uint pieces[TAU_PARTICLE_RANGES];
        // per range: vertices, instances, first vertex, first instance
        uint draws[4u * TAU_PARTICLE_RANGES];
        // per layer: ~min x, ~min y, max x, max y (pixels), ~min and max distance from the camera (float bits)
        uint layers[TAU_PARTICLE_LAYER_WORDS * TAU_PARTICLE_LAYERS];
        // per layer, as draws: its sprites into its density where the piece has others, the layer over the image
        uint front[4u * TAU_PARTICLE_LAYERS];
        uint over[4u * TAU_PARTICLE_LAYERS];
    };

    // a particle as a view draws it
    struct ParticleSprite
    {
        float3 center;   // world
        uint size;       // halves: width, height (metres)
        uint axis;       // octahedral, 16 bit each (TAU_PARTICLE_STRETCHED, _ORIENTED)
        uint turn;       // halves: rotation, softness (metres)
        uint color;      // rgb9e5
        uint emission;   // rgb9e5, pre exposed
        uint cover;      // halves: opacity, the fog's transmittance in front
        uint texture_id; // sampled id | columns - 1 << 18 | rows - 1 << 25
        uint frame;      // half: the flipbook's | unorm16: age over lifetime
        uint emitter;    // emitter | unorm16: its random number
        // particle_light.slang: a white one's radiance (rgb9e5, pre exposed), its main direction (10:10:10 snorm, the
        // length how much of it comes from there) | TAU_PARTICLE_BILLBOARD.. << 30, the fog's in-scatter in front
        uint light;
        uint light_dir;
        uint fog;
        uint _pad;
    };

    // particle_light.slang's
    struct ParticleLightParams
    {
        uint64_t sprites;
        uint64_t order; // (key, sprite) sorted
        uint64_t counters;
        uint64_t emitters;
        LightRefs lights;
        uint fog; // 1: the fog was applied over the image this frame
        uint piece_bits;
        uint layered; // ParticleParams'
        uint _pad;
        // the layers' density (sampled ids), a tile of front_size texels each beside the other
        uint front[2];
        uint2 front_size;
    };

    // particle_sort.slang's
    struct SortParams
    {
        uint64_t src; // uint2 (key, value)
        uint64_t dst;
        uint64_t counts; // digit major, a count per tile
        uint64_t sums;   // per TAU_SORT_SCAN counts
        uint64_t live;   // uint: the elements there are, 0: count of them
        uint count;
        uint shift;
        uint skip; // elements with this key are left out
        uint _pad;
    };

    // tau_particle_draw.slang's
    struct ParticleDrawParams
    {
        uint64_t sprites;
        uint64_t order;
        uint64_t emitters;
        uint64_t counters;
        uint depth;      // sampled id: at the target's resolution
        uint steady;     // 1: without the jitter, as nothing takes it back out where they cover (SMAA T2X)
        uint half_depth; // sampled id: the layers'
        float time;      // ParticleParams'
        float4 clip;     // world, kept where dot(xyz, p) + w >= 0: a view region's exit (the view's own: 0, 0, 0, 1)
        uint layers[TAU_PARTICLE_LAYERS]; // sampled ids
        uint64_t groups;                  // ParticleGroup, as the sprites were made
        uint64_t _pad;
    };

    // vis_view.slang's cs_gbuffer_view; storage ids
    struct GbufferViewParams
    {
        uint albedo;
        uint normal;
        uint material;
        uint emissive;
        uint motion;
        uint color;
        uint view;        // TAU_DEBUG_VIEW_GBUFFER_*, the GI's and directional light's history checks
        uint depth;       // sampled id
        uint prev_depth;  // sampled id
        uint prev_normal; // storage id
        uint history_valid;
        uint _pad;
        DecalRefs decals; // TAU_DEBUG_VIEW_VIS_DECALS
        LightRefs lights; // TAU_DEBUG_VIEW_LIGHT_GRID
        // TAU_DEBUG_VIEW_DIR_LIGHT_VISIBILITY: the visibility buffer (its rays leave the drawn level), clusters 0: none
        uint64_t clusters;
        uint vis;
        uint _pad1;
    };

    // outline.slang's parameters
    struct OutlineParams
    {
        uint64_t entries;      // uint2 (instance slot, level-0 meshlet | 1 << 31 for the highlight) per mask workgroup
        uint64_t clusters;     // the visibility buffer's clusters
        float4 selected_color; // linear
        float4 highlight_color;
        uint vis;  // storage id
        uint mask; // storage id
        uint entry_count;
        uint groups_x;
        float2 scale; // output pixel -> render pixel
        float2 render_size;
        float hidden_alpha;
        uint depth;      // sampled id: a mask fragment in front of it is visible
        uint64_t planes; // float4 per instance slot (scene::clip_planes): a TAU_INSTANCE_CLIPPED one's kept side
    };

    // one directional light cascade as fitted (dir_light_shadows.slang cs_dir_light_fit)
    struct DirLightCascade
    {
        float4x4 view_proj; // world -> cascade clip: xy in [-1, 1] (its atlas quadrant), z in [0, 1] from the
                            // directional light
        float4 info;        // x texel size (m), y depth range (m)
        float4 rect;        // cascade uv (min, max) whose casters were drawn: lookups outside it read as outside
        float4 direction;   // towards the light as fitted: a slowly turning light refits it once it matters
    };

    // the fit's output and its state across frames, in a renderer-owned buffer
    struct DirLightCascades
    {
        DirLightCascade cascades[TAU_DIR_LIGHT_CASCADES];
        // per cascade non-zero when it renders this frame: the conditional-rendering predicate of its quadrant's clear
        uint renders[TAU_DIR_LIGHT_CASCADES];
        uint fitted;     // 0: the cascades hold nothing yet
        uint stale_mask; // cascades whose casters changed since they last rendered
        uint _pad[2];
    };

    // dir_light_shadows.slang's cs_dir_light_fit
    struct DirLightFitParams
    {
        float4x4 inv_view; // the main camera's
        float4 bounds_min; // every instance's world box
        float4 bounds_max;
        float4 direction; // towards the light
        float tan_x;      // the half angles' tangents
        float tan_y;
        float near_z; // reverse infinite projection: view depth = near_z / depth
        float max_dist;
        uint64_t range;    // the depth reduce's (min, max) depth bits
        uint64_t cascades; // DirLightCascades
        uint res;
        uint frame;
        uint flags;         // TAU_DIR_LIGHT_FIT_*
        float split_lambda; // 0 uniform, 1 logarithmic
        uint64_t boxes;     // float4 lo, hi pairs: what casters changed since the last fit
        uint box_count;
        uint _pad;
    };

    // dir_light_shadows.slang's cs_depth_reduce
    struct DepthReduceParams
    {
        uint64_t out; // uint2 (min, max) depth bits, (~0, 0) before
        uint2 size;
        uint depth;      // sampled id
        uint region_ids; // storage id, R8_UINT: only pixels of region count; 0: every pixel
        uint region;
        uint _pad[3];
    };

    // shadow_minmax.slang's cs_shadow_minmax: a depth atlas's (min, max) cells, one group per TAU_SHADOW_MINMAX_TILE^2
    // texel block rendered this frame
    struct ShadowMinMaxParams
    {
        uint64_t cascades; // directional light (blocks 0): DirLightCascades.renders[] picks the quadrants
        uint64_t blocks;   // else: the blocks, x | y << 16 in block units
        uint atlas;        // sampled id, depth
        uint atlas_res;
        uint out[4];      // storage ids: out[k] is level first_level + k (TAU_SHADOW_MINMAX_BASE_CELL << level texels)
        uint all;         // directional light: every quadrant (a new pyramid)
        uint first_level; // levels below are reduced, not stored
        uint levels;      // reduced up to here
        uint _pad;
    };

    // exposure.slang, one per view across frames; next and used land in the next frame's GlobalData.exposure and
    // prev_exposure
    struct ExposureState
    {
        float next;   // the next frame shades with it
        float used;   // what this frame's lit targets and histories hold: the next frame's prev_exposure
        float ev100;  // adapted, before the compensation
        float target; // metered, clamped into the auto range; ev100 without a measurement
        uint samples; // in the histogram this frame
        float light;  // the picture's mean, nits (its brightest 1 % clamped); the last one without a measurement
        uint _pad[2];
        uint bins[TAU_EXPOSURE_BINS];
    };

    // exposure.slang
    struct ExposureParams
    {
        uint64_t state; // ExposureState
        uint hdr;       // the lit HDR, pre-exposed: sampled id for the histogram, else storage id
        uint out;       // the rescale's and the luminance view's storage id
        uint flags;     // TAU_EXPOSURE_*
        float fixed;    // not auto: the next frame's exposure
        float start_ev100;
        float compensation; // EV
        float min_ev100;    // the auto range
        float max_ev100;
        float meter_low; // the metered band, fractions of the samples
        float meter_high;
        float speed_bright; // 1/s towards a brighter / darker scene
        float speed_dark;
        float dt;
        uint _pad;
    };

    // sky.slang: an HDRI's derived data
    struct SkyParams
    {
        uint64_t sh;      // SkySH out
        uint source;      // sampled cube id: the HDRI with its box-filtered mips
        uint source_size; // its mip 0's face side
        uint source_mips;
        uint target; // storage id of the written level (a 2D array of the 6 faces)
        uint mip;    // that level
        uint samples;
        float lod_bias; // added to the filtered importance sampling's level
        uint _pad;
    };

    // the cosine-convolved L2 SH of the normalised HDRI, / pi: diffuse = albedo x sum(c[i] Y_i(n)); rgb
    struct SkySH
    { float4 c[9]; };

    // dir_light_shadow_filter.slang; storage ids unless noted
    struct DirLightVisParams
    {
        uint depth;       // sampled id
        uint normal;      // the G-buffer's, geometric in zw
        uint motion;      // this pixel's position last frame - this frame's, in uv
        uint prev_depth;  // sampled id
        uint prev_normal; // last frame's G-buffer normal
        uint raw;         // RG16F: visibility, -1: no light reaches; the length of the ray it still lacks (m), 0: none
        uint hist_in;     // RG16F: visibility, frame count; last frame's
        uint hist_out;
        uint minmax; // sampled id: the atlas's min / max pyramid (TAU_DIR_LIGHT_MINMAX_LEVELS mips)
        uint flags;  // TAU_DIR_LIGHT_VIS_*
        float n_max; // the history's frame count cap
        uint vis;    // the visibility buffer: its rays leave the drawn level (clusters 0: none)
        uint tiles; // R8UI, 8x8 pixels: what the raw values in it are (TILE_* in the kernel)
        uint _pad;
        uint64_t clusters;
        uint64_t lists; // the rays' pixels and the temporal pass's tiles, their indirect groups before them
    };

#define TAU_GPU_STRUCT_SIZES(X)                                                                                        \
    X(PushConstants, 24)                                                                                               \
    X(GlobalData, 672)                                                                                                 \
    X(RegionGrids, 40)                                                                                                 \
    X(RebaseParams, 96)                                                                                                \
    X(Fsr3Params, 352)                                                                                                 \
    X(BvhRefitItem, 48)                                                                                                \
    X(BvhRefitParams, 16)                                                                                              \
    X(ThumbnailParams, 48)                                                                                             \
    X(ParticleStarted, 40)                                                                                             \
    X(OverlayInstance, 80)                                                                                             \
    X(OverlayLine, 48)                                                                                                 \
    X(MeshLod, 16)                                                                                                     \
    X(Meshlet, 32)                                                                                                     \
    X(BlasInputParams, 16)                                                                                             \
    X(MeshPart, 256)                                                                                                   \
    X(Instance, 160)                                                                                                   \
    X(Light, 64)                                                                                                       \
    X(LightShape, 32)                                                                                                  \
    X(LightRefs, 56)                                                                                                   \
    X(LightGridParams, 80)                                                                                             \
    X(LightTilesParams, 96)                                                                                            \
    X(MaterialRow, 32)                                                                                                 \
    X(DecalRecord, 80)                                                                                                 \
    X(DecalRefs, 32)                                                                                                   \
    X(RayViewParams, 8)                                                                                                \
    X(PathTraceParams, 136)                                                                                            \
    X(SkinParams, 80)                                                                                                  \
    X(CullRecord, 48)                                                                                                  \
    X(CullBucket, 16)                                                                                                  \
    X(CullParams, 416)                                                                                                 \
    X(BloomParams, 32)                                                                                                 \
    X(HizParams, 96)                                                                                                   \
    X(VisParams, 64)                                                                                                   \
    X(VisViewParams, 24)                                                                                               \
    X(VisResolveParams, 120)                                                                                           \
    X(VisPickParams, 56)                                                                                               \
    X(VisPickRegion, 32)                                                                                               \
    X(GbufferViewParams, 152)                                                                                          \
    X(ScreenAmbientRefs, 32)                                                                                           \
    X(DirectLightParams, 192)                                                                                          \
    X(TransparentParams, 112)                                                                                          \
    X(TransparentEntry, 8)                                                                                             \
    X(TransparentVertexLight, 48)                                                                                      \
    X(TransparentLightEntry, 16)                                                                                       \
    X(TransparentLightParams, 24)                                                                                      \
    X(OutlineParams, 96)                                                                                               \
    X(DirLightCascade, 112)                                                                                            \
    X(DirLightCascades, 480)                                                                                           \
    X(DirLightFitParams, 176)                                                                                          \
    X(DepthReduceParams, 40)                                                                                           \
    X(ShadowMinMaxParams, 56)                                                                                          \
    X(ExposureState, 1056)                                                                                             \
    X(ExposureParams, 64)                                                                                              \
    X(DirLightVisParams, 72)                                                                                           \
    X(LightFace, 16)                                                                                                   \
    X(LightClearanceParams, 24)                                                                                        \
    X(LightShadowDrawParams, 48)                                                                                       \
    X(LocalShadowViewParams, 24)                                                                                       \
    X(SkyParams, 40)                                                                                                   \
    X(SkySH, 144)                                                                                                      \
    X(GiCascade, 32)                                                                                                   \
    X(GiData, 896)                                                                                                     \
    X(GiVolume, 144)                                                                                                   \
    X(GiProbeSetParams, 144)                                                                                           \
    X(GiViewParams, 16)                                                                                                \
    X(GiGatherParams, 96)                                                                                              \
    X(GiGatherSplitParams, 104)                                                                                        \
    X(GiUpscaleParams, 72)                                                                                             \
    X(GiDenoiseParams, 40)                                                                                             \
    X(GiScreenViewParams, 48)                                                                                          \
    X(GiOcclusionParams, 64)                                                                                           \
    X(ReflectParams, 256)                                                                                              \
    X(ReflProbe, 128)                                                                                                  \
    X(ReflProbeData, 48)                                                                                               \
    X(ReflProbeParams, 200)                                                                                            \
    X(FogVolume, 128)                                                                                                  \
    X(FogData, 216)                                                                                                    \
    X(FogDenseVolume, 176)                                                                                             \
    X(FogSource, 64)                                                                                                   \
    X(FogSimParams, 224)                                                                                               \
    X(FogDenseBakeParams, 176)                                                                                         \
    X(FogDenseParams, 128)                                                                                             \
    X(FroxelParams, 112)                                                                                               \
    X(FogLightsParams, 80)                                                                                             \
    X(FroxelRegionParams, 48)                                                                                          \
    X(FogApplyParams, 16)                                                                                              \
    X(FinalPassParams, 176)                                                                                            \
    X(OutputPassParams, 16)                                                                                            \
    X(PostEffectInput, 32)                                                                                             \
    X(SmaaParams, 80)                                                                                                  \
    X(TaaParams, 32)                                                                                                   \
    X(DecalGridParams, 48)                                                                                             \
    X(ReflProbeGridParams, 16)                                                                                         \
    X(RegionDirLight, 16)                                                                                              \
    X(ViewRegion, 320)                                                                                                 \
    X(RegionLink, 16)                                                                                                  \
    X(RegionCount, 32)                                                                                                 \
    X(RegionParams, 64)                                                                                                \
    X(ForceField, 176)                                                                                                 \
    X(SwayPose, 64)                                                                                                    \
    X(Sway, 160)                                                                                                       \
    X(SwayPlant, 48)                                                                                                   \
    X(SwayParams, 56)                                                                                                  \
    X(SwayTwin, 16)                                                                                                    \
    X(SwayRayParams, 40)                                                                                               \
    X(Particle, 52)                                                                                                    \
    X(ParticleEmitterData, 176)                                                                                        \
    X(ParticleSpawn, 112)                                                                                              \
    X(ParticleGroup, 16)                                                                                               \
    X(ParticleParams, 288)                                                                                             \
    X(ParticleSurface, 32)                                                                                             \
    X(ParticleCounters, 1544)                                                                                          \
    X(ParticleSprite, 64)                                                                                              \
    X(ParticleLightParams, 120)                                                                                        \
    X(SortParams, 56)                                                                                                  \
    X(ParticleDrawParams, 96)

#ifdef __cplusplus
    #define TAU_GPU_SIZE_CHECK(T, n)                                                                                   \
        static_assert(sizeof(T) == n, #T " is not " #n " bytes: C++ padding or a changed record, see gpu_structs.h");
    TAU_GPU_STRUCT_SIZES(TAU_GPU_SIZE_CHECK)
    #undef TAU_GPU_SIZE_CHECK
} // namespace tau::gpu
#endif
