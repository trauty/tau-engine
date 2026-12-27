#pragma once

// definitions the renderer and its shaders both need, stated once
// included from C++ and Slang under the same path, the cooker passes the engine's header root as an include dir
// preprocessor defines, the subset both languages agree on, each side wraps them in its own idiom; TAU_SHARED_CHECK
// rules between them are checked by C++ only
// Slang expands macros only where used, so the X macro lists may carry C++ only text like VkFormat names
// derived values are expressions of the ones they follow from

// a rule the defines must keep (beside the defines it ties): a static_assert in C++, nothing in Slang
#ifdef __cplusplus
    #define TAU_SHARED_CHECK(cond) static_assert(cond, #cond)
#else
    #define TAU_SHARED_CHECK(cond)
#endif
#define TAU_ALIGN_UP(x, a) (((x) + (a) - 1u) / (a) * (a))

// a bindless image id holding nothing: slot 0 of the sampled and storage tables is never handed out, so a zero-filled
// parameter struct means none; sampled slot 0 holds a 1x1 zero image (an unchecked read of none is black)
#define TAU_BINDLESS_NONE 0u

// a kernel's parameters as constants (C++: pipelines::bind with upload_params(p)), at most 1024 bytes; a file's kernels
// with other structs: one each, by another name
#ifndef __cplusplus
#define TAU_PARAMS(T, name) [[vk::binding(1, 1)]] ConstantBuffer<T, ScalarDataLayout> name
#endif

// bindless sampler slots: indices into the global sampler array
// C++ builds the samplers in this order, shaders ask for them by the same number
#define TAU_SAMPLER_LINEAR_REPEAT 0
#define TAU_SAMPLER_LINEAR_CLAMP 1
#define TAU_SAMPLER_NEAREST_REPEAT 2
#define TAU_SAMPLER_NEAREST_CLAMP 3
#define TAU_SAMPLER_COUNT 4

// debug views: one list, three readers (the C++ enum, the editor's dropdown, the runner's --view)
// label, key and the two property columns are only ever expanded by C++; values stay contiguous (the dropdown
// indexes by value), the defines below repeat them for the shaders (C++ checks they agree)
// kind: what the frame draws
//   SHADED  the lit image (the exposure meters it)
//   LIT     the lighting runs (the next frame's screen reuse) and a module draws the view into its own target
//   UNLIT   no lighting: the scene colour cleared and drawn over
// output: HDR goes through exposure, tone mapping, anti-aliasing and effects; RAW shows display colours as written
#define TAU_DEBUG_VIEW_LIST(X)                                                                                         \
    X(OFF, 0, "Shaded", "shaded", SHADED, HDR)                                                                         \
    X(RAY_DISTANCE, 1, "Ray distance", "distance", UNLIT, RAW)                                                         \
    X(RAY_NORMAL, 2, "Ray normal", "normal", UNLIT, RAW)                                                               \
    X(RAY_INSTANCE, 3, "Ray instance", "instance", UNLIT, RAW)                                                         \
    X(RAY_ALBEDO, 4, "Ray albedo", "albedo", UNLIT, RAW)                                                               \
    X(RAY_ROUGHNESS, 5, "Ray roughness", "roughness", UNLIT, RAW)                                                      \
    X(RAY_METALLIC, 6, "Ray metallic", "metallic", UNLIT, RAW)                                                         \
    X(RAY_EMISSION, 7, "Ray emission", "emission", UNLIT, RAW)                                                         \
    X(RAY_SHADING_NORMAL, 8, "Ray shading normal", "shading_normal", UNLIT, RAW)                                       \
    X(VIS_INSTANCE, 9, "Vis instance", "vis_instance", UNLIT, RAW)                                                     \
    X(VIS_MESHLET, 10, "Vis meshlet", "vis_meshlet", UNLIT, RAW)                                                       \
    X(VIS_TRIANGLE, 11, "Vis triangle", "vis_triangle", UNLIT, RAW)                                                    \
    X(VIS_LOD, 12, "Vis LOD", "vis_lod", UNLIT, RAW)                                                                   \
    X(VIS_DEPTH, 13, "Vis depth", "vis_depth", UNLIT, RAW)                                                             \
    X(VIS_PHASE, 14, "Vis phase", "vis_phase", UNLIT, RAW)                                                             \
    X(GBUFFER_ALBEDO, 15, "G-buffer albedo", "gb_albedo", UNLIT, RAW)                                                  \
    X(GBUFFER_NORMAL, 16, "G-buffer normal", "gb_normal", UNLIT, RAW)                                                  \
    X(GBUFFER_GEO_NORMAL, 17, "G-buffer geometric normal", "gb_geo_normal", UNLIT, RAW)                                \
    X(GBUFFER_ROUGHNESS, 18, "G-buffer roughness", "gb_roughness", UNLIT, RAW)                                         \
    X(GBUFFER_METALLIC, 19, "G-buffer metallic", "gb_metallic", UNLIT, RAW)                                            \
    X(GBUFFER_EMISSION, 20, "G-buffer emission", "gb_emission", UNLIT, RAW)                                            \
    X(GBUFFER_MOTION, 21, "G-buffer motion", "gb_motion", UNLIT, RAW)                                                  \
    X(VIS_DECALS, 22, "Vis decals", "vis_decals", UNLIT, RAW)                                                          \
    X(LIGHT_GRID, 23, "Light grid", "light_grid", UNLIT, RAW)                                                          \
    X(SHADOW_CASCADES, 24, "Shadow cascades", "shadow_cascades", UNLIT, RAW)                                           \
    X(DIR_LIGHT_VISIBILITY, 25, "Directional light visibility", "dir_light_visibility", UNLIT, RAW)                    \
    X(DIR_LIGHT_HISTORY, 26, "Directional light history check", "dir_light_history", UNLIT, RAW)                       \
    X(LOCAL_SHADOWS, 27, "Local shadow atlas", "local_shadows", UNLIT, RAW)                                            \
    X(LUMINANCE, 28, "Luminance (EV100)", "luminance", SHADED, RAW)                                                    \
    X(PATH_TRACED, 29, "Path traced", "pt", SHADED, HDR)                                                               \
    X(GI_CACHE_CELLS, 30, "GI cache cells", "gi_cache_cells", UNLIT, RAW)                                              \
    X(GI_CACHE_RADIANCE, 31, "GI cache radiance", "gi_cache_radiance", UNLIT, HDR)                                     \
    X(GI_IRRADIANCE, 32, "GI irradiance", "gi_irradiance", UNLIT, HDR)                                                 \
    X(GI_PROBE_IRRADIANCE, 33, "GI probe irradiance", "gi_probe_irradiance", UNLIT, HDR)                               \
    X(GI_PROBE_VISIBILITY, 34, "GI probe visibility", "gi_probe_visibility", UNLIT, RAW)                               \
    X(GI_VOLUMES, 35, "GI volumes", "gi_volumes", UNLIT, HDR)                                                          \
    X(GI_ONLY, 36, "GI only", "gi_only", LIT, HDR)                                                                     \
    X(GI_GATHER, 37, "GI gather", "gi_gather", LIT, HDR)                                                               \
    X(GI_GATHER_SOURCE, 38, "GI gather source", "gi_gather_source", LIT, RAW)                                          \
    X(GI_OCCLUSION, 39, "GI occlusion", "gi_occlusion", LIT, RAW)                                                      \
    X(GI_HISTORY, 40, "GI history check", "gi_history", UNLIT, RAW)                                                    \
    X(REFLECTIONS, 41, "Reflections", "reflections", LIT, HDR)                                                         \
    X(REFLECTION_SOURCE, 42, "Reflection source", "reflection_source", LIT, RAW)                                       \
    X(REFLECTION_HISTORY, 43, "Reflection history check", "reflection_history", LIT, RAW)                              \
    X(REFLECTION_PROBES, 44, "Reflection probes", "reflection_probes", LIT, HDR)                                       \
    X(FOG_INSCATTER, 45, "Fog in-scatter", "fog_inscatter", LIT, HDR)                                                  \
    X(FOG_TRANSMITTANCE, 46, "Fog transmittance", "fog_transmittance", LIT, RAW)

#define TAU_DEBUG_VIEW_OFF 0u
#define TAU_DEBUG_VIEW_RAY_DISTANCE 1u
#define TAU_DEBUG_VIEW_RAY_NORMAL 2u
#define TAU_DEBUG_VIEW_RAY_INSTANCE 3u
#define TAU_DEBUG_VIEW_RAY_ALBEDO 4u
#define TAU_DEBUG_VIEW_RAY_ROUGHNESS 5u
#define TAU_DEBUG_VIEW_RAY_METALLIC 6u
#define TAU_DEBUG_VIEW_RAY_EMISSION 7u
#define TAU_DEBUG_VIEW_RAY_SHADING_NORMAL 8u
#define TAU_DEBUG_VIEW_VIS_INSTANCE 9u
#define TAU_DEBUG_VIEW_VIS_MESHLET 10u
#define TAU_DEBUG_VIEW_VIS_TRIANGLE 11u
#define TAU_DEBUG_VIEW_VIS_LOD 12u
#define TAU_DEBUG_VIEW_VIS_DEPTH 13u
#define TAU_DEBUG_VIEW_VIS_PHASE 14u
#define TAU_DEBUG_VIEW_GBUFFER_ALBEDO 15u
#define TAU_DEBUG_VIEW_GBUFFER_NORMAL 16u
#define TAU_DEBUG_VIEW_GBUFFER_GEO_NORMAL 17u
#define TAU_DEBUG_VIEW_GBUFFER_ROUGHNESS 18u
#define TAU_DEBUG_VIEW_GBUFFER_METALLIC 19u
#define TAU_DEBUG_VIEW_GBUFFER_EMISSION 20u
#define TAU_DEBUG_VIEW_GBUFFER_MOTION 21u
#define TAU_DEBUG_VIEW_VIS_DECALS 22u
#define TAU_DEBUG_VIEW_LIGHT_GRID 23u
#define TAU_DEBUG_VIEW_SHADOW_CASCADES 24u
#define TAU_DEBUG_VIEW_DIR_LIGHT_VISIBILITY 25u
#define TAU_DEBUG_VIEW_DIR_LIGHT_HISTORY 26u
#define TAU_DEBUG_VIEW_LOCAL_SHADOWS 27u
#define TAU_DEBUG_VIEW_LUMINANCE 28u
#define TAU_DEBUG_VIEW_PATH_TRACED 29u
#define TAU_DEBUG_VIEW_GI_CACHE_CELLS 30u
#define TAU_DEBUG_VIEW_GI_CACHE_RADIANCE 31u
#define TAU_DEBUG_VIEW_GI_IRRADIANCE 32u
#define TAU_DEBUG_VIEW_GI_PROBE_IRRADIANCE 33u
#define TAU_DEBUG_VIEW_GI_PROBE_VISIBILITY 34u
#define TAU_DEBUG_VIEW_GI_VOLUMES 35u
#define TAU_DEBUG_VIEW_GI_ONLY 36u
#define TAU_DEBUG_VIEW_GI_GATHER 37u
#define TAU_DEBUG_VIEW_GI_GATHER_SOURCE 38u
#define TAU_DEBUG_VIEW_GI_OCCLUSION 39u
#define TAU_DEBUG_VIEW_GI_HISTORY 40u
#define TAU_DEBUG_VIEW_REFLECTIONS 41u
#define TAU_DEBUG_VIEW_REFLECTION_SOURCE 42u
#define TAU_DEBUG_VIEW_REFLECTION_HISTORY 43u
#define TAU_DEBUG_VIEW_REFLECTION_PROBES 44u
#define TAU_DEBUG_VIEW_FOG_INSCATTER 45u
#define TAU_DEBUG_VIEW_FOG_TRANSMITTANCE 46u

// meshlets (mesh_format.h): a triangle is named meshlet << TAU_MESHLET_TRIANGLE_BITS | triangle
#define TAU_MESHLET_MAX_VERTICES 64u
#define TAU_MESHLET_MAX_TRIANGLES 124u
#define TAU_MESHLET_TRIANGLE_BITS 7u
// no mesh shaders: a bucket's draw gives each listed cluster a corner per triangle slot (tau_meshlet's slot_corner)
#define TAU_MESHLET_SLOT_VERTICES (3u << TAU_MESHLET_TRIANGLE_BITS)
// a mesh part's levels of detail (MeshPart.lods, mesh_format.h)
#define TAU_MESH_MAX_LODS 8u
// the transparent pass's draw entries (transparency.h): a level-0 meshlet, | this bit for its back faces
#define TAU_TRANSPARENT_BACK 0x80000000u

// MaterialRow.material_class: an index in the project's class list, NONE: not in it (a plain surface); the cull
// buckets, the resolve's tile lists and the GI's job bins follow the cap
#define TAU_MATERIAL_CLASS_MAX 16u
#define TAU_MATERIAL_CLASS_NONE 0xFFFFFFFFu

// geometry culling: a bucket per raster mode (pipelines::raster_mode_e) x (opaque, masked per class, clipped)
#define TAU_CULL_MODES 3u
#define TAU_CULL_KINDS (2u + TAU_MATERIAL_CLASS_MAX)
// TAU_INSTANCE_CLIPPED instances of any material: the clipped kernels, the masked ones by the rays' alpha test
#define TAU_CULL_KIND_CLIPPED (1u + TAU_MATERIAL_CLASS_MAX)
#define TAU_CULL_BUCKETS (TAU_CULL_MODES * TAU_CULL_KINDS)
#define TAU_CULL_BUCKET_NONE 0xFFFFFFFFu
#define TAU_CULL_TWO_SIDED_MODE 2u
// the cull kernels' workgroup: the draw args step takes a lane per bucket, the ordered appends a counter per bucket
// with a range + 1
#define TAU_CULL_GROUP 64u
TAU_SHARED_CHECK(TAU_CULL_BUCKETS + 1u <= TAU_CULL_GROUP);
// CullRecord.flags
#define TAU_CULL_DEFORMED 1u    // rest-pose meshlet bounds do not hold: instance box only
#define TAU_CULL_NON_UNIFORM 2u // no normal cone test
#define TAU_CULL_SWAYS 4u       // meshlet bounds bent with its Sway, no normal cone test
// CullParams.flags
#define TAU_CULL_FRUSTUM 1u
#define TAU_CULL_OCCLUSION 2u // the Hi-Z holds something to test against
#define TAU_CULL_CONES 4u
#define TAU_CULL_LOD_HISTORY 8u // the per-slot levels hold last frame's
#define TAU_CULL_CASCADE                                                                                               \
    16u // a directional light cascade's casters: its rect and texel size from the cascade buffer, one phase
#define TAU_CULL_LIGHT_FACES 32u // light faces' casters: CullParams.pairs instead of the slots, one phase
// the lists keep their input order (the main view's: draw order decides exact depth ties), see CullParams.order
#define TAU_CULL_ORDERED 64u
// the counters only stats read (instances, clusters, triangles, look-back waits); the overflow word always
#define TAU_CULL_STATS 128u
// a cluster batch: up to this many meshlets of one instance, a workgroup each
#define TAU_CULL_BATCH 64u
// a visible cluster: uint2(instance, meshlet | lod << 27 | phase << 30); the meshlet indexes the part's meshlet array
#define TAU_VIS_MESHLET_MASK 0x07FFFFFFu
#define TAU_VIS_LOD_SHIFT 27u
#define TAU_VIS_PHASE_SHIFT 30u
// the cull counters (u32 words), zero at the frame's start
#define TAU_CC_BATCHES 0u // [phase]
#define TAU_CC_OCCLUDED_INSTANCES 2u
#define TAU_CC_OCCLUDED_CLUSTERS 3u
#define TAU_CC_DISPATCH 4u // [TAU_CC_DISPATCH_*] x, y, z
#define TAU_CC_DISPATCH_CLUSTERS_0 0u
#define TAU_CC_DISPATCH_INSTANCES_1 1u
#define TAU_CC_DISPATCH_CLUSTERS_1 2u
#define TAU_CC_DISPATCH_OCCLUDED 3u
#define TAU_CC_STAT_INSTANCES 16u // [phase]
#define TAU_CC_STAT_CLUSTERS 18u  // [phase]
#define TAU_CC_STAT_TRIANGLES 20u // [phase]
#define TAU_CC_STAT_OVERFLOW 22u  // a list was full: something was not drawn
// TAU_CULL_ORDERED's look-back: polls that found the group before not yet counted, the most in one look-back
#define TAU_CC_STAT_WAITS 23u
#define TAU_CC_STAT_WAIT_MAX 24u
#define TAU_CC_VISIBLE 25u // [phase][bucket]
// [phase][bucket] x, y, z; the draw args and the tickets start on 16 bytes
#define TAU_CC_DRAWS TAU_ALIGN_UP(TAU_CC_VISIBLE + 2u * TAU_CULL_BUCKETS, 4u)
// TAU_CULL_ORDERED: the dispatches' workgroup tickets [TAU_CC_SITE_*], phase 1's waiting clusters per bucket (added
// to phase 1's visible count by the last args step)
#define TAU_CC_TICKETS TAU_ALIGN_UP(TAU_CC_DRAWS + 2u * 3u * TAU_CULL_BUCKETS, 4u)
#define TAU_CC_SITE_INSTANCES 0u // [phase]
#define TAU_CC_SITE_CLUSTERS 2u  // [phase]
#define TAU_CC_SITE_WAITING 4u
#define TAU_CC_SITES 5u
#define TAU_CC_WAITING (TAU_CC_TICKETS + TAU_CC_SITES) // [bucket]
// no mesh shaders: [phase][bucket] VkDrawIndirectCommand (vertex count, 1, first vertex, 0)
#define TAU_CC_VERTEX_DRAWS TAU_ALIGN_UP(TAU_CC_WAITING + TAU_CULL_BUCKETS, 4u)
#define TAU_CC_WORDS (TAU_CC_VERTEX_DRAWS + 2u * 4u * TAU_CULL_BUCKETS)

// the resolve's tile lists (u32 words): per list its tile count, its indirect args, then the lists
// a list per class + the classless one, in each set: 1 the tiles a decal touches, 2 those with something that sways
#define TAU_VIS_TILE 8u
#define TAU_VIS_SETS 4u
#define TAU_VIS_LISTS (TAU_VIS_SETS * (TAU_MATERIAL_CLASS_MAX + 1u))
#define TAU_VIS_ARGS_THREADS 128 // at least TAU_VIS_LISTS
#define TAU_VIS_TILES_COUNT 0u                                         // [list]
#define TAU_VIS_TILES_ARGS (TAU_VIS_TILES_COUNT + TAU_VIS_LISTS)       // [list] x, y, z
#define TAU_VIS_TILES_HEADER (TAU_VIS_TILES_ARGS + 3u * TAU_VIS_LISTS) // [list][max_tiles] x | y << 16

// view regions (regions.h): a view's at most, ids 1..MAX in its R8_UINT region image (0: the view's own pixels)
#define TAU_REGIONS_MAX 16u
// ViewRegion.prev_id of a region new this frame: no texel of last frame's region image holds it
#define TAU_REGION_NEW 255u
// links seen through links at most (view_links.max_depth)
#define TAU_REGION_DEPTH_MAX 4u

// world grids (tau_world_grid.slang): camera-centred cascades of DIM^3 cells, cascade c's cells BASE_CELL x 2^c metres;
// a cell is CELL_WORDS u32 words of u16s: the header (count | OVERFLOW | extra << 8), then up to MAX_PER_CELL ids (at
// most 127), the first id in the header's high half
#define TAU_WORLD_GRID_CASCADES 8u
#define TAU_WORLD_GRID_DIM 16u
#define TAU_WORLD_GRID_GROUP 4u       // cells per group axis in a build
#define TAU_WORLD_GRID_CHUNK 4096u    // the decal grid's items per groupshared bit pass
#define TAU_WORLD_GRID_OVERFLOW 0x80u // header: more entries touch the cell than it lists
// a build's stat words: cells touched by more than they list, the most entries touching one cell
#define TAU_WORLD_GRID_STAT_OVERFLOW 0u
#define TAU_WORLD_GRID_STAT_MAX 1u
#define TAU_WORLD_GRID_STAT_WORDS 2u
// decals (tau_decals.slang)
#define TAU_DECAL_GRID_BASE_CELL 1.0f
#define TAU_DECAL_GRID_CELL_WORDS 16u
#define TAU_DECAL_GRID_MAX_PER_CELL 31u
// local lights (light_grid.slang): an overflowing cell lists its most important; area lights listed last, their count
// the header's extra
#define TAU_LIGHT_GRID_BASE_CELL 2.0f
#define TAU_LIGHT_GRID_CELL_WORDS 32u
#define TAU_LIGHT_GRID_MAX_PER_CELL 63u
#define TAU_LIGHT_GRID_MAX_SLOTS 65535u // u16 ids
// DirectLight's light tiles (light_grid.slang cs_light_tiles): per tile of 8x8 pixels the first grid cells its pixels
// lie in (a cell's first word | the view region << 24, ~0: none), then 64 bits for each: the lights of the cell's list
// that may reach one of its pixels
#define TAU_LIGHT_TILE 8u
#define TAU_LIGHT_TILE_CELLS 4u
#define TAU_LIGHT_TILE_WORDS 12u
#define TAU_LIGHT_TILE_REGION_SHIFT 24u
// a cell with no more lights is not worth the test: FEW where the tiles also list the shadow rays, MANY where they
// serve the lights alone (cs_light_tiles_pick)
#define TAU_LIGHT_TILE_FEW 2u
#define TAU_LIGHT_TILE_MANY 12u
// LightTilesParams.flags: leave out lights wholly in shadow (no light has an untested share); the untested shares take
// rays; every light in every tile (the grid's culling is off)
#define TAU_LIGHT_TILES_SHADOWS 1u
#define TAU_LIGHT_TILES_UNTESTED 2u
#define TAU_LIGHT_TILES_ALL 4u
// a list for an indirect dispatch (tau_lists.slang, graph::clear_lists): its head's words
#define TAU_LIST_HEAD 4u
// LightRefs.flags
#define TAU_LIGHT_REFS_AREA 1u // some slot holds an area light: the grid lists them (after the others)
// a shadowed light has an untested share (no atlas faces, or fading) and untested_rays > 0: a hit's shadow budget takes
// lights without faces (a ray each)
#define TAU_LIGHT_REFS_UNTESTED 2u
// LightRefs.untested_rays at most: the screen's brightest untested shares per pixel, a ray each (tau_lighting.slang)
#define TAU_LIGHT_UNTESTED_RAYS_MAX 4u
// LightGridParams.flags
#define TAU_LIGHT_GRID_NO_CULLING 1u // every live light in every cell, up to the cap (checks the culling)
#define TAU_DECAL_TOUCH_MARGIN 0.01f // box sizes: the classification's slack around a decal
// Decal.flags: bits 0-1 the receive groups (static instances take STATIC, TAU_INSTANCE_DYNAMIC ones DYNAMIC)
#define TAU_DECAL_RECEIVE_STATIC 1u
#define TAU_DECAL_RECEIVE_DYNAMIC 2u
#define TAU_DECAL_RECEIVE_ALL 3u
#define TAU_DECAL_ATTACHED 4u // paints only the instance slots [parent_first, parent_first + parent_count)
#define TAU_DECAL_LIGHT 8u    // its emission is also an area light: GI contexts leave the emission out
// beside the receive groups in apply_decals' receive: a GI context (ray hits past the camera's), TAU_DECAL_LIGHT
// emission left out
#define TAU_DECAL_CONTEXT_GI 0x80000000u

// path_trace.slang's estimators (debug.pt.mode); DIFFUSE, INDIRECT and IRRADIANCE are Lambert only, metals black
#define TAU_PT_MODE_FULL 0u
#define TAU_PT_MODE_DIFFUSE 1u
#define TAU_PT_MODE_INDIRECT 2u   // no emission or light at the first event: the light that scattered at least once
#define TAU_PT_MODE_IRRADIANCE 3u // INDIRECT on a white first hit, sky pixels black: E / pi there
// FULL's first event only (a surface's emission, directional light and lights, or a fog collision's), the sky where the
// camera ray misses
#define TAU_PT_MODE_DIRECT 4u
// PathTraceParams.flags
#define TAU_PT_GLASS_SHADOWS 1u // shadow rays through the glass in between (their own kernel; the scene has glass)
#define TAU_PT_FOG_DIR_LIGHT 2u // the directional light scatters in the fog
#define TAU_PT_FOG_LOCAL 4u     // the local lights scatter in the fog

// the GI's world side (gi.h): TAU_GI_CASCADES cascades of TAU_GI_PROBE_DIM^3 probes at cell centres, cascade c's
// spacing the base x 2^c, camera-centred and snapped; a probe with integer world coordinate w lives in slot w mod DIM
// (toroidal: probes keep their data while the camera scrolls)
#define TAU_GI_CASCADES 6u
#define TAU_GI_PROBE_DIM 24
#define TAU_GI_PROBES_PER_CASCADE (1u * TAU_GI_PROBE_DIM * TAU_GI_PROBE_DIM * TAU_GI_PROBE_DIM)
#define TAU_GI_PROBE_MAX_RAYS 64u
#define TAU_GI_PROBE_RAY_DIST 1000.0f
#define TAU_GI_TRACE_GROUP 64u
// cascades traced per frame at most, the traced volume after them (set trace_count); hit records are this frame's
// only: (set index x TAU_GI_PROBES_PER_CASCADE + probe) x rays + ray
#define TAU_GI_TRACE_SETS 2u
// hit record (uint4): x instance | prim >> 24 << 24, y prim & 0xFFFFFF | flags << 24, z half2 barycentrics, w t (-1:
// a miss)
#define TAU_GI_HIT_FRONT_FACE 1u
// a back face of a double-sided material: lit as its other side
#define TAU_GI_HIT_DOUBLE_SIDED 2u
// GiData.probe_state (and a volume's state) per probe, 0: never traced or no valid ray yet. COUNT_MAX: the updates its
// mean stands for; UPDATES: those since it was exposed, to 15; FOLLOWED: something changed since, the count started
// over; DRIFT, SPREAD: how far the last updates' light was off the mean, signed and either way (8 bits each); BURIED
// (inside geometry: more than a quarter of its rays on single-sided back faces, or three quarters on any back face; no
// weight, and no rays until its cascade scrolls it out or a change region holds it)
#define TAU_GI_PROBE_COUNT_MAX 511u
#define TAU_GI_PROBE_UPDATES_SHIFT 9u
#define TAU_GI_PROBE_FOLLOWED 0x2000u
#define TAU_GI_PROBE_DRIFT_SHIFT 14u
#define TAU_GI_PROBE_SPREAD_SHIFT 22u
#define TAU_GI_PROBE_BURIED 0x80000000u
// every ray missed at its last update: traced at every IDLE-th update only
#define TAU_GI_PROBE_SKY 0x40000000u
#define TAU_GI_PROBE_IDLE 8u
// the probes' atlas: a TILE^2 tile per probe, OCT^2 octahedral texels and a 1-texel border mirroring the edges
// (seamless bilinear), ATLAS_PROBES_X tiles across, cascade c from tile row c x ROWS_PER_CASCADE; irradiance E / pi x
// the world exposure (R32_UINT RGB9E5, sampled as E5B9G9R9), visibility RG16F mean distance and its square
#define TAU_GI_PROBE_OCT 8u
#define TAU_GI_PROBE_TILE (TAU_GI_PROBE_OCT + 2u)
#define TAU_GI_ATLAS_PROBES_X 256u
#define TAU_GI_ATLAS_ROWS_PER_CASCADE ((TAU_GI_PROBES_PER_CASCADE + TAU_GI_ATLAS_PROBES_X - 1u) / TAU_GI_ATLAS_PROBES_X)
#define TAU_GI_ATLAS_WIDTH (TAU_GI_ATLAS_PROBES_X * TAU_GI_PROBE_TILE)
#define TAU_GI_ATLAS_HEIGHT (TAU_GI_CASCADES * TAU_GI_ATLAS_ROWS_PER_CASCADE * TAU_GI_PROBE_TILE)
// the probe update: a thread per octahedral texel, each reading one ray's record
TAU_SHARED_CHECK(TAU_GI_PROBE_MAX_RAYS <= TAU_GI_PROBE_OCT * TAU_GI_PROBE_OCT);
// visibility distances clamp to this many spacings
#define TAU_GI_PROBE_VIS_MAX_SPACINGS 4.0f
// per cascade-0 update (every other frame): cascades updated less often blend more per update; a boost eases
// GiData's from 0.5 back to this. FOLLOW: at most this near something that moves or changes
#define TAU_GI_PROBE_HYSTERESIS 0.99f
#define TAU_GI_PROBE_FOLLOW_HYSTERESIS 0.95f
// lookups: offsets along the normal and towards the viewer (spacings), the blend into the next cascade (probes)
#define TAU_GI_PROBE_NORMAL_BIAS 0.5f
#define TAU_GI_PROBE_VIEW_BIAS 0.7f
// a ray's hit reads the probes at least this many spacings off its surface (hit_free_space)
#define TAU_GI_PROBE_CLEARANCE 0.25f
#define TAU_GI_PROBE_BLEND_BAND 2.0f
// local irradiance volumes (irradiance_volume_t): an oriented box's grid of probes at cell centres (the box is grid
// [0, dims]), x fastest; inside the box they win over the cascades, outside they blend into them over BLEND_BAND
// grid steps. Each volume has its own state and atlas (VOLUME_TILES_X tiles across, the cascades' tile layout)
#define TAU_GI_VOLUME_MIN_DIM 2u
#define TAU_GI_VOLUME_MAX_DIM 24u
// the traced volume takes a trace set's hit records
TAU_SHARED_CHECK(TAU_GI_VOLUME_MAX_DIM * TAU_GI_VOLUME_MAX_DIM * TAU_GI_VOLUME_MAX_DIM <= TAU_GI_PROBES_PER_CASCADE);
#define TAU_GI_VOLUME_TILES_X 32u
#define TAU_GI_VOLUME_BLEND_BAND 1.0f
// the probe overlay (gi_settings_t.overlay): probe dots, ray hits, misses (of every RAY_STRIDE-th probe, hashed)
#define TAU_GI_OVERLAY_HITS 2u
#define TAU_GI_OVERLAY_MISSES 4u
#define TAU_GI_OVERLAY_RAY_STRIDE 16u
// the world radiance cache: an open-addressing hash of uint4 {checksum (0: empty, 1: swept, else a key's), radiance
// RGB9E5 x the world exposure, frame last touched, frame last shaded} (frames + 1, 0: never); a cell is BASE_CELL x
// 2^floor(log2(1 + distance to the nearest anchor / LOD_DISTANCE)) metres, keyed by its level and the normal's face
// (dominant axis and sign); the anchors (GiData.anchors, ANCHORS at most): the views the cells follow
#define TAU_GI_CACHE_ENTRIES 2097152u
// never full in practice: with a full one the order of the inserts decides which cells live
#define TAU_GI_CACHE_WINDOW 64u
#define TAU_GI_CACHE_BASE_CELL 0.25f
#define TAU_GI_CACHE_LOD_DISTANCE 16.0f
#define TAU_GI_ANCHORS 4u
// an entry is shaded again after REUSE frames, blending BLEND per REUSE frames in (a boost eases GiData's from 1
// back to this); untouched for EVICT frames: freed by the sweep, 1 / SWEEP of the table a frame
#define TAU_GI_CACHE_REUSE 4u
#define TAU_GI_CACHE_BLEND 0.1f
#define TAU_GI_CACHE_EVICT 240u
#define TAU_GI_CACHE_SWEEP 64u
#define TAU_GI_CACHE_MAX_BUDGET 65536u
#define TAU_GI_CACHE_GROUP 64u
// world boxes where something changed lately (gi.h): probes and cache entries in them follow faster
#define TAU_GI_REGIONS 8u
// a shading job: (entry, FIRST | age << AGE_SHIFT | probe << RAY_BITS | ray), probe this frame's traced index; past the
// probes' the screen's rays (WANTED_JOBS)
#define TAU_GI_JOB_FIRST 0x80000000u
#define TAU_GI_JOB_AGE_SHIFT 23u
#define TAU_GI_JOB_AGE_MAX 255u
#define TAU_GI_JOB_PROBE_MASK ((1u << TAU_GI_JOB_AGE_SHIFT) - 1u) // probe and ray, or a screen ray
#define TAU_GI_JOB_RAY_BITS 6u
#define TAU_GI_JOB_RAY_MASK ((1u << TAU_GI_JOB_RAY_BITS) - 1u)
TAU_SHARED_CHECK(((TAU_GI_JOB_AGE_MAX << TAU_GI_JOB_AGE_SHIFT) & TAU_GI_JOB_FIRST) == 0u);
TAU_SHARED_CHECK(TAU_GI_PROBE_MAX_RAYS <= TAU_GI_JOB_RAY_MASK + 1u);
// the traced cascades' sets, then the traced volume
TAU_SHARED_CHECK(((TAU_GI_TRACE_SETS + 1u) * TAU_GI_PROBES_PER_CASCADE) <=
                 (TAU_GI_JOB_PROBE_MASK >> TAU_GI_JOB_RAY_BITS) + 1u);
// the jobs past the probes': the screen's rays traced again (GiData.wanted), WANTED_JOBS + their index
#define TAU_GI_WANTED_JOBS (((TAU_GI_TRACE_SETS + 1u) * TAU_GI_PROBES_PER_CASCADE) << TAU_GI_JOB_RAY_BITS)
// a gather ray asks for its cell when that is missing or was shaded more than AGE frames ago (CHANGED while the light
// changes), one ray per WANTED_TILE^2 gather texels
#define TAU_GI_WANTED_TILE 8u
#define TAU_GI_WANTED_AGE 16u
#define TAU_GI_WANTED_AGE_CHANGED 8u
// jobs are shaded per class: a bin per class of the list + the plain bin (classes without a kernel, classless rows)
#define TAU_GI_PLAIN_BIN TAU_MATERIAL_CLASS_MAX
#define TAU_GI_BINS (TAU_MATERIAL_CLASS_MAX + 1u)
// GiData.counters: [0] jobs, [1..3] the bin scatter's dispatch, [4] requests (entries claimed this frame), [5..7] their
// dispatch, [8] the lowest priority bucket shaded (0: all), [9] requests a full window dropped, [10] 1 when the
// requests exceed the budget (the ranking's predicate), [11] the live entries of the part swept, [12] the screen's
// rays traced again; then per bin BIN_WORDS: [0..2] its shade's dispatch, [3] its jobs, [4] its first index in the job
// order; then the requests per priority bucket
#define TAU_GI_COUNTER_REQUESTS 4u
#define TAU_GI_COUNTER_REQUEST_ARGS 5u
#define TAU_GI_COUNTER_THRESHOLD 8u
#define TAU_GI_COUNTER_DROPPED 9u
#define TAU_GI_COUNTER_OVER 10u
#define TAU_GI_COUNTER_LIVE 11u
#define TAU_GI_COUNTER_WANTED 12u
#define TAU_GI_COUNTER_HEAD 16u // read back for the stats
#define TAU_GI_BIN_FIRST TAU_GI_COUNTER_HEAD
#define TAU_GI_BIN_WORDS 8u
#define TAU_GI_RANK_FIRST (TAU_GI_BIN_FIRST + TAU_GI_BINS * TAU_GI_BIN_WORDS)
// a request's priority (gi_cache.slang request_bucket): 4 bits of class (never shaded, in a change region, frames
// since shaded), 12 of a per-frame hash of its key; the budget takes the highest buckets that fit whole
#define TAU_GI_RANK_BUCKETS 65536u
#define TAU_GI_SELECT_GROUP 1024u
TAU_SHARED_CHECK(TAU_GI_RANK_BUCKETS % TAU_GI_SELECT_GROUP == 0u);
#define TAU_GI_COUNTER_WORDS (TAU_GI_RANK_FIRST + TAU_GI_RANK_BUCKETS)
// GiData.claims per entry (0: unclaimed this frame): the highest claim wins, its request is the hit shaded. A hit in a
// change region first, then a per-frame hash, then the request + 1 (never 0)
#define TAU_GI_CLAIM_REGION 0x80000000u
#define TAU_GI_CLAIM_RANK_SHIFT 23u
#define TAU_GI_CLAIM_JOB_MASK 0x7FFFFFu
TAU_SHARED_CHECK((TAU_GI_TRACE_SETS + 1u) * TAU_GI_PROBES_PER_CASCADE * TAU_GI_PROBE_MAX_RAYS < TAU_GI_CLAIM_JOB_MASK);
// GiData.flags
#define TAU_GI_BOUNCE 1u // the cache shading adds the light bounced off other surfaces (last frame's): multi-bounce
// the cache bounce's rays per shade at most (gi.bounce_rays)
#define TAU_GI_BOUNCE_MAX_RAYS 4u
// a ray hands over to the probes HANDOFF_SPACINGS spacings of the finest cascade holding its origin out (a cascade
// resolves nothing smaller than its spacing)
#define TAU_GI_HANDOFF_SPACINGS 2.0f
// the shading's top-K: the brightest shadowed lights tested at most
#define TAU_GI_SHADOW_TOPK 16u
// the screen side (gi_screen.h): one cosine ray per gather texel (a full-res pixel of its scale^2 block, the pick
// rotating per frame); its hit's radiance (last frame's lit image up to SCREEN_MAX m, the cache, the fallback material
// at texture level FALLBACK_LOD x the probes), on a miss the sky; radiance pre-exposed, its luminance at most
// RADIANCE_MAX (the slope's half floats at MIN_COS, the smallest cosine it divides by), while the view moves LIMIT x
// the picture's mean light x (1 + the history's frames) x (1 + the frames / LIMIT_AGE). Last frame's lit image only
// where its pixel spans at most SCREEN_FOOTPRINT m of the hit's surface (half the denoise's world sigma)
#define TAU_GI_GATHER_GROUP 8u
// compat: the split gather's direction bins and its trace group
#define TAU_GI_GATHER_BINS 256u
#define TAU_GI_GATHER_TRACE_GROUP 64u
#define TAU_GI_GATHER_SCREEN_MAX 2.0f
#define TAU_GI_GATHER_SCREEN_FOOTPRINT (0.5f * TAU_GI_DENOISE_WORLD_SIGMA)
#define TAU_GI_GATHER_MIN_COS 0.1f
#define TAU_GI_SPEC_RATIO_MAX 4.0f // the specular's light over the diffuse's at most
#define TAU_GI_GATHER_LIMIT 25.0f
#define TAU_GI_GATHER_LIMIT_AGE 2.0f
// a new texel starts from the probes' light, worth PRIOR frames: from PRIOR_FROM to PRIOR_FULL frames after the view's
// history started or the lighting changed, when they have settled
#define TAU_GI_GATHER_PRIOR 3.0f
#define TAU_GI_GATHER_PRIOR_FROM 64.0f
#define TAU_GI_GATHER_PRIOR_FULL 192.0f
#define TAU_GI_RADIANCE_MAX 4000.0f
#define TAU_GI_GATHER_FALLBACK_LOD 6.0f
// the sky's footprint at a ray (radians): the cosine lobe's light needs no sharper sky
#define TAU_GI_GATHER_SKY_ANGLE 0.5f
// the far field's hard visibility test in the cascades below this
#define TAU_GI_FAR_VIS_CASCADES 4u
// the gather's aux word: f16 hit distance (< 0: none) | source << 16 | age << 24 (frames of history, 255: long)
#define TAU_GI_SRC_SKY 0u
#define TAU_GI_SRC_SCREEN 1u
#define TAU_GI_SRC_CACHE 2u
#define TAU_GI_SRC_VOLUME 3u
#define TAU_GI_SRC_NONE 4u
#define TAU_GI_SRC_INSIDE 5u
#define TAU_GI_SRC_OLD 6u    // the cache, a cell wanted again
#define TAU_GI_SRC_MOVING 8u // + a source: the ray saw a moving instance or a changed region
#define TAU_GI_SRC_MASK 7u
// the gather's denoise: a separable Gaussian (sigma SIGMA x the radius) x geometric normal weight, floored, x
// 2^-(DEPTH_K x the tap's distance from the centre's tangent plane / its linear depth) x a Gaussian of its distance
// from the centre (WORLD_SIGMA m, x gi.denoise_settled once a texel has YOUNG_FRAMES of history); for YOUNG_FRAMES
// after the view moves the radius grows to MAX_RADIUS by age
#define TAU_GI_DENOISE_GROUP 64u
#define TAU_GI_DENOISE_MAX_RADIUS 24u
#define TAU_GI_DENOISE_SIGMA 0.75f
#define TAU_GI_DENOISE_DEPTH_K 40.0f
#define TAU_GI_DENOISE_NORMAL_CAP 5u
#define TAU_GI_DENOISE_WORLD_SIGMA 0.5f
#define TAU_GI_YOUNG_FRAMES 32u
// edges of the light: a Gaussian of the difference of two texels' mean rays (GiLight) against what chance explains
// (K: its variance x 2^2 x 2 ln 2, FLOOR: 3 % of the mean, YOUNG_FRAMES: more below). The mean takes whole blocks of
// BLOCK..BLOCK + 15 frames, over up to FRAMES frames, MOVING_FRAMES while the view moves or a ray sees something that
// does; after a lighting change it follows fast but keeps its count: starting over, the edges were gone for seconds
#define TAU_GI_LIGHT_BLOCK 32u
#define TAU_GI_LIGHT_FRAMES 255.0f
#define TAU_GI_LIGHT_MOVING_FRAMES 64.0f
#define TAU_GI_LIGHT_SPREAD 0.05f
#define TAU_GI_LIGHT_FIRST_VAR 9.0f
#define TAU_GI_LIGHT_K 5.5452f
#define TAU_GI_LIGHT_FLOOR 0.000624f
#define TAU_GI_LIGHT_YOUNG_FRAMES 128.0f
// the gather's history (last frame's denoised gather, reprojected): HISTORY_S seconds, DYN_S on movers and changed
// regions, as frames 2..64
#define TAU_GI_GATHER_HISTORY_S 0.067f
// the upscale: 4 rotated taps TAP_RADIUS gather texels out, weighted by depth (relative difference x DEPTH_K) and
// geometric normal (^8); the near-field obscurance from the taps' hit distances over AO_RADIUS m
#define TAU_GI_UPSCALE_GROUP 8u
#define TAU_GI_UPSCALE_TAP_RADIUS 1.2f
#define TAU_GI_UPSCALE_DEPTH_K 20.0f
#define TAU_GI_UPSCALE_AO_RADIUS 1.0f
// its temporal history: HISTORY_S seconds (8..256 frames), DYN_S on movers and where the taps saw one; image motion
// (pixels^2, saturated) x MOTION_K added to the blend
#define TAU_GI_HISTORY_S 0.7f
#define TAU_GI_HISTORY_DYN_S 0.1f
#define TAU_GI_UPSCALE_MOTION_K 0.02f
// the pixels no tap matched (GiUpscaleFixup): a list's head (tau_lists.slang), then x | y << 16 per pixel
#define TAU_GI_FIXUP_GROUP 64u
// the directional occlusion (gi_occlusion.h): per texel of 1 / scale resolution a horizon search over STEPS depth
// samples to each side of 1 or 2 screen slices, RADIUS m out (about what the gather's denoise blurs over; MAX_HEIGHT of
// the render height at most), fading out from FADE of it on; samples within PLANE_SIN (sine) of the surface's plane are
// the surface, an occluder faces the texel from FACING (cosine) on: beside a wall it is seen nearly edge-on, more would
// lose its light. A temporal over HISTORY_S seconds (1..64 frames), its history within DEPTH_REL in device depth; a
// texel of fewer than YOUNG frames averages its neighbours within YOUNG_R, others within 1. Neighbours and the
// upsample's taps count within PLANE_TOL m of the surface's plane, by their geometric normals. At least MIN of the
// light is left
#define TAU_GI_DO_GROUP 8u
#define TAU_GI_DO_STEPS 6u
#define TAU_GI_DO_RADIUS 0.35f
#define TAU_GI_DO_FADE 0.75f
#define TAU_GI_DO_MAX_HEIGHT 0.125f
#define TAU_GI_DO_PLANE_SIN 0.05f
#define TAU_GI_DO_FACING 0.002f
#define TAU_GI_DO_HISTORY_S 0.5f
#define TAU_GI_DO_DEPTH_REL 0.1f
#define TAU_GI_DO_YOUNG 8.0f
#define TAU_GI_DO_YOUNG_R 3
#define TAU_GI_DO_PLANE_TOL 0.05f
#define TAU_GI_DO_MIN 0.2f

// traced reflections (reflections.h): a GGX ray per scale^2 block (lobe alpha at least ALPHA_MIN^2, RAY_MAX m), a sky
// ray's hit distance MISS_T; the history holds n_max frames, DYN_FRAMES on a moving surface or hit
#define TAU_REFL_GROUP 8u
// cs_reflect_gather's guides (ReflectParams.guides_in): TAU_REFL_GUIDES texels side by side per place, hashed
#define TAU_REFL_GUIDES 8u
#define TAU_REFL_GUIDES_WIDTH 512u
#define TAU_REFL_GUIDES_HEIGHT 128u
#define TAU_REFL_ALPHA_MIN 0.03f
#define TAU_REFL_RAY_MAX 1000.0f
#define TAU_REFL_MISS_T 1000.0f
#define TAU_REFL_DYN_FRAMES 5.0f
#define TAU_REFL_HISTORY_MAX 256.0f
// ReflectParams.flags
#define TAU_REFL_RESOLVE 1u   // the rays around a pixel as far as its lobe blurs; off: its block's ray
#define TAU_REFL_TEMPORAL 2u  // the history blend
#define TAU_REFL_NO_SCREEN 4u // debug: hits never read last frame's image
// a ray's source (the source view): in ray_a's alpha
#define TAU_REFL_SRC_SKY 0u
#define TAU_REFL_SRC_BACK 1u
#define TAU_REFL_SRC_SCREEN 2u
#define TAU_REFL_SRC_SHADED 3u
#define TAU_REFL_SRC_SSR 4u // SSR's hit (under the fallback where it fades)
#define TAU_REFL_SRC_ENV 5u // SSR's fallback, the specular ambient
// the trace's variants (cs_reflect_trace*): rays; SSR, the specular ambient where the march finds nothing; hybrid,
// rays there. The march: STEPS at most through the closest-depth pyramid's HIZ_MIPS levels (cells of 2..256 pixels)
#define TAU_REFL_MODE_RAYS 0
#define TAU_REFL_MODE_SSR 1
#define TAU_REFL_MODE_HYBRID 2
#define TAU_REFL_SSR_STEPS 96u
#define TAU_REFL_HIZ_MIPS 8u

// reflection probes (reflection_probes.h): a cube per probe, level 0 the capture, level m GGX-prefiltered at roughness
// m / (MIPS - 1) from the staging capture's STAGE_MIPS chain with SAMPLES samples; the staging level SH_MIP projected
// into the refit's SH. Binned on a world grid (GRID_BASE_CELL), at most GRID_MAX_PER_CELL per cell, smallest box
// first; the term fades out over ROUGH_FADE below the roughness cut
#define TAU_REFL_PROBE_SIZE 128u
#define TAU_REFL_PROBE_MIPS 6u
#define TAU_REFL_PROBE_STAGE_MIPS 8u
#define TAU_REFL_PROBE_SH_MIP 4u
#define TAU_REFL_PROBE_SAMPLES 32u
#define TAU_REFL_PROBE_RAY_MAX 1000.0f
#define TAU_REFL_PROBE_ROUGH_FADE 0.2f
#define TAU_REFL_PROBE_GROUP 8u
#define TAU_REFL_PROBE_GRID_BASE_CELL 2.0f
#define TAU_REFL_PROBE_GRID_CELL_WORDS 5u
#define TAU_REFL_PROBE_GRID_MAX_PER_CELL 8u
// ReflProbeData.flags, 0: no probes
#define TAU_REFL_PROBE_ON 1u    // probes replace the specular ambient where they cover
#define TAU_REFL_PROBE_REFIT 2u // x the pixel's diffuse ambient over the probe's own irradiance
#define TAU_REFL_PROBE_BOX 4u   // box projection, else the plain direction
#define TAU_REFL_PROBE_NO_SO 8u // debug: no specular occlusion on the probe term

// fog (tau_fog.slang, volumetrics.h): coefficients per metre, emission as radiance per metre
#define TAU_FOG_SHAPE_BOX 0u
#define TAU_FOG_SHAPE_ELLIPSOID 1u
// FogData.flags
#define TAU_FOG_GRID 1u   // the grid is there: the GI and the source, the fog where FogData.integrated is set
#define TAU_FOG_RAYS 2u   // the GI's rays through it: attenuated, its light added
#define TAU_FOG_BEYOND 4u // the medium past the grid's far end, analytically
// source holds last frame's (x prev_exposure) until this frame's froxels write it: what the GI's world passes read
#define TAU_FOG_SOURCE_PREV 8u
// the grid read with a cubic B-spline across the screen; off: one linear tap
#define TAU_FOG_SMOOTH 16u
// the local lights dim through the medium on their way to the lit point (light_medium_transmittance)
#define TAU_FOG_LIGHT_T 32u
// the per-pixel lights' in-scatter (fog_lights.slang) holds this frame's: fog apply and the transparent surfaces add it
#define TAU_FOG_PIXEL_LIGHTS 64u
// the froxels' light pass takes the dense volumes (no march this frame)
#define TAU_FOG_DENSE_GRID 128u
// the march (fog_dense.slang) holds this frame's: fog apply, the transparent surfaces and the per-pixel lights take it
#define TAU_FOG_DENSE_MARCH 256u
// with TAU_FOG_BEYOND: some volume reaches past the grid's far end (fog_beyond takes their chords there)
#define TAU_FOG_BEYOND_VOLUMES 512u
// a ray to the sky
#define TAU_FOG_FAR 1e5f
// dense volumes: at most this many (the lights' masks are 32 bits), voxels per axis at most (a simulated one's), a
// brick's voxels per axis, local light grids per volume at most
#define TAU_FOG_DENSE_MAX 32u
#define TAU_FOG_DENSE_MAX_VOXELS 128u
#define TAU_FOG_SIM_MAX_VOXELS 256u
#define TAU_FOG_DENSE_BRICK 8u
#define TAU_FOG_DENSE_LIGHT_GRIDS 4u
// the lights' grids: voxels per texel along each axis (a coarser grid smooths the billows' optical depth across rays,
// which darkens what lies behind them) and texels per axis at most; a local light's, the directional light's
#define TAU_FOG_DENSE_LIGHT_DIV 2u
#define TAU_FOG_DENSE_LIGHT_TEXELS 64u
#define TAU_FOG_DENSE_DIR_DIV 1u
#define TAU_FOG_DENSE_DIR_TEXELS 128u
// fog_dense.slang: the bake's and grids' group (4^3), the march's (8 x 8)
#define TAU_FOG_DENSE_BAKE_GROUP 4u
#define TAU_FOG_DENSE_GROUP 8u
// local volumes' optical depth: midpoints along the chord through the shape; a local light's segment: fewer
#define TAU_FOG_CHORD_STEPS 8u
#define TAU_FOG_LIGHT_CHORD_STEPS 2u
// a GI ray's (jittered)
#define TAU_FOG_RAY_STEPS 4u
// a local light's segment through dense volumes ends this share of its radius before its centre: the emitting sphere's
// visible cap, on average (the mean height of a hemisphere over its disk)
#define TAU_FOG_LIGHT_CAP 0.6666667f
// FroxelParams.flags: what scatters (off: the fog only absorbs it)
#define TAU_FROXEL_DIR_LIGHT 1u
#define TAU_FROXEL_LOCAL 2u
#define TAU_FROXEL_GI 4u
// the light pass leaves the lights the per-pixel layer takes: those flagged TAU_LIGHT_VOLUMETRIC_PIXEL / every one
#define TAU_FROXEL_SKIP_OPTED 8u
#define TAU_FROXEL_SKIP_LOCAL 16u
#define TAU_FROXEL_GROUP 8u
// the GI's SH and the source function: this much coarser per axis
#define TAU_FROXEL_GI_DIV 2u
// the dense march's light: columns coarser than the froxels' by this, their slices
#define TAU_FROXEL_DENSE_DIV 2u
// view depth of the first slice boundary, metres
#define TAU_FROXEL_NEAR 0.5f
// fog_lights.slang: the group, the equiangular distribution's distance to the light at least (metres; the falloff's
// own floor)
#define TAU_FOG_LIGHTS_GROUP 8u
#define TAU_FOG_LIGHTS_MIN_DIST 0.1f
// the per-pixel lights' and the march's texels (tau_fog.slang fog_block_same): a block's surface within this share of
// a view depth is the same surface (upsample, history)
#define TAU_FOG_BLOCK_DEPTH_REL 0.1f

// the visibility buffer's clear value
#define TAU_VIS_NONE 0xFFFFFFFFu
// a pick's answer (vis_view.slang's cs_vis_pick): the instance slot (TAU_INSTANCE_NONE: nothing there), the surface's
// point, world, and its normal towards the camera, as bits
#define TAU_VIS_PICK_WORDS 7u
#define TAU_HIZ_MAX_MIPS 16u
#define TAU_HIZ_PASS_MIPS 5u // levels per Hi-Z dispatch: a 16x16 tile down to 1x1 in groupshared

// thumbnail.slang's sources (ThumbnailParams.mode)
#define TAU_THUMB_VIEW 0u    // a view's output, 2x2 texels per texel
#define TAU_THUMB_TEXTURE 1u // a 2D texture, letterboxed
#define TAU_THUMB_CUBE 2u    // a cube as its 2:1 panorama

// area lights' LTC table (ltc_data.h): TAU_LTC_SIZE^2 entries, the inverse matrix on the left half of the texture, the
// amplitude on the right
#define TAU_LTC_SIZE 64u

// TLAS instance masks
#define TAU_RAY_MASK_OPAQUE 0x01u
#define TAU_RAY_MASK_TRANSPARENT 0x02u
#define TAU_RAY_MASK_SHADOW 0x04u // opaque or masked and casts shadows: what shadow rays test
#define TAU_RAY_MASK_GI 0x08u     // opaque or masked and contributes to the GI: what probe rays test
#define TAU_RAY_MASK_AIR 0x10u    // stops air: all but plants (sway_t)

// software rays (bvh.h): the walk's stack, a top level path and a part's; an instance record's alpha flag (Vulkan's)
#define TAU_BVH_STACK 32u
#define TAU_BVH_FORCE_NO_OPAQUE 0x08u

// GlobalData.flags
#define TAU_GLOBAL_NO_SURFACE_GI 1u // debug: surfaces take no GI or ambient, the world side keeps running

// GlobalData.dir_light_flags
#define TAU_DIR_LIGHT_VALID 1u
#define TAU_DIR_LIGHT_SHADOWS 2u
#define TAU_DIR_LIGHT_MAPS 4u // the cascades (else one ray); a ray outside them
// a view region pixel (regions.h) reads its region's own cascades (GlobalData.region_dir_lights)
#define TAU_DIR_LIGHT_REGION_MAPS 8u

// directional light cascades (dir_light_shadows.slang): orthographic, in the 2x2 quadrants of one depth atlas, depth 0
// towards the directional light
#define TAU_DIR_LIGHT_CASCADES 4u
#define TAU_DIR_LIGHT_SPLIT_NEAR 0.05f
// filter radius cap in cascade texels
#define TAU_DIR_LIGHT_SHADOW_MAX_RADIUS 16.0f
// texels a PCSS lookup reads around its centre (rotated taps + a gather's 1.5): lookups stay this far inside the drawn
// rect, which reaches this far past the view's slice
#define TAU_DIR_LIGHT_SHADOW_REACH (TAU_DIR_LIGHT_SHADOW_MAX_RADIUS + 1.5f)
// the min / max kernel (shadow_minmax.slang): its level l holds one texel per (BASE_CELL << l)^2 atlas texels, level 0
// its 2x2 threads of 4x4 texels; one group reduces a tile of the coarsest cell
#define TAU_SHADOW_MINMAX_BASE_CELL 8u
#define TAU_SHADOW_MINMAX_TILE 64u
// the atlas's min / max pyramid (PCSS's exact early-out), the kernel's levels from 0; a lookup reads the 2x2 cells of
// the finest level whose cell spans its footprint's diameter
#define TAU_DIR_LIGHT_MINMAX_LEVELS 4u
#define TAU_DIR_LIGHT_MINMAX_CELL TAU_SHADOW_MINMAX_BASE_CELL
// the local lights' shadow atlas (light_shadows.slang): square faces, 6 per group; a point, tube or rect light takes a
// group (its cube faces: +x, -x, +y, -y, +z, -z), a spot one face of a group of spots. Perspective depth over
// [near, range], 0 at near, linear in 1 / z; near: tau_shadow.slang light_shadow_near, at least NEAR
#define TAU_LIGHT_SHADOW_NEAR 0.05f
// a face's basis takes +y as its reference axis, +x where the face's |forward.y| reaches this
#define TAU_LIGHT_FACE_REF_LIMIT 0.99f
// a spot's face spans its cone: tan(outer angle) from the cosine held at COS_MIN, at most TAN_MAX
#define TAU_LIGHT_FACE_COS_MIN 0.2f
#define TAU_LIGHT_FACE_TAN_MAX 4.0f
// texels of filter margin around a cube face's 90 degrees: the filter's reach along an axis (unrotated taps:
// MAX_RADIUS x 0.975 + a gather's 0.5) + the normal offset's shift at a face's edge (sqrt 2)
#define TAU_LIGHT_SHADOW_BORDER 8u
// PCSS's filter radius cap in texels
#define TAU_LIGHT_SHADOW_MAX_RADIUS 5.0f
// texels the blocker search and the filter reach around a lookup (what the min / max early-out reads): the filter's
// farthest tap + a gather's 1.5
#define TAU_LIGHT_SHADOW_REACH (TAU_LIGHT_SHADOW_MAX_RADIUS + 1.5f)
// the atlas's min / max: the kernel's one LEVEL, (min, max) per CELL^2 texels
#define TAU_LIGHT_SHADOW_MINMAX_LEVEL 1u
#define TAU_LIGHT_SHADOW_MINMAX_CELL (TAU_SHADOW_MINMAX_BASE_CELL << TAU_LIGHT_SHADOW_MINMAX_LEVEL)
// faces drawn per frame at most: the face index of a pair, batch or cluster takes the instance word's top 8 bits
#define TAU_LIGHT_SHADOW_MAX_FACES 256u
#define TAU_LIGHT_FACE_SHIFT 24u
#define TAU_LIGHT_FACE_INSTANCE_MASK 0x00FFFFFFu
// LocalShadowViewParams.states
#define TAU_LOCAL_TILE_FREE 0u
#define TAU_LOCAL_TILE_CURRENT 1u // its light reads it, every render current
#define TAU_LOCAL_TILE_PENDING 2u // waits for the budget: never rendered, or stale (its light lags)
#define TAU_LOCAL_TILE_DRAWN 3u   // rendered this frame
#define TAU_LOCAL_TILE_FADING 4u  // its light fades in or out
// the screen noise's blue-noise tile (tau_noise.slang)
#define TAU_BLUE_NOISE_SIZE 128u

// DirLightVisParams.flags
#define TAU_DIR_LIGHT_VIS_HISTORY 1u // hist_in, prev_depth and prev_normal hold last frame's
// the exposure histogram (exposure.slang): bins over absolute EV100 (log2 of nits x 100 / 12.5)
#define TAU_EXPOSURE_BINS 256u
#define TAU_EXPOSURE_MIN_EV100 (-10.0f)
#define TAU_EXPOSURE_EV_RANGE 32.0f
#define TAU_EXPOSURE_BINS_OFFSET 32u // ExposureState.bins
// ExposureParams.flags
#define TAU_EXPOSURE_AUTO 1u     // adapt to the histogram, else the fixed value
#define TAU_EXPOSURE_MEASURED 2u // the histogram ran this frame
#define TAU_EXPOSURE_RESTART 4u  // the state holds nothing: start from start_ev100, snap to the target
// FinalPassParams.tonemap: view_profile_t's tonemap_e
#define TAU_TONEMAP_OFF 0u
#define TAU_TONEMAP_ACES 1u
#define TAU_TONEMAP_REINHARD 2u
#define TAU_TONEMAP_AGX 3u
#define TAU_TONEMAP_PBR_NEUTRAL 4u
// FinalPassParams.flags: the grading steps away from neutral (a neutral grade is the tonemap alone)
#define TAU_FINAL_RAW 1u // a debug view's values: clamped and encoded, nothing else
#define TAU_FINAL_WHITE_BALANCE 2u
#define TAU_FINAL_CONTRAST 4u
#define TAU_FINAL_SATURATION 8u
#define TAU_FINAL_LGG 16u
#define TAU_FINAL_VIGNETTE 32u
#define TAU_FINAL_LUT 64u
// OutputPassParams.flags
#define TAU_OUTPUT_DITHER 1u
#define TAU_OUTPUT_GRAIN 2u
// the HDRI sky's prefiltered cube (sky.slang): face side, levels (roughness level / (mips - 1)), GGX samples (once per
// HDRI: 32 with Krivanek's +1 level bias blurred a clipped sun by up to 29 %, 512 unbiased 1.3 %)
#define TAU_SKY_SPECULAR_SIZE 128u
#define TAU_SKY_SPECULAR_MIPS 6u
#define TAU_SKY_SAMPLES 512u
#define TAU_SKY_LOD_BIAS 0.0f
// the largest face side the SH projects from
#define TAU_SKY_SH_SIZE 32u
// DirLightFitParams.flags
#define TAU_DIR_LIGHT_FIT_RESET 1u           // the atlas and the fit state hold nothing: every cascade renders
#define TAU_DIR_LIGHT_FIT_CASTERS_CHANGED 2u // changes missed (another scene, frames left out): all cascades stale
#define TAU_DIR_LIGHT_FIT_BOXES 32u          // changed casters' boxes tested per cascade; past it the last one grows
#define TAU_DIR_LIGHT_FIT_REGION 4u          // a view region's: no pixel in its depth range, nothing renders

// an instance index naming none (a ray's miss, a surface whose instance the context does not know)
#define TAU_INSTANCE_NONE 0xFFFFFFFFu
// Instance.flags
#define TAU_INSTANCE_MOVING 1u   // moved, added or re-materialed lately: no history on it (two frames)
#define TAU_INSTANCE_REMOVED 2u  // the slot holds no live instance: stored hits that name it are stale
#define TAU_INSTANCE_DEFORMED 4u // skinned: the previous pose sits at vertex + Instance.deform
#define TAU_INSTANCE_DYNAMIC 8u  // moved while simulating, or skinned: takes dynamic decals only
// raster views and shadow maps keep where dot(plane.xyz, world) + plane.w >= 0, the plane per slot beside the row
// (clip_plane_t); rays see the whole mesh
#define TAU_INSTANCE_CLIPPED 16u
#define TAU_INSTANCE_NO_SHADOW 32u
#define TAU_INSTANCE_NO_GI 64u // probe rays pass through it (mesh_renderer_t.contributes_gi off)
#define TAU_INSTANCE_SWAYS 128u // bends in the wind (sway_t): its Sway is Instance.deform (tau_sway.slang)
// a SWAYS instance's row for rays, sheared as a whole along with the bend (render/sway.h): never drawn, the TLAS holds
// it in the place of the instance Instance.deform names
#define TAU_INSTANCE_RAYS_ONLY 256u
// a byte each: what flicker_t takes of its emission (255: all), now and on the average (tau_glow.slang)
#define TAU_INSTANCE_DIM_SHIFT 16u
#define TAU_INSTANCE_STEADY_DIM_SHIFT 24u
#define TAU_INSTANCE_DIM_MASK 0xFFFF0000u

// a sway_t leans at most this far (radians)
#define TAU_SWAY_MAX_LEAN 1.2f
// metres per second: the wind its furthest lean is for, the most its leaves tremble more in
#define TAU_SWAY_STORM 30.0f
#define TAU_SWAY_MOST_AIR 15.0f
// its spring: the share of the critical damping, swings a second of a plant 1 m tall (taller ones slower by the root),
// the least of that by chance; where along its stem it feels the air
#define TAU_SWAY_DAMPING 0.2f
#define TAU_SWAY_SWINGS 1.5f
#define TAU_SWAY_LEAST_SWINGS 0.85f
#define TAU_SWAY_FEELS_AT 0.6f

// SkinParams.flags
#define TAU_SKIN_FIRST 1u // the copy holds nothing yet: the previous pose takes this one

// floats of a CurveKey
#define TAU_CURVE_KEY_FLOATS 5u

// ForceField.shape (force_field_t)
#define TAU_FORCE_SHAPE_EVERYWHERE 0u
#define TAU_FORCE_SHAPE_BOX 1u
#define TAU_FORCE_SHAPE_ELLIPSOID 2u

// particles (render/particles.h): rings of slots, simulated and drawn in blocks
#define TAU_PARTICLE_BLOCK 64u
// ParticleGroup.lanes: the first lane | the one past the last << 8
#define TAU_PARTICLE_LANE_BITS 8u
#define TAU_PARTICLE_SPAWN_NONE 0xFFFFFFFFu
// ParticleEmitterData.flags
#define TAU_PARTICLE_LIT 1u   // else only its emission
#define TAU_PARTICLE_ROUND 2u // brighter towards the light, as a ball
#define TAU_PARTICLE_PIXEL 4u // its pixels have steps of their own
#define TAU_PARTICLE_HALF 8u  // its large ones may go into a half-resolution layer
// Particle.surface: hits << 26, how it stands to the surfaces << 24, the last one's normal (octahedral, 12 bit each)
#define TAU_PARTICLE_HITS_SHIFT 26u
#define TAU_PARTICLE_HITS_MAX 63u
#define TAU_PARTICLE_CONTACT_SHIFT 24u
#define TAU_PARTICLE_CONTACT_NONE 0u
#define TAU_PARTICLE_CONTACT_FLYING 1u // went its whole way in the last update
#define TAU_PARTICLE_CONTACT_RESTING 2u
#define TAU_PARTICLE_CONTACT_STUCK 3u
// steps of Start Others an emitter may have
#define TAU_PARTICLE_STARTS 4u
// ParticleStarted.on: when others are born
#define TAU_PARTICLE_ON_HIT 1u
#define TAU_PARTICLE_ON_END 2u
#define TAU_PARTICLE_ALIVE 4u
// ParticleSprite.light_dir's top two bits: how it faces
#define TAU_PARTICLE_BILLBOARD 0u
#define TAU_PARTICLE_STRETCHED 1u
#define TAU_PARTICLE_ORIENTED 2u
// a sprite's sort key: its piece in the top bits (as many as the pieces need), with layers a bit set on what is in
// none, then far to near; NONE: the culled and the dead
#define TAU_PARTICLE_KEY_BITS 18u
#define TAU_PARTICLE_KEY_NONE 0x3FFFFu
// drawn in pieces between the glass surfaces (transparency.h): piece k before surface k, the last one after them all
#define TAU_PARTICLE_PIECES 32u
// a piece's sprites in its half-resolution layer, then its others
#define TAU_PARTICLE_RANGES 64u
// pieces with a layer at most
#define TAU_PARTICLE_LAYERS 4u
// words of ParticleCounters.layers a layer
#define TAU_PARTICLE_LAYER_WORDS 6u
// pixels across from which a sprite goes into one
#define TAU_PARTICLE_HALF_PIXELS 16.0f
// pixels per texel of a layer's density by distance, its slices
#define TAU_PARTICLE_FRONT_SCALE 8u
#define TAU_PARTICLE_FRONT_SLICES 8u
// a view region's: the frustum's and its pyramid's
#define TAU_PARTICLE_PLANES 12u
TAU_SHARED_CHECK(TAU_PARTICLE_KEY_NONE == (1u << TAU_PARTICLE_KEY_BITS) - 1u);
// cs_particle_look's lanes clear and add up a counter each
TAU_SHARED_CHECK(TAU_PARTICLE_RANGES == 2u * TAU_PARTICLE_PIECES);
TAU_SHARED_CHECK(TAU_PARTICLE_RANGES <= TAU_PARTICLE_BLOCK);
TAU_SHARED_CHECK(TAU_PARTICLE_LAYERS* TAU_PARTICLE_LAYER_WORDS <= TAU_PARTICLE_BLOCK);
// the radix sort (particle_sort.slang): stable, TAU_SORT_BITS a pass
#define TAU_SORT_BITS 6u
#define TAU_SORT_DIGITS 64u
#define TAU_SORT_TILE 1024u
#define TAU_SORT_SCAN 256u
#define TAU_SORT_PASSES (TAU_PARTICLE_KEY_BITS / TAU_SORT_BITS)
// one group scans the block sums
#define TAU_SORT_MAX (TAU_SORT_TILE * TAU_SORT_SCAN * TAU_SORT_SCAN / TAU_SORT_DIGITS)
TAU_SHARED_CHECK(TAU_SORT_DIGITS == 1u << TAU_SORT_BITS);
TAU_SHARED_CHECK(TAU_PARTICLE_KEY_BITS % TAU_SORT_BITS == 0u);
TAU_SHARED_CHECK(TAU_SORT_TILE % TAU_PARTICLE_BLOCK == 0u);

// Light.flags
#define TAU_LIGHT_SPOT 0x100u
#define TAU_LIGHT_NO_SHADOW 0x200u
#define TAU_LIGHT_RECT 0x400u
#define TAU_LIGHT_TUBE 0x800u
#define TAU_LIGHT_AREA 0xC00u          // RECT | TUBE
#define TAU_LIGHT_DIFFUSE_ONLY 0x1000u // an emissive decal's light: no highlight where traced reflections show the glow
#define TAU_LIGHT_VOLUMETRIC_PIXEL 0x2000u // its scattering in fog per pixel (fog_lights.slang), not in the froxels
#define TAU_LIGHT_SHADOW_NONE 0xFFFFFFFFu

// MaterialRow.flags: the low two bits are the alpha mode (0 opaque, 1 mask, 2 blend)
#define TAU_MATERIAL_DOMAIN_MASK 3u
#define TAU_MATERIAL_DOMAIN_OPAQUE 0u
#define TAU_MATERIAL_DOMAIN_MASKED 1u
#define TAU_MATERIAL_DOMAIN_TRANSPARENT 2u
#define TAU_MATERIAL_DOMAIN_DECAL 3u
#define TAU_MATERIAL_DOUBLE_SIDED 4u
// MaterialRow.material_class: TAU_MATERIAL_CLASS_* (with the cull buckets)

// render target format aliases accepted by [RenderTarget("...")], the cooker expands this into its alias lookup;
// SwapchainGamma: the swapchain's UNORM view where there is one (the UI, blending in sRGB space), else Swapchain
#define TAU_FORMAT_SWAPCHAIN_GAMMA VK_FORMAT_MAX_ENUM
#define TAU_RENDER_TARGET_FORMATS(X)                                                                                   \
    X(Swapchain, VK_FORMAT_UNDEFINED)                                                                                  \
    X(SwapchainGamma, TAU_FORMAT_SWAPCHAIN_GAMMA)                                                                      \
    X(RGBA8_SRGB, VK_FORMAT_R8G8B8A8_SRGB)                                                                             \
    X(RGBA8_UNORM, VK_FORMAT_R8G8B8A8_UNORM)                                                                           \
    X(RGBA16_FLOAT, VK_FORMAT_R16G16B16A16_SFLOAT)                                                                     \
    X(RGB10A2_UNORM, VK_FORMAT_A2B10G10R10_UNORM_PACK32)                                                               \
    X(RG16_FLOAT, VK_FORMAT_R16G16_SFLOAT)                                                                             \
    X(RG8_UNORM, VK_FORMAT_R8G8_UNORM)                                                                                 \
    X(R8_UNORM, VK_FORMAT_R8_UNORM)                                                                                    \
    X(R32_UINT, VK_FORMAT_R32_UINT)

// an overlay ball's grid (overlay.slang), two triangles a cell
#define TAU_OVERLAY_BALL_SEGMENTS 64u
#define TAU_OVERLAY_BALL_RINGS 32u
#define TAU_OVERLAY_BALL_VERTICES (TAU_OVERLAY_BALL_SEGMENTS * TAU_OVERLAY_BALL_RINGS * 6u)
