#pragma once

// definitions the renderer and its shaders both need, stated once
// included from C++ and Slang under the same path, the cooker passes the engine's header root as an include dir
// preprocessor defines only, the subset both languages agree on, each side wraps them in its own idiom
// Slang expands macros only where used, so the X macro lists may carry C++ only text like VkFormat names

// clustering
#define TAU_CLUSTER_SLICES_Z 24
#define TAU_MAX_LIGHTS_PER_CLUSTER 64

// bindless sampler slots: indices into the global sampler array
// C++ builds the samplers in this order, shaders ask for them by the same number
#define TAU_SAMPLER_LINEAR_REPEAT 0
#define TAU_SAMPLER_LINEAR_CLAMP 1
#define TAU_SAMPLER_NEAREST_REPEAT 2
#define TAU_SAMPLER_NEAREST_CLAMP 3
#define TAU_SAMPLER_SHADOW_CMP 4
#define TAU_SAMPLER_COUNT 5

// debug views: one list, three readers (the C++ enum, the deferred lighting constants, the editor's dropdown)
// the label is only ever expanded by C++
#define TAU_DEBUG_VIEW_LIST(X)                                                                                         \
    X(OFF, 0, "Shaded")                                                                                                \
    X(ALBEDO, 1, "Albedo")                                                                                             \
    X(NORMAL, 2, "Normal")                                                                                             \
    X(ROUGHNESS, 3, "Roughness")                                                                                       \
    X(METALLIC, 4, "Metallic")                                                                                         \
    X(DEPTH, 5, "Depth")                                                                                               \
    X(CLUSTERS, 6, "Clusters")                                                                                         \
    X(SHADOW_CASCADES, 7, "Cascades")                                                                                  \
    X(SHADOW_TERM, 8, "ShadowTerm")                                                                                    \
    X(WORLD_POS, 9, "WorldPos")

// Instance.flags
#define TAU_INSTANCE_MOVING 1u   // moved, added or re-materialed lately: no history on it (two frames)
#define TAU_INSTANCE_REMOVED 2u  // the slot holds no live instance: stored hits that name it are stale
#define TAU_INSTANCE_DEFORMED 4u // skinned: the previous pose sits at vertex + prev_vertex_offset
#define TAU_INSTANCE_DYNAMIC 8u  // a mover or character
#define TAU_INSTANCE_HIDDEN 16u  // its mesh renderer is inactive
#define TAU_INSTANCE_NO_SHADOW 32u

// Light.flags
#define TAU_LIGHT_SPOT 0x100u
#define TAU_LIGHT_NO_SHADOW 0x200u
#define TAU_LIGHT_RECT 0x400u
#define TAU_LIGHT_TUBE 0x800u
#define TAU_LIGHT_SHADOW_NONE 0xFFFFFFFFu

// MaterialRow.flags: the low two bits are the alpha mode (0 opaque, 1 mask, 2 blend)
#define TAU_MATERIAL_ALPHA_MASK 3u

// render target format aliases accepted by [RenderTarget("...")], the cooker expands this into its alias lookup
#define TAU_RENDER_TARGET_FORMATS(X)                                                                                   \
    X(Swapchain, VK_FORMAT_UNDEFINED)                                                                                  \
    X(RGBA8_SRGB, VK_FORMAT_R8G8B8A8_SRGB)                                                                             \
    X(RGBA8_UNORM, VK_FORMAT_R8G8B8A8_UNORM)                                                                           \
    X(RGBA16_FLOAT, VK_FORMAT_R16G16B16A16_SFLOAT)                                                                     \
    X(RG16_FLOAT, VK_FORMAT_R16G16_SFLOAT)                                                                             \
    X(R8_UNORM, VK_FORMAT_R8_UNORM)                                                                                    \
    X(R32_UINT, VK_FORMAT_R32_UINT)
