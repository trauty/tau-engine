#pragma once

// definitions the renderer and its shaders both need, stated once
// included from C++ and Slang under the same path, the cooker passes the engine's header root as an include dir
// preprocessor defines only, the subset both languages agree on, each side wraps them in its own idiom
// Slang expands macros only where used, so the X macro lists may carry C++ only text like VkFormat names

// bindless sampler slots: indices into the global sampler array
// C++ builds the samplers in this order, shaders ask for them by the same number
#define TAU_SAMPLER_LINEAR_REPEAT 0
#define TAU_SAMPLER_LINEAR_CLAMP 1
#define TAU_SAMPLER_NEAREST_REPEAT 2
#define TAU_SAMPLER_NEAREST_CLAMP 3
#define TAU_SAMPLER_SHADOW_CMP 4
#define TAU_SAMPLER_COUNT 5

// debug views: one list, three readers (the C++ enum, the editor's dropdown, the runner's --view); ray views skip post
// label and key are only ever expanded by C++; values stay contiguous (the dropdown indexes by value)
#define TAU_DEBUG_VIEW_LIST(X)                                                                                         \
    X(OFF, 0, "Shaded", "shaded")                                                                                      \
    X(RAY_DISTANCE, 1, "Ray distance", "distance")                                                                     \
    X(RAY_NORMAL, 2, "Ray normal", "normal")                                                                           \
    X(RAY_INSTANCE, 3, "Ray instance", "instance")                                                                     \
    X(RAY_ALBEDO, 4, "Ray albedo", "albedo")                                                                           \
    X(RAY_ROUGHNESS, 5, "Ray roughness", "roughness")                                                                  \
    X(RAY_METALLIC, 6, "Ray metallic", "metallic")                                                                     \
    X(RAY_EMISSION, 7, "Ray emission", "emission")                                                                     \
    X(RAY_SHADING_NORMAL, 8, "Ray shading normal", "shading_normal")

#define TAU_DEBUG_VIEW_RAY_DISTANCE 1u
#define TAU_DEBUG_VIEW_RAY_NORMAL 2u
#define TAU_DEBUG_VIEW_RAY_INSTANCE 3u
#define TAU_DEBUG_VIEW_RAY_ALBEDO 4u
#define TAU_DEBUG_VIEW_RAY_ROUGHNESS 5u
#define TAU_DEBUG_VIEW_RAY_METALLIC 6u
#define TAU_DEBUG_VIEW_RAY_EMISSION 7u
#define TAU_DEBUG_VIEW_RAY_SHADING_NORMAL 8u

// meshlets (mesh_format.h): a triangle is named meshlet << TAU_MESHLET_TRIANGLE_BITS | triangle
#define TAU_MESHLET_MAX_VERTICES 64u
#define TAU_MESHLET_MAX_TRIANGLES 124u
#define TAU_MESHLET_TRIANGLE_BITS 7u

// TLAS instance masks
#define TAU_RAY_MASK_OPAQUE 0x01u
#define TAU_RAY_MASK_TRANSPARENT 0x02u

// Instance.flags
#define TAU_INSTANCE_MOVING 1u   // moved, added or re-materialed lately: no history on it (two frames)
#define TAU_INSTANCE_REMOVED 2u  // the slot holds no live instance: stored hits that name it are stale
#define TAU_INSTANCE_DEFORMED 4u // skinned: the previous pose sits at vertex + prev_vertex_offset
#define TAU_INSTANCE_DYNAMIC 8u  // a mover or character
#define TAU_INSTANCE_HIDDEN 16u  // its mesh renderer is inactive
#define TAU_INSTANCE_NO_SHADOW 32u

// SkinParams.flags
#define TAU_SKIN_FIRST 1u // the copy holds nothing yet: the previous pose takes this one

// Light.flags
#define TAU_LIGHT_SPOT 0x100u
#define TAU_LIGHT_NO_SHADOW 0x200u
#define TAU_LIGHT_RECT 0x400u
#define TAU_LIGHT_TUBE 0x800u
#define TAU_LIGHT_SHADOW_NONE 0xFFFFFFFFu

// MaterialRow.flags: the low two bits are the alpha mode (0 opaque, 1 mask, 2 blend)
#define TAU_MATERIAL_DOMAIN_MASK 3u
#define TAU_MATERIAL_DOMAIN_OPAQUE 0u
#define TAU_MATERIAL_DOMAIN_MASKED 1u
#define TAU_MATERIAL_DOMAIN_TRANSPARENT 2u
#define TAU_MATERIAL_DOMAIN_DECAL 3u
#define TAU_MATERIAL_DOUBLE_SIDED 4u

// MaterialRow.material_class: an index in the project's class list, NONE: not in it (a plain surface)
#define TAU_MATERIAL_CLASS_MAX 16u
#define TAU_MATERIAL_CLASS_NONE 0xFFFFFFFFu

// render target format aliases accepted by [RenderTarget("...")], the cooker expands this into its alias lookup
#define TAU_RENDER_TARGET_FORMATS(X)                                                                                   \
    X(Swapchain, VK_FORMAT_UNDEFINED)                                                                                  \
    X(RGBA8_SRGB, VK_FORMAT_R8G8B8A8_SRGB)                                                                             \
    X(RGBA8_UNORM, VK_FORMAT_R8G8B8A8_UNORM)                                                                           \
    X(RGBA16_FLOAT, VK_FORMAT_R16G16B16A16_SFLOAT)                                                                     \
    X(RG16_FLOAT, VK_FORMAT_R16G16_SFLOAT)                                                                             \
    X(R8_UNORM, VK_FORMAT_R8_UNORM)                                                                                    \
    X(R32_UINT, VK_FORMAT_R32_UINT)

// a texture or block slot holding nothing (renderer_constants.h BINDLESS_NULL_HANDLE)
#define TAU_NULL_HANDLE 0xffffffffu
