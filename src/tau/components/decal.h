#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

namespace tau
{
    struct material_t;

    enum class decal_receive_e : u8_t
    {
        // surfaces that never moved while simulating
        STATIC,
        // moved while simulating, or skinned
        DYNAMIC,
        ALL,
    };

    // paints a Decal-class material into the surfaces inside the entity's box: the unit cube scaled by the transform,
    // projecting along its -Z (the image faces +Z); a direct child of a mesh renderer paints only that renderer
    struct TAU_ENGINE_API decal_t
    {
        asset_t<material_t> material;
        f32 opacity = 1.0f;
        // cosine between the surface normal and the box's +Z where the decal is gone
        f32 angle_fade = 0.1f;
        // fades towards the box's ends over 1 / end_fade of its half depth
        f32 end_fade = 4.0f;
        decal_receive_e receive = decal_receive_e::STATIC;
        // higher on top, ties in a fixed order (by guid: kept across edits and reloads)
        i32_t layer = 0;
        // an emissive decal (not attached to a mesh renderer) is also a rect area light on its box's +Z face
        bool emits_light = true;
        // metres; 0: where its intensity/d^2 falls to ~82 lx, 2 to 64 m
        f32 light_range = 0.0f;
    };
} // namespace tau
