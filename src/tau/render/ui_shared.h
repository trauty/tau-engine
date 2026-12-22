#pragma once

// the UI pass's records for C++ and Slang (scalar layout), as gpu_structs.h's: apart from them, a change here cooks
// only the UI's shader again

#ifdef __cplusplus
    #include "tau/rhi/gpu_structs.h"

namespace tau::gpu
{
#endif

#define TAU_UI_BOX 0u
#define TAU_UI_GLYPH 1u
// UiQuad.state_kind
#define TAU_UI_KIND_SHIFT 28u
#define TAU_UI_STATE_MASK 0x0FFFFFFFu
#define TAU_UI_NO_TEXTURE 0xFFFFFFFFu
// PushConstants.texture_id: the target's size, width | height << 16
// PushConstants.custom_data: the target takes sRGB-encoded colours (its UNORM view)
#define TAU_UI_GAMMA_TARGET 1u

    struct UiQuad
    {
        // left, top, right, bottom in the state's pixels
        float4 rect;
        // the corners in the texture, unorm 2x16
        uint uv_min;
        uint uv_max;
        // sRGB, straight alpha, 8 bits each; border: a box's
        uint color;
        uint border_color;
        // a box's corners from the left top one clockwise, 1/8 pixels in 2x16 bits
        uint radii_top;
        uint radii_bottom;
        uint texture;
        uint state_kind;
        // a box's border width; how far a glyph is grown
        float border;
        // the edge's softness to either side
        float blur;
        // a glyph's distance from 0 to 1, pixels
        float range;
        uint _pad;
    };

    struct UiState
    {
        // output pixels
        float4 clip;
        // to the output's pixels: axis_x * x + axis_y * y + offset
        float2 axis_x;
        float2 axis_y;
        float2 offset;
        float opacity;
        float _pad;
    };

#ifdef __cplusplus
    static_assert(sizeof(UiQuad) == 64 && sizeof(UiState) == 48);
} // namespace tau::gpu
#endif
