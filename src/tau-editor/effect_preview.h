#pragma once

#include "imgui.h"
#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"

#include <string_view>

// the particle graph's own look at the open effect: it alone over a floor of 1 m squares, over and over, in Play too,
// in a corner of the graph's canvas. No GI and no fog; the scene's sources of it play on beside it
namespace tau::editor::effect_preview
{
    // emission is in nits: how bright it looks depends on the light around it, what is lit looks the same in all
    enum class light_e : u8
    {
        INDOORS,
        DAYLIGHT,
        NIGHT,
        COUNT,
    };

    struct options_t
    {
        bool shown = true;
        // at UI scale 1; at most half of the canvas each way
        vec2 size = {360.0f, 270.0f};
        light_e light = light_e::INDOORS;
    };
    const options_t& options();
    // the saved ones (settings.cpp)
    void set_options(const options_t& options);
    std::string_view light_id(light_e light);

    void init();
    void shutdown();

    // how much of the canvas's right bottom corner it took when last drawn, with its margin; 0: not shown
    vec2 covered();
    // in the canvas's window, over that corner; the effect starts when it was not drawn the frame before
    void draw(asset_handle_t effect, ImVec2 canvas_min, ImVec2 canvas_max);
    // once a frame after the UI: moved on and rendered while drawn, else nothing of it stays but the empty world
    void update();
} // namespace tau::editor::effect_preview
