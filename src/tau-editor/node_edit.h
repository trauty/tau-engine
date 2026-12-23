#pragma once

#include "imgui.h"
#include "tau/defines.h"
#include "tau/nodes/graph.h"
#include "tau/nodes/library.h"
#include "tau/nodes/types.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace tau { struct world_t; }

// parts of a node editor for graphs of nodes::, whoever owns them: their values as widgets, their colours, a search
namespace tau::editor::node_edit
{
    // of a link and its pins
    ImU32 color_of(nodes::type_e type);
    // of a group's frame
    ImU32 color_of(nodes::tint_e tint);
    // in words: "Number", "Colour"
    const char* label_of(nodes::type_e type);
    // "edge_color": "Edge color"
    std::string label_of(std::string_view name);

    // an input's own value, whether it has a widget, how many rows high it is on a node; true: changed. compact: there
    bool has_value(const nodes::pin_t& pin);
    f32 lines_of(nodes::type_e type);
    bool draw_value(world_t& world, const nodes::pin_t& pin, nodes::node_t& node, bool compact = false);

    // an exposed value, or what is set over it: by the input's type
    bool draw_value(world_t& world, const char* label, const nodes::input_t& input, nodes::input_t& value,
                    bool compact = false);
    bool draw_value(world_t& world, const char* label, const nodes::input_t& input, nodes::value_t& value,
                    bool compact = false);
    // what an exposed value is, as set over it
    nodes::value_t value_of(const nodes::input_t& input);
    // the kind of exposed value for an input of this type, and one like the input as the node has it
    nodes::input_e exposed_as(const nodes::pin_t& pin, nodes::type_e type);

    struct entry_t
    {
        std::string group;
        std::string label;
        std::string tooltip;
    };
    // a popup to pick one of them by typing or from its group; open() once, then each frame
    struct search_t
    {
        char text[64] = {};
        size_t at = 0;
        bool opening = false;

        void open();
        // the picked one's index
        std::optional<size_t> draw(const char* id, std::span<const entry_t> entries);
    };
} // namespace tau::editor::node_edit
