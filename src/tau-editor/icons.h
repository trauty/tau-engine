#pragma once

#include "imgui.h"
#include "tau/defines.h"
#include "tau/ecs_fwd.h"

#include <string>
#include <string_view>

namespace tau::reflection { struct type_t; }

// the editor's icons by name: src/tau-editor/resources/icons.json maps names (a reflected type's icon attribute, an
// asset type's "asset.<key>", the editor's own "tool.move") to Phosphor glyphs, a Phosphor name works without an
// entry, anything else shows the fallback; glyphs are characters of the UI fonts (Regular merged in, Fill a font of
// its own), inline in labels or drawn at any size
namespace tau::editor::icons
{
    enum class style_e : u8
    {
        REGULAR,
        // on states: the active tool, a toggle that is on
        FILL,
    };

    // a glyph's UTF-8, empty without the icon font
    struct glyph_t
    {
        char text[4] = {};
        const char* c_str() const { return text; }
    };

    // after theme::init (the fonts)
    void init();
    // before the frame: a changed file is read again
    void update();

    glyph_t glyph(std::string_view name);
    // the glyph, a space and the text
    std::string label(std::string_view name, std::string_view text);

    // a type's icon attribute, its variant by value; the component fallback without one
    std::string_view of_type(const reflection::type_t& type, const void* value = nullptr);
    // the entity's most telling component: camera, light, a game component's, view link, character, rigidbody,
    // mesh, ..., collider, clip plane; "entity" for none
    std::string_view of_entity(ecs::registry_t& registry, ecs::entity_t entity);
    std::string asset_name(std::string_view type_key);

    // an icon's size beside text at the current font: a little larger than the font
    f32 size();
    // the glyph's ink centred on center, size as size()
    void draw(ImDrawList* draw, std::string_view name, ImVec2 center, f32 size, ImU32 color,
              style_e style = style_e::REGULAR);

    // the Theme window's Icons tab: the table's entries beside every glyph, a click assigns and saves
    void draw_tab();
} // namespace tau::editor::icons
