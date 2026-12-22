#include "tau/assets/font.h"
#include "tau/assets/sound.h"
#include "tau/assets/texture.h"
#include "tau/components/reflect.h"
#include "tau/components/ui.h"
#include "tau/reflection.h"
#include "tau/ui/document.h"

namespace tau::reflection
{
    namespace
    {
        using namespace ui;

        bool sized(const length_t& l) { return l.unit != unit_e::AUTO; }
        bool held(const ui_marker_t& m) { return m.keep_in_view; }
        bool slides(const content_t& c) { return c.control == control_e::SLIDER; }
    } // namespace

    void reflect_ui(types_t& types)
    {
        enumeration<unit_e>(types)
            .value<unit_e::AUTO>(label("Auto"), tooltip("As large as what is inside"))
            .value<unit_e::PIXELS>(label("Pixels"), tooltip("At the document's reference size"))
            .value<unit_e::PERCENT>(label("Percent"), tooltip("Of the parent's inside"))
            .value<unit_e::GROW>(label("Grow"), tooltip("Its share of what the others leave"));
        enumeration<stack_e>(types)
            .value<stack_e::COLUMN>(label("Column"))
            .value<stack_e::ROW>(label("Row"))
            .value<stack_e::OVERLAY>(label("Overlay"), tooltip("Over one another, each at its anchor"));
        enumeration<justify_e>(types)
            .value<justify_e::START>(label("Start"))
            .value<justify_e::CENTER>(label("Center"))
            .value<justify_e::END>(label("End"))
            .value<justify_e::SPREAD>(label("Spread"), tooltip("The free space between them"));
        enumeration<align_e>(types)
            .value<align_e::START>(label("Start"))
            .value<align_e::CENTER>(label("Center"))
            .value<align_e::END>(label("End"))
            .value<align_e::STRETCH>(label("Stretch"), tooltip("Auto sizes become the whole inside"));
        enumeration<fit_e>(types)
            .value<fit_e::STRETCH>(label("Stretch"))
            .value<fit_e::CONTAIN>(label("Contain"), tooltip("Whole, in its proportions"))
            .value<fit_e::COVER>(label("Cover"), tooltip("The box full, in its proportions, the rest cut off"));
        enumeration<text_align_e>(types)
            .value<text_align_e::LEFT>(label("Left"))
            .value<text_align_e::CENTER>(label("Center"))
            .value<text_align_e::RIGHT>(label("Right"));
        enumeration<text_side_e>(types)
            .value<text_side_e::TOP>(label("Top"))
            .value<text_side_e::CENTER>(label("Center"))
            .value<text_side_e::BOTTOM>(label("Bottom"));

        enumeration<control_e>(types)
            .value<control_e::NONE>(label("None"))
            .value<control_e::BUTTON>(label("Button"))
            .value<control_e::TOGGLE>(label("Toggle"), tooltip("A click takes its value to the other end of its range"))
            .value<control_e::SLIDER>(label("Slider"), tooltip("Its value by dragging, or by left and right"))
            .value<control_e::CHOICE>(label("Choice"), tooltip("One of its items; a click opens its list, without one "
                                                               "it takes the next"))
            .value<control_e::HANDLE>(label("Handle"), tooltip("In a slider: lies at the value"))
            .value<control_e::LIST>(label("List"), tooltip("In a choice: over everything while it is open, its first "
                                                           "child once for each item"));

        structure<length_t>(types).field<&length_t::unit>().field<&length_t::value>(
            visible_if<&sized>, tooltip("Pixels, percent, or the share of what is left"));

        structure<layout_style_t>(types)
            .partial<&layout_style_t::set>()
            .field<&layout_style_t::stack>(tooltip("How it places its children"))
            .field<&layout_style_t::justify>(tooltip("Its children along the stack"))
            .field<&layout_style_t::align>(tooltip("Its children across the stack"))
            .field<&layout_style_t::width>()
            .field<&layout_style_t::height>()
            .field<&layout_style_t::gap>(units::PIXELS, step(0.5), tooltip("Between its children"))
            .field<&layout_style_t::padding>(units::PIXELS, step(0.5), tooltip("Left, top, right, bottom"))
            .field<&layout_style_t::min_size>(min(0.0), units::PIXELS, step(0.5))
            .field<&layout_style_t::max_size>(min(0.0), units::PIXELS, step(0.5), tooltip("0: any"))
            .field<&layout_style_t::anchor>(tooltip("In an overlay: 0, 0 is the left top corner, 1, 1 the right bottom "
                                                    "one, 0.5, 0.5 the middle"))
            .field<&layout_style_t::offset>(units::PIXELS, step(0.5), tooltip("In an overlay: from its anchor"))
            .field<&layout_style_t::clip>(tooltip("What is below it ends at its inside"))
            .field<&layout_style_t::scroll>(tooltip("What is longer than its inside along the stack is moved by the "
                                                    "wheel, the bar and the focus"));

        structure<box_style_t>(types)
            .partial<&box_style_t::set>()
            .field<&box_style_t::color>(color, range(0.0, 1.0))
            .field<&box_style_t::radii>(min(0.0), units::PIXELS, step(0.25),
                                        tooltip("From the left top corner clockwise"))
            .field<&box_style_t::border>(min(0.0), units::PIXELS, step(0.1), tooltip("Its width, inside the box"))
            .field<&box_style_t::border_color>(color, range(0.0, 1.0))
            .field<&box_style_t::shadow_color>(color, range(0.0, 1.0))
            .field<&box_style_t::shadow_offset>(units::PIXELS, step(0.25))
            .field<&box_style_t::shadow_blur>(min(0.0), units::PIXELS, step(0.25))
            .field<&box_style_t::image_color>(color, range(0.0, 1.0), tooltip("Multiplies the image"))
            .field<&box_style_t::image_fit>()
            .field<&box_style_t::fill_color>(color, range(0.0, 1.0),
                                             tooltip("Over the box from the left as far as the value: a progress bar"))
            .field<&box_style_t::bar_color>(color, range(0.0, 1.0),
                                            tooltip("The scroll bar, seen while not all of it is"))
            .field<&box_style_t::bar_width>(min(0.0), units::PIXELS, step(0.25));

        structure<text_style_t>(types)
            .partial<&text_style_t::set>()
            .field<&text_style_t::font>(tooltip("None: Inter"))
            .field<&text_style_t::size>(min(1.0), units::PIXELS, step(0.25))
            .field<&text_style_t::color>(color, range(0.0, 1.0))
            .field<&text_style_t::align>()
            .field<&text_style_t::side>(label("Vertical"))
            .field<&text_style_t::line_spacing>(min(0.0), tooltip("Times the font's"))
            .field<&text_style_t::letter_spacing>(tooltip("Of the text's size"), step(0.001))
            .field<&text_style_t::max_lines>(tooltip("The rest becomes an ellipsis; 0: any number"))
            .field<&text_style_t::fixed_digits>(tooltip("Every digit as wide as the widest: a running number stands "
                                                        "still"))
            .field<&text_style_t::outline>(min(0.0), units::PIXELS, step(0.05))
            .field<&text_style_t::outline_color>(color, range(0.0, 1.0))
            .field<&text_style_t::shadow_color>(color, range(0.0, 1.0))
            .field<&text_style_t::shadow_offset>(units::PIXELS, step(0.1))
            .field<&text_style_t::shadow_blur>(min(0.0), units::PIXELS, step(0.05));

        structure<effect_style_t>(types)
            .partial<&effect_style_t::set>()
            .field<&effect_style_t::opacity>(range(0.0, 1.0))
            .field<&effect_style_t::offset>(units::PIXELS, step(0.5))
            .field<&effect_style_t::scale>(min(0.0))
            .field<&effect_style_t::rotation>(units::RADIANS);

        using tween::ease_e;
        enumeration<ease_e>(types)
            .value<ease_e::LINEAR>()
            .value<ease_e::QUAD_IN>()
            .value<ease_e::QUAD_OUT>()
            .value<ease_e::QUAD_IN_OUT>()
            .value<ease_e::CUBIC_IN>()
            .value<ease_e::CUBIC_OUT>()
            .value<ease_e::CUBIC_IN_OUT>()
            .value<ease_e::QUART_IN>()
            .value<ease_e::QUART_OUT>()
            .value<ease_e::QUART_IN_OUT>()
            .value<ease_e::SINE_IN>()
            .value<ease_e::SINE_OUT>()
            .value<ease_e::SINE_IN_OUT>()
            .value<ease_e::EXPO_IN>()
            .value<ease_e::EXPO_OUT>()
            .value<ease_e::EXPO_IN_OUT>()
            .value<ease_e::CIRC_IN>()
            .value<ease_e::CIRC_OUT>()
            .value<ease_e::CIRC_IN_OUT>()
            .value<ease_e::BACK_IN>()
            .value<ease_e::BACK_OUT>()
            .value<ease_e::BACK_IN_OUT>()
            .value<ease_e::ELASTIC_IN>()
            .value<ease_e::ELASTIC_OUT>()
            .value<ease_e::ELASTIC_IN_OUT>()
            .value<ease_e::BOUNCE_IN>()
            .value<ease_e::BOUNCE_OUT>()
            .value<ease_e::BOUNCE_IN_OUT>();

        structure<motion_style_t>(types)
            .partial<&motion_style_t::set>()
            .field<&motion_style_t::time>(min(0.0), units::SECONDS, step(0.005),
                                          tooltip("Its values take to a state's and back; 0: at once"))
            .field<&motion_style_t::ease>()
            .field<&motion_style_t::delay>(min(0.0), units::SECONDS, step(0.005),
                                           tooltip("Before it comes in from its hidden values"));

        structure<sound_style_t>(types)
            .partial<&sound_style_t::set>()
            .field<&sound_style_t::focus>(tooltip("The pointer, the keys or the pad came onto the control"))
            .field<&sound_style_t::click>()
            .field<&sound_style_t::change>(tooltip("A slider's, each step"));

        structure<style_t>(types)
            .field<&style_t::layout>(tooltip("Its size, and how it places its children"))
            .field<&style_t::box>()
            .field<&style_t::text>(tooltip("What is not set comes from the parent"))
            .field<&style_t::effect>(tooltip("Over it and all below it, without changing the layout"))
            .field<&style_t::motion>(tooltip("How its values go to a state's and back"))
            .field<&style_t::sound>(tooltip("A control's"));

        structure<content_t>(types)
            .partial<&content_t::set>()
            .field<&content_t::text>()
            .field<&content_t::image>()
            .field<&content_t::value>(tooltip("Within its range: how far the fill reaches, what a control changes"))
            .field<&content_t::visible>(tooltip("Off: it takes no room either"))
            .field<&content_t::control>(tooltip("What the player can do with it"))
            .field<&content_t::enabled>(tooltip("Off: it and all below it do nothing"))
            .field<&content_t::range>(tooltip("What the value goes from and to"))
            .field<&content_t::step>(visible_if<&slides>, min(0.0), tooltip("Its values lie this far apart; 0: any"))
            .field<&content_t::items>(tooltip("Its first child once for each, as that one's text; a choice's options"))
            .field<&content_t::pointer>(tooltip("Off: the pointer goes through it and all below it"));

        structure<override_t>(types)
            .field<&override_t::element>(tooltip("Its name in the document, \"row/label\" for one within another "
                                                 "document in it"))
            .field<&override_t::content>()
            .field<&override_t::style>(tooltip("Over the element's own"))
            .field<&override_t::own>(label("Values"));

        structure<element_t>(types)
            .field<&element_t::name>(tooltip("What code and overrides call it"))
            .field<&element_t::content>()
            .field<&element_t::style>()
            .field<&element_t::own>(label("Values"), tooltip("Over its style"))
            .field<&element_t::document>(tooltip("Another document whose root takes this element's place"))
            .field<&element_t::overrides>(tooltip("Changes to that document's elements"))
            .field<&element_t::children>();

        data_type<ui_style_t>(types, icon("ui_style"), tooltip("Values UI elements share"))
            .field<&ui_style_t::base>(tooltip("What this one does not set comes from there"))
            .field<&ui_style_t::style>(label("Values"))
            .field<&ui_style_t::on>(tooltip("Over the values while the control is on: a toggle, an open choice, the "
                                            "picked item. An element takes the states of the control it lies in"))
            .field<&ui_style_t::focused>(tooltip("Under the pointer, or where the keys or the pad are"))
            .field<&ui_style_t::pressed>()
            .field<&ui_style_t::disabled>()
            .field<&ui_style_t::hidden>(tooltip("While it is gone: it comes from there when it is shown and goes there "
                                                "before it is hidden or closed, over its motion's time"));
        data_type<ui_document_t>(types, icon("ui_document"), tooltip("Text, boxes and images over the view"))
            .field<&ui_document_t::reference>(min(1.0), units::PIXELS, step(1.0),
                                              tooltip("Its lengths are pixels of an output this large, others scale "
                                                      "them"))
            .field<&ui_document_t::modal>(tooltip("While it is shown it alone has the input: the pointer is free, the "
                                                  "game's actions and documents below it see nothing"))
            .field<&ui_document_t::root>(tooltip("Fills the output where its size is auto"));

        component<ui_screen_t>(types, icon("ui_screen"), tooltip("Shows a UI document over the view in Play"))
            .field<&ui_screen_t::document>()
            .field<&ui_screen_t::layer>(tooltip("Higher ones lie over lower ones"))
            .field<&ui_screen_t::visible>(tooltip("Off: hidden, what the game set stays"));
        component<ui_marker_t>(types, icon("ui_marker"),
                               tooltip("Shows a UI document at the entity's place in the view, in Play"))
            .field<&ui_marker_t::document>()
            .field<&ui_marker_t::layer>(tooltip("Higher ones lie over lower ones; a screen's is 0"))
            .field<&ui_marker_t::visible>(tooltip("Off: hidden, what the game set stays"))
            .field<&ui_marker_t::offset>(units::METRES, point(point_space_e::LOCAL),
                                         tooltip("From the entity, in its space"))
            .field<&ui_marker_t::range>(min(0.0), units::METRES, tooltip("Seen from this near; 0: from anywhere"))
            .field<&ui_marker_t::keep_in_view>(tooltip("Out of the view: held at its edge"))
            .field<&ui_marker_t::margin>(visible_if<&held>, min(0.0), units::PIXELS, step(0.5),
                                         tooltip("From the view's edge"));
    }
} // namespace tau::reflection
