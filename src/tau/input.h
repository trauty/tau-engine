#pragma once

#include "tau/defines.h"
#include "tau/math.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

union SDL_Event;

namespace tau { struct world_t; }

// input: actions a game declares with TAU_ACTION and polls in its systems; raw keys and mouse for the engine and editor
namespace tau::input
{
    // physical keys (positions): W stays in place on any layout, display_name gives the layout's label
    enum class key_e : u32
    {
        UNKNOWN = 0,

        A,
        B,
        C,
        D,
        E,
        F,
        G,
        H,
        I,
        J,
        K,
        L,
        M,
        N,
        O,
        P,
        Q,
        R,
        S,
        T,
        U,
        V,
        W,
        X,
        Y,
        Z,

        NUM_0,
        NUM_1,
        NUM_2,
        NUM_3,
        NUM_4,
        NUM_5,
        NUM_6,
        NUM_7,
        NUM_8,
        NUM_9,

        ESCAPE,
        ENTER,
        TAB,
        BACKSPACE,
        SPACE,
        LEFT_SHIFT,
        RIGHT_SHIFT,
        LEFT_CTRL,
        RIGHT_CTRL,
        LEFT_ALT,
        RIGHT_ALT,

        LEFT,
        RIGHT,
        UP,
        DOWN,

        F1,
        F2,
        F3,
        F4,
        F5,
        F6,
        F7,
        F8,
        F9,
        F10,
        F11,
        F12,

        COUNT
    };

    enum class mouse_button_e : u8
    {
        LEFT = 0,
        MIDDLE,
        RIGHT,
        // the side buttons
        X1,
        X2,
        COUNT
    };

    // what a binding reads
    enum class source_e : u8
    {
        NONE,
        KEY,
        MOUSE_BUTTON,
        // the mouse's motion in pixels, scroll in notches (+ up)
        MOUSE_X,
        MOUSE_Y,
        SCROLL,
    };

    struct binding_t
    {
        source_e source = source_e::NONE;
        // key_e / mouse_button_e
        u8 code = 0;
        // what the binding adds to the action's value: keys and buttons while held, motion and scroll per unit
        vec2 scale = {1.0f, 0.0f};

        constexpr binding_t() = default;
        constexpr binding_t(key_e key, vec2 scale_ = {1.0f, 0.0f})
            : source(source_e::KEY), code(static_cast<u8>(key)), scale(scale_)
        {
        }
        constexpr binding_t(mouse_button_e button, vec2 scale_ = {1.0f, 0.0f})
            : source(source_e::MOUSE_BUTTON), code(static_cast<u8>(button)), scale(scale_)
        {
        }
        constexpr binding_t(source_e source_, vec2 scale_) : source(source_), scale(scale_) {}

        static constexpr binding_t mouse_x(vec2 scale = {1.0f, 0.0f}) { return {source_e::MOUSE_X, scale}; }
        static constexpr binding_t mouse_y(vec2 scale = {1.0f, 0.0f}) { return {source_e::MOUSE_Y, scale}; }
        static constexpr binding_t scroll(vec2 scale = {1.0f, 0.0f}) { return {source_e::SCROLL, scale}; }

        // a key or a mouse button
        constexpr bool is_button() const { return source == source_e::KEY || source == source_e::MOUSE_BUTTON; }
        bool operator==(const binding_t& o) const
        { return source == o.source && code == o.code && scale.x == o.scale.x && scale.y == o.scale.y; }
    };

    enum class action_kind_e : u8
    {
        // pressed / held / released
        BUTTON,
        // value(): held keys and buttons add their scale.x, clamped to [-1, 1]; motion and scroll add unclamped
        AXIS,
        // value_2d(): the same per component, the keys' and buttons' part at most length 1 (WASD: four bindings)
        AXIS_2D,
    };

    constexpr u32 MAX_BINDINGS = 8;

    // TAU_ACTION's options, in this order: TAU_ACTION(move, AXIS_2D, .bindings = {{key_e::W, {0, 1}}, ...})
    struct action_desc_t
    {
        // the action's identity: its handle is the name's hash, saved bindings name it
        const char* name = "";
        action_kind_e kind = action_kind_e::BUTTON;
        // the defaults; unused slots NONE
        binding_t bindings[MAX_BINDINGS] = {};
    };

    struct action_t
    {
        u32 id = 0;
        bool operator==(const action_t&) const = default;
    };

    // TAU_ACTION's registrar; the same name again replaces the action (a hot reload's new library)
    // a game library's actions go at its unload, a binding set_bindings / load_bindings changed stays
    TAU_ENGINE_API action_t add_action(const action_desc_t& desc);

    // a world's polls: false / 0 while it is not simulating; FIXED sees what happened since the last fixed step (a
    // press reaches one step), the other stages this frame's; Play start forgets presses before it
    TAU_ENGINE_API bool pressed(const world_t& world, action_t action);
    TAU_ENGINE_API bool held(const world_t& world, action_t action);
    TAU_ENGINE_API bool released(const world_t& world, action_t action);
    TAU_ENGINE_API f32 value(const world_t& world, action_t action);
    TAU_ENGINE_API vec2 value_2d(const world_t& world, action_t action);

    // rebinding: the game's own menu lists, captures, changes and saves
    struct action_info_t
    {
        action_t action;
        std::string_view name;
        action_kind_e kind = action_kind_e::BUTTON;
        std::span<const binding_t> bindings;
        std::span<const binding_t> defaults;
    };
    // in name order; valid until an action or binding changes
    TAU_ENGINE_API std::vector<action_info_t> actions();
    // the first key, mouse button or scroll notch pressed in the poll's window (a menu waiting for a binding);
    // motion is never captured
    TAU_ENGINE_API std::optional<binding_t> first_pressed(const world_t& world);
    // at most MAX_BINDINGS; an unknown action: ignored
    TAU_ENGINE_API void set_bindings(action_t action, std::span<const binding_t> bindings);
    TAU_ENGINE_API void reset_bindings(action_t action);
    // the changed bindings as JSON, by action and binding names ("key:space", "mouse:left", "key:w*0,1"); where it
    // is kept is the game's
    TAU_ENGINE_API std::string save_bindings();
    // replaces what it names; unknown actions or bindings warn and are skipped; false: not readable at all
    TAU_ENGINE_API bool load_bindings(std::string_view text);
    // the binding's stable name as save_bindings writes it, and back
    TAU_ENGINE_API std::string binding_name(const binding_t& binding);
    TAU_ENGINE_API std::optional<binding_t> parse_binding(std::string_view name);
    // a label for a menu: the keyboard layout's key name ("Z" for W on AZERTY), "Left Mouse", "Mouse X"
    TAU_ENGINE_API std::string display_name(const binding_t& binding);

    // raw, this frame's, for the engine and editor: game code polls actions
    TAU_ENGINE_API bool key_held(key_e key);
    // counted from events: a press and release within one frame is both
    TAU_ENGINE_API bool key_pressed(key_e key);
    TAU_ENGINE_API bool key_released(key_e key);
    TAU_ENGINE_API bool mouse_held(mouse_button_e button);
    TAU_ENGINE_API bool mouse_pressed(mouse_button_e button);
    TAU_ENGINE_API bool mouse_released(mouse_button_e button);

    // in the game view, from its top left: the editor's Play viewport, else the window; camera_system::screen_ray
    // takes it
    TAU_ENGINE_API vec2 mouse_position();
    // the game view's size in mouse_position's units
    TAU_ENGINE_API vec2 view_size();
    TAU_ENGINE_API bool mouse_in_view();
    TAU_ENGINE_API vec2 mouse_delta();
    // notches, + up
    TAU_ENGINE_API f32 scroll_delta();

    // what the game wants the pointer to do while it has the input
    enum class cursor_e : u8
    {
        NORMAL,
        // hidden, still free (the game draws its own)
        HIDDEN,
        // hidden and held, only its motion counts (mouse look)
        LOCKED,
    };

    // the game's wish, applied while it has the input; every Play starts NORMAL
    TAU_ENGINE_API void set_cursor(cursor_e cursor);
    TAU_ENGINE_API cursor_e cursor();
    // the game has the input: its window is focused and, in the editor, its view (Play focuses it, Escape or a click
    // outside gives it back, a click in it takes it again); without a window always
    TAU_ENGINE_API bool has_focus();

    namespace detail
    {
        void init();

        // a frame's start: this frame's window opens
        void prepare_update();

        // filtered: UI took it; presses, motion and scroll dropped, releases and the mouse position still apply (no
        // stuck keys)
        void process(const SDL_Event& event, bool filtered);

        // the simulating world: a fixed step consumed the step's window / Play started (both windows forget, the
        // cursor NORMAL) / Play stopped (the cursor NORMAL)
        void end_step();
        void begin_play();
        void end_play();

        // the editor: where the game view sits in the window; size 0: the whole window
        TAU_ENGINE_API void set_view_rect(vec2 offset, vec2 size);
        // the host hands the game the input (the editor: its view's focus); the window's focus is tracked here
        TAU_ENGINE_API void set_view_focus(bool focused);
        // the host holds the pointer itself (the editor's fly camera), over the game's wish
        TAU_ENGINE_API void set_host_capture(bool capture);
        // the pointer is held now, by the game or the host
        TAU_ENGINE_API bool locked();
    } // namespace detail
} // namespace tau::input

// at namespace scope, also in a header: TAU_ACTION(jump, BUTTON, .bindings = {tau::input::key_e::SPACE}) defines
// `jump`, polled with tau::input::pressed(world, jump)
#define TAU_ACTION(action, kind_name, ...)                                                                             \
    inline constexpr tau::input::action_desc_t TAU_CAT(tau_action_desc_, action){                                      \
        .name = #action, .kind = tau::input::action_kind_e::kind_name __VA_OPT__(, ) __VA_ARGS__};                     \
    inline const tau::input::action_t action = tau::input::add_action(TAU_CAT(tau_action_desc_, action))
