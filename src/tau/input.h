#pragma once

#include "tau/defines.h"
#include "tau/hash.h"
#include "tau/math.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

union SDL_Event;

namespace tau { struct world_t; }

// input: actions a game declares with TAU_ACTION and polls in its systems; raw keys and mouse for the engine and editor
// every pad drives the same actions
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

    // positions: SOUTH is A on an Xbox pad, Cross on a PlayStation one, B on a Nintendo one (display_name)
    enum class pad_button_e : u8
    {
        SOUTH = 0,
        EAST,
        WEST,
        NORTH,
        BACK,
        START,
        LEFT_STICK_CLICK,
        RIGHT_STICK_CLICK,
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        DPAD_UP,
        DPAD_DOWN,
        DPAD_LEFT,
        DPAD_RIGHT,
        // share / microphone / capture
        MISC,
        LEFT_PADDLE_1,
        LEFT_PADDLE_2,
        RIGHT_PADDLE_1,
        RIGHT_PADDLE_2,
        TOUCHPAD,
        COUNT
    };

    enum class stick_e : u8
    {
        LEFT = 0,
        RIGHT,
        COUNT
    };

    // sticks + right / + up, -1 to 1; triggers 0 to 1
    enum class pad_axis_e : u8
    {
        LEFT_X = 0,
        LEFT_Y,
        RIGHT_X,
        RIGHT_Y,
        LEFT_TRIGGER,
        RIGHT_TRIGGER,
        COUNT
    };

    // what a binding reads: all + right / + up
    enum class source_e : u8
    {
        NONE,
        // held: 1 while down, an axis or stick as far as it is pushed
        KEY,
        MOUSE_BUTTON,
        PAD_BUTTON,
        PAD_AXIS,
        // both axes of a stick
        PAD_STICK,
        // motion: the mouse in pixels (MOUSE both axes), scroll in notches
        MOUSE,
        MOUSE_X,
        MOUSE_Y,
        SCROLL,
    };

    struct binding_t
    {
        source_e source = source_e::NONE;
        // key_e / mouse_button_e / pad_button_e / pad_axis_e / stick_e
        u8 code = 0;
        // what one unit of the source adds to the action's value; PAD_STICK and MOUSE: per component
        // a BUTTON on an axis or scroll: scale.x's sign is the way that counts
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
        constexpr binding_t(pad_button_e button, vec2 scale_ = {1.0f, 0.0f})
            : source(source_e::PAD_BUTTON), code(static_cast<u8>(button)), scale(scale_)
        {
        }
        constexpr binding_t(pad_axis_e axis, vec2 scale_ = {1.0f, 0.0f})
            : source(source_e::PAD_AXIS), code(static_cast<u8>(axis)), scale(scale_)
        {
        }
        constexpr binding_t(stick_e stick, vec2 scale_ = {1.0f, 1.0f})
            : source(source_e::PAD_STICK), code(static_cast<u8>(stick)), scale(scale_)
        {
        }
        constexpr binding_t(source_e source_, vec2 scale_) : source(source_), scale(scale_) {}

        static constexpr binding_t mouse(vec2 scale = {1.0f, 1.0f}) { return {source_e::MOUSE, scale}; }
        static constexpr binding_t mouse_x(vec2 scale = {1.0f, 0.0f}) { return {source_e::MOUSE_X, scale}; }
        static constexpr binding_t mouse_y(vec2 scale = {1.0f, 0.0f}) { return {source_e::MOUSE_Y, scale}; }
        static constexpr binding_t scroll(vec2 scale = {1.0f, 0.0f}) { return {source_e::SCROLL, scale}; }

        // a key, a mouse or a pad button
        constexpr bool is_button() const
        { return source == source_e::KEY || source == source_e::MOUSE_BUTTON || source == source_e::PAD_BUTTON; }
        constexpr bool is_motion() const
        {
            return source == source_e::MOUSE || source == source_e::MOUSE_X || source == source_e::MOUSE_Y ||
                   source == source_e::SCROLL;
        }
        bool operator==(const binding_t& o) const
        { return source == o.source && code == o.code && scale.x == o.scale.x && scale.y == o.scale.y; }
    };

    enum class action_kind_e : u8
    {
        // pressed / held / released: buttons, an axis past half its way, a scroll notch
        BUTTON,
        // value(): what the held sources add up to, in [-1, 1]
        AXIS,
        // value_2d(): the same per component, at most length 1 (WASD: four bindings; a stick: one)
        AXIS_2D,
        // value(): how far since the last poll's window (the frame, in FIXED the step), unclamped: mouse and scroll add
        // their motion, held sources scale units per second of wall clock (a camera turned by mouse or stick)
        MOTION,
        // value_2d(): the same per component
        MOTION_2D,
    };

    constexpr u32 MAX_BINDINGS = 16;

    // actions switched on and off together: inline constexpr action_set_t GAMEPLAY{"gameplay"}; the default one: {}
    struct action_set_t
    {
        u32 id = 0;
        constexpr action_set_t() = default;
        constexpr explicit action_set_t(std::string_view name) : id(hash_string(name)) {}
        bool operator==(const action_set_t&) const = default;
    };
    // the engine's own for UI documents: ui_confirm, ui_back, ui_left, ui_right, ui_up, ui_down, rebound like any. The
    // only set a modal document leaves on: a game's own menu actions belong in it too
    inline constexpr action_set_t UI_ACTIONS{"ui"};

    // TAU_ACTION's options, in this order: TAU_ACTION(move, AXIS_2D, .bindings = {{key_e::W, {0, 1}}, ...,
    // stick_e::LEFT})
    struct action_desc_t
    {
        // the action's identity: its handle is the name's hash, saved bindings name it
        const char* name = "";
        action_kind_e kind = action_kind_e::BUTTON;
        action_set_t set;
        // the defaults; unused slots NONE
        binding_t bindings[MAX_BINDINGS] = {};
    };

    // motion only moves MOTION kinds (scroll also taps a BUTTON), a whole stick or mouse needs a 2D kind
    constexpr bool fits(action_kind_e kind, const binding_t& binding)
    {
        const bool two = kind == action_kind_e::AXIS_2D || kind == action_kind_e::MOTION_2D;
        const bool motion = kind == action_kind_e::MOTION || kind == action_kind_e::MOTION_2D;
        switch (binding.source)
        {
        case source_e::PAD_STICK: return two;
        case source_e::MOUSE: return kind == action_kind_e::MOTION_2D;
        case source_e::MOUSE_X:
        case source_e::MOUSE_Y: return motion;
        case source_e::SCROLL: return motion || kind == action_kind_e::BUTTON;
        default: return true;
        }
    }
    constexpr bool fits(const action_desc_t& desc)
    {
        for (const binding_t& b : desc.bindings)
        {
            if (!fits(desc.kind, b)) { return false; }
        }
        return true;
    }

    struct action_t
    {
        u32 id = 0;
        bool operator==(const action_t&) const = default;
    };

    // TAU_ACTION's registrar; the same name again replaces the action (a hot reload's new library)
    // a game library's actions go at its unload, a binding set_bindings / load_bindings changed stays
    TAU_ENGINE_API action_t add_action(const action_desc_t& desc);

    // a world's polls: false / 0 while it is not simulating or the action's set is off; FIXED sees what happened since
    // the last fixed step (a press reaches one step; none from while the time scale was 0), the other stages this
    // frame's
    // a BUTTON's press before Play or before its set came on never counts, not as held either
    TAU_ENGINE_API bool pressed(const world_t& world, action_t action);
    TAU_ENGINE_API bool held(const world_t& world, action_t action);
    TAU_ENGINE_API bool released(const world_t& world, action_t action);
    TAU_ENGINE_API f32 value(const world_t& world, action_t action);
    TAU_ENGINE_API vec2 value_2d(const world_t& world, action_t action);

    // on at every Play; on again: from now, nothing that happened before reaches its actions (the key that closed a
    // menu)
    TAU_ENGINE_API void set_enabled(action_set_t set, bool enabled);
    TAU_ENGINE_API bool is_enabled(action_set_t set);

    // a stick's way from the middle, as one length: 0 up to dead_zone, 1 from full on, between them to the power curve
    // (above 1: finer around the middle)
    struct stick_shape_t
    {
        f32 dead_zone = 0.15f;
        f32 full = 0.95f;
        f32 curve = 1.0f;
        bool operator==(const stick_shape_t&) const = default;
    };

    // the player's, in the options (options.h)
    struct input_settings_t
    {
        // times the mouse's and the sticks' part of MOTION actions
        f32 mouse_sensitivity = 1.0f;
        f32 stick_sensitivity = 1.0f;
        stick_shape_t left_stick;
        stick_shape_t right_stick;
        bool operator==(const input_settings_t&) const = default;
    };
    TAU_ENGINE_API const input_settings_t& settings();
    TAU_ENGINE_API void set_settings(const input_settings_t& settings);
    // the game's own defaults, from TAU_ON_PLAY: what the player left alone follows them (every Play starts with the
    // engine's)
    TAU_ENGINE_API void set_default_settings(const input_settings_t& defaults);
    TAU_ENGINE_API const input_settings_t& default_settings();

    // what the player used last, for prompts; other pads count as XBOX
    enum class device_e : u8
    {
        KEYBOARD_MOUSE,
        PAD_XBOX,
        PAD_PLAYSTATION,
        PAD_NINTENDO,
    };
    // its pad unplugged: KEYBOARD_MOUSE
    TAU_ENGINE_API device_e last_device();
    // connected (a game may pause when one goes)
    TAU_ENGINE_API u32 pad_count();
    // the pad used last, low / high frequency motor 0 to 1, over what it still ran; nothing while the keyboard or
    // mouse was used last; stops with Play and with the input's focus
    TAU_ENGINE_API void rumble(const world_t& world, f32 low, f32 high, f32 seconds);

    // rebinding: the game's own menu lists, captures, changes and saves
    struct action_info_t
    {
        action_t action;
        std::string_view name;
        action_kind_e kind = action_kind_e::BUTTON;
        action_set_t set;
        std::span<const binding_t> bindings;
        std::span<const binding_t> defaults;
    };
    // in name order; valid until an action or binding changes
    TAU_ENGINE_API std::vector<action_info_t> actions();
    // the first key, button, scroll notch or axis pushed in the poll's window (a menu waiting for a binding), any
    // set's; mouse motion is never captured; scale.x: the way it went (1 or -1), a direction's binding is its own scale
    // times that
    TAU_ENGINE_API std::optional<binding_t> first_pressed(const world_t& world);
    // at most MAX_BINDINGS, those that fit its kind; an unknown action: ignored
    TAU_ENGINE_API void set_bindings(action_t action, std::span<const binding_t> bindings);
    TAU_ENGINE_API void reset_bindings(action_t action);
    // every action's
    TAU_ENGINE_API void reset_bindings();
    // the changed bindings as JSON, by action and binding names ("key:space", "mouse:left", "key:w*0,1", "pad:south",
    // "pad:left_stick"); options::save keeps them, a game with its own file may too
    TAU_ENGINE_API std::string save_bindings();
    // replaces what it names; unknown actions or bindings warn and are skipped (an action with none left keeps its
    // own; an empty list unbinds); false: not readable at all
    TAU_ENGINE_API bool load_bindings(std::string_view text);
    // the binding's stable name as save_bindings writes it, and back
    TAU_ENGINE_API std::string binding_name(const binding_t& binding);
    TAU_ENGINE_API std::optional<binding_t> parse_binding(std::string_view name);
    // a label for a menu: the keyboard layout's key name ("Z" for W on AZERTY), "Left Mouse", the last used pad's
    // "A" / "Cross", "Left Stick Up"
    // kind: its action's, a BUTTON's axis or scroll says which way
    TAU_ENGINE_API std::string display_name(const binding_t& binding, action_kind_e kind = action_kind_e::BUTTON);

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
    // pixels, + down as the position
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
        // closes the pads, before SDL goes
        void shutdown();

        // a frame's start: this frame's window opens
        void prepare_update();

        // filtered: UI took it; presses, motion and scroll dropped, releases, the mouse position, the sticks' and the
        // pads' coming and going still apply (no stuck keys)
        void process(const SDL_Event& event, bool filtered);

        // the simulating world: a fixed step consumed the step's window (or time stands still) / Play started (both
        // windows forget, every set on, the cursor NORMAL) / Play stopped (the cursor NORMAL, no rumble)
        void end_step();
        void begin_play();
        void end_play();

        // before a frame's systems. modal: a document has the input, the pointer is free (hidden: the keys or the pad
        // move through it), only UI_ACTIONS are polled; off again: from now, as a set
        void set_ui(bool modal, bool hidden);
        TAU_ENGINE_API bool ui_modal();
        // the UI took the mouse buttons' presses / the wheel's motion of this frame, actions do not see them
        void take_buttons();
        void take_scroll();

        // the editor: where the game view sits in the window; size 0: the whole window
        TAU_ENGINE_API void set_view_rect(vec2 offset, vec2 size);
        // the host hands the game the input (the editor: its view's focus), taking it back releases what is held; the
        // window's focus is tracked here
        TAU_ENGINE_API void set_view_focus(bool focused);
        // the host holds the pointer itself (the editor's fly camera), over the game's wish
        TAU_ENGINE_API void set_host_capture(bool capture);
        // the pointer is held now, by the game or the host
        TAU_ENGINE_API bool locked();
    } // namespace detail
} // namespace tau::input

// at namespace scope, also in a header: TAU_ACTION(jump, BUTTON, .set = GAMEPLAY, .bindings =
// {tau::input::key_e::SPACE, tau::input::pad_button_e::SOUTH}) defines `jump`, polled with tau::input::pressed(world,
// jump)
#define TAU_ACTION(action, kind_name, ...)                                                                             \
    inline constexpr tau::input::action_desc_t TAU_CAT(tau_action_desc_, action){                                      \
        .name = #action, .kind = tau::input::action_kind_e::kind_name __VA_OPT__(, ) __VA_ARGS__};                     \
    static_assert(tau::input::fits(TAU_CAT(tau_action_desc_, action)),                                                 \
                  "a binding doesn't fit the action's kind: mouse motion moves MOTION / MOTION_2D actions, a whole "   \
                  "stick needs AXIS_2D / MOTION_2D");                                                                  \
    inline const tau::input::action_t action = tau::input::add_action(TAU_CAT(tau_action_desc_, action))
