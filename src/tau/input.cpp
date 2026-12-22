#include "input.h"

#include "tau/components/reflect.h"
#include "tau/log.h"
#include "tau/modules.h"
#include "tau/os.h"
#include "tau/reflection.h"
#include "tau/reflection_json.h"
#include "tau/render/frame.h"
#include "tau/window.h"
#include "tau/world.h"
#include "tau/world_internal.h"

#include "json/json.hpp"
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_gamepad.h>
#include <SDL3/SDL_keyboard.h>
#include <SDL3/SDL_mouse.h>
#include <SDL3/SDL_scancode.h>
#include <SDL3/SDL_video.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>

namespace tau::input
{
    namespace
    {
        constexpr u32 KEY_COUNT = static_cast<u32>(key_e::COUNT);
        constexpr u32 MOUSE_COUNT = static_cast<u32>(mouse_button_e::COUNT);
        constexpr u32 PAD_BUTTON_COUNT = static_cast<u32>(pad_button_e::COUNT);
        constexpr u32 PAD_AXIS_COUNT = static_cast<u32>(pad_axis_e::COUNT);
        constexpr u32 STICK_COUNT = static_cast<u32>(stick_e::COUNT);
        constexpr u32 STICK_AXES = STICK_COUNT * 2;

        // whatever can be down has an index: keys, mouse buttons, pad buttons, each pad axis' + and - way
        constexpr u32 MOUSE_BASE = KEY_COUNT;
        constexpr u32 PAD_BASE = MOUSE_BASE + MOUSE_COUNT;
        constexpr u32 WAY_BASE = PAD_BASE + PAD_BUTTON_COUNT;
        constexpr u32 PAD_DOWN_COUNT = PAD_BUTTON_COUNT + PAD_AXIS_COUNT * 2;
        constexpr u32 DOWN_COUNT = PAD_BASE + PAD_DOWN_COUNT;

        // an axis as a button: pressed past the first, released below the second
        constexpr f32 STICK_PRESS = 0.5f;
        constexpr f32 STICK_RELEASE = 0.35f;
        constexpr f32 TRIGGER_PRESS = 0.3f;
        constexpr f32 TRIGGER_RELEASE = 0.2f;
        constexpr f32 TRIGGER_DEAD_ZONE = 0.05f;
        // pixels in a frame that count as using the mouse (a knocked desk does not)
        constexpr f64 MOUSE_USED = 4.0;

        // a point in the event stream: events so far, the motion's sums (pixels, + down)
        struct mark_t
        {
            u64 event = 0;
            f64 x = 0.0;
            f64 y = 0.0;
            f64 scroll = 0.0;
        };

        // from its start until now
        struct window_t
        {
            mark_t start;
            std::optional<binding_t> first;
        };

        struct state_t
        {
            mark_t now;
            window_t frame;
            // since the last fixed step
            window_t step;
            // the event number of the last press / release
            std::array<u64, DOWN_COUNT> pressed_at{};
            std::array<u64, DOWN_COUNT> released_at{};
            // how many hold it (one per pad)
            std::array<u8, DOWN_COUNT> held{};
            // the press the UI took
            std::array<u64, MOUSE_COUNT> taken{};
            // a modal document has the input, up to here before it had
            bool modal = false;
            mark_t modal_end;
            vec2 raw_mouse;
            vec2 view_offset;
            vec2 view_size;
        };

        state_t g_state;

        constexpr u32 MAX_PADS = 8;

        struct pad_t
        {
            // null: a free slot
            SDL_Gamepad* handle = nullptr;
            SDL_JoystickID id = 0;
            SDL_GamepadType type = SDL_GAMEPAD_TYPE_UNKNOWN;
            // as sent, sticks + up
            std::array<f32, PAD_AXIS_COUNT> axes{};
            // buttons, then the axes' ways
            std::array<bool, PAD_DOWN_COUNT> down{};
        };

        struct pads_t
        {
            std::array<pad_t, MAX_PADS> slots;
            // of all pads, the furthest pushed, shaped; valid while not stale
            std::array<f32, PAD_AXIS_COUNT> axes{};
            bool stale = true;
            // the slot used last, -1: none, or it is gone
            i32 last = -1;
            // kept for labels after it is gone
            SDL_GamepadType last_type = SDL_GAMEPAD_TYPE_UNKNOWN;
        };

        pads_t g_pads;
        input_settings_t g_settings;
        input_settings_t g_default_settings;
        device_e g_device = device_e::KEYBOARD_MOUSE;

        // the game's wish against who has the input
        struct cursor_state_t
        {
            cursor_e wish = cursor_e::NORMAL;
            bool window_focus = true;
            bool view_focus = true;
            bool host_capture = false;
            // a modal document's, over the game's wish
            bool ui_free = false;
            bool ui_hidden = false;
            // what the window has now
            bool relative = false;
            bool hidden = false;
        };

        cursor_state_t g_cursor;

        void apply_cursor()
        {
            SDL_Window* window = window::handle();
            if (!window) { return; }
            const bool focus = g_cursor.window_focus && g_cursor.view_focus;
            const cursor_e wish = !g_cursor.ui_free    ? g_cursor.wish
                                  : g_cursor.ui_hidden ? cursor_e::HIDDEN
                                                       : cursor_e::NORMAL;
            const bool relative = g_cursor.host_capture || (focus && wish == cursor_e::LOCKED);
            const bool hidden = !relative && focus && wish == cursor_e::HIDDEN;
            if (relative != g_cursor.relative)
            {
                SDL_SetWindowRelativeMouseMode(window, relative);
                g_cursor.relative = relative;
            }
            if (hidden != g_cursor.hidden)
            {
                if (hidden) { SDL_HideCursor(); }
                else
                {
                    SDL_ShowCursor();
                }
                g_cursor.hidden = hidden;
            }
        }
        std::array<key_e, SDL_SCANCODE_COUNT> g_key_of{};
        std::array<SDL_Scancode, KEY_COUNT> g_scancode_of{};

        struct action_entry_t
        {
            u32 id = 0;
            std::string name;
            action_kind_e kind = action_kind_e::BUTTON;
            action_set_t set;
            // in actions_t::sets
            u32 set_slot = 0;
            std::vector<binding_t> defaults;
            // the override, else the defaults
            std::vector<binding_t> bindings;
            // the module holding the declaration
            void* owner = nullptr;
        };

        struct override_t
        {
            u32 id = 0;
            std::vector<binding_t> bindings;
        };

        struct set_entry_t
        {
            u32 id = 0;
            bool on = true;
            // when it came on
            mark_t since;
        };

        struct actions_t
        {
            // by id
            std::vector<action_entry_t> entries;
            // by id; outlive their action's library (a hot reload keeps a rebinding)
            std::vector<override_t> overrides;
            // never shrinks, the default set first
            std::vector<set_entry_t> sets{set_entry_t{}};
        };

        // static registrars run before main: a function-local static
        actions_t& registry()
        {
            static actions_t a;
            return a;
        }

        template <typename T>
        T* find_id(std::vector<T>& items, u32 id)
        {
            const auto it =
                std::lower_bound(items.begin(), items.end(), id, [](const T& e, u32 v) { return e.id < v; });
            return it != items.end() && it->id == id ? &*it : nullptr;
        }

        const action_entry_t* find_action(action_t action) { return find_id(registry().entries, action.id); }

        u32 set_slot(action_set_t set)
        {
            std::vector<set_entry_t>& sets = registry().sets;
            for (u32 i = 0; i < sets.size(); i++)
            {
                if (sets[i].id == set.id) { return i; }
            }
            sets.push_back({.id = set.id});
            return static_cast<u32>(sets.size() - 1);
        }

        // the key names save_bindings writes, by key_e
        constexpr const char* KEY_NAMES[] = {
            "unknown",   "a",     "b",          "c",           "d",         "e",          "f",        "g",
            "h",         "i",     "j",          "k",           "l",         "m",          "n",        "o",
            "p",         "q",     "r",          "s",           "t",         "u",          "v",        "w",
            "x",         "y",     "z",          "0",           "1",         "2",          "3",        "4",
            "5",         "6",     "7",          "8",           "9",         "escape",     "enter",    "tab",
            "backspace", "space", "left_shift", "right_shift", "left_ctrl", "right_ctrl", "left_alt", "right_alt",
            "left",      "right", "up",         "down",        "f1",        "f2",         "f3",       "f4",
            "f5",        "f6",    "f7",         "f8",          "f9",        "f10",        "f11",      "f12",
        };
        static_assert(std::size(KEY_NAMES) == KEY_COUNT);

        constexpr const char* MOUSE_NAMES[] = {"left", "middle", "right", "x1", "x2"};
        constexpr const char* MOUSE_LABELS[] = {"Left Mouse", "Middle Mouse", "Right Mouse", "Mouse 4", "Mouse 5"};
        static_assert(std::size(MOUSE_NAMES) == MOUSE_COUNT && std::size(MOUSE_LABELS) == MOUSE_COUNT);

        struct pad_button_info_t
        {
            const char* name;
            // Xbox, PlayStation, Nintendo
            const char* labels[3];
            SDL_GamepadButton sdl;
        };

        // by pad_button_e; the face buttons' labels follow the pad (pad_label)
        constexpr pad_button_info_t PAD_BUTTONS[] = {
            {"south",             {"A", "Cross", "B"},                              SDL_GAMEPAD_BUTTON_SOUTH         },
            {"east",              {"B", "Circle", "A"},                             SDL_GAMEPAD_BUTTON_EAST          },
            {"west",              {"X", "Square", "Y"},                             SDL_GAMEPAD_BUTTON_WEST          },
            {"north",             {"Y", "Triangle", "X"},                           SDL_GAMEPAD_BUTTON_NORTH         },
            {"back",              {"Back", "Share", "Minus"},                       SDL_GAMEPAD_BUTTON_BACK          },
            {"start",             {"Start", "Options", "Plus"},                     SDL_GAMEPAD_BUTTON_START         },
            {"left_stick_click",  {"Left Stick Click", "L3", "Left Stick Click"},   SDL_GAMEPAD_BUTTON_LEFT_STICK    },
            {"right_stick_click", {"Right Stick Click", "R3", "Right Stick Click"}, SDL_GAMEPAD_BUTTON_RIGHT_STICK   },
            {"left_shoulder",     {"LB", "L1", "L"},                                SDL_GAMEPAD_BUTTON_LEFT_SHOULDER },
            {"right_shoulder",    {"RB", "R1", "R"},                                SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER},
            {"dpad_up",           {"D-Pad Up", "D-Pad Up", "D-Pad Up"},             SDL_GAMEPAD_BUTTON_DPAD_UP       },
            {"dpad_down",         {"D-Pad Down", "D-Pad Down", "D-Pad Down"},       SDL_GAMEPAD_BUTTON_DPAD_DOWN     },
            {"dpad_left",         {"D-Pad Left", "D-Pad Left", "D-Pad Left"},       SDL_GAMEPAD_BUTTON_DPAD_LEFT     },
            {"dpad_right",        {"D-Pad Right", "D-Pad Right", "D-Pad Right"},    SDL_GAMEPAD_BUTTON_DPAD_RIGHT    },
            {"misc",              {"Share", "Microphone", "Capture"},               SDL_GAMEPAD_BUTTON_MISC1         },
            {"left_paddle_1",     {"Left Paddle 1", "Left Paddle 1", "Left SL"},    SDL_GAMEPAD_BUTTON_LEFT_PADDLE1  },
            {"left_paddle_2",     {"Left Paddle 2", "Left Paddle 2", "Left SR"},    SDL_GAMEPAD_BUTTON_LEFT_PADDLE2  },
            {"right_paddle_1",    {"Right Paddle 1", "Right Paddle 1", "Right SR"}, SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1 },
            {"right_paddle_2",    {"Right Paddle 2", "Right Paddle 2", "Right SL"}, SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2 },
            {"touchpad",          {"Touchpad", "Touchpad", "Touchpad"},             SDL_GAMEPAD_BUTTON_TOUCHPAD      },
        };
        static_assert(std::size(PAD_BUTTONS) == PAD_BUTTON_COUNT);

        struct pad_axis_info_t
        {
            const char* name;
            // the axis, its + way, its - way
            const char* labels[3];
        };

        // by pad_axis_e, SDL's order too; the triggers' labels follow the pad
        constexpr pad_axis_info_t PAD_AXES[] = {
            {"left_x",        {"Left Stick X", "Left Stick Right", "Left Stick Left"}   },
            {"left_y",        {"Left Stick Y", "Left Stick Up", "Left Stick Down"}      },
            {"right_x",       {"Right Stick X", "Right Stick Right", "Right Stick Left"}},
            {"right_y",       {"Right Stick Y", "Right Stick Up", "Right Stick Down"}   },
            {"left_trigger",  {"LT", "L2", "ZL"}                                        },
            {"right_trigger", {"RT", "R2", "ZR"}                                        },
        };
        static_assert(std::size(PAD_AXES) == PAD_AXIS_COUNT && SDL_GAMEPAD_AXIS_COUNT == PAD_AXIS_COUNT &&
                      SDL_GAMEPAD_AXIS_RIGHT_TRIGGER == static_cast<u32>(pad_axis_e::RIGHT_TRIGGER));

        constexpr const char* STICK_NAMES[] = {"left_stick", "right_stick"};
        constexpr const char* STICK_LABELS[] = {"Left Stick", "Right Stick"};
        static_assert(std::size(STICK_NAMES) == STICK_COUNT && std::size(STICK_LABELS) == STICK_COUNT);

        void build_scancode_tables()
        {
            g_key_of.fill(key_e::UNKNOWN);
            auto map = [](SDL_Scancode sc, key_e key)
            {
                g_key_of[sc] = key;
                g_scancode_of[static_cast<u32>(key)] = sc;
            };

            for (u32 i = 0; i < 26; i++)
            {
                map(static_cast<SDL_Scancode>(SDL_SCANCODE_A + i), static_cast<key_e>(static_cast<u32>(key_e::A) + i));
            }
            // SDL: 1..9 then 0
            map(SDL_SCANCODE_0, key_e::NUM_0);
            for (u32 i = 0; i < 9; i++)
            {
                map(static_cast<SDL_Scancode>(SDL_SCANCODE_1 + i),
                    static_cast<key_e>(static_cast<u32>(key_e::NUM_1) + i));
            }
            for (u32 i = 0; i < 12; i++)
            {
                map(static_cast<SDL_Scancode>(SDL_SCANCODE_F1 + i),
                    static_cast<key_e>(static_cast<u32>(key_e::F1) + i));
            }

            map(SDL_SCANCODE_ESCAPE, key_e::ESCAPE);
            map(SDL_SCANCODE_RETURN, key_e::ENTER);
            map(SDL_SCANCODE_TAB, key_e::TAB);
            map(SDL_SCANCODE_BACKSPACE, key_e::BACKSPACE);
            map(SDL_SCANCODE_SPACE, key_e::SPACE);
            map(SDL_SCANCODE_LSHIFT, key_e::LEFT_SHIFT);
            map(SDL_SCANCODE_RSHIFT, key_e::RIGHT_SHIFT);
            map(SDL_SCANCODE_LCTRL, key_e::LEFT_CTRL);
            map(SDL_SCANCODE_RCTRL, key_e::RIGHT_CTRL);
            map(SDL_SCANCODE_LALT, key_e::LEFT_ALT);
            map(SDL_SCANCODE_RALT, key_e::RIGHT_ALT);
            map(SDL_SCANCODE_LEFT, key_e::LEFT);
            map(SDL_SCANCODE_RIGHT, key_e::RIGHT);
            map(SDL_SCANCODE_UP, key_e::UP);
            map(SDL_SCANCODE_DOWN, key_e::DOWN);
        }

        bool valid(const binding_t& b)
        {
            switch (b.source)
            {
            case source_e::NONE: return false;
            case source_e::KEY: return b.code > 0 && b.code < KEY_COUNT;
            case source_e::MOUSE_BUTTON: return b.code < MOUSE_COUNT;
            case source_e::PAD_BUTTON: return b.code < PAD_BUTTON_COUNT;
            case source_e::PAD_AXIS: return b.code < PAD_AXIS_COUNT;
            case source_e::PAD_STICK: return b.code < STICK_COUNT;
            default: return true;
            }
        }

        // the way of an axis or scroll a BUTTON takes
        bool negative(const binding_t& b) { return b.scale.x != 0.0f ? b.scale.x < 0.0f : b.scale.y < 0.0f; }

        struct down_range_t
        {
            u32 first = 0;
            u32 count = 0;
        };

        // what a binding can hold down; none for motion
        down_range_t down_range(action_kind_e kind, const binding_t& b)
        {
            switch (b.source)
            {
            case source_e::KEY: return {b.code, 1};
            case source_e::MOUSE_BUTTON: return {MOUSE_BASE + b.code, 1};
            case source_e::PAD_BUTTON: return {PAD_BASE + b.code, 1};
            case source_e::PAD_AXIS:
                if (kind == action_kind_e::BUTTON) { return {WAY_BASE + b.code * 2u + (negative(b) ? 1u : 0u), 1}; }
                return {WAY_BASE + b.code * 2u, 2};
            case source_e::PAD_STICK: return {WAY_BASE + b.code * 4u, 4};
            default: return {};
            }
        }

        void press(u32 index, const binding_t& binding)
        {
            g_state.held[index]++;
            g_state.pressed_at[index] = ++g_state.now.event;
            for (window_t* w : {&g_state.frame, &g_state.step})
            {
                if (!w->first) { w->first = binding; }
            }
        }

        void release(u32 index)
        {
            g_state.held[index]--;
            g_state.released_at[index] = ++g_state.now.event;
        }

        void stop_rumble()
        {
            for (const pad_t& pad : g_pads.slots)
            {
                if (pad.handle) { SDL_RumbleGamepad(pad.handle, 0, 0, 0); }
            }
        }

        // the game lost the input
        void release_all()
        {
            for (u32 i = 0; i < DOWN_COUNT; i++)
            {
                if (g_state.held[i] == 0) { continue; }
                g_state.held[i] = 0;
                g_state.released_at[i] = ++g_state.now.event;
            }
            for (pad_t& pad : g_pads.slots) { pad.down.fill(false); }
            stop_rumble();
        }

        device_e device_of(SDL_GamepadType type)
        {
            switch (type)
            {
            case SDL_GAMEPAD_TYPE_PS3:
            case SDL_GAMEPAD_TYPE_PS4:
            case SDL_GAMEPAD_TYPE_PS5: return device_e::PAD_PLAYSTATION;
            case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO:
            case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_LEFT:
            case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT:
            case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_PAIR:
            case SDL_GAMEPAD_TYPE_GAMECUBE: return device_e::PAD_NINTENDO;
            default: return device_e::PAD_XBOX;
            }
        }

        // for a label: the last used pad's, else a connected one's
        SDL_GamepadType label_type()
        {
            if (g_pads.last_type != SDL_GAMEPAD_TYPE_UNKNOWN) { return g_pads.last_type; }
            for (const pad_t& pad : g_pads.slots)
            {
                if (pad.handle) { return pad.type; }
            }
            return SDL_GAMEPAD_TYPE_STANDARD;
        }

        const char* pad_label(pad_button_e button)
        {
            const SDL_GamepadType type = label_type();
            const pad_button_info_t& info = PAD_BUTTONS[static_cast<u32>(button)];
            // a GameCube pad's face buttons lie differently
            switch (SDL_GetGamepadButtonLabelForType(type, info.sdl))
            {
            case SDL_GAMEPAD_BUTTON_LABEL_A: return "A";
            case SDL_GAMEPAD_BUTTON_LABEL_B: return "B";
            case SDL_GAMEPAD_BUTTON_LABEL_X: return "X";
            case SDL_GAMEPAD_BUTTON_LABEL_Y: return "Y";
            default: return info.labels[static_cast<u32>(device_of(type)) - 1];
            }
        }

        void use_pad(u32 slot)
        {
            g_pads.last = static_cast<i32>(slot);
            g_pads.last_type = g_pads.slots[slot].type;
            g_device = device_of(g_pads.last_type);
        }

        // the length to the shape's curve, the direction kept
        vec2 shaped(vec2 v, const stick_shape_t& shape, bool curved)
        {
            const f32 len = std::sqrt(v.x * v.x + v.y * v.y);
            if (len <= shape.dead_zone || len <= 0.0f) { return {}; }
            f32 t = std::min((len - shape.dead_zone) / std::max(shape.full - shape.dead_zone, 1e-3f), 1.0f);
            if (curved && shape.curve != 1.0f) { t = std::pow(t, shape.curve); }
            return v * (t / len);
        }

        f32 shaped_trigger(f32 v)
        { return std::clamp((v - TRIGGER_DEAD_ZONE) / (1.0f - 2.0f * TRIGGER_DEAD_ZONE), 0.0f, 1.0f); }

        const stick_shape_t& shape_of(u32 stick) { return stick == 0 ? g_settings.left_stick : g_settings.right_stick; }

        void merge_axes()
        {
            g_pads.stale = false;
            g_pads.axes.fill(0.0f);
            for (const pad_t& pad : g_pads.slots)
            {
                if (!pad.handle) { continue; }
                for (u32 i = 0; i < STICK_COUNT; i++)
                {
                    f32* best = &g_pads.axes[i * 2];
                    const vec2 v = shaped({pad.axes[i * 2], pad.axes[i * 2 + 1]}, shape_of(i), true);
                    if (v.x * v.x + v.y * v.y > best[0] * best[0] + best[1] * best[1])
                    {
                        best[0] = v.x;
                        best[1] = v.y;
                    }
                }
                for (u32 i = STICK_AXES; i < PAD_AXIS_COUNT; i++)
                {
                    g_pads.axes[i] = std::max(g_pads.axes[i], shaped_trigger(pad.axes[i]));
                }
            }
        }

        f32 axis(u32 index)
        {
            // a stick is a state, no event brings it back to the middle when the focus goes
            if (!has_focus()) { return 0.0f; }
            if (g_pads.stale) { merge_axes(); }
            return g_pads.axes[index];
        }

        pad_t* find_pad(SDL_JoystickID id)
        {
            for (pad_t& pad : g_pads.slots)
            {
                if (pad.handle && pad.id == id) { return &pad; }
            }
            return nullptr;
        }

        u32 slot_of(const pad_t& pad) { return static_cast<u32>(&pad - g_pads.slots.data()); }

        void add_pad(SDL_JoystickID id)
        {
            if (find_pad(id)) { return; }
            for (pad_t& pad : g_pads.slots)
            {
                if (pad.handle) { continue; }
                SDL_Gamepad* handle = SDL_OpenGamepad(id);
                if (!handle)
                {
                    TAU_LOG_WARN("INPUT", "A gamepad could not be opened: {}", SDL_GetError());
                    return;
                }
                pad = {.handle = handle, .id = id, .type = SDL_GetGamepadType(handle)};
                g_pads.stale = true;
                const char* name = SDL_GetGamepadName(handle);
                TAU_LOG_INFO("INPUT", "Gamepad connected: {}", name ? name : "unnamed");
                return;
            }
            TAU_LOG_WARN("INPUT", "More than {} gamepads, one more ignored", MAX_PADS);
        }

        void set_down(pad_t& pad, u32 index, bool down, const binding_t& binding)
        {
            if (pad.down[index] == down) { return; }
            pad.down[index] = down;
            if (down) { press(PAD_BASE + index, binding); }
            else
            {
                release(PAD_BASE + index);
            }
        }

        void remove_pad(pad_t& pad)
        {
            for (u32 i = 0; i < PAD_DOWN_COUNT; i++) { set_down(pad, i, false, {}); }
            if (g_pads.last == static_cast<i32>(slot_of(pad)))
            {
                g_pads.last = -1;
                g_device = device_e::KEYBOARD_MOUSE;
            }
            SDL_CloseGamepad(pad.handle);
            pad = {};
            g_pads.stale = true;
        }

        void on_axis(pad_t& pad, u32 index, f32 value, bool filtered)
        {
            pad.axes[index] = value;
            g_pads.stale = true;

            // one way of an axis as a button
            const auto push = [&](u32 a, bool minus, f32 amount, f32 on, f32 off)
            {
                const u32 way = PAD_BUTTON_COUNT + a * 2 + (minus ? 1 : 0);
                const bool down = pad.down[way] ? amount >= off : amount >= on && !filtered;
                set_down(pad, way, down, binding_t(static_cast<pad_axis_e>(a), {minus ? -1.0f : 1.0f, 0.0f}));
            };

            bool used = false;
            if (index < STICK_AXES)
            {
                const u32 x = index & ~1u;
                const vec2 v = shaped({pad.axes[x], pad.axes[x + 1]}, shape_of(x / 2), false);
                push(x, false, v.x, STICK_PRESS, STICK_RELEASE);
                push(x, true, -v.x, STICK_PRESS, STICK_RELEASE);
                push(x + 1, false, v.y, STICK_PRESS, STICK_RELEASE);
                push(x + 1, true, -v.y, STICK_PRESS, STICK_RELEASE);
                used = v.x != 0.0f || v.y != 0.0f;
            }
            else
            {
                const f32 v = shaped_trigger(value);
                push(index, false, v, TRIGGER_PRESS, TRIGGER_RELEASE);
                used = v > 0.0f;
            }
            if (used && !filtered) { use_pad(slot_of(pad)); }
        }

        struct poll_t
        {
            // null: nothing to see
            const action_entry_t* action = nullptr;
            // the poll's window: since the frame / the last step, or since its set came on
            const mark_t* start = nullptr;
            // a BUTTON's presses before it don't count
            u64 set_since = 0;
        };

        poll_t poll_of(const world_t& world, action_t action)
        {
            if (!world.simulating()) { return {}; }
            const action_entry_t* e = find_action(action);
            if (!e) { return {}; }
            const set_entry_t& set = registry().sets[e->set_slot];
            const bool ui = set.id == UI_ACTIONS.id;
            if (!set.on || (g_state.modal && !ui)) { return {}; }
            const mark_t& window = world_access_t::in_fixed_step(world) ? g_state.step.start : g_state.frame.start;
            const mark_t& since = !ui && g_state.modal_end.event > set.since.event ? g_state.modal_end : set.since;
            return {e, since.event > window.event ? &since : &window, since.event};
        }

        // the UI has not taken its press
        bool counts(u32 index)
        {
            const u32 button = index - MOUSE_BASE;
            return button >= MOUSE_COUNT || g_state.taken[button] == 0 ||
                   g_state.taken[button] != g_state.pressed_at[index];
        }

        // since the mark, + right / + up
        vec2 motion_since(const mark_t& start, const binding_t& b)
        {
            const mark_t& now = g_state.now;
            const f32 x = static_cast<f32>(now.x - start.x);
            const f32 y = static_cast<f32>(start.y - now.y);
            switch (b.source)
            {
            case source_e::MOUSE: return vec2{b.scale.x * x, b.scale.y * y} * g_settings.mouse_sensitivity;
            case source_e::MOUSE_X: return b.scale * (x * g_settings.mouse_sensitivity);
            case source_e::MOUSE_Y: return b.scale * (y * g_settings.mouse_sensitivity);
            case source_e::SCROLL: return b.scale * static_cast<f32>(now.scroll - start.scroll);
            default: return {};
            }
        }

        // motion counts as a tap; for a BUTTON (scroll) when it goes the binding's way
        bool moved(const poll_t& p, const binding_t& b)
        {
            if (p.action->kind == action_kind_e::BUTTON)
            {
                const f64 notches = g_state.now.scroll - p.start->scroll;
                return negative(b) ? notches < 0.0 : notches > 0.0;
            }
            const vec2 v = motion_since(*p.start, b);
            return v.x != 0.0f || v.y != 0.0f;
        }

        // what a held source adds
        vec2 reach(const binding_t& b)
        {
            if (b.source == source_e::PAD_STICK)
            {
                return {b.scale.x * axis(b.code * 2u), b.scale.y * axis(b.code * 2u + 1u)};
            }
            if (b.source == source_e::PAD_AXIS) { return b.scale * axis(b.code); }
            const u32 index = down_range(action_kind_e::AXIS, b).first;
            return g_state.held[index] > 0 && counts(index) ? b.scale : vec2{};
        }

        bool on_stick(const binding_t& b)
        { return b.source == source_e::PAD_STICK || (b.source == source_e::PAD_AXIS && b.code < STICK_AXES); }

        vec2 value_of(const world_t& world, action_t action)
        {
            const poll_t p = poll_of(world, action);
            if (!p.action) { return {}; }
            const action_kind_e kind = p.action->kind;
            if (kind == action_kind_e::BUTTON) { return {held(world, action) ? 1.0f : 0.0f, 0.0f}; }

            if (kind == action_kind_e::MOTION || kind == action_kind_e::MOTION_2D)
            {
                vec2 amount, rate;
                for (const binding_t& b : p.action->bindings)
                {
                    if (b.is_motion()) { amount = amount + motion_since(*p.start, b); }
                    else
                    {
                        rate = rate + reach(b) * (on_stick(b) ? g_settings.stick_sensitivity : 1.0f);
                    }
                }
                // a hitch turns a held stick by no more than game time moves
                f32 seconds = world.tick().real_dt;
                if (!world_access_t::in_fixed_step(world))
                {
                    seconds = std::min(seconds, static_cast<f32>(world_t::MAX_FRAME_DT));
                }
                return amount + rate * seconds;
            }

            vec2 sum;
            for (const binding_t& b : p.action->bindings) { sum = sum + reach(b); }
            sum = {std::clamp(sum.x, -1.0f, 1.0f), std::clamp(sum.y, -1.0f, 1.0f)};
            if (kind == action_kind_e::AXIS) { return sum; }
            const f32 len = std::sqrt(sum.x * sum.x + sum.y * sum.y);
            return len > 1.0f ? sum * (1.0f / len) : sum;
        }

        std::vector<binding_t> used(std::span<const binding_t> bindings, action_kind_e kind, const char* action_name)
        {
            std::vector<binding_t> out;
            for (const binding_t& b : bindings)
            {
                if (!valid(b)) { continue; }
                if (!fits(kind, b))
                {
                    TAU_LOG_WARN("INPUT", "Action '{}': '{}' doesn't fit its kind, dropped", action_name,
                                 binding_name(b));
                    continue;
                }
                if (out.size() == MAX_BINDINGS)
                {
                    TAU_LOG_WARN("INPUT", "Action '{}': more than {} bindings, the rest dropped", action_name,
                                 MAX_BINDINGS);
                    break;
                }
                out.push_back(b);
            }
            return out;
        }

        // a game library's actions go with it; their overrides stay
        u32 remove_actions_of(void* module_base)
        {
            return static_cast<u32>(std::erase_if(registry().entries, [module_base](const action_entry_t& e)
                                                  { return e.owner == module_base; }));
        }

        const modules::unload_hook_registrar_t g_unload({"input action(s)", &remove_actions_of});

        // scaled per component, {1, 1} unless said
        bool is_2d(source_e source) { return source == source_e::PAD_STICK || source == source_e::MOUSE; }

        std::string format_f32(f32 v)
        {
            char buf[32];
            const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), v);
            return ec == std::errc() ? std::string(buf, end) : std::string("0");
        }

        bool parse_f32(std::string_view text, f32& out)
        {
            const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
            return ec == std::errc() && end == text.data() + text.size();
        }
    } // namespace

    action_t add_action(const action_desc_t& desc)
    {
        const u32 id = hash_string(desc.name);
        actions_t& a = registry();

        action_entry_t entry;
        entry.id = id;
        entry.name = desc.name;
        entry.kind = desc.kind;
        entry.set = desc.set;
        entry.set_slot = set_slot(desc.set);
        entry.owner = os::module_base_of(&desc);
        entry.defaults = used(desc.bindings, desc.kind, desc.name);
        const override_t* o = find_id(a.overrides, id);
        entry.bindings = o ? used(o->bindings, desc.kind, desc.name) : entry.defaults;
        // the action changed its kind under them
        if (o && entry.bindings.empty() && !o->bindings.empty()) { entry.bindings = entry.defaults; }

        if (action_entry_t* existing = find_id(a.entries, id)) { *existing = std::move(entry); }
        else
        {
            const auto it = std::lower_bound(a.entries.begin(), a.entries.end(), id,
                                             [](const action_entry_t& e, u32 v) { return e.id < v; });
            a.entries.insert(it, std::move(entry));
        }
        return {id};
    }

    bool pressed(const world_t& world, action_t action)
    {
        const poll_t p = poll_of(world, action);
        if (!p.action) { return false; }
        for (const binding_t& b : p.action->bindings)
        {
            if (b.is_motion())
            {
                if (moved(p, b)) { return true; }
                continue;
            }
            const down_range_t r = down_range(p.action->kind, b);
            for (u32 i = r.first; i < r.first + r.count; i++)
            {
                if (g_state.pressed_at[i] > p.start->event && counts(i)) { return true; }
            }
        }
        return false;
    }

    bool held(const world_t& world, action_t action)
    {
        const poll_t p = poll_of(world, action);
        if (!p.action) { return false; }
        const u64 since = p.action->kind == action_kind_e::BUTTON ? p.set_since : 0;
        for (const binding_t& b : p.action->bindings)
        {
            if (b.is_motion())
            {
                if (moved(p, b)) { return true; }
                continue;
            }
            const down_range_t r = down_range(p.action->kind, b);
            for (u32 i = r.first; i < r.first + r.count; i++)
            {
                if (g_state.held[i] > 0 && g_state.pressed_at[i] > since && counts(i)) { return true; }
            }
        }
        return false;
    }

    bool released(const world_t& world, action_t action)
    {
        const poll_t p = poll_of(world, action);
        if (!p.action) { return false; }
        const u64 since = p.action->kind == action_kind_e::BUTTON ? p.set_since : 0;
        for (const binding_t& b : p.action->bindings)
        {
            if (b.is_motion())
            {
                if (moved(p, b)) { return true; }
                continue;
            }
            const down_range_t r = down_range(p.action->kind, b);
            for (u32 i = r.first; i < r.first + r.count; i++)
            {
                if (g_state.released_at[i] > p.start->event && g_state.pressed_at[i] > since && counts(i))
                {
                    return true;
                }
            }
        }
        return false;
    }

    f32 value(const world_t& world, action_t action) { return value_of(world, action).x; }

    vec2 value_2d(const world_t& world, action_t action) { return value_of(world, action); }

    void set_enabled(action_set_t set, bool enabled)
    {
        set_entry_t& e = registry().sets[set_slot(set)];
        if (enabled && !e.on) { e.since = g_state.now; }
        e.on = enabled;
    }

    bool is_enabled(action_set_t set) { return registry().sets[set_slot(set)].on; }

    const input_settings_t& settings() { return g_settings; }

    void set_settings(const input_settings_t& settings)
    {
        if (settings == g_settings) { return; }
        g_settings = settings;
        g_pads.stale = true;
    }

    const input_settings_t& default_settings() { return g_default_settings; }

    void set_default_settings(const input_settings_t& defaults)
    {
        if (defaults == g_default_settings) { return; }
        input_settings_t next = defaults;
        const nlohmann::json changed =
            reflection_json::diff(reflection::cref_of(g_settings), reflection::cref_of(g_default_settings));
        reflection_json::apply(reflection::ref_of(next), changed);
        g_default_settings = defaults;
        set_settings(next);
    }

    device_e last_device() { return g_device; }

    u32 pad_count()
    {
        return static_cast<u32>(std::count_if(g_pads.slots.begin(), g_pads.slots.end(),
                                              [](const pad_t& pad) { return pad.handle != nullptr; }));
    }

    void rumble(const world_t& world, f32 low, f32 high, f32 seconds)
    {
        if (!world.simulating() || !has_focus() || g_device == device_e::KEYBOARD_MOUSE || g_pads.last < 0) { return; }
        const auto motor = [](f32 v) { return static_cast<Uint16>(std::clamp(v, 0.0f, 1.0f) * 65535.0f); };
        SDL_RumbleGamepad(g_pads.slots[static_cast<u32>(g_pads.last)].handle, motor(low), motor(high),
                          static_cast<Uint32>(std::clamp(seconds, 0.0f, 60.0f) * 1000.0f));
    }

    std::vector<action_info_t> actions()
    {
        std::vector<action_info_t> out;
        for (const action_entry_t& e : registry().entries)
        {
            out.push_back({{e.id}, e.name, e.kind, e.set, e.bindings, e.defaults});
        }
        std::sort(out.begin(), out.end(),
                  [](const action_info_t& a, const action_info_t& b) { return a.name < b.name; });
        return out;
    }

    std::optional<binding_t> first_pressed(const world_t& world)
    {
        if (!world.simulating()) { return std::nullopt; }
        return world_access_t::in_fixed_step(world) ? g_state.step.first : g_state.frame.first;
    }

    void set_bindings(action_t action, std::span<const binding_t> bindings)
    {
        actions_t& a = registry();
        action_entry_t* e = find_id(a.entries, action.id);
        if (!e) { return; }

        e->bindings = used(bindings, e->kind, e->name.c_str());
        if (override_t* o = find_id(a.overrides, action.id)) { o->bindings = e->bindings; }
        else
        {
            const auto it = std::lower_bound(a.overrides.begin(), a.overrides.end(), action.id,
                                             [](const override_t& o, u32 v) { return o.id < v; });
            a.overrides.insert(it, {action.id, e->bindings});
        }
    }

    void reset_bindings(action_t action)
    {
        actions_t& a = registry();
        std::erase_if(a.overrides, [action](const override_t& o) { return o.id == action.id; });
        if (action_entry_t* e = find_id(a.entries, action.id)) { e->bindings = e->defaults; }
    }

    void reset_bindings()
    {
        actions_t& a = registry();
        a.overrides.clear();
        for (action_entry_t& e : a.entries) { e.bindings = e.defaults; }
    }

    std::string save_bindings()
    {
        actions_t& a = registry();
        nlohmann::json out = nlohmann::json::object();
        for (const override_t& o : a.overrides)
        {
            // a removed action's override has no name to save under
            const action_entry_t* e = find_id(a.entries, o.id);
            if (!e) { continue; }
            nlohmann::json list = nlohmann::json::array();
            for (const binding_t& b : o.bindings) { list.push_back(binding_name(b)); }
            out[e->name] = std::move(list);
        }
        return out.dump(4);
    }

    bool load_bindings(std::string_view text)
    {
        const nlohmann::json in = nlohmann::json::parse(text.begin(), text.end(), nullptr, false);
        if (in.is_discarded() || !in.is_object())
        {
            TAU_LOG_WARN("INPUT", "Bindings: not a JSON object, nothing loaded");
            return false;
        }

        for (const auto& [name, list] : in.items())
        {
            const action_t action{hash_string(name)};
            const action_entry_t* e = find_action(action);
            if (!e || e->name != name)
            {
                TAU_LOG_WARN("INPUT", "Bindings: no action '{}', skipped", name);
                continue;
            }
            if (!list.is_array())
            {
                TAU_LOG_WARN("INPUT", "Bindings: '{}' is not a list, skipped", name);
                continue;
            }

            std::vector<binding_t> bindings;
            for (const nlohmann::json& item : list)
            {
                const std::optional<binding_t> b =
                    item.is_string() ? parse_binding(item.get<std::string>()) : std::nullopt;
                if (b) { bindings.push_back(*b); }
                else
                {
                    TAU_LOG_WARN("INPUT", "Bindings: '{}' has an unknown binding {}, skipped", name, item.dump());
                }
            }
            if (bindings.empty() && !list.empty()) { continue; }
            set_bindings(action, bindings);
        }
        return true;
    }

    std::string binding_name(const binding_t& binding)
    {
        if (!valid(binding)) { return "none"; }
        std::string out;
        switch (binding.source)
        {
        case source_e::KEY: out = std::string("key:") + KEY_NAMES[binding.code]; break;
        case source_e::MOUSE_BUTTON: out = std::string("mouse:") + MOUSE_NAMES[binding.code]; break;
        case source_e::PAD_BUTTON: out = std::string("pad:") + PAD_BUTTONS[binding.code].name; break;
        case source_e::PAD_AXIS: out = std::string("pad:") + PAD_AXES[binding.code].name; break;
        case source_e::PAD_STICK: out = std::string("pad:") + STICK_NAMES[binding.code]; break;
        case source_e::MOUSE: out = "mouse"; break;
        case source_e::MOUSE_X: out = "mouse_x"; break;
        case source_e::MOUSE_Y: out = "mouse_y"; break;
        case source_e::SCROLL: out = "scroll"; break;
        case source_e::NONE: return "none";
        }
        if (binding.scale.x != 1.0f || binding.scale.y != (is_2d(binding.source) ? 1.0f : 0.0f))
        {
            out += "*" + format_f32(binding.scale.x) + "," + format_f32(binding.scale.y);
        }
        return out;
    }

    std::optional<binding_t> parse_binding(std::string_view name)
    {
        vec2 scale = {1.0f, 0.0f};
        bool scaled = false;
        if (const size_t star = name.find('*'); star != std::string_view::npos)
        {
            const std::string_view s = name.substr(star + 1);
            const size_t comma = s.find(',');
            if (comma == std::string_view::npos || !parse_f32(s.substr(0, comma), scale.x) ||
                !parse_f32(s.substr(comma + 1), scale.y))
            {
                return std::nullopt;
            }
            name = name.substr(0, star);
            scaled = true;
        }
        const vec2 scale_2d = scaled ? scale : vec2{1.0f, 1.0f};

        if (name == "mouse") { return binding_t::mouse(scale_2d); }
        if (name == "mouse_x") { return binding_t::mouse_x(scale); }
        if (name == "mouse_y") { return binding_t::mouse_y(scale); }
        if (name == "scroll") { return binding_t::scroll(scale); }
        if (name.starts_with("key:"))
        {
            const std::string_view key = name.substr(4);
            for (u32 i = 1; i < KEY_COUNT; i++)
            {
                if (key == KEY_NAMES[i]) { return binding_t(static_cast<key_e>(i), scale); }
            }
        }
        if (name.starts_with("mouse:"))
        {
            const std::string_view button = name.substr(6);
            for (u32 i = 0; i < MOUSE_COUNT; i++)
            {
                if (button == MOUSE_NAMES[i]) { return binding_t(static_cast<mouse_button_e>(i), scale); }
            }
        }
        if (name.starts_with("pad:"))
        {
            const std::string_view part = name.substr(4);
            for (u32 i = 0; i < PAD_BUTTON_COUNT; i++)
            {
                if (part == PAD_BUTTONS[i].name) { return binding_t(static_cast<pad_button_e>(i), scale); }
            }
            for (u32 i = 0; i < PAD_AXIS_COUNT; i++)
            {
                if (part == PAD_AXES[i].name) { return binding_t(static_cast<pad_axis_e>(i), scale); }
            }
            for (u32 i = 0; i < STICK_COUNT; i++)
            {
                if (part == STICK_NAMES[i]) { return binding_t(static_cast<stick_e>(i), scale_2d); }
            }
        }
        return std::nullopt;
    }

    std::string display_name(const binding_t& binding, action_kind_e kind)
    {
        if (!valid(binding)) { return "None"; }
        // an axis or scroll a BUTTON takes: 1 its + way, 2 its - way
        const u32 way = kind == action_kind_e::BUTTON ? (negative(binding) ? 2 : 1) : 0;
        switch (binding.source)
        {
        case source_e::KEY:
        {
            const SDL_Keycode keycode = SDL_GetKeyFromScancode(g_scancode_of[binding.code], SDL_KMOD_NONE, false);
            const char* label = keycode != SDLK_UNKNOWN ? SDL_GetKeyName(keycode) : nullptr;
            if (label && *label) { return label; }
            return KEY_NAMES[binding.code];
        }
        case source_e::MOUSE_BUTTON: return MOUSE_LABELS[binding.code];
        case source_e::PAD_BUTTON: return pad_label(static_cast<pad_button_e>(binding.code));
        case source_e::PAD_AXIS:
            if (binding.code < STICK_AXES) { return PAD_AXES[binding.code].labels[way]; }
            return PAD_AXES[binding.code].labels[static_cast<u32>(device_of(label_type())) - 1];
        case source_e::PAD_STICK: return STICK_LABELS[binding.code];
        case source_e::MOUSE: return "Mouse";
        case source_e::MOUSE_X: return "Mouse X";
        case source_e::MOUSE_Y: return "Mouse Y";
        case source_e::SCROLL: return way == 0 ? "Scroll" : way == 1 ? "Scroll Up" : "Scroll Down";
        case source_e::NONE: break;
        }
        return "None";
    }

    bool key_held(key_e key) { return static_cast<u32>(key) < KEY_COUNT && g_state.held[static_cast<u32>(key)] > 0; }

    bool key_pressed(key_e key)
    {
        return static_cast<u32>(key) < KEY_COUNT &&
               g_state.pressed_at[static_cast<u32>(key)] > g_state.frame.start.event;
    }

    bool key_released(key_e key)
    {
        return static_cast<u32>(key) < KEY_COUNT &&
               g_state.released_at[static_cast<u32>(key)] > g_state.frame.start.event;
    }

    bool mouse_held(mouse_button_e button)
    { return static_cast<u32>(button) < MOUSE_COUNT && g_state.held[MOUSE_BASE + static_cast<u32>(button)] > 0; }

    bool mouse_pressed(mouse_button_e button)
    {
        return static_cast<u32>(button) < MOUSE_COUNT &&
               g_state.pressed_at[MOUSE_BASE + static_cast<u32>(button)] > g_state.frame.start.event;
    }

    bool mouse_released(mouse_button_e button)
    {
        return static_cast<u32>(button) < MOUSE_COUNT &&
               g_state.released_at[MOUSE_BASE + static_cast<u32>(button)] > g_state.frame.start.event;
    }

    vec2 mouse_position() { return g_state.raw_mouse - g_state.view_offset; }

    vec2 view_size()
    {
        if (g_state.view_size.x > 0.0f && g_state.view_size.y > 0.0f) { return g_state.view_size; }
        if (SDL_Window* window = window::handle())
        {
            int w = 0, h = 0;
            SDL_GetWindowSize(window, &w, &h);
            return {static_cast<f32>(w), static_cast<f32>(h)};
        }
        // headless: the output
        const VkExtent2D extent = renderer::frame::logical_extent();
        return {static_cast<f32>(extent.width), static_cast<f32>(extent.height)};
    }

    bool mouse_in_view()
    {
        const vec2 p = mouse_position();
        const vec2 size = view_size();
        return p.x >= 0.0f && p.y >= 0.0f && p.x < size.x && p.y < size.y;
    }

    vec2 mouse_delta()
    {
        const mark_t& start = g_state.frame.start;
        return {static_cast<f32>(g_state.now.x - start.x), static_cast<f32>(g_state.now.y - start.y)};
    }

    f32 scroll_delta() { return static_cast<f32>(g_state.now.scroll - g_state.frame.start.scroll); }

    void set_cursor(cursor_e cursor)
    {
        g_cursor.wish = cursor;
        apply_cursor();
    }

    cursor_e cursor() { return g_cursor.wish; }

    bool has_focus() { return !window::handle() || (g_cursor.window_focus && g_cursor.view_focus); }

    namespace detail
    {
        void init()
        {
            g_state = {};
            build_scancode_tables();
        }

        void shutdown()
        {
            for (pad_t& pad : g_pads.slots)
            {
                if (pad.handle) { remove_pad(pad); }
            }
        }

        void prepare_update() { g_state.frame = {g_state.now, std::nullopt}; }

        void process(const SDL_Event& event, bool filtered)
        {
            // an unfocused window's hover and clicks are not the game's
            filtered = filtered || !g_cursor.window_focus;
            switch (event.type)
            {
            case SDL_EVENT_WINDOW_FOCUS_GAINED:
            case SDL_EVENT_WINDOW_FOCUS_LOST:
                if (SDL_GetWindowFromEvent(&event) == window::handle())
                {
                    g_cursor.window_focus = event.type == SDL_EVENT_WINDOW_FOCUS_GAINED;
                    if (!g_cursor.window_focus) { release_all(); }
                    apply_cursor();
                }
                break;

            case SDL_EVENT_KEY_DOWN:
                if (!filtered && event.key.repeat == 0 && event.key.scancode < SDL_SCANCODE_COUNT)
                {
                    const key_e key = g_key_of[event.key.scancode];
                    const u32 index = static_cast<u32>(key);
                    if (key != key_e::UNKNOWN && !g_state.held[index])
                    {
                        press(index, binding_t(key));
                        g_device = device_e::KEYBOARD_MOUSE;
                    }
                }
                break;

            case SDL_EVENT_KEY_UP:
                if (event.key.scancode < SDL_SCANCODE_COUNT)
                {
                    // only a key that is down: pairs with its press
                    const u32 index = static_cast<u32>(g_key_of[event.key.scancode]);
                    if (index != 0 && g_state.held[index]) { release(index); }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (!filtered && event.button.button >= 1 && event.button.button <= MOUSE_COUNT)
                {
                    const u32 button = event.button.button - 1u;
                    if (!g_state.held[MOUSE_BASE + button])
                    {
                        press(MOUSE_BASE + button, binding_t(static_cast<mouse_button_e>(button)));
                        g_device = device_e::KEYBOARD_MOUSE;
                    }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (event.button.button >= 1 && event.button.button <= MOUSE_COUNT)
                {
                    const u32 index = MOUSE_BASE + event.button.button - 1u;
                    if (g_state.held[index]) { release(index); }
                }
                break;

            case SDL_EVENT_MOUSE_MOTION:
                // the position always (mouse_in_view over UI is false), the motion only for the game
                g_state.raw_mouse = {event.motion.x, event.motion.y};
                if (filtered) { break; }
                g_state.now.event++;
                g_state.now.x += event.motion.xrel;
                g_state.now.y += event.motion.yrel;
                if (std::abs(g_state.now.x - g_state.frame.start.x) + std::abs(g_state.now.y - g_state.frame.start.y) >=
                    MOUSE_USED)
                {
                    g_device = device_e::KEYBOARD_MOUSE;
                }
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                if (filtered || event.wheel.y == 0.0f) { break; }
                g_state.now.event++;
                g_state.now.scroll += event.wheel.y;
                g_device = device_e::KEYBOARD_MOUSE;
                for (window_t* w : {&g_state.frame, &g_state.step})
                {
                    if (!w->first) { w->first = binding_t::scroll({event.wheel.y > 0.0f ? 1.0f : -1.0f, 0.0f}); }
                }
                break;

            case SDL_EVENT_GAMEPAD_ADDED: add_pad(event.gdevice.which); break;

            case SDL_EVENT_GAMEPAD_REMOVED:
                if (pad_t* pad = find_pad(event.gdevice.which))
                {
                    TAU_LOG_INFO("INPUT", "Gamepad disconnected");
                    remove_pad(*pad);
                }
                break;

            case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
            case SDL_EVENT_GAMEPAD_BUTTON_UP:
            {
                pad_t* pad = find_pad(event.gbutton.which);
                if (!pad || (event.gbutton.down && filtered)) { break; }
                for (u32 i = 0; i < PAD_BUTTON_COUNT; i++)
                {
                    if (PAD_BUTTONS[i].sdl != event.gbutton.button) { continue; }
                    set_down(*pad, i, event.gbutton.down, binding_t(static_cast<pad_button_e>(i)));
                    if (event.gbutton.down) { use_pad(slot_of(*pad)); }
                    break;
                }
                break;
            }

            case SDL_EVENT_GAMEPAD_AXIS_MOTION:
                if (pad_t* pad = find_pad(event.gaxis.which); pad && event.gaxis.axis < PAD_AXIS_COUNT)
                {
                    const u32 index = event.gaxis.axis;
                    const f32 v = std::max(static_cast<f32>(event.gaxis.value) / 32767.0f, -1.0f);
                    // SDL: sticks + down
                    on_axis(*pad, index, index < STICK_AXES && (index & 1u) != 0 ? -v : v, filtered);
                }
                break;
            }
        }

        void set_ui(bool modal, bool hidden)
        {
            if (g_state.modal && !modal) { g_state.modal_end = g_state.frame.start; }
            g_state.modal = modal;
            if (g_cursor.ui_free == modal && g_cursor.ui_hidden == hidden) { return; }
            g_cursor.ui_free = modal;
            g_cursor.ui_hidden = hidden;
            apply_cursor();
        }

        bool ui_modal() { return g_state.modal; }

        void take_buttons()
        {
            for (u32 i = 0; i < MOUSE_COUNT; i++)
            {
                const u64 at = g_state.pressed_at[MOUSE_BASE + i];
                if (at > g_state.frame.start.event) { g_state.taken[i] = at; }
            }
        }

        void take_scroll()
        {
            g_state.frame.start.scroll = g_state.now.scroll;
            g_state.step.start.scroll = g_state.now.scroll;
        }

        void end_step() { g_state.step = {g_state.now, std::nullopt}; }

        void begin_play()
        {
            g_state.frame = {g_state.now, std::nullopt};
            g_state.step = g_state.frame;
            for (set_entry_t& set : registry().sets)
            {
                set.on = true;
                set.since = g_state.now;
            }
            if (SDL_Window* window = window::handle())
            {
                g_cursor.window_focus = (SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS) != 0;
            }
            g_cursor.wish = cursor_e::NORMAL;
            set_ui(false, false);
            g_state.modal_end = {};
            apply_cursor();
        }

        void end_play()
        {
            g_cursor.wish = cursor_e::NORMAL;
            set_ui(false, false);
            apply_cursor();
            stop_rumble();
        }

        void set_view_rect(vec2 offset, vec2 size)
        {
            g_state.view_offset = offset;
            g_state.view_size = size;
        }

        void set_view_focus(bool focused)
        {
            if (g_cursor.view_focus && !focused) { release_all(); }
            g_cursor.view_focus = focused;
            apply_cursor();
        }

        void set_host_capture(bool capture)
        {
            g_cursor.host_capture = capture;
            apply_cursor();
        }

        bool locked() { return g_cursor.relative; }
    } // namespace detail
} // namespace tau::input

namespace tau::reflection
{
    void reflect_input(types_t& types)
    {
        using shape_t = input::stick_shape_t;
        structure<shape_t>(types, label("Stick"))
            .field<&shape_t::dead_zone>(range(0.0, 0.9), tooltip("How far a stick moves before it counts"))
            .field<&shape_t::full>(range(0.1, 1.0), tooltip("Where it counts as pushed all the way"))
            .field<&shape_t::curve>(range(0.25, 4.0), tooltip("Above 1: finer around the middle"));
        using input_t = input::input_settings_t;
        structure<input_t>(types, label("Input"))
            .field<&input_t::mouse_sensitivity>(min(0.0))
            .field<&input_t::stick_sensitivity>(min(0.0))
            .field<&input_t::left_stick>()
            .field<&input_t::right_stick>();
    }
} // namespace tau::reflection
