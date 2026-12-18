#include "input.h"

#include "tau/log.h"
#include "tau/modules.h"
#include "tau/os.h"
#include "tau/render/frame.h"
#include "tau/window.h"
#include "tau/world.h"
#include "tau/world_internal.h"

#include "json/json.hpp"
#include <SDL3/SDL_events.h>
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
        constexpr u32 BUTTON_COUNT = KEY_COUNT + MOUSE_COUNT;

        // what happened in a span of events: presses and releases counted (saturating), motion summed
        struct window_t
        {
            std::array<u8, BUTTON_COUNT> presses{};
            std::array<u8, BUTTON_COUNT> releases{};
            vec2 motion;
            f32 scroll = 0.0f;
            std::optional<binding_t> first;
        };

        struct state_t
        {
            std::array<bool, BUTTON_COUNT> held{};
            // this frame's events
            window_t frame;
            // since the last fixed step
            window_t step;
            vec2 raw_mouse;
            vec2 view_offset;
            vec2 view_size;
        };

        state_t g_state;

        // the game's wish against who has the input
        struct cursor_state_t
        {
            cursor_e wish = cursor_e::NORMAL;
            bool window_focus = true;
            bool view_focus = true;
            bool host_capture = false;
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
            const bool relative = g_cursor.host_capture || (focus && g_cursor.wish == cursor_e::LOCKED);
            const bool hidden = !relative && focus && g_cursor.wish == cursor_e::HIDDEN;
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

        struct actions_t
        {
            // by id
            std::vector<action_entry_t> entries;
            // by id; outlive their action's library (a hot reload keeps a rebinding)
            std::vector<override_t> overrides;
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

        u32 button_index(const binding_t& b) { return b.source == source_e::KEY ? b.code : KEY_COUNT + b.code; }

        bool valid_button(const binding_t& b)
        {
            return (b.source == source_e::KEY && b.code > 0 && b.code < KEY_COUNT) ||
                   (b.source == source_e::MOUSE_BUTTON && b.code < MOUSE_COUNT);
        }

        void count(u8& c)
        {
            if (c < 255) { c++; }
        }

        void on_press(u32 index, const binding_t& binding)
        {
            g_state.held[index] = true;
            for (window_t* w : {&g_state.frame, &g_state.step})
            {
                count(w->presses[index]);
                if (!w->first) { w->first = binding; }
            }
        }

        void on_release(u32 index)
        {
            g_state.held[index] = false;
            count(g_state.frame.releases[index]);
            count(g_state.step.releases[index]);
        }

        // FIXED: since the last fixed step
        const window_t& window_of(const world_t& world)
        { return world_access_t::in_fixed_step(world) ? g_state.step : g_state.frame; }

        f32 amount(const window_t& w, const binding_t& b)
        {
            switch (b.source)
            {
            case source_e::MOUSE_X: return w.motion.x;
            case source_e::MOUSE_Y: return w.motion.y;
            case source_e::SCROLL: return w.scroll;
            default: return 0.0f;
            }
        }

        // motion and scroll count as a tap when they move the binding's way
        bool moved(const window_t& w, const binding_t& b)
        {
            const f32 a = amount(w, b);
            return a * b.scale.x > 0.0f || a * b.scale.y > 0.0f;
        }

        // the keys' and buttons' part, the motion's part
        void sum(const world_t& world, const action_entry_t& e, vec2& buttons, vec2& motion)
        {
            const window_t& w = window_of(world);
            for (const binding_t& b : e.bindings)
            {
                if (b.is_button())
                {
                    if (valid_button(b) && g_state.held[button_index(b)]) { buttons = buttons + b.scale; }
                }
                else
                {
                    motion = motion + b.scale * amount(w, b);
                }
            }
        }

        const action_entry_t* polled(const world_t& world, action_t action)
        { return world.simulating() ? find_action(action) : nullptr; }

        std::vector<binding_t> used(std::span<const binding_t> bindings, const char* action_name)
        {
            std::vector<binding_t> out;
            for (const binding_t& b : bindings)
            {
                if (b.source == source_e::NONE) { continue; }
                if (b.is_button() && !valid_button(b)) { continue; }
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
        entry.owner = os::module_base_of(&desc);
        for (const binding_t& b : desc.bindings)
        {
            if (b.source != source_e::NONE && (!b.is_button() || valid_button(b))) { entry.defaults.push_back(b); }
        }
        const override_t* o = find_id(a.overrides, id);
        entry.bindings = o ? o->bindings : entry.defaults;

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
        const action_entry_t* e = polled(world, action);
        if (!e) { return false; }
        const window_t& w = window_of(world);
        for (const binding_t& b : e->bindings)
        {
            if (b.is_button() ? w.presses[button_index(b)] > 0 : moved(w, b)) { return true; }
        }
        return false;
    }

    bool held(const world_t& world, action_t action)
    {
        const action_entry_t* e = polled(world, action);
        if (!e) { return false; }
        const window_t& w = window_of(world);
        for (const binding_t& b : e->bindings)
        {
            if (b.is_button() ? g_state.held[button_index(b)] : moved(w, b)) { return true; }
        }
        return false;
    }

    bool released(const world_t& world, action_t action)
    {
        const action_entry_t* e = polled(world, action);
        if (!e) { return false; }
        const window_t& w = window_of(world);
        for (const binding_t& b : e->bindings)
        {
            if (b.is_button() ? w.releases[button_index(b)] > 0 : moved(w, b)) { return true; }
        }
        return false;
    }

    f32 value(const world_t& world, action_t action)
    {
        const action_entry_t* e = polled(world, action);
        if (!e) { return 0.0f; }
        vec2 buttons, motion;
        sum(world, *e, buttons, motion);
        return std::clamp(buttons.x, -1.0f, 1.0f) + motion.x;
    }

    vec2 value_2d(const world_t& world, action_t action)
    {
        const action_entry_t* e = polled(world, action);
        if (!e) { return {}; }
        vec2 buttons, motion;
        sum(world, *e, buttons, motion);
        buttons = {std::clamp(buttons.x, -1.0f, 1.0f), std::clamp(buttons.y, -1.0f, 1.0f)};
        const f32 len = std::sqrt(buttons.x * buttons.x + buttons.y * buttons.y);
        if (len > 1.0f) { buttons = buttons * (1.0f / len); }
        return buttons + motion;
    }

    std::vector<action_info_t> actions()
    {
        std::vector<action_info_t> out;
        for (const action_entry_t& e : registry().entries)
        {
            out.push_back({{e.id}, e.name, e.kind, e.bindings, e.defaults});
        }
        std::sort(out.begin(), out.end(),
                  [](const action_info_t& a, const action_info_t& b) { return a.name < b.name; });
        return out;
    }

    std::optional<binding_t> first_pressed(const world_t& world)
    {
        if (!world.simulating()) { return std::nullopt; }
        return window_of(world).first;
    }

    void set_bindings(action_t action, std::span<const binding_t> bindings)
    {
        actions_t& a = registry();
        action_entry_t* e = find_id(a.entries, action.id);
        if (!e) { return; }

        e->bindings = used(bindings, e->name.c_str());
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
            set_bindings(action, bindings);
        }
        return true;
    }

    std::string binding_name(const binding_t& binding)
    {
        std::string out;
        switch (binding.source)
        {
        case source_e::KEY:
            out = binding.code < KEY_COUNT ? std::string("key:") + KEY_NAMES[binding.code] : "none";
            break;
        case source_e::MOUSE_BUTTON:
            out = binding.code < MOUSE_COUNT ? std::string("mouse:") + MOUSE_NAMES[binding.code] : "none";
            break;
        case source_e::MOUSE_X: out = "mouse_x"; break;
        case source_e::MOUSE_Y: out = "mouse_y"; break;
        case source_e::SCROLL: out = "scroll"; break;
        case source_e::NONE: return "none";
        }
        if (binding.scale.x != 1.0f || binding.scale.y != 0.0f)
        {
            out += "*" + format_f32(binding.scale.x) + "," + format_f32(binding.scale.y);
        }
        return out;
    }

    std::optional<binding_t> parse_binding(std::string_view name)
    {
        vec2 scale = {1.0f, 0.0f};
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
        }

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
        return std::nullopt;
    }

    std::string display_name(const binding_t& binding)
    {
        switch (binding.source)
        {
        case source_e::KEY:
        {
            if (binding.code == 0 || binding.code >= KEY_COUNT) { return "None"; }
            const SDL_Keycode keycode = SDL_GetKeyFromScancode(g_scancode_of[binding.code], SDL_KMOD_NONE, false);
            const char* label = keycode != SDLK_UNKNOWN ? SDL_GetKeyName(keycode) : nullptr;
            if (label && *label) { return label; }
            return KEY_NAMES[binding.code];
        }
        case source_e::MOUSE_BUTTON: return binding.code < MOUSE_COUNT ? MOUSE_LABELS[binding.code] : "None";
        case source_e::MOUSE_X: return "Mouse X";
        case source_e::MOUSE_Y: return "Mouse Y";
        case source_e::SCROLL: return "Scroll";
        case source_e::NONE: break;
        }
        return "None";
    }

    bool key_held(key_e key) { return static_cast<u32>(key) < KEY_COUNT && g_state.held[static_cast<u32>(key)]; }

    bool key_pressed(key_e key)
    { return static_cast<u32>(key) < KEY_COUNT && g_state.frame.presses[static_cast<u32>(key)] > 0; }

    bool key_released(key_e key)
    { return static_cast<u32>(key) < KEY_COUNT && g_state.frame.releases[static_cast<u32>(key)] > 0; }

    bool mouse_held(mouse_button_e button)
    { return static_cast<u32>(button) < MOUSE_COUNT && g_state.held[KEY_COUNT + static_cast<u32>(button)]; }

    bool mouse_pressed(mouse_button_e button)
    {
        return static_cast<u32>(button) < MOUSE_COUNT &&
               g_state.frame.presses[KEY_COUNT + static_cast<u32>(button)] > 0;
    }

    bool mouse_released(mouse_button_e button)
    {
        return static_cast<u32>(button) < MOUSE_COUNT &&
               g_state.frame.releases[KEY_COUNT + static_cast<u32>(button)] > 0;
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

    vec2 mouse_delta() { return g_state.frame.motion; }

    f32 scroll_delta() { return g_state.frame.scroll; }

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

        void prepare_update() { g_state.frame = {}; }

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
                    apply_cursor();
                }
                break;

            case SDL_EVENT_KEY_DOWN:
                if (!filtered && event.key.repeat == 0 && event.key.scancode < SDL_SCANCODE_COUNT)
                {
                    const key_e key = g_key_of[event.key.scancode];
                    const u32 index = static_cast<u32>(key);
                    if (key != key_e::UNKNOWN && !g_state.held[index]) { on_press(index, binding_t(key)); }
                }
                break;

            case SDL_EVENT_KEY_UP:
                if (event.key.scancode < SDL_SCANCODE_COUNT)
                {
                    // only a key that is down: pairs with its press
                    const u32 index = static_cast<u32>(g_key_of[event.key.scancode]);
                    if (index != 0 && g_state.held[index]) { on_release(index); }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (!filtered && event.button.button >= 1 && event.button.button <= MOUSE_COUNT)
                {
                    const u32 button = event.button.button - 1u;
                    if (!g_state.held[KEY_COUNT + button])
                    {
                        on_press(KEY_COUNT + button, binding_t(static_cast<mouse_button_e>(button)));
                    }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (event.button.button >= 1 && event.button.button <= MOUSE_COUNT)
                {
                    const u32 index = KEY_COUNT + event.button.button - 1u;
                    if (g_state.held[index]) { on_release(index); }
                }
                break;

            case SDL_EVENT_MOUSE_MOTION:
                // the position always (mouse_in_view over UI is false), the motion only for the game
                g_state.raw_mouse = {event.motion.x, event.motion.y};
                if (filtered) { break; }
                for (window_t* w : {&g_state.frame, &g_state.step})
                {
                    w->motion = w->motion + vec2{event.motion.xrel, event.motion.yrel};
                }
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                if (filtered || event.wheel.y == 0.0f) { break; }
                for (window_t* w : {&g_state.frame, &g_state.step})
                {
                    w->scroll += event.wheel.y;
                    if (!w->first) { w->first = binding_t::scroll({event.wheel.y > 0.0f ? 1.0f : -1.0f, 0.0f}); }
                }
                break;
            }
        }

        void end_step() { g_state.step = {}; }

        void begin_play()
        {
            g_state.frame = {};
            g_state.step = {};
            if (SDL_Window* window = window::handle())
            {
                g_cursor.window_focus = (SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS) != 0;
            }
            g_cursor.wish = cursor_e::NORMAL;
            apply_cursor();
        }

        void end_play()
        {
            g_cursor.wish = cursor_e::NORMAL;
            apply_cursor();
        }

        void set_view_rect(vec2 offset, vec2 size)
        {
            g_state.view_offset = offset;
            g_state.view_size = size;
        }

        void set_view_focus(bool focused)
        {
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
