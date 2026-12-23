#include "theme.h"

#include "tau-editor/commands.h"
#include "tau-editor/icons.h"
#include "tau-editor/project_manager.h"
#include "tau-editor/widgets.h"
#include "tau/log.h"
#include "tau/os.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <json/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tau::editor::theme
{
    namespace
    {
        constexpr size_t COLOR_COUNT = static_cast<size_t>(color_e::COUNT);
        constexpr size_t SPACE_COUNT = static_cast<size_t>(space_e::COUNT);
        constexpr size_t RADIUS_COUNT = static_cast<size_t>(radius_e::COUNT);

        struct token_t
        {
            const char* key;
            const char* name;
            // what it is read on, for the window's contrast column; COUNT: none
            color_e on = color_e::COUNT;
        };

        constexpr token_t COLORS[COLOR_COUNT] = {
            {"canvas", "Canvas"},
            {"surface", "Surface Base"},
            {"surface_elevated", "Surface Elevated"},
            {"border", "Border", color_e::SURFACE},
            {"border_elevated", "Border Elevated", color_e::SURFACE_ELEVATED},
            {"text_disabled", "Text Disabled", color_e::SURFACE},
            {"text_muted", "Text Muted", color_e::SURFACE},
            {"text_secondary", "Text Secondary", color_e::SURFACE},
            {"text", "Text Primary", color_e::SURFACE},
            {"hover", "Hover"},
            {"accent", "Accent Primary", color_e::SURFACE},
            {"accent_hover", "Accent Hover"},
            {"accent_pressed", "Accent Pressed"},
            {"on_accent", "On Accent", color_e::ACCENT},
            {"accent_subtle", "Accent Subtle"},
            {"error_text", "Error Text", color_e::SURFACE},
            {"error_base", "Error Base"},
            {"error_subtle", "Error Subtle"},
            {"on_error", "On Error", color_e::ERROR_BASE},
            {"warning_text", "Warning Text", color_e::SURFACE},
            {"warning_base", "Warning Base"},
            {"warning_subtle", "Warning Subtle"},
            {"on_warning", "On Warning", color_e::WARNING_BASE},
            {"info_text", "Info Text", color_e::SURFACE},
            {"info_base", "Info Base"},
            {"info_subtle", "Info Subtle"},
            {"on_info", "On Info", color_e::INFO_BASE},
        };
        constexpr const char* SPACE_KEYS[SPACE_COUNT] = {"xxs", "xs", "s", "m", "l", "xl", "xxl"};
        constexpr const char* RADIUS_KEYS[RADIUS_COUNT] = {"small", "medium"};

        struct values_t
        {
            ImVec4 colors[COLOR_COUNT] = {};
            // without the file: these sizes, colours from ImGui's dark style
            f32 spacing[SPACE_COUNT] = {2.0f, 4.0f, 6.0f, 8.0f, 12.0f, 16.0f, 24.0f};
            f32 radius[RADIUS_COUNT] = {3.0f, 6.0f};
            f32 font_size = 15.0f;
            f32 label_column = 0.4f;
        };

        values_t g_values;
        // false: the file did not load, ImGui's dark style
        bool g_loaded = false;
        f32 g_scale = 1.0f;
        ImFont* g_heading = nullptr;
        ImFont* g_body = nullptr;
        ImFont* g_icon_fill = nullptr;
        // the CJK and icon fonts' bytes, merged into both text fonts
        std::vector<u8> g_cjk;
        std::vector<u8> g_icons;

        // the write time as last read or written: another one is an outside edit
        std::filesystem::file_time_type g_file_time;
        f64 g_next_poll = 0.0;
        bool g_apply_pending = false;
        bool g_open = false;
        bool g_unsaved = false;

        size_t at(color_e token) { return static_cast<size_t>(token); }

        std::filesystem::path file_path()
        { return project_manager::engine_layout().root / "src" / "tau-editor" / "resources" / "theme.json"; }

        std::filesystem::file_time_type file_time()
        {
            std::error_code ec;
            const std::filesystem::file_time_type time = std::filesystem::last_write_time(file_path(), ec);
            return ec ? std::filesystem::file_time_type{} : time;
        }

        // #RRGGBB or #RRGGBBAA
        std::optional<ImVec4> parse_hex(const std::string& text)
        {
            if ((text.size() != 7 && text.size() != 9) || text[0] != '#') { return std::nullopt; }
            u32 bytes[4] = {0, 0, 0, 255};
            for (size_t i = 0; i < (text.size() - 1) / 2; i++)
            {
                const char* first = text.data() + 1 + i * 2;
                const auto [end, ec] = std::from_chars(first, first + 2, bytes[i], 16);
                if (ec != std::errc{} || end != first + 2) { return std::nullopt; }
            }
            return ImVec4(static_cast<f32>(bytes[0]) / 255.0f, static_cast<f32>(bytes[1]) / 255.0f,
                          static_cast<f32>(bytes[2]) / 255.0f, static_cast<f32>(bytes[3]) / 255.0f);
        }

        std::string to_hex(const ImVec4& c)
        {
            const auto byte = [](f32 v) { return static_cast<u32>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
            char text[10];
            if (byte(c.w) == 255)
            {
                std::snprintf(text, sizeof(text), "#%02X%02X%02X", byte(c.x), byte(c.y), byte(c.z));
            }
            else
            {
                std::snprintf(text, sizeof(text), "#%02X%02X%02X%02X", byte(c.x), byte(c.y), byte(c.z), byte(c.w));
            }
            return text;
        }

        bool read_number(const nlohmann::json& object, const char* key, f32 lo, f32 hi, f32& out)
        {
            const auto it = object.find(key);
            if (it == object.end() || !it->is_number()) { return false; }
            out = it->get<f32>();
            return out >= lo && out <= hi;
        }

        // all of it or nothing; error names the first bad key
        std::optional<values_t> read_values(std::string& error)
        {
            const std::optional<std::string> text = os::read_file(file_path());
            if (!text)
            {
                error = "cannot be read";
                return std::nullopt;
            }
            const nlohmann::json data = nlohmann::json::parse(*text, nullptr, false);
            if (!data.is_object())
            {
                error = "is not valid JSON";
                return std::nullopt;
            }

            values_t values;
            const auto colors = data.find("colors");
            for (size_t i = 0; i < COLOR_COUNT; i++)
            {
                std::optional<ImVec4> color;
                if (colors != data.end() && colors->is_object())
                {
                    const auto it = colors->find(COLORS[i].key);
                    if (it != colors->end() && it->is_string()) { color = parse_hex(it->get<std::string>()); }
                }
                if (!color)
                {
                    error = std::string("has no colors.") + COLORS[i].key + " as #RRGGBB or #RRGGBBAA";
                    return std::nullopt;
                }
                values.colors[i] = *color;
            }

            const auto spacing = data.find("spacing");
            const auto radius = data.find("radius");
            for (size_t i = 0; i < SPACE_COUNT; i++)
            {
                if (spacing == data.end() || !read_number(*spacing, SPACE_KEYS[i], 0.0f, 64.0f, values.spacing[i]))
                {
                    error = std::string("has no spacing.") + SPACE_KEYS[i] + " in 0-64";
                    return std::nullopt;
                }
            }
            for (size_t i = 0; i < RADIUS_COUNT; i++)
            {
                if (radius == data.end() || !read_number(*radius, RADIUS_KEYS[i], 0.0f, 32.0f, values.radius[i]))
                {
                    error = std::string("has no radius.") + RADIUS_KEYS[i] + " in 0-32";
                    return std::nullopt;
                }
            }
            if (!read_number(data, "font_size", 8.0f, 48.0f, values.font_size))
            {
                error = "has no font_size in 8-48";
                return std::nullopt;
            }
            if (!read_number(data, "label_column", 0.1f, 0.9f, values.label_column))
            {
                error = "has no label_column in 0.1-0.9";
                return std::nullopt;
            }
            return values;
        }

        nlohmann::ordered_json number(f32 value)
        {
            const f64 v = std::round(static_cast<f64>(value) * 100.0) / 100.0;
            if (v == std::floor(v)) { return static_cast<i64>(v); }
            return v;
        }

        bool write_values()
        {
            nlohmann::ordered_json colors = nlohmann::ordered_json::object();
            for (size_t i = 0; i < COLOR_COUNT; i++) { colors[COLORS[i].key] = to_hex(g_values.colors[i]); }
            nlohmann::ordered_json spacing = nlohmann::ordered_json::object();
            for (size_t i = 0; i < SPACE_COUNT; i++) { spacing[SPACE_KEYS[i]] = number(g_values.spacing[i]); }
            nlohmann::ordered_json radius = nlohmann::ordered_json::object();
            for (size_t i = 0; i < RADIUS_COUNT; i++) { radius[RADIUS_KEYS[i]] = number(g_values.radius[i]); }

            nlohmann::ordered_json data = nlohmann::ordered_json::object();
            data["colors"] = std::move(colors);
            data["spacing"] = std::move(spacing);
            data["radius"] = std::move(radius);
            data["font_size"] = number(g_values.font_size);
            data["label_column"] = number(g_values.label_column);
            if (!os::write_file_atomic(file_path(), data.dump(4) + '\n')) { return false; }
            g_file_time = file_time();
            return true;
        }

        // the nearest of ImGui's dark colours: legible, no meaning in the semantic ones
        void fallback_colors()
        {
            ImGuiStyle dark;
            ImGui::StyleColorsDark(&dark);
            const ImVec4* c = dark.Colors;
            const ImVec4 none(0.0f, 0.0f, 0.0f, 0.0f);
            const ImVec4 by_token[COLOR_COUNT] = {
                c[ImGuiCol_TitleBg],       c[ImGuiCol_WindowBg],
                c[ImGuiCol_PopupBg],       c[ImGuiCol_Separator],
                c[ImGuiCol_Border],        c[ImGuiCol_TextDisabled],
                c[ImGuiCol_TextDisabled],  c[ImGuiCol_Text],
                c[ImGuiCol_Text],          c[ImGuiCol_HeaderHovered],
                c[ImGuiCol_Button],        c[ImGuiCol_ButtonHovered],
                c[ImGuiCol_ButtonActive],  c[ImGuiCol_Text],
                c[ImGuiCol_Header],        c[ImGuiCol_Text],
                c[ImGuiCol_Button],        none,
                c[ImGuiCol_Text],          c[ImGuiCol_Text],
                c[ImGuiCol_PlotHistogram], none,
                c[ImGuiCol_WindowBg],      c[ImGuiCol_Text],
                c[ImGuiCol_Button],        none,
                c[ImGuiCol_Text],
            };
            for (size_t i = 0; i < COLOR_COUNT; i++) { g_values.colors[i] = by_token[i]; }
        }

        ImVec4 over_vec(ImVec4 base, ImVec4 top, f32 strength)
        {
            const f32 a = std::clamp(top.w * strength, 0.0f, 1.0f);
            return ImVec4(base.x + (top.x - base.x) * a, base.y + (top.y - base.y) * a, base.z + (top.z - base.z) * a,
                          base.w);
        }

        // push_zoom's, the last one counts
        std::vector<f32> g_zooms;
        f32 zoom() { return g_zooms.empty() ? 1.0f : g_zooms.back(); }

        f32 step(space_e s) { return g_values.spacing[static_cast<size_t>(s)] * g_scale * zoom(); }

        void apply_style()
        {
            // from the defaults: sizes scale once
            ImGuiStyle& style = ImGui::GetStyle();
            style = ImGuiStyle();
            style.ScaleAllSizes(g_scale);
            style.FontSizeBase = g_values.font_size;
            style.FontScaleMain = g_scale;
            // keeps platform windows looking like the main one
            style.WindowRounding = 0.0f;

            if (!g_loaded)
            {
                ImGui::StyleColorsDark(&style);
                return;
            }

            const f32 line = std::max(1.0f, std::floor(g_scale));
            const f32 small = radius(radius_e::SMALL);
            style.WindowPadding = {step(space_e::M), step(space_e::M)};
            style.FramePadding = {step(space_e::M), step(space_e::XS)};
            style.ItemSpacing = {step(space_e::M), step(space_e::S)};
            style.ItemInnerSpacing = {step(space_e::S), step(space_e::XS)};
            style.CellPadding = {step(space_e::S), step(space_e::XXS)};
            style.IndentSpacing = step(space_e::XL);
            style.ScrollbarSize = step(space_e::L);
            style.ScrollbarRounding = step(space_e::L) * 0.5f;
            style.ScrollbarPadding = step(space_e::XXS);
            style.GrabMinSize = step(space_e::L);
            style.GrabRounding = small;
            style.ChildRounding = small;
            style.FrameRounding = small;
            style.TabRounding = small;
            style.PopupRounding = radius(radius_e::MEDIUM);
            style.WindowBorderSize = line;
            style.ChildBorderSize = line;
            style.PopupBorderSize = line;
            style.FrameBorderSize = line;
            style.TabBorderSize = 0.0f;
            style.TabBarBorderSize = line;
            style.TabBarOverlineSize = line * 2.0f;
            style.SeparatorSize = line;
            style.SeparatorTextBorderSize = line;
            style.SeparatorTextPadding = {step(space_e::L), step(space_e::XS)};
            // one line between panels: ImGui widens the splitter's grab area by its hover padding
            style.DockingSeparatorSize = line;
            style.WindowMenuButtonPosition = ImGuiDir_None;

            const ImVec4 text = color_vec(color_e::TEXT);
            const ImVec4 surface = color_vec(color_e::SURFACE);
            // disabled widgets fade to Text Disabled over the panels
            style.DisabledAlpha = std::clamp(
                (color_vec(color_e::TEXT_DISABLED).y - surface.y) / std::max(text.y - surface.y, 1e-3f), 0.2f, 1.0f);

            ImVec4* c = style.Colors;
            const ImVec4 none(0.0f, 0.0f, 0.0f, 0.0f);
            const ImVec4 canvas = color_vec(color_e::CANVAS);
            const ImVec4 elevated = color_vec(color_e::SURFACE_ELEVATED);
            const ImVec4 hover = color_vec(color_e::HOVER);
            c[ImGuiCol_Text] = text;
            // hints and shortcuts; disabled widgets fade by DisabledAlpha
            c[ImGuiCol_TextDisabled] = color_vec(color_e::TEXT_MUTED);
            c[ImGuiCol_WindowBg] = surface;
            c[ImGuiCol_ChildBg] = none;
            c[ImGuiCol_PopupBg] = elevated;
            c[ImGuiCol_Border] = color_vec(color_e::BORDER_ELEVATED);
            c[ImGuiCol_BorderShadow] = none;
            c[ImGuiCol_FrameBg] = canvas;
            c[ImGuiCol_FrameBgHovered] = over_vec(canvas, hover, 1.0f);
            c[ImGuiCol_FrameBgActive] = over_vec(canvas, hover, 2.0f);
            c[ImGuiCol_TitleBg] = canvas;
            c[ImGuiCol_TitleBgActive] = canvas;
            c[ImGuiCol_TitleBgCollapsed] = canvas;
            c[ImGuiCol_MenuBarBg] = canvas;
            c[ImGuiCol_ScrollbarBg] = none;
            c[ImGuiCol_ScrollbarGrab] = color_vec(color_e::BORDER_ELEVATED);
            c[ImGuiCol_ScrollbarGrabHovered] = color_vec(color_e::TEXT_DISABLED);
            c[ImGuiCol_ScrollbarGrabActive] = color_vec(color_e::TEXT_MUTED);
            c[ImGuiCol_CheckMark] = color_vec(color_e::ON_ACCENT);
            c[ImGuiCol_CheckboxSelectedBg] = color_vec(color_e::ACCENT);
            c[ImGuiCol_SliderGrab] = color_vec(color_e::ACCENT);
            c[ImGuiCol_SliderGrabActive] = color_vec(color_e::ACCENT_HOVER);
            c[ImGuiCol_Button] = elevated;
            c[ImGuiCol_ButtonHovered] = over_vec(elevated, hover, 1.0f);
            c[ImGuiCol_ButtonActive] = over_vec(elevated, hover, 2.0f);
            c[ImGuiCol_Header] = color_vec(color_e::ACCENT_SUBTLE);
            c[ImGuiCol_HeaderHovered] = hover;
            c[ImGuiCol_HeaderActive] = color_vec(color_e::ACCENT_SUBTLE);
            c[ImGuiCol_Separator] = color_vec(color_e::BORDER);
            c[ImGuiCol_SeparatorHovered] = color_vec(color_e::TEXT_MUTED);
            c[ImGuiCol_SeparatorActive] = color_vec(color_e::TEXT_SECONDARY);
            c[ImGuiCol_ResizeGrip] = none;
            c[ImGuiCol_ResizeGripHovered] = color_vec(color_e::BORDER_ELEVATED);
            c[ImGuiCol_ResizeGripActive] = color_vec(color_e::TEXT_MUTED);
            c[ImGuiCol_InputTextCursor] = text;
            // tabs: the open one elevated in any panel (the focused panel's with the accent line), the others a faint
            // handle over the bar
            c[ImGuiCol_TabHovered] = over_vec(elevated, hover, 1.0f);
            c[ImGuiCol_Tab] = over_vec(canvas, hover, 0.4f);
            c[ImGuiCol_TabSelected] = elevated;
            c[ImGuiCol_TabSelectedOverline] = color_vec(color_e::ACCENT);
            c[ImGuiCol_TabDimmed] = over_vec(canvas, hover, 0.4f);
            c[ImGuiCol_TabDimmedSelected] = elevated;
            c[ImGuiCol_TabDimmedSelectedOverline] = none;
            c[ImGuiCol_DockingPreview] = color_vec(color_e::INFO_BASE, 0.4f);
            c[ImGuiCol_DockingEmptyBg] = canvas;
            c[ImGuiCol_PlotLines] = color_vec(color_e::INFO_BASE);
            c[ImGuiCol_PlotLinesHovered] = color_vec(color_e::INFO_TEXT);
            c[ImGuiCol_PlotHistogram] = color_vec(color_e::ACCENT);
            c[ImGuiCol_PlotHistogramHovered] = color_vec(color_e::ACCENT_HOVER);
            c[ImGuiCol_TableHeaderBg] = elevated;
            c[ImGuiCol_TableBorderStrong] = color_vec(color_e::BORDER_ELEVATED);
            c[ImGuiCol_TableBorderLight] = color_vec(color_e::BORDER);
            c[ImGuiCol_TableRowBg] = none;
            c[ImGuiCol_TableRowBgAlt] = color_vec(color_e::HOVER, 0.5f);
            c[ImGuiCol_TextLink] = color_vec(color_e::INFO_TEXT);
            c[ImGuiCol_TextSelectedBg] = color_vec(color_e::ACCENT_SUBTLE);
            c[ImGuiCol_TreeLines] = color_vec(color_e::BORDER_ELEVATED);
            c[ImGuiCol_DragDropTarget] = color_vec(color_e::INFO_BASE);
            c[ImGuiCol_DragDropTargetBg] = color_vec(color_e::INFO_SUBTLE);
            c[ImGuiCol_UnsavedMarker] = color_vec(color_e::WARNING_BASE);
            // the keyboard's focus in the selection's colour
            c[ImGuiCol_NavCursor] = color_vec(color_e::ACCENT);
            c[ImGuiCol_NavWindowingHighlight] = color_vec(color_e::ACCENT);
            c[ImGuiCol_NavWindowingDimBg] = color_vec(color_e::CANVAS, 0.5f);
            c[ImGuiCol_ModalWindowDimBg] = color_vec(color_e::CANVAS, 0.6f);
        }

        void read_file(bool startup)
        {
            std::string error;
            std::optional<values_t> values = read_values(error);
            // a bad file too: the next change is the next try
            g_file_time = file_time();
            if (!values)
            {
                if (startup)
                {
                    TAU_LOG_WARN("EDITOR", "The theme {} {}: ImGui's dark style", file_path().string(), error);
                    g_loaded = false;
                    fallback_colors();
                }
                else
                {
                    TAU_LOG_WARN("EDITOR", "The theme {} {}: the last one stays", file_path().string(), error);
                }
                return;
            }
            g_values = *values;
            g_loaded = true;
            g_unsaved = false;
            g_apply_pending = true;
            if (!startup) { TAU_LOG_INFO("EDITOR", "Theme read again from {}", file_path().string()); }
        }

        // Inter for the UI, SemiBold for headings, Phosphor Regular and Noto Sans CJK merged into both, Phosphor Fill
        // alone for on states (OFL and MIT, lib/fonts; Inter is the games' default font: assets/fonts); glyphs bake
        // when first drawn; ImGui's own font without them
        void load_fonts()
        {
            ImGuiIO& io = ImGui::GetIO();
            const std::filesystem::path& root = project_manager::engine_layout().root;
            const std::filesystem::path dir = root / "lib" / "fonts";
            const auto read = [](const std::filesystem::path& path, std::vector<u8>& out, const char* without)
            {
                if (std::optional<std::string> bytes = os::read_file(path))
                {
                    out.assign(bytes->begin(), bytes->end());
                }
                else
                {
                    TAU_LOG_WARN("EDITOR", "No font at {}: {}", path.string(), without);
                }
            };
            read(dir / "noto-cjk" / "NotoSansCJKsc-Regular.otf", g_cjk, "CJK characters show as '?'");
            read(dir / "phosphor" / "Phosphor.ttf", g_icons, "no icons");

            // Inter's own private use glyphs would cover Phosphor's
            static constexpr ImWchar NO_PRIVATE_USE[] = {0xE000, 0xF8FF, 0};
            // Phosphor's em box centre (448 / 1024 above its baseline) onto Inter's line middle (0.3006 of the size)
            const f32 icon_offset = std::round((448.0f / 1024.0f * ICON_RATIO - 0.3006f) * g_values.font_size);

            const auto merge = [&](std::vector<u8>& bytes, f32 size, f32 offset_y)
            {
                if (bytes.empty()) { return; }
                ImFontConfig merge;
                merge.MergeMode = true;
                merge.FontDataOwnedByAtlas = false;
                merge.GlyphOffset = ImVec2(0.0f, offset_y);
                io.Fonts->AddFontFromMemoryTTF(bytes.data(), static_cast<i32>(bytes.size()), size, &merge);
            };
            const auto add = [&](const char* name) -> ImFont*
            {
                const std::string path = (root / "assets" / "fonts" / name).string();
                std::error_code ec;
                ImFontConfig config;
                config.GlyphExcludeRanges = NO_PRIVATE_USE;
                ImFont* font = std::filesystem::is_regular_file(path, ec)
                                   ? io.Fonts->AddFontFromFileTTF(path.c_str(), g_values.font_size, &config)
                                   : nullptr;
                if (!font)
                {
                    TAU_LOG_WARN("EDITOR", "No font at {}", path);
                    return nullptr;
                }
                merge(g_icons, g_values.font_size * ICON_RATIO, icon_offset);
                merge(g_cjk, g_values.font_size, 0.0f);
                return font;
            };

            g_body = add("inter.ttf");
            if (!g_body)
            {
                io.Fonts->AddFontDefaultVector();
                return;
            }
            g_heading = add("inter_semibold.ttf");

            const std::filesystem::path fill = dir / "phosphor" / "Phosphor-Fill.ttf";
            std::error_code ec;
            g_icon_fill = std::filesystem::is_regular_file(fill, ec)
                              ? io.Fonts->AddFontFromFileTTF(fill.string().c_str(), g_values.font_size)
                              : nullptr;
            if (!g_icon_fill) { TAU_LOG_WARN("EDITOR", "No font at {}: on states drawn as off", fill.string()); }
        }

        // WCAG's ratio of two opaque colours
        f32 contrast(ImVec4 a, ImVec4 b)
        {
            const auto luminance = [](ImVec4 c)
            {
                const auto linear = [](f32 v)
                { return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); };
                return 0.2126f * linear(c.x) + 0.7152f * linear(c.y) + 0.0722f * linear(c.z);
            };
            const f32 la = luminance(a), lb = luminance(b);
            return (std::max(la, lb) + 0.05f) / (std::min(la, lb) + 0.05f);
        }

        void edited()
        {
            g_unsaved = true;
            g_apply_pending = true;
        }

        // the Theme tab
        void draw_tokens();
    } // namespace

    void init()
    {
        read_file(true);
        load_fonts();
        apply_style();
        g_apply_pending = false;

        commands::set(commands::command_e::THEME,
                      {.id = "theme",
                       .label = "Theme",
                       .checked = [](const editor_context_t&, u32) { return g_open; },
                       .run = [](world_t&, editor_context_t&, const commands::request_t&) { g_open = !g_open; }});
    }

    void set_ui_scale(f32 scale)
    {
        g_scale = scale;
        apply_style();
    }

    void update()
    {
        const f64 now = ImGui::GetTime();
        if (now >= g_next_poll)
        {
            g_next_poll = now + 0.5;
            const std::filesystem::file_time_type time = file_time();
            if (time != std::filesystem::file_time_type{} && time != g_file_time) { read_file(false); }
        }
        if (std::exchange(g_apply_pending, false)) { apply_style(); }
    }

    void draw_window()
    {
        if (!g_open) { return; }

        ImGui::SetNextWindowSize(ImVec2(520.0f * g_scale, 680.0f * g_scale), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Theme", &g_open) && ImGui::BeginTabBar("##theme_tabs"))
        {
            if (ImGui::BeginTabItem("Theme"))
            {
                draw_tokens();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Icons"))
            {
                icons::draw_tab();
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
        ImGui::End();
    }

    namespace
    {
        void draw_tokens()
        {
            ImGui::TextDisabled("%s", file_path().string().c_str());
            if (!g_loaded)
            {
                ImGui::TextColored(color_vec(color_e::WARNING_TEXT), "Not loaded (see the log): Save writes these.");
            }

            ImGui::BeginDisabled(!g_unsaved && g_loaded);
            widgets::push_button_colors(widgets::button_e::PRIMARY);
            if (ImGui::Button("Save"))
            {
                if (write_values())
                {
                    g_unsaved = false;
                    g_loaded = true;
                }
                else
                {
                    TAU_LOG_ERROR("EDITOR", "Could not write the theme to {}", file_path().string());
                }
            }
            widgets::pop_button_colors();
            ImGui::SameLine();
            if (ImGui::Button("Revert")) { read_file(false); }
            ImGui::EndDisabled();
            if (g_unsaved)
            {
                ImGui::SameLine();
                ImGui::TextColored(color_vec(color_e::WARNING_TEXT), "unsaved");
            }

            ImGui::SeparatorText("Colours");
            constexpr ImGuiTableFlags TABLE = ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg;
            if (ImGui::BeginTable("##colors", 3, TABLE))
            {
                ImGui::TableSetupColumn("Token", ImGuiTableColumnFlags_WidthStretch, 0.35f);
                ImGui::TableSetupColumn("Colour", ImGuiTableColumnFlags_WidthStretch, 0.45f);
                ImGui::TableSetupColumn("Contrast", ImGuiTableColumnFlags_WidthStretch, 0.2f);
                ImGui::TableHeadersRow();
                for (size_t i = 0; i < COLOR_COUNT; i++)
                {
                    const token_t& token = COLORS[i];
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted(token.name);
                    ImGui::SetItemTooltip("%s", token.key);
                    ImGui::TableNextColumn();
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    ImGui::PushID(token.key);
                    constexpr ImGuiColorEditFlags EDIT = ImGuiColorEditFlags_AlphaBar |
                                                         ImGuiColorEditFlags_AlphaPreviewHalf |
                                                         ImGuiColorEditFlags_DisplayHex | ImGuiColorEditFlags_Uint8;
                    if (ImGui::ColorEdit4("##color", &g_values.colors[i].x, EDIT)) { edited(); }
                    ImGui::PopID();
                    ImGui::TableNextColumn();
                    if (token.on != color_e::COUNT)
                    {
                        const ImVec4 on = g_values.colors[at(token.on)];
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextDisabled("%.1f",
                                            static_cast<f64>(contrast(over_vec(on, g_values.colors[i], 1.0f), on)));
                        ImGui::SetItemTooltip("on %s", COLORS[at(token.on)].name);
                    }
                }
                ImGui::EndTable();
            }

            ImGui::SeparatorText("Spacing (px at UI scale 1)");
            for (size_t i = 0; i < SPACE_COUNT; i++)
            {
                if (ImGui::DragFloat(SPACE_KEYS[i], &g_values.spacing[i], 0.25f, 0.0f, 64.0f, "%.0f")) { edited(); }
            }
            ImGui::SeparatorText("Radius");
            for (size_t i = 0; i < RADIUS_COUNT; i++)
            {
                if (ImGui::DragFloat(RADIUS_KEYS[i], &g_values.radius[i], 0.1f, 0.0f, 32.0f, "%.1f")) { edited(); }
            }
            ImGui::SeparatorText("Font");
            if (ImGui::DragFloat("size", &g_values.font_size, 0.1f, 8.0f, 48.0f, "%.1f px")) { edited(); }
            ImGui::SeparatorText("Inspectors");
            if (ImGui::DragFloat("label column", &g_values.label_column, 0.005f, 0.1f, 0.9f, "%.2f")) { edited(); }
            ImGui::SetItemTooltip("The labels' share of a row, at most %.0f font sizes wide",
                                  static_cast<f64>(LABEL_MAX_EM));
        }
    } // namespace

    ImU32 color(color_e token, f32 alpha) { return ImGui::ColorConvertFloat4ToU32(color_vec(token, alpha)); }

    ImVec4 color_vec(color_e token, f32 alpha)
    {
        ImVec4 c = g_values.colors[at(token)];
        c.w = std::clamp(c.w * alpha, 0.0f, 1.0f);
        return c;
    }

    ImVec4 over(color_e base, color_e top, f32 strength) { return over_vec(color_vec(base), color_vec(top), strength); }

    f32 space(space_e step_index) { return step(step_index); }

    f32 radius(radius_e step_index) { return g_values.radius[static_cast<size_t>(step_index)] * g_scale * zoom(); }

    // apply_style's sizes that widgets read
    void push_zoom(f32 to)
    {
        g_zooms.push_back(to);
        ImGui::PushFont(nullptr, g_values.font_size * to);
        const f32 line = std::max(1.0f, std::floor(g_scale * to));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {step(space_e::M), step(space_e::XS)});
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {step(space_e::M), step(space_e::S)});
        ImGui::PushStyleVar(ImGuiStyleVar_ItemInnerSpacing, {step(space_e::S), step(space_e::XS)});
        ImGui::PushStyleVar(ImGuiStyleVar_IndentSpacing, step(space_e::XL));
        ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, step(space_e::L));
        ImGui::PushStyleVar(ImGuiStyleVar_GrabRounding, radius(radius_e::SMALL));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, radius(radius_e::SMALL));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, line);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {step(space_e::M), step(space_e::M)});
        ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, radius(radius_e::MEDIUM));
    }

    void pop_zoom()
    {
        ImGui::PopStyleVar(10);
        ImGui::PopFont();
        g_zooms.pop_back();
    }

    ImFont* heading_font() { return g_heading; }

    ImFont* body_font() { return g_body; }

    ImFont* icon_fill_font() { return g_icon_fill; }

    f32 label_share() { return g_values.label_column; }
} // namespace tau::editor::theme
