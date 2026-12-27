#include "icons.h"

#include "tau-editor/project_manager.h"
#include "tau-editor/theme.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/reflection.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <json/json.hpp>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tau::editor::icons
{
    namespace
    {
        struct string_hash_t
        {
            using is_transparent = void;
            size_t operator()(std::string_view text) const { return std::hash<std::string_view>{}(text); }
        };

        template <typename V>
        using by_name_t = std::unordered_map<std::string, V, string_hash_t, std::equal_to<>>;

        constexpr const char* DEFAULT_FALLBACK = "puzzle-piece";

        struct entry_t
        {
            std::string name;
            std::string glyph;
            // 0: not a Phosphor glyph, the fallback
            u32 codepoint = 0;
        };

        // Phosphor's names, from its stylesheet; sorted for the picker
        by_name_t<u32> g_phosphor;
        std::vector<std::pair<std::string, u32>> g_sorted;

        // the file's entries in its order
        std::vector<entry_t> g_entries;
        by_name_t<size_t> g_index;
        std::string g_fallback_name = DEFAULT_FALLBACK;
        u32 g_fallback = 0;
        // asked for with no entry and no glyph of that name
        std::unordered_set<std::string, string_hash_t, std::equal_to<>> g_missing;

        std::filesystem::file_time_type g_file_time;
        f64 g_next_poll = 0.0;

        // the picker
        std::string g_selected;
        char g_search[64] = {};
        std::vector<u32> g_shown;
        bool g_shown_dirty = true;

        // a component's rank for hierarchy rows, by its icon's name; game components between light and the view link
        // (a game's portal over the link it drives), a clip plane below the meshes it cuts
        constexpr std::string_view ROW_ORDER[] = {
            "camera",
            "light",
            "",
            "view_link",
            "character",
            "rigidbody",
            "mesh",
            "skinned_mesh",
            "particles",
            "audio_source",
            "audio_listener",
            "ui_screen",
            "ui_marker",
            "environment",
            "fog_volume",
            "fog_source",
            "force_field",
            "irradiance_volume",
            "reflection_probe",
            "profile_volume",
            "decal",
            "collider",
            "clip_plane",
            "sway",
            "flicker",
            "socket",
            "clip_player",
        };
        // never an entity's icon
        constexpr std::string_view NOT_TELLING[] = {"transform", "tag"};
        constexpr u32 GAME_RANK = 2;

        struct ranked_t
        {
            const reflection::type_t* type = nullptr;
            u32 rank = 0;
        };
        std::vector<ranked_t> g_ranked;
        u32 g_ranked_generation = ~0u;

        std::filesystem::path map_path()
        { return project_manager::engine_layout().root / "lib" / "fonts" / "phosphor" / "Phosphor.css"; }

        std::filesystem::path file_path()
        { return project_manager::engine_layout().root / "src" / "tau-editor" / "resources" / "icons.json"; }

        std::filesystem::file_time_type file_time()
        {
            std::error_code ec;
            const std::filesystem::file_time_type time = std::filesystem::last_write_time(file_path(), ec);
            return ec ? std::filesystem::file_time_type{} : time;
        }

        glyph_t encode(u32 codepoint)
        {
            glyph_t g;
            // the private use area: three bytes
            if (codepoint >= 0x800 && codepoint <= 0xFFFF)
            {
                g.text[0] = static_cast<char>(0xE0 | (codepoint >> 12));
                g.text[1] = static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
                g.text[2] = static_cast<char>(0x80 | (codepoint & 0x3F));
            }
            return g;
        }

        // .ph.ph-acorn:before {\n  content: "\eb9a";\n}
        void read_map()
        {
            const std::optional<std::string> text = os::read_file(map_path());
            if (!text)
            {
                TAU_LOG_WARN("EDITOR", "No icon map at {}: no icons", map_path().string());
                return;
            }
            constexpr std::string_view OPEN = ".ph.ph-";
            constexpr std::string_view BEFORE = ":before";
            constexpr std::string_view CONTENT = "content: \"\\";
            const std::string_view css = *text;
            size_t at = 0;
            while ((at = css.find(OPEN, at)) != std::string_view::npos)
            {
                const size_t name_start = at + OPEN.size();
                const size_t name_end = css.find(BEFORE, name_start);
                const size_t close = css.find('}', name_start);
                if (name_end == std::string_view::npos || close == std::string_view::npos) { break; }
                at = close;
                const size_t content = css.find(CONTENT, name_end);
                if (name_end > close || content > close) { continue; }

                const char* first = css.data() + content + CONTENT.size();
                u32 codepoint = 0;
                const auto [end, ec] = std::from_chars(first, css.data() + close, codepoint, 16);
                if (ec != std::errc{} || *end != '"' || codepoint < 0xE000 || codepoint > 0xF8FF) { continue; }
                g_phosphor.emplace(std::string(css.substr(name_start, name_end - name_start)), codepoint);
            }
            g_sorted.assign(g_phosphor.begin(), g_phosphor.end());
            std::ranges::sort(g_sorted);
            if (g_phosphor.empty()) { TAU_LOG_WARN("EDITOR", "The icon map {} names no glyphs", map_path().string()); }
        }

        u32 phosphor(std::string_view name)
        {
            const auto it = g_phosphor.find(name);
            return it != g_phosphor.end() ? it->second : 0;
        }

        void resolve()
        {
            g_index.clear();
            for (size_t i = 0; i < g_entries.size(); i++)
            {
                entry_t& entry = g_entries[i];
                entry.codepoint = phosphor(entry.glyph);
                g_index[entry.name] = i;
            }
            g_fallback = phosphor(g_fallback_name);
            if (g_fallback == 0) { g_fallback = phosphor(DEFAULT_FALLBACK); }
        }

        void read_file(bool startup)
        {
            g_file_time = file_time();
            const std::optional<std::string> text = os::read_file(file_path());
            // ordered: entries keep the file's order through a save
            const nlohmann::ordered_json data =
                text ? nlohmann::ordered_json::parse(*text, nullptr, false) : nlohmann::ordered_json();
            const auto icons = data.is_object() ? data.find("icons") : data.end();
            if (!data.is_object() || icons == data.end() || !icons->is_object())
            {
                if (startup)
                {
                    TAU_LOG_WARN("EDITOR", "The icon table {} {}: Phosphor names only", file_path().string(),
                                 text ? "is not a JSON object with an icons object" : "cannot be read");
                    resolve();
                }
                else
                {
                    TAU_LOG_WARN("EDITOR", "The icon table {} is not valid: the last one stays", file_path().string());
                }
                return;
            }

            g_entries.clear();
            for (const auto& [name, glyph] : icons->items())
            {
                if (glyph.is_string()) { g_entries.push_back({name, glyph.get<std::string>()}); }
            }
            const auto fallback = data.find("fallback");
            g_fallback_name =
                fallback != data.end() && fallback->is_string() ? fallback->get<std::string>() : DEFAULT_FALLBACK;
            resolve();
            g_missing.clear();

            if (!g_phosphor.empty())
            {
                for (const entry_t& entry : g_entries)
                {
                    if (entry.codepoint == 0)
                    {
                        TAU_LOG_WARN("EDITOR", "Icon {} names {}, not a Phosphor glyph: the fallback", entry.name,
                                     entry.glyph);
                    }
                }
            }
            if (!startup) { TAU_LOG_INFO("EDITOR", "Icon table read again from {}", file_path().string()); }
        }

        bool write_file()
        {
            nlohmann::ordered_json icons = nlohmann::ordered_json::object();
            for (const entry_t& entry : g_entries) { icons[entry.name] = entry.glyph; }
            nlohmann::ordered_json data = nlohmann::ordered_json::object();
            data["fallback"] = g_fallback_name;
            data["icons"] = std::move(icons);
            if (!os::write_file_atomic(file_path(), data.dump(4) + '\n')) { return false; }
            g_file_time = file_time();
            return true;
        }

        u32 codepoint(std::string_view name)
        {
            if (const auto it = g_index.find(name); it != g_index.end())
            {
                const u32 cp = g_entries[it->second].codepoint;
                return cp != 0 ? cp : g_fallback;
            }
            if (const u32 cp = phosphor(name)) { return cp; }
            if (!g_phosphor.empty() && g_missing.emplace(name).second)
            {
                TAU_LOG_WARN("EDITOR", "No icon named {}: the fallback", name);
            }
            return g_fallback;
        }

        u32 rank_of(std::string_view name)
        {
            if (std::ranges::find(NOT_TELLING, name) != std::end(NOT_TELLING)) { return ~0u; }
            const auto it = std::ranges::find(ROW_ORDER, name);
            return it != std::end(ROW_ORDER) ? static_cast<u32>(it - std::begin(ROW_ORDER)) : GAME_RANK;
        }

        void rank_components()
        {
            g_ranked.clear();
            for (const reflection::type_t* type : reflection::all())
            {
                const reflection::icon_t* icon = reflection::attr<reflection::icon_t>(*type);
                if (!type->component || type->hidden || !icon) { continue; }
                const u32 rank = rank_of(icon->name);
                if (rank != ~0u) { g_ranked.push_back({type, rank}); }
            }
            std::ranges::stable_sort(g_ranked, {}, &ranked_t::rank);
            g_ranked_generation = reflection::generation();
        }

        void assign(const std::string& name, const std::string& glyph)
        {
            if (name == "fallback") { g_fallback_name = glyph; }
            else if (const auto it = g_index.find(name); it != g_index.end()) { g_entries[it->second].glyph = glyph; }
            else
            {
                g_entries.push_back({name, glyph});
            }
            g_missing.erase(name);
            resolve();
            if (!write_file())
            {
                TAU_LOG_ERROR("EDITOR", "Could not write the icon table to {}", file_path().string());
            }
        }

        void draw_entry(const std::string& name, const std::string& glyph, u32 cp, bool missing)
        {
            const bool selected = g_selected == name;
            ImGui::PushID(name.c_str());
            const ImVec2 pos = ImGui::GetCursorScreenPos();
            if (ImGui::Selectable("##entry", selected, ImGuiSelectableFlags_None,
                                  ImVec2(0.0f, ImGui::GetFrameHeight())))
            {
                g_selected = name;
            }
            const f32 h = ImGui::GetFrameHeight();
            const f32 icon = size();
            const theme::color_e ink =
                missing || cp == 0 ? theme::color_e::WARNING_TEXT : theme::color_e::TEXT_SECONDARY;
            if (cp != 0 || !missing)
            {
                draw(ImGui::GetWindowDrawList(), cp ? glyph : g_fallback_name,
                     ImVec2(pos.x + h * 0.5f, pos.y + h * 0.5f), icon, theme::color(ink));
            }
            const f32 text_y = pos.y + (h - ImGui::GetFontSize()) * 0.5f;
            ImDrawList* list = ImGui::GetWindowDrawList();
            list->AddText(ImVec2(pos.x + h + theme::space(theme::space_e::XS), text_y),
                          theme::color(theme::color_e::TEXT), name.c_str());
            const std::string note = missing ? std::string("no entry") : glyph;
            const f32 note_w = ImGui::CalcTextSize(note.c_str()).x;
            const f32 right = pos.x + ImGui::GetContentRegionAvail().x;
            list->AddText(ImVec2(std::max(right - note_w, pos.x + h * 4.0f), text_y),
                          theme::color(ink == theme::color_e::WARNING_TEXT ? ink : theme::color_e::TEXT_MUTED),
                          note.c_str());
            ImGui::PopID();
        }

        void filter_glyphs()
        {
            g_shown.clear();
            const std::string_view search = g_search;
            for (u32 i = 0; i < g_sorted.size(); i++)
            {
                if (search.empty() || g_sorted[i].first.find(search) != std::string::npos) { g_shown.push_back(i); }
            }
            g_shown_dirty = false;
        }
    } // namespace

    void init()
    {
        read_map();
        read_file(true);
    }

    void update()
    {
        const f64 now = ImGui::GetTime();
        if (now < g_next_poll) { return; }
        g_next_poll = now + 0.5;
        const std::filesystem::file_time_type time = file_time();
        if (time != std::filesystem::file_time_type{} && time != g_file_time) { read_file(false); }
    }

    glyph_t glyph(std::string_view name) { return g_phosphor.empty() ? glyph_t{} : encode(codepoint(name)); }

    std::string label(std::string_view name, std::string_view text)
    {
        const glyph_t g = glyph(name);
        if (g.text[0] == '\0') { return std::string(text); }
        std::string out = g.c_str();
        out += ' ';
        out += text;
        return out;
    }

    std::string_view of_type(const reflection::type_t& type, const void* value)
    {
        const char* name = reflection::icon_of(type, value);
        return name ? name : "component";
    }

    std::string_view of_entity(ecs::registry_t& registry, ecs::entity_t entity)
    {
        if (g_ranked_generation != reflection::generation()) { rank_components(); }
        for (const ranked_t& ranked : g_ranked)
        {
            if (const void* value = ranked.type->component->get(registry, entity))
            {
                return reflection::icon_of(*ranked.type, value);
            }
        }
        return "entity";
    }

    std::string asset_name(std::string_view type_key) { return "asset." + std::string(type_key); }

    f32 size() { return std::round(ImGui::GetFontSize() * theme::ICON_RATIO); }

    void draw(ImDrawList* draw, std::string_view name, ImVec2 center, f32 size, ImU32 color, style_e style)
    {
        ImFont* font = style == style_e::FILL ? theme::icon_fill_font() : theme::body_font();
        if (!font || g_phosphor.empty()) { return; }
        const u32 cp = codepoint(name);
        if (cp == 0) { return; }

        // the merged Regular glyphs are ICON_RATIO of the body font's size
        const f32 font_size = style == style_e::FILL ? size : size / theme::ICON_RATIO;
        ImFontBaked* baked = font->GetFontBaked(font_size);
        const ImFontGlyph* g = baked->FindGlyph(static_cast<ImWchar>(cp));
        if (!g) { return; }
        // Phosphor's outlines keep their artboard's left edge (every box starts at x 0) and span the em: centred on the
        // advance across, the box down
        const f32 scale = font_size / baked->Size;
        const ImVec2 at(std::round(center.x - g->AdvanceX * scale * 0.5f),
                        std::round(center.y - (g->Y0 + g->Y1) * scale * 0.5f));
        draw->AddText(font, font_size, at, color, encode(cp).c_str());
    }

    void draw_tab()
    {
        if (g_phosphor.empty() || !theme::body_font())
        {
            ImGui::TextColored(theme::color_vec(theme::color_e::WARNING_TEXT), "No icon font or map (see the log)");
            return;
        }
        ImGui::TextDisabled("%s", file_path().string().c_str());
        ImGui::TextDisabled("Pick an entry, then a glyph: the table saves at once");

        constexpr ImGuiTableFlags TABLE = ImGuiTableFlags_Resizable | ImGuiTableFlags_BordersInnerV;
        if (!ImGui::BeginTable("##icons", 2, TABLE, ImGui::GetContentRegionAvail())) { return; }
        ImGui::TableSetupColumn("Entries", ImGuiTableColumnFlags_WidthStretch, 0.5f);
        ImGui::TableSetupColumn("Glyphs", ImGuiTableColumnFlags_WidthStretch, 0.5f);
        ImGui::TableNextRow();

        ImGui::TableNextColumn();
        ImGui::BeginChild("##entries", ImVec2(0.0f, ImGui::GetContentRegionAvail().y));
        draw_entry("fallback", g_fallback_name, phosphor(g_fallback_name), false);
        ImGui::Separator();
        for (size_t i = 0; i < g_entries.size(); i++)
        {
            // assign may grow the list
            const entry_t entry = g_entries[i];
            draw_entry(entry.name, entry.glyph, entry.codepoint, false);
        }
        if (!g_missing.empty())
        {
            ImGui::SeparatorText("Asked for, no entry");
            std::vector<std::string> missing(g_missing.begin(), g_missing.end());
            std::ranges::sort(missing);
            for (const std::string& name : missing) { draw_entry(name, {}, 0, true); }
        }
        ImGui::EndChild();

        ImGui::TableNextColumn();
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::InputTextWithHint("##search", "search glyphs", g_search, sizeof(g_search))) { g_shown_dirty = true; }
        if (g_shown_dirty) { filter_glyphs(); }

        ImGui::BeginChild("##glyphs", ImVec2(0.0f, ImGui::GetContentRegionAvail().y));
        const f32 cell = std::round(size() * 2.2f);
        const i32 columns = std::max(1, static_cast<i32>(ImGui::GetContentRegionAvail().x / cell));
        const i32 rows = (static_cast<i32>(g_shown.size()) + columns - 1) / columns;
        ImGuiListClipper clipper;
        clipper.Begin(rows, cell);
        while (clipper.Step())
        {
            for (i32 row = clipper.DisplayStart; row < clipper.DisplayEnd; row++)
            {
                for (i32 column = 0; column < columns; column++)
                {
                    const size_t at = static_cast<size_t>(row * columns + column);
                    if (at >= g_shown.size()) { break; }
                    const auto& [name, cp] = g_sorted[g_shown[at]];
                    if (column > 0) { ImGui::SameLine(0.0f, 0.0f); }
                    ImGui::PushID(static_cast<i32>(cp));
                    const ImVec2 pos = ImGui::GetCursorScreenPos();
                    if (ImGui::InvisibleButton("##glyph", ImVec2(cell, cell)) && !g_selected.empty())
                    {
                        assign(g_selected, name);
                    }
                    const bool hovered = ImGui::IsItemHovered();
                    if (hovered)
                    {
                        ImGui::GetWindowDrawList()->AddRectFilled(pos, ImVec2(pos.x + cell, pos.y + cell),
                                                                  theme::color(theme::color_e::HOVER),
                                                                  theme::radius(theme::radius_e::SMALL));
                        ImGui::SetTooltip("%s", name.c_str());
                    }
                    draw(ImGui::GetWindowDrawList(), name, ImVec2(pos.x + cell * 0.5f, pos.y + cell * 0.5f),
                         std::round(size() * 1.4f),
                         theme::color(hovered ? theme::color_e::TEXT : theme::color_e::TEXT_SECONDARY));
                    ImGui::PopID();
                }
            }
        }
        ImGui::EndChild();
        ImGui::EndTable();
    }
} // namespace tau::editor::icons
