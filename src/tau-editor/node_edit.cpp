#include "node_edit.h"

#include "tau-editor/curve_edit.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/assets/texture.h"
#include "tau/world.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <utility>
#include <vector>

namespace tau::editor::node_edit
{
    namespace
    {
        using nodes::input_e;
        using nodes::type_e;

        // a hundred pixels for what it is now, or was at first
        f32 drag_speed(const f32* v, i32 count, const f32* initial)
        {
            f32 most = 0.2f;
            for (i32 i = 0; i < count; i++) { most = std::max({most, std::abs(v[i]), std::abs(initial[i])}); }
            return most * 0.01f;
        }

        bool draw_floats(const char* label, f32* v, i32 count, f32 lo, f32 hi, const f32* initial)
        {
            const std::string id = widgets::label_column(label);
            constexpr const char* FORMAT = "%.6g";
            if (hi > lo) { return ImGui::SliderScalarN(id.c_str(), ImGuiDataType_Float, v, count, &lo, &hi, FORMAT); }
            return ImGui::DragScalarN(id.c_str(), ImGuiDataType_Float, v, count, drag_speed(v, count, initial), nullptr,
                                      nullptr, FORMAT, ImGuiSliderFlags_NoRoundToFormat);
        }

        bool draw_whole(const char* label, f32& v, i32 lo, i32 hi, i32 least)
        {
            i32 whole = static_cast<i32>(v);
            const std::string id = widgets::label_column(label);
            const bool changed = hi > lo ? ImGui::SliderInt(id.c_str(), &whole, lo, hi)
                                         : ImGui::DragInt(id.c_str(), &whole, 0.1f, least, INT_MAX);
            if (changed) { v = static_cast<f32>(std::max(whole, least)); }
            return changed;
        }

        bool draw_switch(const char* label, f32& v)
        {
            bool on = v != 0.0f;
            const bool changed = widgets::checkbox(widgets::label_column(label).c_str(), &on);
            if (changed) { v = on ? 1.0f : 0.0f; }
            return changed;
        }

        bool draw_texture(world_t& world, const char* label, asset_t<texture_t>& texture)
        {
            asset_handle_t picked = texture.handle;
            if (!widgets::asset_slot(world, label, get_type_id<texture_t>(), texture.handle, picked, "##texture"))
            {
                return false;
            }
            texture = asset_t<texture_t>{picked};
            return true;
        }

        // "None, Linear, Round"
        bool draw_names(const char* label, const std::string& names, f32& v)
        {
            std::vector<std::string> labels;
            for (size_t at = 0; at < names.size();)
            {
                const size_t end = std::min(names.find(',', at), names.size());
                std::string one = names.substr(at, end - at);
                one.erase(0, std::min(one.find_first_not_of(' '), one.size()));
                labels.push_back(std::move(one));
                at = end + 1;
            }
            const size_t now = static_cast<size_t>(std::max(v, 0.0f));
            bool changed = false;
            const std::string id = widgets::label_column(label);
            if (ImGui::BeginCombo(id.c_str(), now < labels.size() ? labels[now].c_str() : ""))
            {
                for (size_t i = 0; i < labels.size(); i++)
                {
                    if (!ImGui::Selectable(labels[i].c_str(), i == now)) { continue; }
                    v = static_cast<f32>(i);
                    changed = true;
                }
                ImGui::EndCombo();
            }
            return changed;
        }

        template <typename T>
        bool draw_exposed(world_t& world, const char* label, const nodes::input_t& input, T& v, bool compact)
        {
            const f32 lo = input.range.x;
            const f32 hi = input.range.y;
            const auto numbers = [&](i32 count)
            { return draw_floats(label, &v.number.x, count, lo, hi, &input.number.x); };
            switch (input.type)
            {
            case input_e::NUMBER: return numbers(1);
            case input_e::VECTOR2: return numbers(2);
            case input_e::VECTOR3: return numbers(3);
            case input_e::WHOLE:
                return draw_whole(label, v.number.x, static_cast<i32>(lo), static_cast<i32>(hi), INT_MIN);
            case input_e::SWITCH: return draw_switch(label, v.number.x);
            case input_e::COLOR:
                return widgets::color_edit(label, &v.number.x, 4, compact ? ImGuiColorEditFlags_NoInputs : 0);
            case input_e::TEXTURE: return draw_texture(world, label, v.texture);
            case input_e::CURVE: return curve_edit::draw(world, label, v.curve, !compact);
            case input_e::GRADIENT: return curve_edit::draw(world, label, v.gradient, !compact);
            }
            return false;
        }

        char lower(char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }

        // where it is found in it, how well: 0 at its start, 1 at a word's, 2 anywhere; -1: not
        i32 match(std::string_view text, std::string_view part)
        {
            const auto it =
                std::ranges::search(text, part, [](char a, char b) { return lower(a) == lower(b); }).begin();
            if (part.empty() || it == text.begin()) { return 0; }
            if (it == text.end()) { return -1; }
            if (*(it - 1) == ' ') { return 1; }
            return 2;
        }
    } // namespace

    ImU32 color_of(type_e type)
    {
        switch (type)
        {
        case type_e::ANY: return IM_COL32(150, 158, 150, 255);
        case type_e::FLOAT: return IM_COL32(168, 190, 204, 255);
        case type_e::FLOAT2: return IM_COL32(104, 190, 182, 255);
        case type_e::FLOAT3: return IM_COL32(168, 146, 226, 255);
        case type_e::FLOAT4: return IM_COL32(224, 146, 186, 255);
        case type_e::INT:
        case type_e::UINT: return IM_COL32(122, 148, 214, 255);
        case type_e::BOOL: return IM_COL32(196, 162, 128, 255);
        case type_e::TEXTURE: return IM_COL32(206, 134, 96, 255);
        case type_e::CURVE: return IM_COL32(186, 200, 104, 255);
        case type_e::GRADIENT: return IM_COL32(212, 188, 150, 255);
        case type_e::EVENT: return IM_COL32(228, 232, 228, 255);
        }
        return IM_COL32_WHITE;
    }

    ImU32 color_of(nodes::tint_e tint)
    {
        switch (tint)
        {
        case nodes::tint_e::NONE: break;
        case nodes::tint_e::GREEN: return IM_COL32(118, 170, 120, 255);
        case nodes::tint_e::BLUE: return IM_COL32(104, 150, 206, 255);
        case nodes::tint_e::VIOLET: return IM_COL32(158, 134, 208, 255);
        case nodes::tint_e::ORANGE: return IM_COL32(208, 150, 92, 255);
        case nodes::tint_e::RED: return IM_COL32(204, 108, 104, 255);
        }
        return IM_COL32(150, 158, 150, 255);
    }

    const char* label_of(type_e type)
    {
        switch (type)
        {
        case type_e::ANY: return "Number or vector";
        case type_e::FLOAT: return "Number";
        case type_e::FLOAT2: return "Vector of 2";
        case type_e::FLOAT3: return "Vector";
        case type_e::FLOAT4: return "Colour";
        case type_e::INT:
        case type_e::UINT: return "Whole number";
        case type_e::BOOL: return "Switch";
        case type_e::TEXTURE: return "Texture";
        case type_e::CURVE: return "Curve";
        case type_e::GRADIENT: return "Gradient";
        case type_e::EVENT: return "Start";
        }
        return "";
    }

    std::string label_of(std::string_view name)
    {
        std::string out(name);
        std::ranges::replace(out, '_', ' ');
        if (!out.empty()) { out[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(out[0]))); }
        return out;
    }

    bool has_value(const nodes::pin_t& pin)
    { return pin.member.edit != shader_member_edit_e::HIDDEN && pin.member.edit != shader_member_edit_e::SAMPLER; }

    f32 lines_of(type_e type)
    {
        if (type == type_e::CURVE) { return curve_edit::CURVE_LINES; }
        return type == type_e::GRADIENT ? curve_edit::GRADIENT_LINES : 1.0f;
    }

    bool draw_value(world_t& world, const nodes::pin_t& pin, nodes::node_t& node, bool compact)
    {
        const shader_member_t& m = pin.member;
        const std::string label = label_of(m.name);
        const nodes::value_t* set = nodes::find(node.values, m.name);

        if (pin.type == type_e::TEXTURE || pin.type == type_e::CURVE || pin.type == type_e::GRADIENT)
        {
            nodes::value_t v;
            if (set) { v = *set; }
            bool changed = false;
            if (pin.type == type_e::TEXTURE) { changed = draw_texture(world, label.c_str(), v.texture); }
            else if (pin.type == type_e::CURVE) { changed = curve_edit::draw(world, label.c_str(), v.curve, !compact); }
            else
            {
                changed = curve_edit::draw(world, label.c_str(), v.gradient, !compact);
            }
            if (!changed) { return false; }
            const bool none = pin.type == type_e::TEXTURE ? !v.texture.is_valid()
                              : pin.type == type_e::CURVE ? v.curve.keys.empty()
                                                          : v.gradient.keys.empty();
            if (none)
            {
                std::erase_if(node.values, [&m](const nodes::value_t& x) { return x.input == m.name; });
            }
            else if (pin.type == type_e::TEXTURE) { nodes::set(node.values, {m.name, v.texture}); }
            else if (pin.type == type_e::CURVE) { nodes::set(node.values, {m.name, std::move(v.curve)}); }
            else
            {
                nodes::set(node.values, {m.name, std::move(v.gradient)});
            }
            return true;
        }

        vec4 v = set && set->set.has(nodes::value_t::NUMBER) ? set->number : pin.initial;
        const i32 count = static_cast<i32>(std::max(nodes::width(pin.type), 1u));
        bool changed = false;
        if (m.edit == shader_member_edit_e::ENUM) { changed = draw_names(label.c_str(), m.enum_names, v.x); }
        else if (m.edit == shader_member_edit_e::COLOR && count >= 3)
        {
            changed = widgets::color_edit(label.c_str(), &v.x, static_cast<u32>(count),
                                          compact ? ImGuiColorEditFlags_NoInputs : 0);
        }
        else if (pin.type == type_e::BOOL) { changed = draw_switch(label.c_str(), v.x); }
        else if (pin.type == type_e::INT || pin.type == type_e::UINT)
        {
            changed = draw_whole(label.c_str(), v.x, static_cast<i32>(m.range_min), static_cast<i32>(m.range_max),
                                 pin.type == type_e::UINT ? 0 : INT_MIN);
        }
        else
        {
            changed = draw_floats(label.c_str(), &v.x, count, m.range_min, m.range_max, &pin.initial.x);
        }
        if (!changed) { return false; }

        // one number for as many as it turns out to take
        if (pin.type == type_e::ANY) { v = {v.x, v.x, v.x, v.x}; }
        bool as_first = true;
        for (i32 i = 0; i < count; i++) { as_first = as_first && v[i] == pin.initial[i]; }
        if (as_first)
        {
            std::erase_if(node.values, [&m](const nodes::value_t& x) { return x.input == m.name; });
        }
        else
        {
            nodes::set(node.values, {m.name, v});
        }
        return true;
    }

    bool draw_value(world_t& world, const char* label, const nodes::input_t& input, nodes::input_t& value, bool compact)
    { return draw_exposed(world, label, input, value, compact); }

    bool draw_value(world_t& world, const char* label, const nodes::input_t& input, nodes::value_t& value, bool compact)
    { return draw_exposed(world, label, input, value, compact); }

    nodes::value_t value_of(const nodes::input_t& input)
    {
        nodes::value_t v;
        v.input = input.name;
        v.set.add(nodes::value_t::INPUT);
        v.set.add(nodes::field_of(input.type));
        v.number = input.number;
        v.texture = input.texture;
        v.curve = input.curve;
        v.gradient = input.gradient;
        return v;
    }

    input_e exposed_as(const nodes::pin_t& pin, type_e type)
    {
        switch (type)
        {
        case type_e::FLOAT2: return input_e::VECTOR2;
        case type_e::FLOAT3: return pin.member.edit == shader_member_edit_e::COLOR ? input_e::COLOR : input_e::VECTOR3;
        case type_e::FLOAT4: return input_e::COLOR;
        case type_e::INT:
        case type_e::UINT: return input_e::WHOLE;
        case type_e::BOOL: return input_e::SWITCH;
        case type_e::TEXTURE: return input_e::TEXTURE;
        case type_e::CURVE: return input_e::CURVE;
        case type_e::GRADIENT: return input_e::GRADIENT;
        case type_e::ANY:
        case type_e::EVENT:
        case type_e::FLOAT: break;
        }
        return input_e::NUMBER;
    }

    void search_t::open()
    {
        *this = {};
        opening = true;
    }

    std::optional<size_t> search_t::draw(const char* id, std::span<const entry_t> entries)
    {
        if (std::exchange(opening, false)) { ImGui::OpenPopup(id); }
        const f32 em = ImGui::GetFontSize();
        ImGui::SetNextWindowSize({em * 18.0f, 0.0f});
        if (!ImGui::BeginPopup(id)) { return std::nullopt; }

        std::optional<size_t> picked;
        if (text[0] == '\0' && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) { ImGui::CloseCurrentPopup(); }
        if (ImGui::IsWindowAppearing()) { ImGui::SetKeyboardFocusHere(); }
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::InputTextWithHint("##search", "Search", text, sizeof(text), ImGuiInputTextFlags_EscapeClearsAll))
        {
            at = 0;
        }

        std::vector<size_t> found;
        for (size_t i = 0; i < entries.size(); i++)
        {
            if (match(entries[i].label, text) >= 0 || (text[0] != '\0' && match(entries[i].group, text) >= 0))
            {
                found.push_back(i);
            }
        }
        const bool typed = text[0] != '\0';
        if (typed)
        {
            // the shorter of two alike, the group's own after the labels'
            const auto rank = [&](size_t i)
            {
                const i32 m = match(entries[i].label, text);
                return std::pair(m >= 0 ? m : 3, m >= 0 ? entries[i].label.size() : 0);
            };
            std::ranges::stable_sort(found, {}, rank);
        }

        bool moved = false;
        if (!found.empty())
        {
            const size_t before = at;
            if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) { at = (at + 1) % found.size(); }
            if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) { at = (at + found.size() - 1) % found.size(); }
            at = std::min(at, found.size() - 1);
            moved = at != before;
            if (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false))
            {
                picked = found[at];
            }
        }

        const f32 height =
            std::min(20.0f, static_cast<f32>(found.size()) + 6.0f) * ImGui::GetTextLineHeightWithSpacing();
        if (ImGui::BeginChild("##found", {0.0f, height}, 0, ImGuiWindowFlags_NoNavInputs))
        {
            const std::string* group = nullptr;
            for (size_t n = 0; n < found.size(); n++)
            {
                const entry_t& e = entries[found[n]];
                if (!typed && (!group || *group != e.group))
                {
                    group = &e.group;
                    if (!e.group.empty()) { ImGui::SeparatorText(e.group.c_str()); }
                }
                ImGui::PushID(static_cast<i32>(n));
                const f32 right = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
                if (ImGui::Selectable(e.label.c_str(), n == at)) { picked = found[n]; }
                if (moved && n == at) { ImGui::SetScrollHereY(); }
                if (!e.tooltip.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
                {
                    ImGui::SetTooltip("%s", e.tooltip.c_str());
                }
                if (typed && !e.group.empty())
                {
                    const f32 width = ImGui::CalcTextSize(e.group.c_str()).x;
                    ImGui::SameLine(right - width);
                    ImGui::TextDisabled("%s", e.group.c_str());
                }
                ImGui::PopID();
            }
            if (found.empty()) { ImGui::TextDisabled("Nothing by that name"); }
        }
        ImGui::EndChild();
        if (picked) { ImGui::CloseCurrentPopup(); }
        ImGui::EndPopup();
        return picked;
    }
} // namespace tau::editor::node_edit
