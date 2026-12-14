#include "scene_view.h"

#include "imgui.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <array>

namespace tau::editor::scene_view
{
    namespace
    {
        using renderer::frame::debug_view_e;
        using renderer::frame::debug_view_kind_e;

        struct gizmo_info_t
        {
            const char* label;
            const char* tooltip;
        };

        constexpr std::array<gizmo_info_t, static_cast<size_t>(gizmo_e::COUNT)> GIZMOS = {
            {
             {"Colliders", "Outline colliders: static green, kinematic blue, dynamic orange, sensors yellow,\n"
                              "gray without a rigidbody."},
             {"Lights", "Every light's shape; the selected ones show without it."},
             {"Decals", "Every decal's box; the selected ones show without it."},
             {"GI Volumes",
                 "Every irradiance volume's box and where its blend ends; the selected ones show without it."},
             {"Reflection Probes", "Every reflection probe's box, where its fade ends and its capture point; the "
                                      "selected ones show without it."},
             {"Fog Volumes",
                 "Every fog volume's shape and where its edge fade starts; the selected ones show without it."},
             {"Profile Volumes",
                 "Every local profile volume's box and where its blend ends; the selected ones show without it."},
             }
        };

#define TAU_DEBUG_VIEW_LABEL(name, value, label, key, kind, output) label,
        constexpr const char* DEBUG_VIEW_LABELS[] = {TAU_DEBUG_VIEW_LIST(TAU_DEBUG_VIEW_LABEL)};
#undef TAU_DEBUG_VIEW_LABEL
        constexpr u32 DEBUG_VIEW_COUNT = static_cast<u32>(std::size(DEBUG_VIEW_LABELS));

        struct kind_group_t
        {
            debug_view_kind_e kind;
            const char* heading;
        };

        constexpr kind_group_t KINDS[] = {
            {debug_view_kind_e::SHADED, "Shaded"        },
            {debug_view_kind_e::LIT,    "Lighting terms"},
            {debug_view_kind_e::UNLIT,  "Buffers"       },
        };

        options_t g_options;

        u32 gizmo_bit(u32 gizmo) { return 1u << gizmo; }

        f32 combo_width(const char* preview)
        { return ImGui::CalcTextSize(preview).x + ImGui::GetStyle().FramePadding.x * 2.0f + ImGui::GetFrameHeight(); }

        f32 checkbox_width(const char* label)
        { return ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize(label).x; }

        // the widest label: the strip keeps its place when the view changes
        f32 debug_view_width()
        {
            f32 widest = 0.0f;
            for (const char* label : DEBUG_VIEW_LABELS) { widest = std::max(widest, ImGui::CalcTextSize(label).x); }
            return widest + ImGui::GetStyle().FramePadding.x * 2.0f + ImGui::GetFrameHeight();
        }
    } // namespace

    void init(editor_context_t&)
    {
        using commands::command_e;
        using commands::request_t;

        commands::set(command_e::DEBUG_VIEW, {.label = "Debug View",
                                              .checked = [](const editor_context_t&, u32 value)
                                              { return static_cast<u32>(g_options.debug_view) == value; },
                                              .run =
                                                  [](world_t&, editor_context_t&, const request_t& request)
                                              {
                                                  if (request.value < DEBUG_VIEW_COUNT)
                                                  {
                                                      g_options.debug_view = static_cast<debug_view_e>(request.value);
                                                  }
                                              }});
        commands::set(command_e::GIZMO,
                      {.label = "Gizmo",
                       .checked = [](const editor_context_t&, u32 value)
                       { return value < GIZMOS.size() && (g_options.gizmos & gizmo_bit(value)) != 0; },
                       .run =
                           [](world_t&, editor_context_t&, const request_t& request)
                       {
                           if (request.value < GIZMOS.size()) { g_options.gizmos ^= gizmo_bit(request.value); }
                       }});
        commands::set(command_e::POST_PROCESSING,
                      {.id = "post_processing",
                       .label = "Post",
                       .checked = [](const editor_context_t&, u32) { return g_options.post_processing; },
                       .run = [](world_t&, editor_context_t&, const request_t&)
                       { g_options.post_processing = !g_options.post_processing; }});
        commands::set(command_e::STATS, {.id = "stats",
                                         .label = "Renderer Stats",
                                         .checked = [](const editor_context_t&, u32) { return g_options.stats; },
                                         .run = [](world_t&, editor_context_t&, const request_t&)
                                         { g_options.stats = !g_options.stats; }});
    }

    const options_t& options() { return g_options; }

    bool shows(gizmo_e gizmo) { return (g_options.gizmos & gizmo_bit(static_cast<u32>(gizmo))) != 0; }

    void draw_menus(const editor_context_t& ctx, f32 y)
    {
        using commands::command_e;

        constexpr const char* GIZMOS_LABEL = "Gizmos";
        constexpr const char* POST_LABEL = "Post";
        constexpr const char* STATS_LABEL = "Stats";

        const ImGuiStyle& style = ImGui::GetStyle();
        const f32 view_w = debug_view_width();
        const f32 width = combo_width(GIZMOS_LABEL) + view_w + checkbox_width(POST_LABEL) +
                          checkbox_width(STATS_LABEL) + style.ItemSpacing.x * 3.0f;
        ImGui::SetCursorPos(ImVec2(std::max(ImGui::GetWindowWidth() - width - 6.0f, 6.0f), y));

        ImGui::SetNextItemWidth(combo_width(GIZMOS_LABEL));
        if (ImGui::BeginCombo("##gizmos", GIZMOS_LABEL))
        {
            // several switches in one visit
            ImGui::PushItemFlag(ImGuiItemFlags_AutoClosePopups, false);
            for (u32 i = 0; i < GIZMOS.size(); i++)
            {
                commands::menu_item(ctx, {.command = command_e::GIZMO, .value = i}, GIZMOS[i].label);
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("%s", GIZMOS[i].tooltip); }
            }
            ImGui::PopItemFlag();
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Which gizmos show for every entity, not only the selected"); }

        ImGui::SameLine();
        ImGui::SetNextItemWidth(view_w);
        const u32 current = static_cast<u32>(g_options.debug_view);
        if (ImGui::BeginCombo("##debug_view", DEBUG_VIEW_LABELS[current], ImGuiComboFlags_HeightLargest))
        {
            for (const kind_group_t& group : KINDS)
            {
                ImGui::SeparatorText(group.heading);
                for (u32 i = 0; i < DEBUG_VIEW_COUNT; i++)
                {
                    if (renderer::frame::DEBUG_VIEW_INFO[i].kind != group.kind) { continue; }
                    commands::menu_item(ctx, {.command = command_e::DEBUG_VIEW, .value = i}, DEBUG_VIEW_LABELS[i]);
                }
            }
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Debug view"); }

        ImGui::SameLine();
        commands::checkbox(ctx, command_e::POST_PROCESSING, POST_LABEL);
        commands::tooltip(command_e::POST_PROCESSING, "Run the camera's post-process stack and volumes in the "
                                                      "viewport.\nOff still tonemaps, so the scene stays viewable.");

        ImGui::SameLine();
        commands::checkbox(ctx, command_e::STATS, STATS_LABEL);
        commands::tooltip(command_e::STATS, "The renderer's stats over the scene view");
    }
} // namespace tau::editor::scene_view
