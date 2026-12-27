#include "scene_view.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/graphics_settings.h"
#include "tau-editor/handle_math.h"
#include "tau-editor/handles.h"
#include "tau-editor/history.h"
#include "tau-editor/outline_feed.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau-editor/picking.h"
#include "tau-editor/placing.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/profiler.h"
#include "tau-editor/settings.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/audio/audio.h"
#include "tau/components/renderer.h"
#include "tau/hash.h"
#include "tau/input.h"
#include "tau/render/path_trace.h"
#include "tau/render/post/exposure.h"
#include "tau/render/stats.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/camera.h"
#include "tau/systems/guid.h"
#include "tau/time.h"
#include "tau/ui/ui_internal.h"
#include "tau/world.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace tau::editor::scene_view
{
    namespace
    {
        using renderer::frame::debug_view_e;
        using renderer::frame::debug_view_kind_e;

        struct gizmo_info_t
        {
            const char* id;
            const char* label;
            const char* tooltip;
        };

        constexpr std::array<gizmo_info_t, static_cast<size_t>(gizmo_e::COUNT)> GIZMOS = {
            {
             {"colliders", "Colliders",
                 "Outline colliders: static green, kinematic blue, dynamic orange, sensors yellow,\n"
                 "gray without a rigidbody."},
             {"lights", "Lights", "Every light's shape; the selected ones show without it."},
             {"decals", "Decals", "Every decal's box; the selected ones show without it."},
             {"gi_volumes", "GI Volumes",
                 "Every irradiance volume's box and where its blend ends; the selected ones show without it."},
             {"reflection_probes", "Reflection Probes",
                 "Every reflection probe's box, where its fade ends and its capture point; the "
                 "selected ones show without it."},
             {"fog_volumes", "Fog Volumes",
                 "Every fog volume's and fog source's shape and where its edge fade starts; the selected ones show\n"
                 "without it."},
             {"force_fields", "Force Fields",
                 "Every force field's shape and where its edge fade ends; the selected ones show without it, and how\n"
                 "the air moves in them."},
             {"profile_volumes", "Profile Volumes",
                 "Every local profile volume's box and where its blend ends; the selected ones show without it."},
             {"view_links", "View Links",
                 "Every view link's surface and, carried through the link, where its far side lies at the exit, with\n"
                 "their fronts; the selected ones show without it."},
             {"clip_planes", "Clip Planes",
                 "Every clip plane's plane with the side it keeps; the selected ones show without it."},
             {"sounds", "Sounds",
                 "How far every sound with a place is heard; the selected ones show without it, and up to where they\n"
                 "are at full volume too."},
             }
        };

        constexpr std::array<gizmo_info_t, static_cast<size_t>(gizmo_level_e::COUNT)> GIZMO_LEVELS = {
            {
             {"none", "None", "No gizmos and no selection outline. The transform handles stay."},
             {"selected", "Selected", "Only the selected entities' gizmos and their outline."},
             {"kinds", "Selected and These",
                 "The selected entities', and every one of the kinds switched on below."},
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

        constexpr f32 CLICK_SLOP_PX = 4.0f;
        constexpr f32 MAX_GROUND_DISTANCE = 500.0f;

        options_t g_options;
        view_t g_view;

        // a left press in the view, for the click on its release
        bool g_pressed = false;
        vec2 g_press_pixel;
        bool g_was_picking = false;

        u32 gizmo_bit(u32 gizmo) { return 1u << gizmo; }

        constexpr std::array<const char*, static_cast<size_t>(tab_e::COUNT)> TABS = {"Scene Viewport", "Game Viewport"};
        // frames ImGui may take to bring a tab to the front
        constexpr u32 SHOW_FRAMES = 3;

        tab_e g_tab = tab_e::SCENE;
        // Edit's, for Stop
        tab_e g_edit_tab = tab_e::SCENE;
        u32 g_showing = 0;

        gizmo_level_e& tab_level() { return g_tab == tab_e::SCENE ? g_options.scene_gizmos : g_options.game_gizmos; }

        // the widest label: the strip keeps its place when the view changes
        f32 debug_view_width()
        {
            f32 widest = 0.0f;
            for (const char* label : DEBUG_VIEW_LABELS) { widest = std::max(widest, ImGui::CalcTextSize(label).x); }
            return widest + ImGui::GetStyle().FramePadding.x * 2.0f + ImGui::GetFrameHeight();
        }

        // a group floating over the view on a plate: drawn in front, the plate behind once its size is known
        template <typename body_fn>
        ImRect island(ImVec2 at, body_fn&& body)
        {
            const f32 pad = theme::space(theme::space_e::XS);
            const f32 radius = theme::radius(theme::radius_e::MEDIUM);
            ImDrawList* draw = ImGui::GetWindowDrawList();
            draw->ChannelsSplit(2);
            draw->ChannelsSetCurrent(1);
            ImGui::SetCursorScreenPos({std::round(at.x + pad), std::round(at.y + pad)});
            ImGui::BeginGroup();
            body();
            ImGui::EndGroup();
            const ImRect rect({ImGui::GetItemRectMin().x - pad, ImGui::GetItemRectMin().y - pad},
                              {ImGui::GetItemRectMax().x + pad, ImGui::GetItemRectMax().y + pad});
            draw->ChannelsSetCurrent(0);
            draw->AddRectFilled(rect.Min, rect.Max, theme::color(theme::color_e::SURFACE_ELEVATED), radius);
            draw->AddRect(rect.Min, rect.Max, theme::color(theme::color_e::BORDER_ELEVATED), radius);
            draw->ChannelsMerge();
            return rect;
        }

        // the left island: the transform tools, their axes and snap steps
        void draw_tools(const editor_context_t& ctx)
        {
            using commands::command_e;
            const f32 tight = theme::space(theme::space_e::XXS);
            const std::pair<command_e, const char*> tools[] = {
                {command_e::SELECT_TOOL, "Select only"},
                {command_e::MOVE_TOOL,   "Move"       },
                {command_e::ROTATE_TOOL, "Rotate"     },
                {command_e::SCALE_TOOL,  "Scale"      },
            };
            for (const auto& [command, tooltip] : tools)
            {
                commands::icon_button(ctx, command);
                commands::tooltip(command, tooltip);
                ImGui::SameLine(0.0f, tight);
            }

            widgets::group_separator();
            commands::icon_button(ctx, command_e::HANDLE_SPACE, handles::local() ? "space.local" : "space.world");
            commands::tooltip(command_e::HANDLE_SPACE, handles::local()
                                                           ? "Handle axes: the entity's own (click: the world's)"
                                                           : "Handle axes: the world's (click: the entity's own)");

            ImGui::SameLine(0.0f, tight);
            if (widgets::icon_button("##snap", "snap", "Snap steps, used while Ctrl is held during a drag"))
            {
                ImGui::OpenPopup("SnapSettings");
            }
            if (ImGui::BeginPopup("SnapSettings"))
            {
                const bool edited = handles::edit_snaps(120.0f);
                ImGui::TextDisabled("Hold Ctrl while dragging");
                if (edited) { settings::save(); }
                ImGui::EndPopup();
            }
        }

        // the menus' width but the debug view's box
        f32 menus_rest_width()
        {
            std::string changes;
            const u32 debug_count = graphics_settings::debug_changes(&changes);
            char debug_label[32] = {};
            std::snprintf(debug_label, sizeof(debug_label), "Debug: %u", debug_count);
            const ImGuiStyle& style = ImGui::GetStyle();
            const f32 debug_w =
                debug_count > 0 ? ImGui::CalcTextSize(debug_label).x + style.FramePadding.x * 2.0f + style.ItemSpacing.x
                                : 0.0f;
            return debug_w + ImGui::GetFrameHeight() * 3.0f + style.ItemSpacing.x +
                   theme::space(theme::space_e::XXS) * 2.0f;
        }

        // the view's menus from the cursor, the debug view's box view_w wide
        void draw_menus(const editor_context_t& ctx, f32 view_w)
        {
            using commands::command_e;

            std::string changes;
            const u32 debug_count = graphics_settings::debug_changes(&changes);
            char debug_label[32] = {};
            std::snprintf(debug_label, sizeof(debug_label), "Debug: %u", debug_count);
            const f32 tight = theme::space(theme::space_e::XXS);

            // the view is not what the renderer draws by default
            if (debug_count > 0)
            {
                ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::WARNING_TEXT));
                if (ImGui::Button(debug_label)) { graphics_settings::open_debug(); }
                ImGui::PopStyleColor();
                if (ImGui::IsItemHovered())
                {
                    ImGui::SetTooltip("Render Debug switches off their defaults:\n%s", changes.c_str());
                }
                ImGui::SameLine();
            }

            const ImVec2 gizmos_at = ImGui::GetCursorScreenPos();
            if (widgets::icon_button("##gizmos", "gizmos", "Gizmos: how much shows over the view, for each tab",
                                     widgets::button_e::NORMAL, ImGui::IsPopupOpen("##gizmo_menu")))
            {
                ImGui::OpenPopup("##gizmo_menu");
            }
            ImGui::SetNextWindowPos(ImVec2(gizmos_at.x, gizmos_at.y + ImGui::GetFrameHeight()));
            if (ImGui::BeginPopup("##gizmo_menu"))
            {
                // several switches in one visit
                ImGui::PushItemFlag(ImGuiItemFlags_AutoClosePopups, false);
                ImGui::SeparatorText(g_tab == tab_e::SCENE ? "In the Scene Tab" : "In the Game Tab");
                for (u32 i = 0; i < GIZMO_LEVELS.size(); i++)
                {
                    commands::menu_item(ctx, {.command = command_e::GIZMO_LEVEL, .value = i}, GIZMO_LEVELS[i].label);
                    if (ImGui::IsItemHovered()) { ImGui::SetTooltip("%s", GIZMO_LEVELS[i].tooltip); }
                }
                ImGui::Separator();
                ImGui::BeginDisabled(gizmo_level() != gizmo_level_e::KINDS);
                for (u32 i = 0; i < GIZMOS.size(); i++)
                {
                    commands::menu_item(ctx, {.command = command_e::GIZMO, .value = i}, GIZMOS[i].label);
                    if (ImGui::IsItemHovered()) { ImGui::SetTooltip("%s", GIZMOS[i].tooltip); }
                }
                ImGui::EndDisabled();
                ImGui::PopItemFlag();
                ImGui::EndPopup();
            }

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

            ImGui::SameLine(0.0f, tight);
            commands::icon_button(ctx, command_e::POST_PROCESSING);
            commands::tooltip(command_e::POST_PROCESSING,
                              "Post-processing: the camera's post-process stack and volumes in the "
                              "viewport.\nOff still tonemaps, so the scene stays viewable.");

            ImGui::SameLine(0.0f, tight);
            commands::icon_button(ctx, command_e::STATS);
            commands::tooltip(command_e::STATS, "Renderer stats over the scene view");
        }

        struct drop_point_t
        {
            vec3 at;
            vec3 normal = {0.0f, 1.0f, 0.0f};
        };

        // the hover pick's surface; without one the ground plane under the pixel, near enough, else a point in front of
        // the camera
        drop_point_t drop_point(const view_t& view, vec2 pixel)
        {
            if (const picking::hover_t h = picking::hover(); h.valid) { return {h.position, h.normal}; }
            const ray_t ray = ray_through(view, pixel);
            vec3 at = ray.origin + ray.direction * 5.0f;

            vec3 hit;
            if (handle_math::ray_plane(ray.origin, ray.direction, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, hit))
            {
                const vec3 to_hit = hit - ray.origin;
                if (dot(to_hit, to_hit) < MAX_GROUND_DISTANCE * MAX_GROUND_DISTANCE) { at = hit; }
            }
            return {at};
        }

        bool is_decal(const std::string& material)
        {
            const material_t* mat = assets::get(assets::load<material_t>(material));
            return mat && mat->domain == material_domain_e::DECAL;
        }

        struct drop_target_t
        {
            u64 guid = 0;
            ecs::entity_t entity = ecs::NULL_ENTITY;
            u32 submesh = 0;
        };

        // the hover pick's renderer and the submesh of its part
        drop_target_t material_target(world_t& world)
        {
            const picking::hover_t h = picking::hover();
            if (!h.valid || !world.registry.valid(h.entity)) { return {}; }
            const mesh_renderer_t* mr = world.registry.try_get<mesh_renderer_t>(h.entity);
            const mesh_t* mesh = mr ? assets::get(mr->mesh) : nullptr;
            if (!mesh || h.part >= mesh->parts.size()) { return {}; }
            return {guid_system::ensure(world.registry, h.entity), h.entity, mesh->parts[h.part].submesh};
        }

        // one undo step; on a prefab instance an override like any inspector edit
        void drop_material(world_t& world, const std::string& vfs, const drop_target_t& target, bool all)
        {
            if (target.guid == 0 || !world.registry.valid(target.entity)) { return; }
            mesh_renderer_t* mr = world.registry.try_get<mesh_renderer_t>(target.entity);
            const mesh_t* mesh = mr ? assets::get(mr->mesh) : nullptr;
            if (!mesh) { return; }
            const history::target_t undo = history::entity_target(target.guid);
            history::begin(world, all ? "Drop material on every slot" : "Drop material", {&undo, 1});
            const asset_t<material_t> material = assets::load<material_t>(vfs);
            if (all) { mr->materials.assign(mesh->submeshes.size(), material); }
            else
            {
                if (mr->materials.size() <= target.submesh) { mr->materials.resize(target.submesh + 1); }
                mr->materials[target.submesh] = material;
            }
            history::end(world);
        }

        // assets dropped on the image: a material on the submesh under the cursor, outlined until the drop, a decal's
        // onto the surface there; others through their editor's drop_in_viewport
        void accept_drops(world_t& world, editor_context_t& ctx)
        {
            bool picks = false;
            if (ctx.mode == editor_mode_e::EDIT && g_tab == tab_e::SCENE && ImGui::BeginDragDropTarget())
            {
                const std::vector<std::string> paths = panels::payload_paths(ImGui::GetDragDropPayload());
                // one material: onto the submesh under the cursor
                const asset_editors::asset_editor_t* single =
                    paths.size() == 1 ? asset_editors::of_path(paths.front()) : nullptr;
                const vec2 mouse = mouse_pixel(g_view);
                const bool material = single && single->type_id == get_type_id<material_t>();
                // picked a few frames behind
                picks = material || asset_editors::can_drop_in_viewport(paths);
                if (picks) { picking::request_hover(mouse); }
                if (material && is_decal(paths.front()))
                {
                    if (ImGui::AcceptDragDropPayload(panels::ASSET_PAYLOAD))
                    {
                        const drop_point_t p = drop_point(g_view, mouse);
                        placing::place_decal(world, ctx, paths.front(), p.at, p.normal,
                                             tau::forward(g_view.camera.rotation));
                    }
                }
                else if (material)
                {
                    const bool all = ImGui::GetIO().KeyShift;
                    const drop_target_t target = material_target(world);
                    if (target.guid != 0) { outline_feed::highlight(target.guid, target.submesh, all); }
                    if (ImGui::AcceptDragDropPayload(panels::ASSET_PAYLOAD))
                    {
                        drop_material(world, paths.front(), target, all);
                    }
                }
                else if (picks)
                {
                    if (ImGui::AcceptDragDropPayload(panels::ASSET_PAYLOAD))
                    {
                        asset_editors::drop_in_viewport(world, ctx, paths, drop_point(g_view, mouse).at);
                    }
                }
                ImGui::EndDragDropTarget();
            }
            // a later drag starts without an old answer
            if (g_was_picking && !picks) { picking::clear_hover(); }
            g_was_picking = picks;
        }

        // the main view's luminance histogram over EV100: the metered band brighter, the auto range's ends grey, the
        // metered EV yellow, the adapted one white
        // the plates under text over the scene
        ImU32 overlay_color() { return theme::color(theme::color_e::CANVAS, 0.63f); }

        void draw_exposure_histogram(ImDrawList* draw, ImVec2 at, const renderer::exposure::stats_t& e)
        {
            using theme::color_e;
            constexpr f32 WIDTH = 256.0f;
            constexpr f32 HEIGHT = 56.0f;
            const auto x_of = [&](f32 ev)
            {
                const f32 t = (ev - TAU_EXPOSURE_MIN_EV100) / TAU_EXPOSURE_EV_RANGE;
                return at.x + std::clamp(t, 0.0f, 1.0f) * WIDTH;
            };
            draw->AddRectFilled({at.x - 4.0f, at.y - 2.0f}, {at.x + WIDTH + 4.0f, at.y + HEIGHT + 14.0f},
                                overlay_color(), theme::radius(theme::radius_e::SMALL));
            u32 most = 1;
            for (const u32 b : e.bins) { most = std::max(most, b); }
            const f32 low = e.meter_low * static_cast<f32>(e.samples);
            const f32 high = e.meter_high * static_cast<f32>(e.samples);
            f32 below = 0.0f;
            const f32 bar = WIDTH / static_cast<f32>(TAU_EXPOSURE_BINS);
            for (u32 i = 0; i < TAU_EXPOSURE_BINS; i++)
            {
                const f32 c = static_cast<f32>(e.bins[i]);
                const bool metered = below + c > low && below < high;
                below += c;
                if (e.bins[i] == 0) { continue; }
                // square root: the few bright pixels stay visible next to a full bin
                const f32 h = std::sqrt(c / static_cast<f32>(most)) * HEIGHT;
                const f32 x = at.x + static_cast<f32>(i) * bar;
                draw->AddRectFilled({x, at.y + HEIGHT - h}, {x + bar, at.y + HEIGHT},
                                    theme::color(metered ? color_e::INFO_TEXT : color_e::TEXT_DISABLED));
            }
            for (const f32 ev : {e.min_ev100, e.max_ev100})
            {
                draw->AddLine({x_of(ev), at.y}, {x_of(ev), at.y + HEIGHT}, theme::color(color_e::TEXT_MUTED));
            }
            draw->AddLine({x_of(e.target), at.y}, {x_of(e.target), at.y + HEIGHT}, theme::color(color_e::WARNING_BASE),
                          2.0f);
            draw->AddLine({x_of(e.ev100), at.y}, {x_of(e.ev100), at.y + HEIGHT}, theme::color(color_e::TEXT));
            char label[64];
            std::snprintf(label, sizeof(label), "EV100 %.0f", TAU_EXPOSURE_MIN_EV100);
            draw->AddText({at.x, at.y + HEIGHT}, theme::color(color_e::TEXT_SECONDARY), label);
            std::snprintf(label, sizeof(label), "%.0f", TAU_EXPOSURE_MIN_EV100 + TAU_EXPOSURE_EV_RANGE);
            draw->AddText({at.x + WIDTH - ImGui::CalcTextSize(label).x, at.y + HEIGHT},
                          theme::color(color_e::TEXT_SECONDARY), label);
        }

        // the profiler's line and the renderer's stats lines for the scene view, top left, the exposure histogram under
        // them
        void draw_stats(ImVec2 at)
        {
            renderer::stats::sink_t lines;
            if (!profiler::overlay_line().empty()) { lines.text = profiler::overlay_line() + '\n'; }
            renderer::stats::write(renderer::frame::MAIN_VIEW, lines);
            const audio::stats_t& sound = audio::stats();
            lines.line("sound: {} playing, {} mixed in {:.1f} ms a second{}", sound.voices, sound.mixed, sound.load_ms,
                       sound.device ? "" : ", no device");
            if (!lines.text.empty() && lines.text.back() == '\n') { lines.text.pop_back(); }
            const char* text = lines.text.c_str();
            ImDrawList* draw = ImGui::GetWindowDrawList();
            const ImVec2 pos = {at.x + 8.0f, at.y + 8.0f};
            const ImVec2 size = ImGui::CalcTextSize(text);
            draw->AddRectFilled({pos.x - 4.0f, pos.y - 2.0f}, {pos.x + size.x + 4.0f, pos.y + size.y + 2.0f},
                                overlay_color(), theme::radius(theme::radius_e::SMALL));
            draw->AddText(pos, theme::color(theme::color_e::TEXT), text);
            const renderer::exposure::stats_t ex = renderer::exposure::stats(renderer::frame::MAIN_VIEW);
            if (ex.valid && ex.is_auto && ex.samples > 0)
            {
                draw_exposure_histogram(draw, {pos.x, pos.y + size.y + 10.0f}, ex);
            }
        }

        // the path tracer's progress, bottom left of the scene view
        void draw_path_trace_label(ImVec2 at, ImVec2 size)
        {
            const renderer::path_trace::stats_t s = renderer::path_trace::stats();
            if (!s.valid) { return; }
            char text[96];
            std::snprintf(text, sizeof(text), "path traced  %u / %u spp%s", s.samples, s.max_samples,
                          s.samples >= s.max_samples ? "  (done)" : "");
            ImDrawList* draw = ImGui::GetWindowDrawList();
            const ImVec2 extent = ImGui::CalcTextSize(text);
            const ImVec2 pos = {at.x + 8.0f, at.y + size.y - extent.y - 8.0f};
            draw->AddRectFilled({pos.x - 4.0f, pos.y - 2.0f}, {pos.x + extent.x + 4.0f, pos.y + extent.y + 2.0f},
                                overlay_color(), theme::radius(theme::radius_e::SMALL));
            draw->AddText(pos, theme::color(theme::color_e::TEXT), text);
        }
        bool g_game_focus = false;
        // seconds since an Escape the game has seen; below 0: none
        f32 g_escape = -1.0f;
        // for a menu it opened to load
        constexpr f32 ESCAPE_WAIT = 0.5f;
        // ImGui's focus follows at the next update
        bool g_focus_view = false;
        // ImGui is kept off a held pointer
        bool g_mouse_off = false;

        // over the image's middle, instead of it
        void draw_note(const char* text)
        {
            const ImVec2 pos = ImGui::GetCursorScreenPos();
            const ImVec2 room = ImGui::GetContentRegionAvail();
            const ImVec2 size = ImGui::CalcTextSize(text);
            ImGui::GetWindowDrawList()->AddText(
                {std::round(pos.x + (room.x - size.x) * 0.5f), std::round(pos.y + (room.y - size.y) * 0.5f)},
                theme::color(theme::color_e::TEXT_MUTED), text);
        }

        // the main view's image and what floats over it, into the current window
        void draw_view(world_t& world, editor_context_t& ctx)
        {
            const bool scene_tab = g_tab == tab_e::SCENE;
            g_view.hovered = ImGui::IsWindowHovered();
            g_view.focused = ImGui::IsWindowFocused();

            const ImVec2 size = ImGui::GetContentRegionAvail();
            const ImVec2 pos = ImGui::GetCursorScreenPos();
            if (size.x > 0.0f && size.y > 0.0f)
            {
                g_view.width = static_cast<u32>(size.x);
                g_view.height = static_cast<u32>(size.y);
            }
            g_view.pos = {pos.x, pos.y};
            g_view.size = {size.x, size.y};

            // mouse events count from the hosting window's corner, ImGui from the desktop's
            const ImVec2 host = ImGui::GetWindowViewport()->Pos;
            input::detail::set_view_rect({pos.x - host.x, pos.y - host.y}, g_view.size);

            const u32 tex_id = renderer::frame::get_target_texture_id("EditorViewport"_h);
            if (!scene_tab && camera_system::active(world).id == ecs::NULL_ENTITY)
            {
                draw_note("No active camera in the scene");
            }
            else if (tex_id != renderer::BINDLESS_NONE)
            {
                ImGui::Image((ImTextureID)(intptr_t)(tex_id), size);
                accept_drops(world, ctx);
            }

            // the islands over the view: the tools and the open prefab's way back on the left, the view's menus on
            // the right (the debug view's box narrows first, then the right island goes under the left)
            const f32 margin = theme::space(theme::space_e::M);
            const f32 pad = theme::space(theme::space_e::XS);
            ImRect left({pos.x, pos.y}, {pos.x, pos.y});
            if (scene_tab)
            {
                left = island({pos.x + margin, pos.y + margin},
                              [&]
                              {
                                  draw_tools(ctx);
                                  if (prefab_stage::is_open())
                                  {
                                      widgets::group_separator();
                                      prefab_stage::draw_bar(world, ctx);
                                  }
                              });
            }
            f32 top = left.Max.y;
            bool over_island = scene_tab && left.Contains(ImGui::GetMousePos());
            // a game that has the input shows as its players see it
            if (!g_game_focus)
            {
                const f32 rest = menus_rest_width();
                const f32 right_x = pos.x + size.x - margin;
                const f32 room = right_x - pad * 2.0f - rest - (left.Max.x + margin);
                const f32 min_view = ImGui::GetFrameHeight() * 4.0f;
                const bool under = room < min_view;
                const f32 view_w = under ? std::min(debug_view_width(), size.x - margin * 2.0f - pad * 2.0f - rest)
                                         : std::min(room, debug_view_width());
                const f32 right_w = rest + std::max(view_w, min_view) + pad * 2.0f;
                const ImRect right =
                    island({std::max(right_x - right_w, pos.x + margin), under ? left.Max.y + margin : pos.y + margin},
                           [&] { draw_menus(ctx, std::max(view_w, min_view)); });
                if (under) { top = right.Max.y; }
                over_island |= right.Contains(ImGui::GetMousePos());
            }

            if (tex_id != renderer::BINDLESS_NONE)
            {
                if (g_options.stats) { draw_stats({pos.x, top}); }
                if (g_options.debug_view == debug_view_e::PATH_TRACED) { draw_path_trace_label(pos, size); }
            }

            // the islands take the mouse
            if (over_island) { g_view.hovered = false; }

            // over the game tab the keys are the game's
            if (scene_tab && !editor_camera::flying())
            {
                if (g_view.focused) { commands::set_focus(commands::scope_e::SCENE); }
                if (g_view.hovered) { commands::set_hover(commands::scope_e::SCENE); }
            }
        }
    } // namespace

    bool game_focused() { return g_game_focus; }

    void set_game_focus(bool focused)
    {
        if (focused && !g_game_focus) { g_focus_view = true; }
        g_game_focus = focused;
        g_escape = -1.0f;
        input::detail::set_view_focus(focused);
    }

    void init()
    {
        using commands::command_e;
        using commands::request_t;

        set_game_focus(false);
        events::on(events::event_e::PLAY_STARTING,
                   [](world_t&, editor_context_t&)
                   {
                       g_edit_tab = g_tab;
                       if (g_options.follow_play) { show(tab_e::GAME); }
                       set_game_focus(g_tab == tab_e::GAME);
                   });
        events::on(events::event_e::PLAY_STOPPED,
                   [](world_t&, editor_context_t&)
                   {
                       set_game_focus(false);
                       if (g_options.follow_play) { show(g_edit_tab); }
                   });

        commands::set(command_e::DEBUG_VIEW, {.label = "Debug View",
                                              .checked = [](const editor_context_t&, u32 value)
                                              { return static_cast<u32>(g_options.debug_view) == value; },
                                              .run =
                                                  [](world_t&, editor_context_t&, const request_t& request)
                                              {
                                                  if (request.value < DEBUG_VIEW_COUNT)
                                                  {
                                                      g_options.debug_view = static_cast<debug_view_e>(request.value);
                                                      settings::save();
                                                  }
                                              }});
        commands::set(command_e::GIZMO,
                      {.label = "Gizmo",
                       .checked = [](const editor_context_t&, u32 value)
                       { return value < GIZMOS.size() && (g_options.gizmos & gizmo_bit(value)) != 0; },
                       .run =
                           [](world_t&, editor_context_t&, const request_t& request)
                       {
                           if (request.value < GIZMOS.size())
                           {
                               g_options.gizmos ^= gizmo_bit(request.value);
                               settings::save();
                           }
                       }});
        commands::set(command_e::GIZMO_LEVEL, {.label = "Gizmo Level",
                                               .checked = [](const editor_context_t&, u32 value)
                                               { return static_cast<u32>(tab_level()) == value; },
                                               .run =
                                                   [](world_t&, editor_context_t&, const request_t& request)
                                               {
                                                   if (request.value < GIZMO_LEVELS.size())
                                                   {
                                                       tab_level() = static_cast<gizmo_level_e>(request.value);
                                                       settings::save();
                                                   }
                                               }});
        commands::set(command_e::POST_PROCESSING,
                      {.id = "post_processing",
                       .label = "Post-Processing",
                       .icon = "post_processing",
                       .checked = [](const editor_context_t&, u32) { return g_options.post_processing; },
                       .run =
                           [](world_t&, editor_context_t&, const request_t&)
                       {
                           g_options.post_processing = !g_options.post_processing;
                           settings::save();
                       }});
        commands::set(command_e::STATS, {.id = "stats",
                                         .label = "Renderer Stats",
                                         .icon = "stats",
                                         .checked = [](const editor_context_t&, u32) { return g_options.stats; },
                                         .run =
                                             [](world_t&, editor_context_t&, const request_t&)
                                         {
                                             g_options.stats = !g_options.stats;
                                             settings::save();
                                         }});
    }

    view_t& get() { return g_view; }

    const options_t& options() { return g_options; }

    void set_options(const options_t& options)
    {
        g_options = options;
        if (static_cast<u32>(g_options.debug_view) >= DEBUG_VIEW_COUNT)
        {
            g_options.debug_view = renderer::frame::DEFAULT_DEBUG_VIEW;
        }
        g_options.gizmos &= gizmo_bit(static_cast<u32>(gizmo_e::COUNT)) - 1;
    }

    tab_e tab() { return g_tab; }

    void show(tab_e tab)
    {
        if (tab == g_tab) { return; }
        g_tab = tab;
        g_showing = SHOW_FRAMES;
        g_focus_view = true;
    }

    gizmo_level_e gizmo_level() { return tab_level(); }

    bool shows(gizmo_e gizmo) { return (g_options.gizmos & gizmo_bit(static_cast<u32>(gizmo))) != 0; }

    const char* gizmo_id(gizmo_e gizmo) { return GIZMOS[static_cast<size_t>(gizmo)].id; }
    const char* gizmo_level_id(gizmo_level_e level) { return GIZMO_LEVELS[static_cast<size_t>(level)].id; }

    ray_t ray_through(const view_t& view, vec2 pixel)
    { return camera_system::screen_ray({view.view, view.projection, view.view_proj}, pixel, view.size); }

    std::optional<vec2> to_pixel(const view_t& view, vec3 world)
    { return camera_system::world_to_screen({view.view, view.projection, view.view_proj}, world, view.size); }

    vec2 mouse_pixel(const view_t& view)
    {
        const ImVec2 mouse = ImGui::GetMousePos();
        return {mouse.x - view.pos.x, mouse.y - view.pos.y};
    }

    bool inside(const view_t& view, vec2 pixel)
    { return pixel.x >= 0.0f && pixel.y >= 0.0f && pixel.x < view.size.x && pixel.y < view.size.y; }

    void draw(world_t& world, editor_context_t& ctx)
    {
        // GPU counters only while someone reads them
        renderer::stats::enable(g_options.stats);
        // a tab docked over the view hides it
        g_view.hovered = false;
        g_view.focused = false;

        // the windows alone first: they say which tab is in front
        std::array<bool, TABS.size()> open = {};
        std::array<bool, TABS.size()> focused = {};
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2{0, 0});
        for (size_t i = 0; i < TABS.size(); i++)
        {
            // their keys are the camera's and the game's, never the navigation's
            ImGuiWindowFlags flags = ImGuiWindowFlags_NoNavInputs;
            if (i != 0)
            {
                // a layout without it: behind the scene's
                if (const ImGuiWindow* scene = ImGui::FindWindowByName(TABS[0]); scene && scene->DockId != 0)
                {
                    ImGui::SetNextWindowDockID(scene->DockId, ImGuiCond_FirstUseEver);
                }
                flags |= ImGuiWindowFlags_NoFocusOnAppearing;
            }
            open[i] = ImGui::Begin(TABS[i], nullptr, flags);
            focused[i] = ImGui::IsWindowFocused();
            ImGui::End();
        }
        // the windows keep their padding, their popups (gizmos, the debug view) take the theme's
        ImGui::PopStyleVar();

        const size_t shown = static_cast<size_t>(g_tab);
        const size_t other = 1 - shown;
        g_showing = open[shown] || g_showing == 0 ? 0 : g_showing - 1;
        if (g_showing == 0 && !g_focus_view && open[other] && (!open[shown] || focused[other]))
        {
            g_tab = static_cast<tab_e>(other);
        }
        if (g_tab == tab_e::SCENE && g_game_focus) { set_game_focus(false); }

        // a tab on its way to the front: where the last one was
        const size_t at =
            open[static_cast<size_t>(g_tab)] ? static_cast<size_t>(g_tab) : 1 - static_cast<size_t>(g_tab);
        if (open[at])
        {
            ImGui::Begin(TABS[at]);
            draw_view(world, ctx);
            ImGui::End();
        }
        if (open[0] && open[1])
        {
            ImGui::Begin(TABS[1 - at]);
            draw_note("Click to show this view");
            ImGui::End();
        }
    }

    void update(const editor_context_t& ctx)
    {
        // a menu keeps the input, also one the game opens on this Escape: its pointer is free, a click outside takes it
        if (input::detail::ui_modal()) { g_escape = -1.0f; }
        else if (g_escape >= 0.0f)
        {
            g_escape += static_cast<f32>(time::get_dt());
            if (!ui::detail::opening() || g_escape > ESCAPE_WAIT) { set_game_focus(false); }
        }
        else if (ctx.mode == editor_mode_e::PLAY && g_game_focus && input::key_pressed(input::key_e::ESCAPE))
        {
            g_escape = 0.0f;
        }
        if (g_focus_view)
        {
            ImGui::SetWindowFocus(TABS[static_cast<size_t>(g_tab)]);
            g_focus_view = false;
        }
        const bool held = input::detail::locked();
        if (held != g_mouse_off)
        {
            ImGuiIO& io = ImGui::GetIO();
            if (held) { io.ConfigFlags |= ImGuiConfigFlags_NoMouse; }
            else
            {
                io.ConfigFlags &= ~ImGuiConfigFlags_NoMouse;
            }
            g_mouse_off = held;
        }

        if (g_tab != tab_e::SCENE)
        {
            g_pressed = false;
            return;
        }

        const vec2 pixel = mouse_pixel(g_view);
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && g_view.hovered && !editor_camera::flying() &&
            !handles::hovered() && !placing::active() && inside(g_view, pixel))
        {
            g_pressed = true;
            g_press_pixel = pixel;
        }

        if (g_pressed && ImGui::IsMouseReleased(ImGuiMouseButton_Left))
        {
            g_pressed = false;

            const vec2 moved = pixel - g_press_pixel;
            if (dot(moved, moved) <= CLICK_SLOP_PX * CLICK_SLOP_PX)
            {
                handles::drop_point();
                picking::request_click(g_press_pixel, ImGui::GetIO().KeyCtrl);
            }
        }
    }

    void submit()
    {
        // {0, 0}: the swapchain's
        renderer::frame::submit_output_target("EditorViewport"_h, {g_view.width, g_view.height});

        renderer::frame::set_view_debug_view(renderer::frame::MAIN_VIEW, g_options.debug_view);
        renderer::frame::set_view_post_processing(renderer::frame::MAIN_VIEW, g_options.post_processing);

        renderer::frame::set_view_ui(renderer::frame::MAIN_VIEW, g_tab == tab_e::GAME);

        // without another the scene's camera is the main view's
        if (g_tab == tab_e::GAME) { return; }

        // no view size yet: the output's last
        VkExtent2D extent = {g_view.width, g_view.height};
        if (extent.width == 0 || extent.height == 0) { extent = renderer::frame::logical_extent(); }
        const editor_camera_t& cam = g_view.camera;
        const f32 aspect = extent.height ? static_cast<f32>(extent.width) / static_cast<f32>(extent.height) : 1.0f;
        const vec3 forward = tau::forward(cam.rotation);
        const vec3 up = tau::up(cam.rotation);
        const camera_system::camera_matrices_t m =
            camera_system::matrices(cam.position, forward, up, cam.fov_deg, aspect, cam.near_plane);
        g_view.view = m.view;
        g_view.projection = m.projection;
        g_view.view_proj = m.view_proj;

        renderer::frame::submit_view(
            renderer::frame::MAIN_VIEW,
            {.position = cam.position, .forward = forward, .up = up, .fov_deg = cam.fov_deg, .z_near = cam.near_plane});
    }
} // namespace tau::editor::scene_view
