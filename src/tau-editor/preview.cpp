#include "preview.h"

#include "imgui.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/assets/prefab.h"
#include "tau/components/camera.h"
#include "tau/components/environment.h"
#include "tau/components/light.h"
#include "tau/components/renderer.h"
#include "tau/entity.h"
#include "tau/log.h"
#include "tau/prefab.h"
#include "tau/render/scene.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/systems/transform.h"
#include "tau/time.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

namespace tau::editor::preview
{
    namespace
    {
        // the subject's sphere: material previews
        constexpr std::string_view SPHERE_MESH = "engine://assets/models/sphere.glb/sphere.mesh";

        // degrees
        constexpr vec3 KEY_COLOR = {1.0f, 0.96f, 0.9f};
        constexpr f32 KEY_YAW = 35.0f;
        constexpr f32 KEY_PITCH = -50.0f;
        constexpr f32 FOV_DEG = 30.0f;
        // the bounds fill this much of the narrower side
        constexpr f32 FRAME_MARGIN = 1.15f;
        constexpr f64 TIMEOUT_SECONDS = 30.0;

        asset_t<mesh_t> g_sphere;

        struct live_t
        {
            stage_t stage;
            orbit_t orbit;
            // draw_live ran this frame
            bool shown = false;
            // the image's size in pixels this frame, 0: not drawn (an image subject shows in its own inspector)
            u32 width = 0;
            u32 height = 0;
        };
        live_t g_live;

        constexpr u32 LIVE_OUTPUT = "AssetPreviewOutput"_h;
        constexpr u32 LIVE_VIEW = "AssetPreview"_h;

        quat orbit_rotation(f32 yaw, f32 pitch)
        { return angle_axis(yaw, vec3{0.0f, 1.0f, 0.0f}) * angle_axis(pitch, vec3{1.0f, 0.0f, 0.0f}); }

        void drop_subject(stage_t& stage)
        {
            if (stage.world && stage.root != ecs::NULL_ENTITY && stage.world->registry.valid(stage.root))
            {
                entity::destroy_now(*stage.world, {&stage.root, 1});
            }
            stage.root = ecs::NULL_ENTITY;
        }

        // a prefab's own camera or environment would take over the rig's
        void strip_rig_parts(world_t& world, ecs::entity_t root)
        {
            std::vector<ecs::entity_t> below;
            const auto walk = [&](auto&& self, ecs::entity_t e) -> void
            {
                below.push_back(e);
                for (ecs::entity_t c = transform_system::first_child(world.registry, e); c != ecs::NULL_ENTITY;
                     c = transform_system::next_sibling(world.registry, c))
                {
                    self(self, c);
                }
            };
            walk(walk, root);
            for (const ecs::entity_t e : below) { world.registry.remove<camera_t, environment_t>(e); }
        }

        // false: nothing drawn; the transparent flag beside
        bool frame_bounds(stage_t& stage)
        {
            const ecs::registry_t& reg = stage.world->registry;
            bool any = false;
            vec3 center = {0.0f, 0.0f, 0.0f};
            f32 radius = 0.0f;
            stage.transparent = false;
            for (const auto [e, renderer] : reg.view<const mesh_renderer_t>().each())
            {
                const mesh_t* mesh = assets::get(renderer.mesh);
                if (!mesh || mesh->submeshes.empty()) { continue; }

                for (u32 i = 0; i < mesh->submeshes.size(); i++)
                {
                    const material_t* mat = assets::get(slot_material(renderer, mesh, i));
                    stage.transparent |= mat && mat->domain == material_domain_e::TRANSPARENT;
                }

                const vec3 c = transform_point(transform_system::shown_world_matrix(reg, e), mesh->local_center);
                const vec3 scale = transform_system::shown_world_scale(reg, e);
                const f32 r = std::max(mesh->local_radius * std::max({scale.x, scale.y, scale.z}), 0.001f);
                const vec3 offset = c - center;
                const f32 distance = std::sqrt(dot(offset, offset));
                if (!any || distance + radius <= r)
                {
                    center = c;
                    radius = r;
                    any = true;
                }
                else if (distance + r > radius)
                {
                    const f32 merged = (distance + radius + r) * 0.5f;
                    center = center + offset * ((merged - radius) / distance);
                    radius = merged;
                }
            }
            stage.center = center;
            stage.radius = radius;
            return any;
        }

        bool reloaded(const stage_t& stage)
        {
            const std::span<const asset_handle_t> reloads = assets::reloaded_this_frame();
            if (reloads.empty() || !stage.subject.asset.is_valid()) { return false; }
            const std::vector<asset_handle_t> closure = assets::closure({&stage.subject.asset, 1});
            return std::any_of(reloads.begin(), reloads.end(), [&](const asset_handle_t& h)
                               { return std::find(closure.begin(), closure.end(), h) != closure.end(); });
        }
    } // namespace

    std::unique_ptr<world_t> make_world(const rig_t& rig)
    {
        auto world = std::make_unique<world_t>();

        const entity_ref_t light = entity::create(*world, "Preview Key");
        light.get<transform_t>().local_rotation = orbit_rotation(radians(KEY_YAW), radians(KEY_PITCH));
        light_t& l = light.add<light_t>();
        l.type = light_type_e::DIRECTIONAL;
        l.color = KEY_COLOR;

        const entity_ref_t env = entity::create(*world, "Preview Environment");
        environment_t& e = env.add<environment_t>();
        e.sky_color = {1.0f, 1.0f, 1.0f};
        e.dir_light = light.id;

        const entity_ref_t camera = entity::create(*world, "Preview Camera");
        camera_t& c = camera.add<camera_t>();
        c.priority = INT_MAX;
        c.fov_deg = FOV_DEG;
        c.profile.exposure.mode = exposure_mode_e::MANUAL;

        set_rig(*world, rig);
        return world;
    }

    void set_rig(world_t& world, const rig_t& rig)
    {
        for (const auto [entity, light] : world.registry.view<light_t>().each()) { light.intensity = rig.key_lux; }
        for (const auto [entity, env] : world.registry.view<environment_t>().each())
        {
            env.sky_intensity = rig.key_lux * rig.sky_nits_per_lux;
        }
        for (const auto [entity, camera] : world.registry.view<camera_t>().each())
        {
            camera.profile.exposure.ev100 = std::log2(rig.key_lux / (std::numbers::pi_v<f32> * 1.2f));
        }
    }

    orbit_t default_orbit() { return {radians(30.0f), radians(-20.0f), 1.0f}; }

    void drag_orbit(orbit_t& orbit)
    {
        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f))
        {
            const ImVec2 delta = ImGui::GetIO().MouseDelta;
            orbit.yaw -= delta.x * 0.01f;
            orbit.pitch = std::clamp(orbit.pitch - delta.y * 0.01f, radians(-89.0f), radians(89.0f));
        }
        if (!ImGui::IsItemHovered()) { return; }
        ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
        const f32 wheel = ImGui::GetIO().MouseWheel;
        if (wheel != 0.0f) { orbit.zoom = std::clamp(orbit.zoom * std::pow(0.9f, wheel), 0.1f, 10.0f); }
        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) { orbit = default_orbit(); }
    }

    void init()
    {
        g_sphere = assets::pin(assets::load_async<mesh_t>(SPHERE_MESH));
        g_live.orbit = default_orbit();

        // the game library's types and the open project's assets leave the worlds first
        events::on(events::event_e::TYPES_UNLOADING, [](world_t&, editor_context_t&) { reset(g_live.stage); });
        events::on(events::event_e::PROJECT_OPENED, [](world_t&, editor_context_t&) { reset(g_live.stage); });
    }

    void shutdown()
    {
        reset(g_live.stage);
        assets::unpin(g_sphere.handle);
        g_sphere = {};
    }

    void show(stage_t& stage, const std::string& vfs)
    {
        if (vfs == stage.vfs && stage.state != state_e::EMPTY) { return; }

        clear(stage);
        if (vfs.empty()) { return; }

        stage.vfs = vfs;
        stage.since = time::get_time();
        const asset_editors::asset_editor_t* editor = asset_editors::of_path(vfs);
        if (!editor || !editor->subject)
        {
            stage.state = state_e::NONE;
            return;
        }
        stage.subject = editor->subject(vfs);
        if (!stage.subject.asset.is_valid())
        {
            stage.state = state_e::NONE;
            return;
        }
        assets::pin(stage.subject.asset);
        stage.state = state_e::LOADING;
    }

    void clear(stage_t& stage)
    {
        drop_subject(stage);
        assets::unpin(stage.subject.asset);
        stage.subject = {};
        stage.vfs.clear();
        stage.state = state_e::EMPTY;
        stage.transparent = false;
    }

    void reset(stage_t& stage)
    {
        clear(stage);
        stage.world.reset();
    }

    void update(stage_t& stage)
    {
        if (stage.state == state_e::EMPTY || stage.state == state_e::NONE) { return; }

        if ((stage.state == state_e::SPAWNED || stage.state == state_e::READY) && reloaded(stage))
        {
            drop_subject(stage);
            stage.state = state_e::LOADING;
            stage.since = time::get_time();
        }

        if (stage.state == state_e::LOADING)
        {
            const asset_handle_t asset = stage.subject.asset;
            const assets::settled_t settled = assets::settled({&asset, 1});
            if (settled.done == settled.total)
            {
                if (assets::state(asset) != asset_state_e::READY) { stage.state = state_e::NONE; }
                else if (stage.subject.image)
                {
                    if (stage.subject.image(asset)) { stage.state = state_e::READY; }
                }
                else if (stage.subject.spawn)
                {
                    if (!stage.world) { stage.world = make_world(); }
                    stage.root = entity::create(*stage.world, "Preview Subject").id;
                    if (stage.subject.spawn(*stage.world, stage.root, asset))
                    {
                        strip_rig_parts(*stage.world, stage.root);
                        stage.state = state_e::SPAWNED;
                        stage.since = time::get_time();
                    }
                    else
                    {
                        drop_subject(stage);
                        stage.state = state_e::NONE;
                    }
                }
                else
                {
                    stage.state = state_e::NONE;
                }
            }
        }

        if (stage.world && (stage.state == state_e::SPAWNED || stage.state == state_e::READY))
        {
            // its stages time themselves, the UI's runs again after
            stage.world->update();

            if (stage.state == state_e::SPAWNED && renderer::scene::ready(*stage.world))
            {
                stage.state = frame_bounds(stage) ? state_e::READY : state_e::NONE;
            }
        }

        if ((stage.state == state_e::LOADING || stage.state == state_e::SPAWNED) &&
            time::get_time() - stage.since > TIMEOUT_SECONDS)
        {
            TAU_LOG_WARN("EDITOR", "Preview of {} timed out", stage.vfs);
            drop_subject(stage);
            stage.state = state_e::NONE;
        }
    }

    renderer::frame::view_desc_t view(const stage_t& stage, const orbit_t& orbit, f32 aspect, const char* label)
    { return view(*stage.world, stage.center, stage.radius, orbit, aspect, label); }

    renderer::frame::view_desc_t view(world_t& world, const vec3& center, f32 sphere, const orbit_t& orbit, f32 aspect,
                                      const char* label)
    {
        const quat rotation = orbit_rotation(orbit.yaw, orbit.pitch);
        const vec3 forward = tau::forward(rotation);
        const f32 half_v = radians(FOV_DEG) * 0.5f;
        const f32 half_h = std::atan(std::tan(half_v) * std::max(aspect, 0.01f));
        const f32 radius = std::max(sphere, 0.001f);
        const f32 distance = radius / std::sin(std::min(half_v, half_h)) * FRAME_MARGIN * orbit.zoom;
        return {.position = center - forward * distance,
                .forward = forward,
                .up = tau::up(rotation),
                .fov_deg = FOV_DEG,
                .z_near = std::max((distance - radius) * 0.5f, distance * 0.001f),
                .world = &world,
                .label = label};
    }

    bool spawn_mesh(world_t& world, ecs::entity_t root, asset_handle_t asset)
    {
        const entity_ref_t e = entity::create(world, "Mesh");
        e.set_parent(e.other(root), false);
        e.add<mesh_renderer_t>().mesh = asset_t<mesh_t>{asset};
        return true;
    }

    bool spawn_material(world_t& world, ecs::entity_t root, asset_handle_t asset)
    {
        const material_t* mat = assets::get(asset_t<material_t>{asset});
        // post effects have no row, decals no surface of their own
        if (!mat || mat->row == ~0u || mat->domain == material_domain_e::DECAL) { return false; }

        const entity_ref_t e = entity::create(world, "Sphere");
        e.set_parent(e.other(root), false);
        mesh_renderer_t& r = e.add<mesh_renderer_t>();
        r.mesh = g_sphere;
        r.materials = {asset_t<material_t>{asset}};
        return true;
    }

    bool spawn_prefab(world_t& world, ecs::entity_t root, asset_handle_t asset)
    { return prefab::spawn(world, asset_t<prefab_t>{asset}, {.parent = root}).valid(); }

    void draw_live(const std::string& vfs)
    {
        if (vfs != g_live.stage.vfs) { g_live.orbit = default_orbit(); }
        show(g_live.stage, vfs);
        g_live.shown = true;
        if (g_live.stage.state == state_e::NONE || g_live.stage.subject.image) { return; }

        ImGui::Separator();
        const f32 width = std::max(ImGui::GetContentRegionAvail().x, 1.0f);
        const f32 height = std::clamp(width * 0.75f, ImGui::GetFrameHeight() * 4.0f, width);
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton("##preview", ImVec2(width, height),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
        g_live.width = static_cast<u32>(width);
        g_live.height = static_cast<u32>(height);

        drag_orbit(g_live.orbit);

        ImDrawList* draw = ImGui::GetWindowDrawList();
        const ImVec2 max(pos.x + width, pos.y + height);
        const u32 image = renderer::frame::get_target_texture_id(LIVE_OUTPUT);
        if (g_live.stage.state == state_e::READY && image != renderer::BINDLESS_NONE)
        {
            draw->AddImage((ImTextureID)(intptr_t)image, pos, max);
        }
        else
        {
            draw->AddRectFilled(pos, max, ImGui::GetColorU32(ImGuiCol_FrameBg));
            const char* text = "Loading ...";
            const ImVec2 size = ImGui::CalcTextSize(text);
            draw->AddText(ImVec2(pos.x + (width - size.x) * 0.5f, pos.y + (height - size.y) * 0.5f),
                          ImGui::GetColorU32(ImGuiCol_TextDisabled), text);
        }
    }

    void update_live()
    {
        // not shown this frame: the subject goes, the world stays for the next
        if (!std::exchange(g_live.shown, false))
        {
            if (g_live.stage.state != state_e::EMPTY) { clear(g_live.stage); }
            return;
        }

        update(g_live.stage);
        if (g_live.stage.state == state_e::READY && g_live.stage.world && g_live.width > 0 && g_live.height > 0)
        {
            renderer::frame::submit_output_target(LIVE_OUTPUT, {g_live.width, g_live.height}, LIVE_VIEW);
            renderer::frame::submit_view(
                LIVE_VIEW, view(g_live.stage, g_live.orbit,
                                static_cast<f32>(g_live.width) / static_cast<f32>(g_live.height), "Preview"));
        }
        g_live.width = 0;
        g_live.height = 0;
    }
} // namespace tau::editor::preview
