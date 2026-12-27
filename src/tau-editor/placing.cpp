#include "placing.h"

#include "imgui.h"
#include "tau-editor/editor_camera.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/handles.h"
#include "tau-editor/history.h"
#include "tau-editor/picking.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/scene_edit.h"
#include "tau-editor/scene_view.h"
#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/assets/texture.h"
#include "tau/components/decal.h"
#include "tau/components/renderer.h"
#include "tau/components/transform.h"
#include "tau/engine.h"
#include "tau/entity.h"
#include "tau/guid.h"
#include "tau/hash.h"
#include "tau/render/frame.h"
#include "tau/render/overlay.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <optional>
#include <random>
#include <vector>

namespace tau::editor::placing
{
    namespace
    {
        constexpr f32 TWO_PI = 6.28318530718f;
        // steeper than this is a wall: nothing is turned at random there
        constexpr f32 WALL_COS = 0.7f;
        constexpr f32 SIZE_VARY = 0.2f;
        constexpr f32 DECAL_DEPTH = 0.25f;
        // an answer that never came (the view was not drawn)
        constexpr u32 PATIENCE = 60;
        constexpr vec4 RING_COLOR = {1.0f, 0.62f, 0.05f, 1.0f};

        struct stroke_t
        {
            std::vector<u64> sources;
            std::vector<ecs::entity_t> made;
            // the hover asked for on the press
            u64 first = 0;
            u64 used = 0;
            // of every copy made
            std::vector<vec3> places;
            f32 spacing = 0.0f;
            u32 waited = 0;
            bool open = false;
        };

        editor_context_t* g_ctx = nullptr;
        std::optional<stroke_t> g_stroke;
        bool g_armed = false;
        std::minstd_rand g_random{0x7a75u};

        f32 random(f32 lo, f32 hi) { return std::uniform_real_distribution<f32>(lo, hi)(g_random); }

        // metres to the sides from the origin to the edge of what is drawn, 0: nothing is
        f32 reach(const world_t& world, ecs::entity_t root)
        {
            std::vector<ecs::entity_t> parts;
            scene_edit::append_subtree(world, root, parts);
            const vec3 origin = translation_of(transform_system::shown_world_matrix(world.registry, root));
            f32 out = 0.0f;
            for (const ecs::entity_t e : parts)
            {
                const mat4 m = transform_system::shown_world_matrix(world.registry, e);
                if (world.registry.all_of<decal_t>(e))
                {
                    out = std::max(out, 0.5f * std::max(length(m[0].xyz()), length(m[1].xyz())));
                }
                const mesh_renderer_t* mr = world.registry.try_get<mesh_renderer_t>(e);
                const mesh_t* mesh = mr ? assets::get(mr->mesh) : nullptr;
                if (!mesh) { continue; }
                for (const mesh_part_t& part : mesh->parts)
                {
                    for (u32 c = 0; c < 8; c++)
                    {
                        const vec3 at = transform_point(m, {(c & 1) != 0 ? part.aabb_max.x : part.aabb_min.x,
                                                            (c & 2) != 0 ? part.aabb_max.y : part.aabb_min.y,
                                                            (c & 4) != 0 ? part.aabb_max.z : part.aabb_min.z});
                        out = std::max(out, std::hypot(at.x - origin.x, at.z - origin.z));
                    }
                }
            }
            return out;
        }

        bool belongs(const world_t& world, ecs::entity_t entity, const stroke_t& stroke)
        {
            for (ecs::entity_t e = entity; e != ecs::NULL_ENTITY; e = transform_system::parent(world.registry, e))
            {
                if (std::ranges::find(stroke.made, e) != stroke.made.end()) { return true; }
                if (std::ranges::find(stroke.sources, guid_system::of(world.registry, e)) != stroke.sources.end())
                {
                    return true;
                }
            }
            return false;
        }

        std::vector<u64> sources_of(world_t& world, const editor_context_t& ctx)
        {
            std::vector<u64> out;
            for (const ecs::entity_t root : scene_edit::selected_roots(world, ctx))
            {
                if (world.registry.all_of<transform_t>(root))
                {
                    out.push_back(guid_system::ensure(world.registry, root));
                }
            }
            return out;
        }

        void stamp(world_t& world, stroke_t& stroke, const picking::hover_t& h, bool exact)
        {
            const size_t pick = std::uniform_int_distribution<size_t>(0, stroke.sources.size() - 1)(g_random);
            const ecs::entity_t source = guid_system::find(world.registry, stroke.sources[pick]);
            if (source == ecs::NULL_ENTITY) { return; }
            if (!stroke.open)
            {
                history::begin_group("Stamp " + scene_edit::display_name(world, source));
                stroke.open = true;
            }

            const std::vector<u64> copies = scene_edit::begin_duplicate(world, {&source, 1}, "Stamp");
            const ecs::entity_t copy = guid_system::find(world.registry, copies.front());
            const bool wall = std::fabs(h.normal.y) < WALL_COS;
            const quat turn = exact || wall ? quat{} : angle_axis(random(0.0f, TWO_PI), {0.0f, 1.0f, 0.0f});
            quat rotation = transform_system::world_rotation(world.registry, copy);
            if (world.registry.all_of<decal_t>(copy))
            {
                rotation = decal_rotation(h.normal, forward(scene_view::get().camera.rotation));
            }
            transform_system::set_world_position(world.registry, copy, h.position);
            transform_system::set_world_rotation(world.registry, copy, turn * rotation);
            if (!exact)
            {
                vec3& scale = world.registry.get<transform_t>(copy).local_scale;
                scale = scale * random(1.0f - SIZE_VARY, 1.0f + SIZE_VARY);
            }
            history::end(world);

            stroke.made.push_back(copy);
            stroke.places.push_back(h.position);
            stroke.spacing = std::max(reach(world, source), 0.1f);
        }

        void end_stroke(world_t& world)
        {
            if (g_stroke && g_stroke->open) { history::end_group(world); }
            g_stroke.reset();
        }

        // where the next copy goes: a ring of its size, and the surface's normal
        void build_ring(renderer::graph::graph_t&, const renderer::frame::world_targets_t&,
                        const renderer::frame::view_targets_t& v, ecs::registry_t&)
        {
            const picking::hover_t h = picking::hover();
            if (!v.main || !g_armed || !g_ctx || !h.valid) { return; }
            world_t& world = engine::get_active_world();
            f32 radius = 0.1f;
            for (const ecs::entity_t root : scene_edit::selected_roots(world, *g_ctx))
            {
                if (world.registry.all_of<transform_t>(root)) { radius = std::max(radius, reach(world, root)); }
            }
            static renderer::overlay_batch_t batch;
            mat4 m = mat_from_quat(decal_rotation(h.normal, {0.0f, 0.0f, -1.0f}));
            for (i32 i = 0; i < 3; i++) { m[i] = m[i] * radius; }
            m[3] = {h.position.x, h.position.y, h.position.z, 1.0f};
            batch.add(renderer::overlay_shape_e::CIRCLE, m, RING_COLOR);
            batch.line(h.position, h.position + h.normal * (radius * 0.5f), RING_COLOR);
            batch.submit(v.view.name_hash, 2.0f);
        }
    } // namespace

    quat decal_rotation(vec3 normal, vec3 view_dir)
    {
        vec3 up = {0.0f, 1.0f, 0.0f};
        if (std::fabs(normal.y) >= WALL_COS)
        {
            up = {view_dir.x, 0.0f, view_dir.z};
            if (dot(up, up) < 1e-6f) { up = {0.0f, 0.0f, -1.0f}; }
        }
        const vec3 x = normalize(cross(up, normal));
        const vec3 y = cross(normal, x);
        mat4 m;
        m[0] = {x.x, x.y, x.z, 0.0f};
        m[1] = {y.x, y.y, y.z, 0.0f};
        m[2] = {normal.x, normal.y, normal.z, 0.0f};
        return quat_from_mat(m);
    }

    void place_decal(world_t& world, editor_context_t& ctx, const std::string& material, vec3 at, vec3 normal,
                     vec3 view_dir)
    {
        const u64 guid = guid::generate();
        const history::target_t target = history::entity_target(guid);
        const std::string name = std::filesystem::path(material).stem().string();
        history::begin(world, "Create " + name, {&target, 1});

        const entity_ref_t entity = entity::create(world, name, guid);
        decal_t& decal = entity.add<decal_t>();
        decal.material = assets::load<material_t>(material);

        // a metre wide, as high as its image says
        f32 height = 1.0f;
        if (const material_t* mat = assets::get(decal.material))
        {
            const asset_t<texture_t>* image = mat->textures.find("albedo_tex"_h);
            const texture_t* tex = image ? assets::get(*image) : nullptr;
            if (tex && tex->width > 0) { height = static_cast<f32>(tex->height) / static_cast<f32>(tex->width); }
        }
        transform_t& t = entity.get<transform_t>();
        t.local_position = at;
        t.local_rotation = decal_rotation(normal, view_dir);
        t.local_scale = {1.0f, height, DECAL_DEPTH};

        if (const ecs::entity_t root = prefab_stage::root(world); root != ecs::NULL_ENTITY)
        {
            entity.set_parent(entity.other(root), true);
        }
        ctx.selection.set(guid);
        history::end(world);
    }

    void init(editor_context_t& ctx)
    {
        g_ctx = &ctx;
        events::on(events::event_e::PLAY_STARTING, [](world_t& world, editor_context_t&) { end_stroke(world); });
        events::on(events::event_e::PROJECT_OPENED, [](world_t&, editor_context_t&) { g_stroke.reset(); });
        renderer::frame::register_producer("EditorPlacing", renderer::FEATURE_ORDER_OVERLAY - 1, &build_ring);
    }

    bool active() { return g_armed || g_stroke; }

    void update(world_t& world, editor_context_t& ctx)
    {
        const scene_view::view_t& view = scene_view::get();
        const vec2 mouse = scene_view::mouse_pixel(view);
        const ImGuiIO& io = ImGui::GetIO();
        const bool editing = ctx.mode == editor_mode_e::EDIT && scene_view::tab() == scene_view::tab_e::SCENE;
        const bool was_active = active();
        const bool pointing = editing && scene_view::inside(view, mouse) && !editor_camera::flying();
        g_armed =
            pointing && view.hovered && io.KeyCtrl && io.KeyShift && !handles::dragging() && !ctx.selection.empty();
        // the next one starts without an old answer
        if (was_active && !active()) { picking::clear_hover(); }

        if (g_stroke && (!editing || ImGui::IsKeyPressed(ImGuiKey_Escape, false)))
        {
            if (editing && g_stroke->open) { history::cancel(world); }
            end_stroke(world);
            // the cancelling frame's Escape is not also a deselect
            g_armed = true;
            return;
        }

        const bool pressed = g_armed && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
        u64 asked = 0;
        if (g_armed || (g_stroke && pointing && g_stroke->used != 0)) { asked = picking::request_hover(mouse); }
        if (pressed && !g_stroke)
        {
            stroke_t s;
            s.sources = sources_of(world, ctx);
            s.first = asked;
            if (!s.sources.empty()) { g_stroke = std::move(s); }
        }
        if (!g_stroke) { return; }

        stroke_t& s = *g_stroke;
        const picking::hover_t h = picking::hover();
        if (h.asked >= s.first && h.asked != s.used)
        {
            s.used = h.asked;
            const auto close = [&](vec3 place) { return length(h.position - place) < s.spacing; };
            if (h.valid && !belongs(world, h.entity, s) && std::ranges::none_of(s.places, close))
            {
                stamp(world, s, h, io.KeyAlt);
            }
        }
        // a quick click is over before its answer comes
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left) && (s.used != 0 || ++s.waited > PATIENCE)) { end_stroke(world); }
    }
} // namespace tau::editor::placing
