#include "handles.h"

#include "imgui.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_camera.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/handle_math.h"
#include "tau-editor/history.h"
#include "tau-editor/placing.h"
#include "tau-editor/points.h"
#include "tau-editor/scene_edit.h"
#include "tau-editor/scene_view.h"
#include "tau/asset.h"
#include "tau/assets/mesh.h"
#include "tau/components/transform.h"
#include "tau/render/frame.h"
#include "tau/render/overlay.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <cmath>
#include <optional>
#include <span>
#include <vector>

namespace tau::editor::handles
{
    namespace
    {
        using namespace handle_math;

        constexpr u32 VIEW = renderer::frame::MAIN_VIEW;

        constexpr f32 HANDLE_PX = 110.0f;
        constexpr f32 HIT_PX = 8.0f;
        // a point's dot: its radius, and how far a click reaches
        constexpr f32 DOT_PX = 6.0f;
        constexpr f32 DOT_HIT_PX = 9.0f;

        constexpr f32 AXIS_START = 0.1f;
        constexpr f32 MOVE_END = 1.0f;
        constexpr f32 SCALE_END = 0.94f;
        constexpr f32 PLANE_MIN = 0.25f;
        constexpr f32 PLANE_MAX = 0.45f;
        constexpr f32 RING_RADIUS = 0.988f;
        constexpr f32 VIEW_RING_RADIUS = 1.15f;
        constexpr u32 RING_SEGMENTS = 64;

        vec4 srgb(f32 r, f32 g, f32 b)
        {
            auto linear = [](f32 c)
            {
                c /= 255.0f;
                return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
            };
            return {linear(r), linear(g), linear(b), 1.0f};
        }

        const vec4 AXIS_COLORS[3] = {srgb(240, 70, 80), srgb(130, 205, 40), srgb(50, 135, 245)};
        const vec4 HOT_COLOR = srgb(255, 210, 50);
        const vec4 NEUTRAL_COLOR = srgb(220, 220, 220);
        const vec4 DOT_COLOR = srgb(245, 245, 245);

        enum class part_e : u8
        {
            NONE,
            AXIS_X,
            AXIS_Y,
            AXIS_Z,
            PLANE_X,
            PLANE_Y,
            PLANE_Z,
            CENTER,
            VIEW_RING,
        };

        part_e axis_part(u32 axis) { return static_cast<part_e>(static_cast<u32>(part_e::AXIS_X) + axis); }
        part_e plane_part(u32 axis) { return static_cast<part_e>(static_cast<u32>(part_e::PLANE_X) + axis); }
        bool is_axis(part_e part) { return part >= part_e::AXIS_X && part <= part_e::AXIS_Z; }
        bool is_plane(part_e part) { return part >= part_e::PLANE_X && part <= part_e::PLANE_Z; }
        u32 axis_of(part_e part)
        {
            return is_axis(part) ? static_cast<u32>(part) - static_cast<u32>(part_e::AXIS_X)
                                 : static_cast<u32>(part) - static_cast<u32>(part_e::PLANE_X);
        }

        struct frame_t
        {
            vec3 origin;
            vec3 axes[3];
            vec3 view_dir;
            f32 size;
        };

        struct target_t
        {
            ecs::entity_t entity;
            vec3 world_pos;
            quat world_rot;
            vec3 local_scale;
        };

        struct drag_t
        {
            part_e part;
            tool_e mode;
            frame_t frame;
            f32 start_t = 0.0f;
            vec3 start_hit;
            vec2 start_pixel;
            f32 start_screen_angle = 0.0f;
            f32 last_angle = 0.0f;
            // set when the ring was grabbed close to edge on
            bool ring_tangent = false;
            vec2 tangent_px;
            std::vector<target_t> targets;
            // a point moves instead of the targets
            std::optional<points::id_t> point;
        };

        struct meshes_t
        {
            asset_t<mesh_t> move;
            asset_t<mesh_t> rotate;
            asset_t<mesh_t> scale;
            asset_t<mesh_t> center;
            asset_t<mesh_t> plane;
            asset_t<mesh_t> dot;
        };

        editor_context_t* g_ctx = nullptr;
        meshes_t meshes;
        std::optional<drag_t> drag;
        part_e hovered_part = part_e::NONE;

        tool_e g_tool = tool_e::MOVE;
        bool g_local = true;
        snaps_t g_snaps;
        // this frame's
        bool g_hovered = false;
        bool g_dragging = false;

        // the clicked point: the move handle sits on it
        std::optional<points::id_t> g_point;
        std::optional<points::id_t> g_hovered_dot;
        // the primary selection's
        std::vector<points::point_t> g_dots;

        // a point has a position only: the move handle
        tool_e shown_tool() { return g_point ? tool_e::MOVE : g_tool; }

        // the world size of px pixels at the position
        f32 pixel_size(vec3 position, f32 px)
        {
            const scene_view::view_t& view = scene_view::get();
            const vec3 to = position - view.camera.position;
            const f32 distance = length(to);
            if (distance < 1e-4f || view.size.y <= 0.0f) { return 0.0f; }
            return distance * std::tan(radians(view.camera.fov_deg) * 0.5f) * 2.0f * px / view.size.y;
        }

        // 0 hidden: the axis points at the camera, or the plane is seen edge on
        f32 axis_visibility(const frame_t& frame, u32 axis)
        { return std::clamp((0.99f - std::fabs(dot(frame.axes[axis], frame.view_dir))) / 0.04f, 0.0f, 1.0f); }
        f32 plane_visibility(const frame_t& frame, u32 normal_axis)
        { return std::clamp((std::fabs(dot(frame.axes[normal_axis], frame.view_dir)) - 0.1f) / 0.1f, 0.0f, 1.0f); }

        // cyclic, so a mesh modelled along +y keeps its winding on every axis
        void axis_columns(const frame_t& frame, u32 axis, vec3 out[3])
        {
            out[0] = frame.axes[(axis + 2) % 3];
            out[1] = frame.axes[axis];
            out[2] = frame.axes[(axis + 1) % 3];
        }

        void submit_mesh(asset_t<mesh_t> mesh, const mat4& world, vec4 color)
        {
            const renderer::overlay_instance_t instance{world, color};
            renderer::submit_overlay(renderer::overlay_mesh_desc_t{
                .view_hash = VIEW,
                .mesh = mesh,
                .instances = {&instance, 1},
                .depth = renderer::overlay_depth_e::ON_TOP
            });
        }

        mat4 model_matrix(vec3 origin, const vec3 columns[3], f32 scale)
        {
            mat4 m;
            for (i32 c = 0; c < 3; c++)
            {
                m[c][0] = columns[c].x * scale;
                m[c][1] = columns[c].y * scale;
                m[c][2] = columns[c].z * scale;
            }
            m[3][0] = origin.x;
            m[3][1] = origin.y;
            m[3][2] = origin.z;
            return m;
        }

        bool build_frame(ecs::registry_t& reg, const editor_context_t& ctx, frame_t& out)
        {
            out.axes[0] = {1.0f, 0.0f, 0.0f};
            out.axes[1] = {0.0f, 1.0f, 0.0f};
            out.axes[2] = {0.0f, 0.0f, 1.0f};
            if (g_point)
            {
                const std::optional<points::point_t> point = points::find(reg, *g_point);
                if (!point) { return false; }

                out.origin = point->world;
                if (g_local) { std::copy(std::begin(point->axes), std::end(point->axes), out.axes); }
            }
            else
            {
                const ecs::entity_t primary = guid_system::find(reg, ctx.selection.primary());
                if (primary == ecs::NULL_ENTITY || !reg.all_of<transform_t>(primary)) { return false; }

                out.origin = transform_system::world_position(reg, primary);
                if (g_local || g_tool == tool_e::SCALE)
                {
                    const quat rot = transform_system::world_rotation(reg, primary);
                    out.axes[0] = normalize(tau::right(rot));
                    out.axes[1] = normalize(tau::up(rot));
                    out.axes[2] = normalize(rotate(rot, {0.0f, 0.0f, 1.0f}));
                }
            }

            const vec3 to_origin = out.origin - scene_view::get().camera.position;
            const f32 distance = length(to_origin);
            out.size = pixel_size(out.origin, HANDLE_PX);
            if (out.size <= 0.0f) { return false; }

            out.view_dir = to_origin * (1.0f / distance);
            return true;
        }

        // a point on the ring around an axis: u, v span its plane
        vec3 ring_point(const frame_t& frame, vec3 u, vec3 v, u32 i)
        {
            const f32 angle = static_cast<f32>(i) / RING_SEGMENTS * (2.0f * PI);
            return frame.origin + (u * std::cos(angle) + v * std::sin(angle)) * (frame.size * RING_RADIUS);
        }

        // the primary selection's points, the clicked one left out (its handle's centre is there)
        void collect_dots(ecs::registry_t& reg, const editor_context_t& ctx, std::vector<points::point_t>& out)
        {
            out.clear();
            const ecs::entity_t primary = guid_system::find(reg, ctx.selection.primary());
            if (primary == ecs::NULL_ENTITY) { return; }

            points::collect(reg, primary, out);
            if (g_point)
            {
                std::erase_if(out, [](const points::point_t& p) { return p.id == *g_point; });
            }
        }

        std::optional<points::id_t> hit_dot(const scene_view::view_t& view, vec2 mouse)
        {
            std::optional<points::id_t> best;
            f32 best_dist = DOT_HIT_PX;
            for (const points::point_t& p : g_dots)
            {
                const std::optional<vec2> px = scene_view::to_pixel(view, p.world);
                if (!px) { continue; }

                const f32 dist = length(mouse - *px);
                if (dist < best_dist)
                {
                    best_dist = dist;
                    best = p.id;
                }
            }
            return best;
        }

        void draw_dots(std::span<const points::point_t> dots)
        {
            for (const points::point_t& p : dots)
            {
                const f32 size = pixel_size(p.world, DOT_PX * 2.0f);
                if (size <= 0.0f) { continue; }

                const vec3 columns[3] = {
                    {1.0f, 0.0f, 0.0f},
                    {0.0f, 1.0f, 0.0f},
                    {0.0f, 0.0f, 1.0f}
                };
                const vec4 color = g_hovered_dot == p.id ? HOT_COLOR : DOT_COLOR;
                submit_mesh(meshes.dot, model_matrix(p.world, columns, size), color);
            }
        }

        part_e hit_test(const scene_view::view_t& view, const frame_t& frame, vec2 mouse, const ray_t& ray)
        {
            part_e best = part_e::NONE;
            f32 best_dist = HIT_PX;
            auto consider = [&](part_e part, f32 dist)
            {
                if (dist < best_dist)
                {
                    best_dist = dist;
                    best = part;
                }
            };

            const std::optional<vec2> origin_px = scene_view::to_pixel(view, frame.origin);

            if (shown_tool() == tool_e::MOVE || shown_tool() == tool_e::SCALE)
            {
                const f32 end = shown_tool() == tool_e::MOVE ? MOVE_END : SCALE_END;
                for (u32 axis = 0; axis < 3; axis++)
                {
                    if (axis_visibility(frame, axis) < 0.5f) { continue; }

                    const std::optional<vec2> a =
                        scene_view::to_pixel(view, frame.origin + frame.axes[axis] * (frame.size * AXIS_START));
                    const std::optional<vec2> b =
                        scene_view::to_pixel(view, frame.origin + frame.axes[axis] * (frame.size * end));
                    if (a && b) { consider(axis_part(axis), segment_distance(mouse, *a, *b)); }
                }

                if (origin_px) { consider(part_e::CENTER, length(mouse - *origin_px) - 2.0f); }
            }

            if (shown_tool() == tool_e::MOVE)
            {
                for (u32 normal = 0; normal < 3; normal++)
                {
                    if (plane_visibility(frame, normal) < 0.5f) { continue; }

                    vec3 hit;
                    if (!ray_plane(ray.origin, ray.direction, frame.origin, frame.axes[normal], hit)) { continue; }

                    const vec3 local = hit - frame.origin;
                    const f32 u = dot(local, frame.axes[(normal + 2) % 3]) / frame.size;
                    const f32 v = dot(local, frame.axes[(normal + 1) % 3]) / frame.size;
                    if (u >= PLANE_MIN && u <= PLANE_MAX && v >= PLANE_MIN && v <= PLANE_MAX)
                    {
                        consider(plane_part(normal), 1.0f);
                    }
                }
            }

            if (shown_tool() == tool_e::ROTATE)
            {
                for (u32 axis = 0; axis < 3; axis++)
                {
                    const vec3 u = frame.axes[(axis + 1) % 3];
                    const vec3 v = frame.axes[(axis + 2) % 3];

                    std::optional<vec2> prev;
                    for (u32 i = 0; i <= RING_SEGMENTS; i++)
                    {
                        const vec3 point = ring_point(frame, u, v, i);

                        const std::optional<vec2> px = scene_view::to_pixel(view, point);
                        if (px && prev) { consider(axis_part(axis), segment_distance(mouse, *prev, *px)); }
                        prev = px;
                    }
                }

                if (origin_px)
                {
                    const vec3 side = normalize(cross(frame.view_dir, tau::up(view.camera.rotation)));
                    if (const std::optional<vec2> rim =
                            scene_view::to_pixel(view, frame.origin + side * (frame.size * VIEW_RING_RADIUS)))
                    {
                        const f32 radius = length(*rim - *origin_px);
                        const f32 dist = length(mouse - *origin_px);
                        consider(part_e::VIEW_RING, std::fabs(dist - radius));
                    }
                }
            }

            return best;
        }

        vec4 color_for(part_e part, vec4 base, f32 alpha)
        {
            const bool hot = drag ? drag->part == part : hovered_part == part;
            vec4 color = hot ? HOT_COLOR : base;
            color.w *= alpha;
            return color;
        }

        void draw(const frame_t& frame)
        {
            using renderer::overlay_depth_e;

            if (shown_tool() == tool_e::MOVE || shown_tool() == tool_e::SCALE)
            {
                const asset_t<mesh_t> axis_mesh = shown_tool() == tool_e::MOVE ? meshes.move : meshes.scale;
                for (u32 axis = 0; axis < 3; axis++)
                {
                    const f32 alpha = axis_visibility(frame, axis);
                    if (alpha <= 0.0f) { continue; }

                    vec3 columns[3];
                    axis_columns(frame, axis, columns);
                    submit_mesh(axis_mesh, model_matrix(frame.origin, columns, frame.size),
                                color_for(axis_part(axis), AXIS_COLORS[axis], alpha));
                }

                submit_mesh(meshes.center, model_matrix(frame.origin, frame.axes, frame.size),
                            color_for(part_e::CENTER, NEUTRAL_COLOR, 1.0f));
            }

            if (shown_tool() == tool_e::MOVE)
            {
                for (u32 normal = 0; normal < 3; normal++)
                {
                    const f32 alpha = plane_visibility(frame, normal) * 0.5f;
                    if (alpha <= 0.0f) { continue; }

                    vec3 columns[3];
                    axis_columns(frame, normal, columns);
                    submit_mesh(meshes.plane, model_matrix(frame.origin, columns, frame.size),
                                color_for(plane_part(normal), AXIS_COLORS[normal], alpha));
                }
            }

            if (shown_tool() == tool_e::ROTATE)
            {
                const asset_t<mesh_t> ring = meshes.rotate;
                for (u32 axis = 0; axis < 3; axis++)
                {
                    vec3 columns[3];
                    axis_columns(frame, axis, columns);
                    submit_mesh(ring, model_matrix(frame.origin, columns, frame.size),
                                color_for(axis_part(axis), AXIS_COLORS[axis], 1.0f));
                }

                const vec3 up = normalize(frame.view_dir * -1.0f);
                const vec3 right = normalize(cross(up, tau::up(scene_view::get().camera.rotation)));
                const vec3 forward = cross(right, up);
                const vec3 columns[3] = {right, up, forward};
                submit_mesh(ring, model_matrix(frame.origin, columns, frame.size * VIEW_RING_RADIUS / RING_RADIUS),
                            color_for(part_e::VIEW_RING, NEUTRAL_COLOR, 1.0f));
            }
        }

        // screen dir of a positive turn at the ring point nearest the mouse
        vec2 ring_tangent(const scene_view::view_t& view, const frame_t& frame, u32 axis, vec2 mouse)
        {
            const vec3 u = frame.axes[(axis + 1) % 3];
            const vec3 v = frame.axes[(axis + 2) % 3];

            vec3 nearest = frame.origin + u * frame.size;
            f32 nearest_dist = 1e30f;
            for (u32 i = 0; i < RING_SEGMENTS; i++)
            {
                const vec3 point = ring_point(frame, u, v, i);

                const std::optional<vec2> px = scene_view::to_pixel(view, point);
                if (!px) { continue; }

                const f32 dist = length(*px - mouse);
                if (dist < nearest_dist)
                {
                    nearest_dist = dist;
                    nearest = point;
                }
            }

            const vec3 tangent = normalize(cross(frame.axes[axis], nearest - frame.origin));
            const std::optional<vec2> a = scene_view::to_pixel(view, nearest);
            const std::optional<vec2> b = scene_view::to_pixel(view, nearest + tangent * (frame.size * 0.1f));
            if (!a || !b) { return {1.0f, 0.0f}; }

            const vec2 along = *b - *a;
            const f32 len = length(along);
            return len > 1e-4f ? along * (1.0f / len) : vec2{1.0f, 0.0f};
        }

        void begin_drag(world_t& world, const editor_context_t& ctx, const scene_view::view_t& view,
                        const frame_t& frame, part_e part, const ray_t& ray, vec2 mouse)
        {
            drag_t d;
            d.part = part;
            d.mode = shown_tool();
            d.frame = frame;
            d.start_pixel = mouse;

            if (g_point)
            {
                d.point = g_point;
                const history::target_t target = history::entity_target(g_point->entity);
                history::begin(world, "Move " + points::label(*g_point), {&target, 1});
            }
            else
            {
                std::vector<history::target_t> undo_targets;
                for (const u64 guid : ctx.selection.keys())
                {
                    const ecs::entity_t entity = guid_system::find(world.registry, guid);
                    if (entity == ecs::NULL_ENTITY || !world.registry.all_of<transform_t>(entity)) { continue; }
                    if (scene_edit::selected_above(world, ctx, entity)) { continue; }

                    d.targets.push_back({entity, transform_system::world_position(world.registry, entity),
                                         transform_system::world_rotation(world.registry, entity),
                                         world.registry.get<transform_t>(entity).local_scale});
                    undo_targets.push_back(history::entity_target(guid));
                }

                constexpr const char* LABELS[] = {"", "Move", "Rotate", "Scale"};
                history::begin(world, LABELS[static_cast<u32>(d.mode)], undo_targets);
            }

            if (is_axis(part) && d.mode != tool_e::ROTATE)
            {
                ray_line_param(ray.origin, ray.direction, frame.origin, frame.axes[axis_of(part)], d.start_t);
            }
            else if (is_plane(part))
            {
                ray_plane(ray.origin, ray.direction, frame.origin, frame.axes[axis_of(part)], d.start_hit);
            }
            else if (part == part_e::CENTER && d.mode == tool_e::MOVE)
            {
                ray_plane(ray.origin, ray.direction, frame.origin, frame.view_dir, d.start_hit);
            }
            else if (is_axis(part))
            {
                const vec3 axis = frame.axes[axis_of(part)];
                d.ring_tangent = std::fabs(dot(axis, frame.view_dir)) < 0.25f ||
                                 !ray_plane(ray.origin, ray.direction, frame.origin, axis, d.start_hit);
                if (d.ring_tangent) { d.tangent_px = ring_tangent(view, frame, axis_of(part), mouse); }
            }

            if (const std::optional<vec2> origin_px = scene_view::to_pixel(view, frame.origin))
            {
                d.start_screen_angle = std::atan2(mouse.y - origin_px->y, mouse.x - origin_px->x);
            }

            drag = std::move(d);
        }

        void apply_move(world_t& world, vec3 delta)
        {
            if (drag->point) { points::set_world(world, *drag->point, drag->frame.origin + delta); }
            for (const target_t& t : drag->targets)
            {
                transform_system::set_world_position(world.registry, t.entity, t.world_pos + delta);
            }
        }

        void apply_rotation(world_t& world, vec3 axis, f32 angle)
        {
            const quat q = angle_axis(angle, axis);
            const vec3 pivot = drag->frame.origin;

            for (const target_t& t : drag->targets)
            {
                const vec3 rotated = rotate(q, t.world_pos - pivot);

                transform_system::set_world_rotation(world.registry, t.entity, q * t.world_rot);
                transform_system::set_world_position(world.registry, t.entity, pivot + rotated);
            }
        }

        void apply_scale(world_t& world, vec3 factor)
        {
            for (const target_t& t : drag->targets)
            {
                world.registry.get<transform_t>(t.entity).local_scale = {
                    t.local_scale.x * factor.x, t.local_scale.y * factor.y, t.local_scale.z * factor.z};
            }
        }

        void update_drag(world_t& world, const scene_view::view_t& view, const ray_t& ray, vec2 mouse)
        {
            const frame_t& frame = drag->frame;
            const bool snapping = ImGui::GetIO().KeyCtrl;

            if (drag->mode == tool_e::MOVE)
            {
                vec3 delta = {0.0f, 0.0f, 0.0f};
                if (is_axis(drag->part))
                {
                    const vec3 axis = frame.axes[axis_of(drag->part)];
                    f32 t = 0.0f;
                    if (!ray_line_param(ray.origin, ray.direction, frame.origin, axis, t)) { return; }

                    const f32 along = snapping ? snap(t - drag->start_t, g_snaps.move) : t - drag->start_t;
                    delta = axis * along;
                }
                else
                {
                    const vec3 normal = is_plane(drag->part) ? frame.axes[axis_of(drag->part)] : frame.view_dir;
                    vec3 hit;
                    if (!ray_plane(ray.origin, ray.direction, frame.origin, normal, hit)) { return; }

                    delta = hit - drag->start_hit;
                    if (snapping && is_plane(drag->part))
                    {
                        const vec3 u = frame.axes[(axis_of(drag->part) + 2) % 3];
                        const vec3 v = frame.axes[(axis_of(drag->part) + 1) % 3];
                        delta = u * snap(dot(delta, u), g_snaps.move) + v * snap(dot(delta, v), g_snaps.move);
                    }
                }
                apply_move(world, delta);
            }
            else if (drag->mode == tool_e::ROTATE)
            {
                vec3 axis = frame.view_dir;
                f32 angle = drag->last_angle;

                if (drag->part == part_e::VIEW_RING)
                {
                    if (const std::optional<vec2> origin_px = scene_view::to_pixel(view, frame.origin))
                    {
                        angle = drag->start_screen_angle - std::atan2(mouse.y - origin_px->y, mouse.x - origin_px->x);
                    }
                }
                else if (drag->ring_tangent)
                {
                    axis = frame.axes[axis_of(drag->part)];
                    const vec2 moved = mouse - drag->start_pixel;
                    angle = (moved.x * drag->tangent_px.x + moved.y * drag->tangent_px.y) / (HANDLE_PX * RING_RADIUS);
                }
                else
                {
                    axis = frame.axes[axis_of(drag->part)];
                    vec3 hit;
                    if (ray_plane(ray.origin, ray.direction, frame.origin, axis, hit))
                    {
                        angle = signed_angle(drag->start_hit - frame.origin, hit - frame.origin, axis);
                    }
                }

                drag->last_angle = angle;
                if (snapping) { angle = snap(angle, radians(g_snaps.rotate_deg)); }
                apply_rotation(world, axis, angle);
            }
            else if (drag->mode == tool_e::SCALE)
            {
                vec3 factor = {1.0f, 1.0f, 1.0f};
                if (is_axis(drag->part))
                {
                    const u32 axis = axis_of(drag->part);
                    f32 t = 0.0f;
                    if (!ray_line_param(ray.origin, ray.direction, frame.origin, frame.axes[axis], t)) { return; }

                    f32 amount = (t - drag->start_t) / frame.size;
                    if (snapping) { amount = snap(amount, g_snaps.scale); }
                    (&factor.x)[axis] = std::max(1.0f + amount, 0.001f);
                }
                else
                {
                    f32 amount = ((mouse.x - drag->start_pixel.x) - (mouse.y - drag->start_pixel.y)) / HANDLE_PX;
                    if (snapping) { amount = snap(amount, g_snaps.scale); }
                    const f32 uniform = std::max(1.0f + amount, 0.001f);
                    factor = {uniform, uniform, uniform};
                }
                apply_scale(world, factor);
            }
        }

        void end_drag(world_t& world)
        {
            history::end(world);
            drag.reset();
        }

        bool editing(const editor_context_t& ctx)
        { return ctx.mode == editor_mode_e::EDIT && scene_view::tab() == scene_view::tab_e::SCENE; }

        // drawn at render, after the transform update, in the main view
        void build_handles(renderer::graph::graph_t&, const renderer::frame::world_targets_t&,
                           const renderer::frame::view_targets_t& v, ecs::registry_t& reg)
        {
            if (!v.main || !g_ctx || !editing(*g_ctx)) { return; }

            // after the transform update: its own list
            static std::vector<points::point_t> dots;
            collect_dots(reg, *g_ctx, dots);
            draw_dots(dots);
            frame_t frame;
            if (shown_tool() != tool_e::SELECT && build_frame(reg, *g_ctx, frame)) { draw(frame); }
        }

        template <tool_e TOOL>
        void set_tool(commands::command_e command, const char* id, const char* label, const char* icon, ImGuiKey key)
        {
            commands::set(command, {.id = id,
                                    .label = label,
                                    .icon = icon,
                                    .keys = {key},
                                    .scope = commands::scope_e::SCENE,
                                    .enabled = [](const editor_context_t&) { return !g_dragging; },
                                    .checked = [](const editor_context_t&, u32) { return g_tool == TOOL; },
                                    .run =
                                        [](world_t&, editor_context_t&, const commands::request_t&)
                                    {
                                        g_tool = TOOL;
                                        g_point.reset();
                                    }});
        }
    } // namespace

    void init(editor_context_t& ctx)
    {
        g_ctx = &ctx;

        using commands::command_e;
        set_tool<tool_e::SELECT>(command_e::SELECT_TOOL, "select_tool", "Select", "tool.select", ImGuiKey_Q);
        set_tool<tool_e::MOVE>(command_e::MOVE_TOOL, "move_tool", "Move", "tool.move", ImGuiKey_W);
        set_tool<tool_e::ROTATE>(command_e::ROTATE_TOOL, "rotate_tool", "Rotate", "tool.rotate", ImGuiKey_E);
        set_tool<tool_e::SCALE>(command_e::SCALE_TOOL, "scale_tool", "Scale", "tool.scale", ImGuiKey_R);
        commands::set(command_e::HANDLE_SPACE,
                      {.id = "handle_space",
                       .label = "Handle Space",
                       .run = [](world_t&, editor_context_t&, const commands::request_t&) { g_local = !g_local; }});

        events::on(events::event_e::PLAY_STARTING,
                   [](world_t& world, editor_context_t&)
                   {
                       if (drag) { end_drag(world); }
                       g_point.reset();
                   });
        renderer::frame::register_producer("EditorHandles", renderer::FEATURE_ORDER_OVERLAY - 1, &build_handles);

        meshes.move = assets::pin(assets::load<mesh_t>("engine://assets/models/move.glb/move.mesh"));
        meshes.rotate = assets::pin(assets::load<mesh_t>("engine://assets/models/rotate.glb/rotate.mesh"));
        meshes.scale = assets::pin(assets::load<mesh_t>("engine://assets/models/scale.glb/scale.mesh"));
        meshes.center = assets::pin(assets::load<mesh_t>("engine://assets/models/center.glb/center.mesh"));
        meshes.plane = assets::pin(assets::load<mesh_t>("engine://assets/models/plane.glb/plane.mesh"));
        meshes.dot = assets::pin(assets::load<mesh_t>("engine://assets/models/sphere.glb/sphere.mesh"));
    }

    tool_e tool() { return g_tool; }

    bool local() { return g_local; }

    snaps_t& snaps() { return g_snaps; }

    bool edit_snaps(f32 width)
    {
        bool edited = false;
        const auto field = [&](const char* label, f32* value, f32 speed, f32 min, f32 max, const char* format)
        {
            if (width > 0.0f) { ImGui::SetNextItemWidth(width); }
            ImGui::DragFloat(label, value, speed, min, max, format);
            edited |= ImGui::IsItemDeactivatedAfterEdit();
        };
        field("Move", &g_snaps.move, 0.05f, 0.001f, 1000.0f, "%.3f");
        field("Rotate", &g_snaps.rotate_deg, 0.5f, 0.1f, 180.0f, "%.1f deg");
        field("Scale", &g_snaps.scale, 0.01f, 0.001f, 10.0f, "%.3f");
        return edited;
    }

    bool hovered() { return g_hovered; }

    bool dragging() { return g_dragging; }

    bool drop_point()
    {
        if (!g_point || drag) { return false; }
        g_point.reset();
        return true;
    }

    void update(world_t& world, editor_context_t& ctx)
    {
        g_hovered = false;
        g_dragging = false;
        g_hovered_dot.reset();

        const bool active = editing(ctx);
        // the clicked point goes with its entity's selection, its component or its field
        if (g_point &&
            (!active || g_point->entity != ctx.selection.primary() || !points::find(world.registry, *g_point)))
        {
            if (drag) { end_drag(world); }
            g_point.reset();
        }

        g_dots.clear();
        if (active) { collect_dots(world.registry, ctx, g_dots); }

        frame_t frame;
        const bool shown = active && shown_tool() != tool_e::SELECT && build_frame(world.registry, ctx, frame);
        if (!shown && drag) { end_drag(world); }
        hovered_part = part_e::NONE;
        if (!active) { return; }

        const scene_view::view_t& view = scene_view::get();
        const vec2 mouse = scene_view::mouse_pixel(view);
        const ray_t ray = scene_view::ray_through(view, mouse);

        if (drag)
        {
            // the cancelling frame still counts as a drag: its Escape is not also a deselect
            if (ImGui::IsKeyPressed(ImGuiKey_Escape, false))
            {
                history::cancel(world);
                drag.reset();
                g_dragging = true;
            }
            else if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) { end_drag(world); }
            else
            {
                g_dragging = true;
                update_drag(world, view, ray, mouse);
            }
            return;
        }

        // a dot over the handle: the handle's centre can sit on a point
        const bool pointing =
            scene_view::inside(view, mouse) && view.hovered && !editor_camera::flying() && !placing::active();
        if (pointing) { g_hovered_dot = hit_dot(view, mouse); }
        if (pointing && shown && !g_hovered_dot) { hovered_part = hit_test(view, frame, mouse, ray); }
        g_hovered = g_hovered_dot || hovered_part != part_e::NONE;

        if (g_hovered_dot)
        {
            ImGui::SetTooltip("%s", points::label(*g_hovered_dot).c_str());
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) { g_point = g_hovered_dot; }
        }
        else if (g_hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
        {
            begin_drag(world, ctx, view, frame, hovered_part, ray, mouse);
            g_dragging = true;
        }
    }
} // namespace tau::editor::handles
