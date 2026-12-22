#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"

#include <span>
#include <unordered_map>
#include <vector>

namespace tau { struct mesh_t; }

// lines and meshes drawn over a view after its post-processing, for editors and debug drawing. Submitted each frame
// for the frame's views (by name hash), drawn once per instance
namespace tau::renderer
{
    enum class overlay_depth_e : u8
    {
        // tested against the view's depth
        SCENE,
        // in front of everything, tested only against the other ON_TOP meshes
        ON_TOP,
        // like ON_TOP, but faint where the scene is in front of it
        SEE_THROUGH,
    };

    struct overlay_line_t
    {
        vec3 a;
        vec3 b;
        vec4 color = {1.0f, 1.0f, 1.0f, 1.0f};
    };

    struct overlay_instance_t
    {
        mat4 world;
        vec4 color = {1.0f, 1.0f, 1.0f, 1.0f};
    };

    // lines kept on the GPU, drawn in each instance's space: the built-in unit shapes, or made from lines
    struct overlay_shape_h
    {
        u32 index = 0;
        u32 generation = 0;

        bool valid() const { return index != 0; }
    };

    enum class overlay_shape_e : u8
    {
        // radius 1 in the XY plane
        CIRCLE,
        // the circle's upper half (y >= 0)
        HALF_CIRCLE,
        // +-1 in the XY plane
        SQUARE,
        // the cube +-1
        BOX,
        // radius 1: a circle in each axis plane
        SPHERE,
        // apex at the origin, a base circle of radius 1 at z = -1, a line to it along +-x and +-y
        CONE,
        COUNT,
    };

    struct overlay_lines_desc_t
    {
        u32 view_hash = 0;
        // drawn per instance, each line's colour times the instance's
        overlay_shape_h shape;
        // without a shape: these lines, copied for this frame
        std::span<const overlay_line_t> lines;
        // none: once, untransformed, white
        std::span<const overlay_instance_t> instances;
        f32 width_px = 1.0f;
        overlay_depth_e depth = overlay_depth_e::ON_TOP;
    };

    struct overlay_mesh_desc_t
    {
        u32 view_hash = 0;
        asset_t<mesh_t> mesh;
        std::span<const overlay_instance_t> instances;
        overlay_depth_e depth = overlay_depth_e::SCENE;
    };

    // spheres of radius 1 per instance, scaled evenly: see-through, brighter towards the edge, from inside too
    struct overlay_balls_desc_t
    {
        u32 view_hash = 0;
        std::span<const overlay_instance_t> instances;
        overlay_depth_e depth = overlay_depth_e::SEE_THROUGH;
    };

    TAU_ENGINE_API void submit_overlay(const overlay_lines_desc_t& desc);
    TAU_ENGINE_API void submit_overlay(const overlay_mesh_desc_t& desc);
    TAU_ENGINE_API void submit_overlay(const overlay_balls_desc_t& desc);

    TAU_ENGINE_API overlay_shape_h overlay_shape(overlay_shape_e shape);
    // usable at once; destroyed after the draws already submitted. Main thread
    TAU_ENGINE_API overlay_shape_h create_overlay_shape(std::span<const overlay_line_t> lines, const char* name);
    // a stale or null handle is ignored
    TAU_ENGINE_API void destroy_overlay_shape(overlay_shape_h shape);

    // instances by shape, balls and loose lines gathered over one drawing, submitted as a draw per shape
    struct TAU_ENGINE_API overlay_batch_t
    {
        void add(overlay_shape_h shape, const mat4& world, vec4 color);
        void add(overlay_shape_e shape, const mat4& world, vec4 color) { add(overlay_shape(shape), world, color); }
        void ball(vec3 center, f32 radius, vec4 color);
        void line(vec3 a, vec3 b, vec4 color) { lines.push_back({a, b, color}); }
        // then empty, its capacity kept
        void submit(u32 view_hash, f32 width_px = 1.0f, overlay_depth_e depth = overlay_depth_e::SEE_THROUGH);

        struct run_t
        {
            overlay_shape_h shape;
            std::vector<overlay_instance_t> instances;
        };
        // in first-use order; emptied runs stay for the next batch
        std::vector<run_t> runs;
        std::unordered_map<u64, u32> run_of;
        std::vector<overlay_instance_t> balls;
        std::vector<overlay_line_t> lines;
    };

    namespace overlay
    {
        void init();
        void shutdown();
    } // namespace overlay
} // namespace tau::renderer
