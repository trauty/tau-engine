#pragma once

#include "tau/components/view_link.h"
#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"

#include <array>
#include <span>

namespace tau::audio
{
    // a view link as sound sees it: a hole in the world
    struct opening_t
    {
        ecs::entity_t surface = ecs::NULL_ENTITY;
        ecs::entity_t exit = ecs::NULL_ENTITY;
        // the surface's frame (rigid) to world, its front +z, and back
        mat4 frame;
        mat4 to_frame;
        // the hole in the frame's z = 0 plane, metres
        plane_rect_t rect;
        // view_link_through
        mat4 through;
    };

    // one way of a sound to the listener
    struct arrival_t
    {
        // from the listener to where it seems to come from
        vec3 towards;
        // metres, the whole way
        f32 distance = 0.0f;
        // what is left of it, by its length and its bends
        f32 reach = 0.0f;
    };

    // the ways to a listener: directly and through one or two openings, each the shortest one. A sound without a
    // straight way bends around an edge and gets quieter by the detour, so a way fades out beside its opening and
    // behind it. An opening leads elsewhere: what lies behind it is heard around it
    struct ways_t
    {
        // the nearest ones
        static constexpr u32 MAX_WAYS = 32;

        struct source_t
        {
            vec3 point;
            // whole up to radius, half at each doubling from there, nothing from range
            f32 radius = 1.0f;
            f32 range = 50.0f;
            // ways up to here are given, at reach 0 past the range
            f32 farthest = 50.0f;
        };

        // farthest: no sound is heard from farther
        void build(std::span<const opening_t> openings, const vec3& listener, f32 farthest);
        // MAX_WAYS + 1 at most, without those too quiet to matter beside the others; none from a NaN
        u32 find(const source_t& source, arrival_t* out) const;

      private:
        static constexpr u32 NONE = ~0u;

        struct candidate_t
        {
            // the least there is up to the last opening
            f32 before = 0.0f;
            u32 first = 0;
            u32 second = NONE;
        };

        // everything in the first opening's frame, the rest of the world where it seems to be
        struct way_t
        {
            plane_rect_t first;
            vec3 listener;
            bool two = false;
            mat4 from_beyond;
            mat4 to_world;
            // the second one's frame
            plane_rect_t second;
            mat4 to_second;
            mat4 from_second;
        };

        // the last openings' exits side by side: every sound asks which ways are too long for it
        struct bounds_t
        {
            alignas(32) f32 x[MAX_WAYS];
            alignas(32) f32 y[MAX_WAYS];
            alignas(32) f32 z[MAX_WAYS];
            // the least there is up to the exit, without its radius
            alignas(32) f32 before[MAX_WAYS];
            // the most its bends before the last opening leave
            alignas(32) f32 share[MAX_WAYS];
        };

        // an opening the direct way may meet
        struct door_t
        {
            // the height over it
            vec4 front;
            f32 height = 0.0f;
            u32 way = 0;
        };

        // a way as it is, before its length counts
        struct found_t
        {
            vec3 towards;
            f32 distance = 0.0f;
            f32 share = 1.0f;
        };

        void add(const candidate_t& candidate);
        found_t directly(const vec3& point) const;
        // false: longer than farthest
        bool through(const way_t& way, const vec3& point, f32 farthest, found_t& out) const;

        vec3 m_listener;
        u32 m_count = 0;
        u32 m_door_count = 0;
        // by before
        std::array<candidate_t, MAX_WAYS> m_candidates;
        bounds_t m_bounds = {};
        std::array<way_t, MAX_WAYS> m_ways;
        std::array<door_t, MAX_WAYS> m_doors;
    };
} // namespace tau::audio
