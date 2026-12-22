#include "tau/audio/links.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace tau::audio
{
    namespace
    {
        // this little behind a surface is still in it
        constexpr f32 IN_SURFACE = 0.05f;
        // a detour this long takes half of a sound (6 dB)
        constexpr f32 HALF_DETOUR = 1.0f;
        // of the power there is: less than this changes nothing one hears (0.04 dB)
        constexpr f32 TOO_LITTLE = 0.01f;

        // a height over a front
        f32 height_of(f32 z) { return z < 0.0f && z > -IN_SURFACE ? 0.0f : z; }

        f32 length_of(f32 x, f32 y) { return std::sqrt(x * x + y * y); }

        f32 distance_to(const plane_rect_t& r, const vec3& p)
        {
            const f32 x = std::max({r.lo.x - p.x, 0.0f, p.x - r.hi.x});
            const f32 y = std::max({r.lo.y - p.y, 0.0f, p.y - r.hi.y});
            return length(vec3{x, y, p.z});
        }

        bool inside(const plane_rect_t& r, const vec3& p)
        { return p.x >= r.lo.x && p.x <= r.hi.x && p.y >= r.lo.y && p.y <= r.hi.y; }

        // where the shortest way between two points by way of the plane meets it
        vec3 on_plane(const vec3& from, const vec3& to)
        {
            const f32 a = std::abs(from.z);
            const f32 b = std::abs(to.z);
            const f32 share = a + b > 0.0f ? a / (a + b) : 0.0f;
            return {from.x + (to.x - from.x) * share, from.y + (to.y - from.y) * share, 0.0f};
        }

        // where the shortest one by way of the opening's edges does; plane: on_plane's
        vec3 on_edge(const plane_rect_t& r, const vec3& from, const vec3& to, const vec3& plane)
        {
            vec3 best = plane;
            f32 shortest = std::numeric_limits<f32>::max();
            // the edge at side, across the axis along
            const auto edge = [&](i32 along, f32 side)
            {
                const i32 across = 1 - along;
                // both turned about the edge into one plane: a line
                const f32 a = length_of(from[across] - side, from.z);
                const f32 b = length_of(to[across] - side, to.z);
                const f32 share = a + b > 0.0f ? a / (a + b) : 0.0f;
                const f32 at = std::clamp(from[along] + (to[along] - from[along]) * share, r.lo[along], r.hi[along]);
                const f32 way = length_of(from[along] - at, a) + length_of(to[along] - at, b);
                if (way >= shortest) { return; }
                shortest = way;
                best[along] = at;
                best[across] = side;
            };
            // from outside only the edges that face it
            const bool any = inside(r, plane);
            for (i32 across = 0; across < 2; across++)
            {
                if (any || plane[across] < r.lo[across]) { edge(1 - across, r.lo[across]); }
                if (any || plane[across] > r.hi[across]) { edge(1 - across, r.hi[across]); }
            }
            return best;
        }

        struct passing_t
        {
            vec3 at;
            bool straight = false;
            // metres to turn back: it comes from behind the front, or leaves to there
            f32 back = 0.0f;
        };

        // from over the opening's front to under it
        passing_t pass(const plane_rect_t& r, vec3 from, vec3 to)
        {
            from.z = height_of(from.z);
            to.z = -height_of(-to.z);
            const vec3 plane = on_plane(from, to);
            const bool right = from.z >= 0.0f && to.z <= 0.0f;
            if (right && inside(r, plane)) { return {plane, true}; }
            return {on_edge(r, from, to, plane), false,
                    right ? 0.0f : 2.0f * std::min(std::abs(from.z), std::abs(to.z))};
        }

        f32 falloff(const ways_t::source_t& source, f32 distance)
        {
            const f32 part = std::min(distance / source.range, 1.0f);
            const f32 window = 1.0f - part * part * part * part;
            return source.radius / std::max(distance, source.radius) * window * window;
        }

        f32 bend(f32 detour) { return HALF_DETOUR / (HALF_DETOUR + std::max(detour, 0.0f)); }
    } // namespace

    void ways_t::add(const candidate_t& candidate)
    {
        const auto end = m_candidates.begin() + m_count;
        const auto place = std::upper_bound(m_candidates.begin(), end, candidate.before,
                                            [](f32 before, const candidate_t& c) { return before < c.before; });
        if (place == m_candidates.end()) { return; }
        const auto kept = m_count < MAX_WAYS ? end : end - 1;
        std::move_backward(place, kept, kept + 1);
        *place = candidate;
        m_count = std::min(m_count + 1, MAX_WAYS);
    }

    void ways_t::build(std::span<const opening_t> openings, const vec3& listener, f32 farthest)
    {
        m_listener = listener;
        m_count = 0;
        m_door_count = 0;
        const u32 count = static_cast<u32>(openings.size());
        for (u32 i = 0; i < count; i++)
        {
            const opening_t& first = openings[i];
            const f32 before = distance_to(first.rect, transform_point(first.to_frame, listener));
            if (!(before < farthest)) { continue; }
            add({before, i});
            const vec3 beyond = transform_point(first.through, listener);
            for (u32 j = 0; j < count; j++)
            {
                const opening_t& second = openings[j];
                // back where it came from
                if (second.surface == first.exit) { continue; }
                const f32 both = std::max(before, distance_to(second.rect, transform_point(second.to_frame, beyond)));
                if (both < farthest) { add({both, i, j}); }
            }
        }

        for (u32 i = 0; i < m_count; i++)
        {
            const candidate_t& c = m_candidates[i];
            const opening_t& first = openings[c.first];
            way_t& way = m_ways[i];
            way.first = first.rect;
            way.listener = transform_point(first.to_frame, listener);
            way.to_world = first.frame;
            way.two = c.second != NONE;
            const opening_t* last = &first;
            mat4 through = first.through;
            f32 before = c.before;
            f32 share = 1.0f;
            if (way.two)
            {
                last = &openings[c.second];
                way.second = last->rect;
                way.to_second = last->to_frame * first.through * first.frame;
                way.from_second = inverse(way.to_second);
                through = last->through * through;
            }
            else
            {
                const mat4& f = first.to_frame;
                m_doors[m_door_count++] = {
                    {f[0].z, f[1].z, f[2].z, f[3].z},
                    height_of(way.listener.z), i
                };
            }
            way.from_beyond = first.to_frame * inverse(through);

            const vec2 middle = (last->rect.lo + last->rect.hi) * 0.5f;
            const vec3 center = {middle.x, middle.y, 0.0f};
            const f32 radius = length(last->rect.hi - last->rect.lo) * 0.5f;
            if (way.two)
            {
                // to the second one's middle: no point of it is reached with much less
                const vec3 to = transform_point(way.from_second, center);
                const passing_t p = pass(way.first, way.listener, to);
                const f32 path = length(p.at - way.listener) + length(to - p.at);
                const f32 detour = std::max(path - length(to - way.listener) - 2.0f * radius, 0.0f);
                share = bend(detour + std::max(p.back - 2.0f * radius, 0.0f));
                before = std::max(before, path - radius);
            }
            const vec3 exit = transform_point(last->through * last->frame, center);
            m_bounds.x[i] = exit.x;
            m_bounds.y[i] = exit.y;
            m_bounds.z[i] = exit.z;
            m_bounds.before[i] = before - radius;
            m_bounds.share[i] = share;
        }
    }

    ways_t::found_t ways_t::directly(const vec3& point) const
    {
        const vec3 line = point - m_listener;
        const f32 distance = length(line);
        found_t out = {line, distance, 1.0f};
        for (u32 i = 0; i < m_door_count; i++)
        {
            const door_t& door = m_doors[i];
            const f32 height = height_of(dot(door.front, vec4(point, 1.0f)));
            if ((height < 0.0f) == (door.height < 0.0f)) { continue; }
            const way_t& way = m_ways[door.way];
            const vec3 from = {way.listener.x, way.listener.y, door.height};
            const vec3 to = {dot(way.to_world[0].xyz(), point - way.to_world[3].xyz()),
                             dot(way.to_world[1].xyz(), point - way.to_world[3].xyz()), height};
            const vec3 plane = on_plane(from, to);
            if (!inside(way.first, plane)) { continue; }
            const vec3 at = on_edge(way.first, from, to, plane);
            const f32 around = length(at - from) + length(to - at);
            if (around <= out.distance) { continue; }
            out = {transform_dir(way.to_world, at - from), around, bend(around - distance)};
        }
        return out;
    }

    bool ways_t::through(const way_t& way, const vec3& point, f32 farthest, found_t& out) const
    {
        const vec3 here = transform_point(way.from_beyond, point);
        vec3 towards = here - way.listener;
        const f32 line = length(towards);
        if (!(line < farthest)) { return false; }

        f32 distance = line;
        f32 detour = 0.0f;
        passing_t first = pass(way.first, way.listener, here);
        if (!way.two)
        {
            if (!first.straight)
            {
                towards = first.at - way.listener;
                distance = length(towards) + length(here - first.at);
                detour = distance - line + first.back;
            }
        }
        else
        {
            passing_t second =
                pass(way.second, transform_point(way.to_second, first.at), transform_point(way.to_second, here));
            second.at = transform_point(way.from_second, second.at);
            // again, now that it is known where it goes on
            if (!second.straight) { first = pass(way.first, way.listener, second.at); }
            if (!first.straight || !second.straight)
            {
                towards = (first.straight ? second.at : first.at) - way.listener;
                distance = length(first.at - way.listener) + length(second.at - first.at) + length(here - second.at);
                detour = distance - line + first.back + second.back;
            }
        }
        out = {transform_dir(way.to_world, towards), distance, bend(detour)};
        return distance < farthest;
    }

    u32 ways_t::find(const source_t& source, arrival_t* out) const
    {
        u32 count = 0;
        f32 power = 0.0f;
        const auto add = [&](const found_t& f)
        {
            const f32 reach = falloff(source, f.distance) * f.share;
            out[count++] = {f.towards, f.distance, reach};
            power += reach * reach;
        };
        const found_t direct = directly(source.point);
        if (direct.distance < source.farthest) { add(direct); }

        // the least each way takes, squared from its exit on
        u32 reaches[MAX_WAYS];
        f32 beyond[MAX_WAYS];
        const u32 ways = m_count;
        for (u32 i = 0; i < ways; i++)
        {
            const f32 x = source.point.x - m_bounds.x[i];
            const f32 y = source.point.y - m_bounds.y[i];
            const f32 z = source.point.z - m_bounds.z[i];
            const f32 left = std::max(source.farthest - m_bounds.before[i], 0.0f);
            beyond[i] = x * x + y * y + z * z;
            reaches[i] = beyond[i] < left * left ? 1u : 0u;
        }
        for (u32 i = 0; i < ways; i++)
        {
            if (reaches[i] == 0) { continue; }
            const f32 most =
                falloff(source, std::max(m_bounds.before[i] + std::sqrt(beyond[i]), 0.0f)) * m_bounds.share[i];
            if (most * most < power * TOO_LITTLE) { continue; }
            found_t way;
            if (through(m_ways[i], source.point, source.farthest, way)) { add(way); }
        }
        return count;
    }
} // namespace tau::audio
