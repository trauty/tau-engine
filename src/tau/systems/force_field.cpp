#include "force_field.h"

#include "tau/components/force_field.h"
#include "tau/components/transform.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tau::force_field_system
{
    namespace
    {
        // of the shape's smallest half: how far from the middle whirl and pull are at full speed
        constexpr f32 CORE = 0.25f;

        struct fields_t
        {
            std::vector<gpu::ForceField> list;
            // counts the updates, never 0
            u64 update = 1;
        };

        // where a field was, beside the component
        struct last_t
        {
            mat4 world;
            // fields_t::update of then, 0: it jumped since
            u64 update = 0;
        };

        fields_t& fields_of(ecs::registry_t& reg)
        {
            fields_t* f = reg.ctx().find<fields_t>();
            return f ? *f : reg.ctx().emplace<fields_t>();
        }

        vec3 unit(vec3 v)
        {
            const f32 len = length(v);
            return len > 1e-9f ? v * (1.0f / len) : vec3{};
        }

        // of its own motion since last, turned and scaled along
        void add_motion(gpu::ForceField& f, const mat4& last, const mat4& now, f32 share)
        {
            // where what is at r from the center now was from the center then
            mat4 before = last;
            mat4 after = now;
            before[3] = {0.0f, 0.0f, 0.0f, 1.0f};
            after[3] = before[3];
            const mat4 turn = before * inverse(after);
            const vec3 way = translation_of(now) - translation_of(last);
            for (i32 r = 0; r < 3; r++)
            {
                const vec4 moved = {(r == 0 ? 1.0f : 0.0f) - turn[0][r], (r == 1 ? 1.0f : 0.0f) - turn[1][r],
                                    (r == 2 ? 1.0f : 0.0f) - turn[2][r], way[r]};
                f.velocity[r] = f.velocity[r] + moved * share;
            }
        }
    } // namespace

    bool describe(const force_field_t& field, const mat4& world, gpu::ForceField& out)
    {
        mat4 box = world;
        for (i32 k = 0; k < 3; k++) { box[k] = box[k] * 0.5f; }
        const vec3 half = scale_of(box);
        const bool everywhere = field.shape == force_shape_e::EVERYWHERE;
        const bool flat = std::abs(dot(box[0].xyz(), cross(box[1].xyz(), box[2].xyz()))) < 1e-12f;
        if (flat && !everywhere) { return false; }

        out = {};
        const mat4 inv = flat ? mat4{} : inverse(box);
        const vec3 wind =
            unit(box[0].xyz()) * field.wind.x + unit(box[1].xyz()) * field.wind.y + unit(box[2].xyz()) * field.wind.z;
        for (i32 r = 0; r < 3; r++)
        {
            out.world_to_local[r] = {inv[0][r], inv[1][r], inv[2][r], inv[3][r]};
            out.velocity[r] = {0.0f, 0.0f, 0.0f, wind[r]};
        }
        out.center = translation_of(world);
        out.pull = field.pull;
        out.up = unit(box[1].xyz());
        out.whirl = field.whirl;
        out.core = std::max(CORE * std::min({half.x, half.y, half.z}), 1e-3f);
        out.inv_edge = 1.0f / std::max(field.edge, 1e-4f);
        switch (field.shape)
        {
        case force_shape_e::EVERYWHERE: out.shape = TAU_FORCE_SHAPE_EVERYWHERE; break;
        case force_shape_e::BOX: out.shape = TAU_FORCE_SHAPE_BOX; break;
        case force_shape_e::ELLIPSOID: out.shape = TAU_FORCE_SHAPE_ELLIPSOID; break;
        }
        return true;
    }

    void update(ecs::registry_t& reg, f32 dt)
    {
        const auto view = reg.view<const force_field_t, const transform_t>();
        if (view.begin() == view.end())
        {
            if (fields_t* f = reg.ctx().find<fields_t>()) { f->list.clear(); }
            return;
        }
        fields_t& fields = fields_of(reg);
        fields.list.clear();
        const u64 before = fields.update++;
        for (const auto [entity, field, transform] : view.each())
        {
            const mat4 world = transform_system::shown_world_matrix(reg, entity);
            last_t& last = reg.get_or_emplace<last_t>(entity);
            const bool known = last.update == before;
            gpu::ForceField f;
            if (describe(field, world, f))
            {
                if (known && dt > 0.0f && field.carry != 0.0f) { add_motion(f, last.world, world, field.carry / dt); }
                fields.list.push_back(f);
            }
            last = {world, fields.update};
        }
    }

    std::span<const gpu::ForceField> fields(const ecs::registry_t& reg)
    {
        const fields_t* f = reg.ctx().find<fields_t>();
        return f ? std::span<const gpu::ForceField>(f->list) : std::span<const gpu::ForceField>();
    }

    void teleport(ecs::registry_t& reg, ecs::entity_t entity)
    {
        for (const auto [field, last] : reg.view<last_t>().each())
        {
            ecs::entity_t e = field;
            while (e != ecs::NULL_ENTITY && e != entity) { e = transform_system::parent(reg, e); }
            if (e != ecs::NULL_ENTITY) { last.update = 0; }
        }
    }

    vec3 air_velocity(std::span<const gpu::ForceField> fields, vec3 at, f32& share)
    {
        vec3 sum;
        share = 0.0f;
        for (const gpu::ForceField& f : fields)
        {
            f32 s = 1.0f;
            if (f.shape != TAU_FORCE_SHAPE_EVERYWHERE)
            {
                const vec4 p = {at, 1.0f};
                const vec3 q = {std::abs(dot(f.world_to_local[0], p)), std::abs(dot(f.world_to_local[1], p)),
                                std::abs(dot(f.world_to_local[2], p))};
                const f32 d = f.shape == TAU_FORCE_SHAPE_ELLIPSOID ? length(q) : std::max({q.x, q.y, q.z});
                s = std::clamp((1.0f - d) * f.inv_edge, 0.0f, 1.0f);
                s = s * s * (3.0f - 2.0f * s);
            }
            if (s <= 0.0f) { continue; }
            const vec3 r = at - f.center;
            const vec4 p = {r, 1.0f};
            const vec3 around = cross(f.up, r);
            const vec3 v = vec3{dot(f.velocity[0], p), dot(f.velocity[1], p), dot(f.velocity[2], p)} +
                           around * (f.whirl / std::max(length(around), f.core)) -
                           r * (f.pull / std::max(length(r), f.core));
            sum += v * s;
            share += s * (1.0f - share);
        }
        return share > 0.0f ? sum * (1.0f / share) : vec3{};
    }
} // namespace tau::force_field_system
