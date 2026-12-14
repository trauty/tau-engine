#include "points.h"

#include "tau/reflection.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

namespace tau::editor::points
{
    namespace
    {
        using reflection::point_space_e;

        struct resolved_t
        {
            const reflection::field_t* field = nullptr;
            const reflection::point_t* attr = nullptr;
            // the struct holding the field
            u8* owner = nullptr;
        };

        // the field and the struct holding it in the component, when the point shows
        bool resolve_leaf(const reflection::leaf_t& leaf, u8* instance, resolved_t& out)
        {
            const reflection::field_t& field = *leaf.field;
            const reflection::point_t* attr = reflection::attr<reflection::point_t>(field);
            if (!attr || field.hidden) { return false; }

            // an accessor's leaf offset is its owner's
            u8* owner = instance + leaf.offset - (field.accessor() ? 0 : field.offset);
            if (!reflection::visible(field, owner)) { return false; }

            out = {&field, attr, owner};
            return true;
        }

        vec3 read(const resolved_t& r)
        {
            vec3 value = {};
            if (r.field->accessor()) { r.field->get(r.owner, &value); }
            else
            {
                value = *reinterpret_cast<const vec3*>(r.owner + r.field->offset);
            }
            return value;
        }

        void write(const resolved_t& r, vec3 value)
        {
            if (r.field->accessor()) { r.field->set(r.owner, &value); }
            else
            {
                *reinterpret_cast<vec3*>(r.owner + r.field->offset) = value;
            }
        }

        point_t make(const ecs::registry_t& reg, ecs::entity_t entity, const id_t& id, const resolved_t& r)
        {
            const mat4 space = space_matrix(reg, entity, r.attr->space);
            point_t out;
            out.id = id;
            out.world = transform_point(space, read(r));
            for (i32 k = 0; k < 3; k++)
            {
                const vec3 axis = space[k].xyz();
                const f32 len = length(axis);
                out.axes[k] = len > 0.0f ? axis * (1.0f / len) : vec3{};
            }
            return out;
        }

        struct found_t
        {
            ecs::entity_t entity = ecs::NULL_ENTITY;
            const reflection::type_t* type = nullptr;
            resolved_t field;
        };

        bool lookup(ecs::registry_t& reg, const id_t& id, found_t& out)
        {
            out.entity = guid_system::find(reg, id.entity);
            out.type = reflection::find(id.type);
            if (out.entity == ecs::NULL_ENTITY || !out.type || !out.type->component) { return false; }

            u8* instance = static_cast<u8*>(out.type->component->get(reg, out.entity));
            if (!instance) { return false; }

            for (const reflection::leaf_t& leaf : out.type->leaves)
            {
                if (leaf.path == id.path) { return resolve_leaf(leaf, instance, out.field); }
            }
            return false;
        }
    } // namespace

    mat4 space_matrix(const ecs::registry_t& reg, ecs::entity_t entity, point_space_e space)
    {
        if (space == point_space_e::WORLD) { return mat4{}; }

        mat4 m = transform_system::shown_world_matrix(reg, entity);
        if (space == point_space_e::LOCAL_UNSCALED)
        {
            for (i32 k = 0; k < 3; k++)
            {
                const f32 len = length(m[k].xyz());
                if (len > 0.0f) { m[k] = m[k] * (1.0f / len); }
            }
        }
        return m;
    }

    void collect(ecs::registry_t& reg, ecs::entity_t entity, std::vector<point_t>& out)
    {
        out.clear();
        const u64 guid = guid_system::of(reg, entity);
        if (guid == 0) { return; }

        for (const reflection::type_t* type : reflection::all())
        {
            if (!type->component || type->hidden) { continue; }

            u8* instance = static_cast<u8*>(type->component->get(reg, entity));
            if (!instance) { continue; }

            for (const reflection::leaf_t& leaf : type->leaves)
            {
                resolved_t r;
                if (resolve_leaf(leaf, instance, r))
                {
                    out.push_back(make(reg, entity, {guid, type->hash, leaf.path}, r));
                }
            }
        }
    }

    std::optional<point_t> find(ecs::registry_t& reg, const id_t& id)
    {
        found_t f;
        if (!lookup(reg, id, f)) { return std::nullopt; }
        return make(reg, f.entity, id, f.field);
    }

    std::string label(const id_t& id)
    {
        const reflection::type_t* type = reflection::find(id.type);
        if (!type) { return {}; }

        for (const reflection::leaf_t& leaf : type->leaves)
        {
            if (leaf.path == id.path) { return leaf.field->label; }
        }
        return {};
    }

    bool set_world(world_t& world, const id_t& id, vec3 position)
    {
        found_t f;
        if (!lookup(world.registry, id, f)) { return false; }

        const mat4 space = space_matrix(world.registry, f.entity, f.field.attr->space);
        write(f.field, transform_point(inverse(space), position));
        if (f.type->component->on_changed) { f.type->component->on_changed(world, f.entity); }
        return true;
    }
} // namespace tau::editor::points
