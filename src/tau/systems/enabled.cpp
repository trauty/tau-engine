#include "enabled.h"

#include "tau/components/enabled.h"
#include "tau/log.h"
#include "tau/reflection.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <optional>
#include <utility>
#include <vector>

namespace tau::enabled_system
{
    namespace
    {
        struct request_t
        {
            ecs::entity_t entity = ecs::NULL_ENTITY;
            // 0: the entity's own flag
            u32_t type = 0;
            bool enabled = true;
        };

        // per registry
        struct queue_t
        {
            std::vector<request_t> requests;
            std::vector<request_t> applying;
            // entities whose state may differ from their parent's: own flag or links changed
            std::vector<ecs::entity_t> marked;
            std::vector<ecs::entity_t> walking;
            std::vector<std::pair<ecs::entity_t, bool>> stack;
        };

        // the world's switchable component types, by type hash; made per apply, never kept (a game library may
        // unload between frames)
        struct ops_table_t
        {
            std::vector<std::pair<u32_t, const reflection::component_ops_t*>> types;

            explicit ops_table_t(const world_t& world)
            {
                for (auto [id, type] : reflection::resolve(*world.reflection_ctx))
                {
                    const reflection::component_ops_t* ops = reflection::component_ops(type);
                    if (ops && !ops->always_enabled)
                    {
                        types.emplace_back(static_cast<u32_t>(type.info().hash()), ops);
                    }
                }
            }

            const reflection::component_ops_t* find(u32_t type) const
            {
                for (const auto& [hash, ops] : types)
                {
                    if (hash == type) { return ops; }
                }
                return nullptr;
            }
        };

        // never makes a pool: it runs inside destroy hooks, while the registry walks its pools
        bool nothing_disabled(const ecs::registry_t& reg)
        {
            const auto* flags = reg.storage<disabled_t>();
            const auto* tags = reg.storage<disabled_in_hierarchy_t>();
            return (!flags || flags->empty()) && (!tags || tags->empty());
        }

        void on_flag(ecs::registry_t& reg, ecs::entity_t entity) { mark(reg, entity); }

        void set_flag(ecs::registry_t& reg, ecs::entity_t entity, bool enabled)
        {
            if (enabled) { reg.remove<disabled_t>(entity); }
            else if (!reg.all_of<disabled_t>(entity)) { reg.emplace<disabled_t>(entity); }
        }

        // the entity's state from its parent's and its flag, down to where nothing changes
        void walk(ecs::registry_t& reg, queue_t& q, const ops_table_t& ops, ecs::entity_t root)
        {
            const ecs::entity_t parent = transform_system::parent(reg, root);
            q.stack.clear();
            q.stack.emplace_back(root, parent == ecs::NULL_ENTITY || !inactive(reg, parent));
            while (!q.stack.empty())
            {
                const auto [entity, parent_active] = q.stack.back();
                q.stack.pop_back();

                const bool active = parent_active && !reg.all_of<disabled_t>(entity);
                // unchanged: so is everything below
                if (active == !inactive(reg, entity)) { continue; }

                if (active) { reg.remove<disabled_in_hierarchy_t>(entity); }
                else
                {
                    reg.emplace<disabled_in_hierarchy_t>(entity);
                }
                for (const auto& [type, o] : ops.types) { o->set_active(reg, entity, active); }

                for (ecs::entity_t c = transform_system::first_child(reg, entity); c != ecs::NULL_ENTITY;
                     c = transform_system::next_sibling(reg, c))
                {
                    q.stack.emplace_back(c, active);
                }
            }
        }

        void refresh_marked(world_t& world, queue_t& q, std::optional<ops_table_t>& ops)
        {
            ecs::registry_t& reg = world.registry;
            while (!q.marked.empty())
            {
                if (nothing_disabled(reg))
                {
                    q.marked.clear();
                    return;
                }
                if (!ops) { ops.emplace(world); }
                q.walking.swap(q.marked);
                for (const ecs::entity_t entity : q.walking)
                {
                    if (reg.valid(entity)) { walk(reg, q, *ops, entity); }
                }
                q.walking.clear();
            }
        }
    } // namespace

    namespace detail
    {
        void refuse(const char* type) { TAU_LOG_WARN("ENTITY", "{} can't be turned off", type); }
    } // namespace detail

    bool enabled(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const auto* flags = reg.storage<disabled_t>();
        return !(flags && flags->contains(entity));
    }

    bool enabled_in_hierarchy(const ecs::registry_t& reg, ecs::entity_t entity) { return !inactive(reg, entity); }

    void request(world_t& world, std::span<const ecs::entity_t> entities, u32_t type, bool enabled)
    {
        queue_t& q = world.registry.ctx().get<queue_t>();
        for (const ecs::entity_t entity : entities) { q.requests.push_back({entity, type, enabled}); }
    }

    void set_enabled_now(world_t& world, std::span<const ecs::entity_t> entities, bool enabled)
    {
        for (const ecs::entity_t entity : entities)
        {
            if (world.registry.valid(entity)) { set_flag(world.registry, entity, enabled); }
        }
        refresh(world);
    }

    void apply(world_t& world)
    {
        ecs::registry_t& reg = world.registry;
        queue_t* q = reg.ctx().find<queue_t>();
        if (!q || (q->requests.empty() && q->marked.empty())) { return; }

        std::optional<ops_table_t> ops;
        while (!q->requests.empty() || !q->marked.empty())
        {
            q->applying.swap(q->requests);
            for (const request_t& r : q->applying)
            {
                if (!reg.valid(r.entity)) { continue; }
                if (r.type == 0)
                {
                    set_flag(reg, r.entity, r.enabled);
                    continue;
                }
                if (!ops) { ops.emplace(world); }
                if (const reflection::component_ops_t* o = ops->find(r.type))
                {
                    o->set_enabled(reg, r.entity, r.enabled);
                }
                else
                {
                    TAU_LOG_WARN("ENTITY", "Component type {} is not reflected or always on: it can't be turned off",
                                 r.type);
                }
            }
            q->applying.clear();
            refresh_marked(world, *q, ops);
        }
    }

    void refresh(world_t& world)
    {
        queue_t* q = world.registry.ctx().find<queue_t>();
        if (!q || q->marked.empty()) { return; }
        std::optional<ops_table_t> ops;
        refresh_marked(world, *q, ops);
    }

    void mark(ecs::registry_t& reg, ecs::entity_t entity)
    {
        queue_t* q = reg.ctx().find<queue_t>();
        // nothing turned off: no link change can change a state
        if (q && !nothing_disabled(reg)) { q->marked.push_back(entity); }
    }

    void connect(ecs::registry_t& reg)
    {
        reg.ctx().emplace<queue_t>();
        reg.on_construct<disabled_t>().connect<&on_flag>();
        reg.on_destroy<disabled_t>().connect<&on_flag>();
        // made now: a hook must not make one while the registry walks its pools
        reg.storage<disabled_in_hierarchy_t>();
    }

    void clear(ecs::registry_t& reg)
    {
        if (queue_t* q = reg.ctx().find<queue_t>())
        {
            q->requests.clear();
            q->marked.clear();
        }
    }
} // namespace tau::enabled_system
