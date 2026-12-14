#include "transform.h"

#include "tau/components/transform.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/ecs_fwd.h"
#include "tau/log.h"
#include "tau/math.h"
#include "tau/profiling.h"
#include "tau/scene_internal.h"
#include "tau/systems/enabled.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace tau::transform_system
{
    namespace
    {
        constexpr u32 NO_ROW = ~0u;

        // per registry, a parent's row before its children's (holes allowed); the hot data
        struct table_t
        {
            std::vector<ecs::entity_t> entity;
            std::vector<u32> parent;
            std::vector<mat4> world;
            std::vector<mat4> local;
            std::vector<u8> dirty;
            std::vector<ecs::entity_t> changed;
            // lowest dirty row, NO_ROW: nothing to propagate
            u32 first_dirty = NO_ROW;

            // created or reparented since the last update, placed then
            std::vector<ecs::entity_t> pending;
            // rows of destroyed transforms
            u32 holes = 0;

            // rebuild scratch, kept for its capacity
            std::vector<ecs::entity_t> stack;
            std::vector<ecs::entity_t> next_entity;
            std::vector<u32> next_parent;
            std::vector<mat4> next_world;
            std::vector<mat4> next_local;
        };

        void mark_pending(ecs::registry_t& reg, ecs::entity_t entity)
        { reg.ctx().emplace<table_t>().pending.push_back(entity); }

        void append_row(table_t& table, ecs::entity_t entity, u32 parent, const mat4& world, const mat4& local)
        {
            table.entity.push_back(entity);
            table.parent.push_back(parent);
            table.world.push_back(world);
            table.local.push_back(local);
            table.dirty.push_back(0);
        }

        void clear_row(table_t& table, u32 row)
        {
            table.entity[row] = ecs::NULL_ENTITY;
            table.parent[row] = NO_ROW;
            table.holes++;
        }

        // a transform's links and update state, engine-private so transform_t stays a plain value
        struct node_t
        {
            // the slot's owner, null: free
            ecs::entity_t entity = ecs::NULL_ENTITY;
            ecs::entity_t parent = ecs::NULL_ENTITY;
            ecs::entity_t first_child = ecs::NULL_ENTITY;
            // appends in O(1)
            ecs::entity_t last_child = ecs::NULL_ENTITY;
            ecs::entity_t next_sibling = ecs::NULL_ENTITY;
            ecs::entity_t prev_sibling = ecs::NULL_ENTITY;

            // row in the transform table, none until the next update places it
            u32 row = NO_ROW;

            // what the local matrix was built from, to detect moves
            vec3 built_position;
            f32 built_rotation[4] = {};
            vec3 built_scale;

            bool is_dirty = true;
            bool has_shown = false;
            // in a destroy batch: its subtree goes with it, the hook only frees it
            bool doomed = false;
        };

        // per registry, nodes by entity index (not an entt pool: a range destroy never removes them before the
        // transform's on_destroy); top level transforms are linked siblings too
        struct hierarchy_t
        {
            std::vector<node_t> nodes;
            // per node, the version at the last link change at or below it; apart from the update's hot nodes
            std::vector<u32> subtree_versions;
            ecs::entity_t first_root = ecs::NULL_ENTITY;
            ecs::entity_t last_root = ecs::NULL_ENTITY;
            u32 version = 0;

            // destroy scratch, kept for its capacity
            std::vector<ecs::entity_t> batch;
#ifndef NDEBUG
            // entities whose children the hook moved up: gone by the next update means a plain reg.destroy
            std::vector<ecs::entity_t> lifted;
#endif
        };

        template <typename H>
        auto* find_node(H& h, ecs::entity_t entity)
        {
            const size_t index = entt::to_entity(entity);
            return entity != ecs::NULL_ENTITY && index < h.nodes.size() && h.nodes[index].entity == entity
                       ? &h.nodes[index]
                       : nullptr;
        }

        // an entity known to have a transform
        node_t& node(hierarchy_t& h, ecs::entity_t entity) { return h.nodes[entt::to_entity(entity)]; }

        const node_t* node_of(const ecs::registry_t& reg, ecs::entity_t entity)
        {
            const hierarchy_t* h = reg.ctx().find<hierarchy_t>();
            return h ? find_node(*h, entity) : nullptr;
        }

        template <typename T>
        bool same_bits(const T& a, const T& b)
        { return std::memcmp(&a, &b, sizeof(T)) == 0; }
    } // namespace

    struct internal_t
    {
        // a link change at entity: it and its ancestors take a new version
        static void touch(hierarchy_t& h, ecs::entity_t entity)
        {
            h.version++;
            for (ecs::entity_t e = entity; e != ecs::NULL_ENTITY; e = node(h, e).parent)
            {
                h.subtree_versions[entt::to_entity(e)] = h.version;
            }
        }

        static void unlink(hierarchy_t& h, ecs::entity_t entity, node_t& n)
        {
            ecs::entity_t& first = n.parent != ecs::NULL_ENTITY ? node(h, n.parent).first_child : h.first_root;
            ecs::entity_t& last = n.parent != ecs::NULL_ENTITY ? node(h, n.parent).last_child : h.last_root;
            if (first == entity) { first = n.next_sibling; }
            if (last == entity) { last = n.prev_sibling; }
            if (n.prev_sibling != ecs::NULL_ENTITY) { node(h, n.prev_sibling).next_sibling = n.next_sibling; }
            if (n.next_sibling != ecs::NULL_ENTITY) { node(h, n.next_sibling).prev_sibling = n.prev_sibling; }

            n.parent = ecs::NULL_ENTITY;
            n.next_sibling = ecs::NULL_ENTITY;
            n.prev_sibling = ecs::NULL_ENTITY;
        }

        // before `before` if it is a sibling, else last
        static void link(hierarchy_t& h, ecs::entity_t entity, node_t& n, ecs::entity_t parent, ecs::entity_t before)
        {
            n.parent = parent;
            ecs::entity_t& first = parent != ecs::NULL_ENTITY ? node(h, parent).first_child : h.first_root;
            ecs::entity_t& last = parent != ecs::NULL_ENTITY ? node(h, parent).last_child : h.last_root;

            node_t* b = before != entity ? find_node(h, before) : nullptr;
            if (b && b->parent == parent)
            {
                n.next_sibling = before;
                n.prev_sibling = b->prev_sibling;
                if (b->prev_sibling != ecs::NULL_ENTITY) { node(h, b->prev_sibling).next_sibling = entity; }
                else
                {
                    first = entity;
                }
                b->prev_sibling = entity;
                return;
            }

            n.prev_sibling = last;
            n.next_sibling = ecs::NULL_ENTITY;
            if (last != ecs::NULL_ENTITY) { node(h, last).next_sibling = entity; }
            else
            {
                first = entity;
            }
            last = entity;
        }

        static ecs::entity_t root_of(hierarchy_t& h, ecs::entity_t entity)
        {
            while (node(h, entity).parent != ecs::NULL_ENTITY) { entity = node(h, entity).parent; }
            return entity;
        }

        // a root's scene membership onto an entity that becomes a root
        static void copy_member(ecs::registry_t& reg, ecs::entity_t root, ecs::entity_t entity)
        {
            if (const scene_member_t* member = reg.try_get<scene_member_t>(root))
            {
                reg.emplace_or_replace<scene_member_t>(entity, *member);
            }
        }

        static void set_parent(ecs::registry_t& reg, ecs::entity_t child, ecs::entity_t parent, ecs::entity_t before)
        {
            hierarchy_t& h = reg.ctx().get<hierarchy_t>();
            node_t* n = find_node(h, child);
            if (!n || (parent != ecs::NULL_ENTITY && !find_node(h, parent)))
            {
                TAU_LOG_WARN("TRANSFORM", "set_parent needs a transform on both entities");
                return;
            }
            for (ecs::entity_t e = parent; e != ecs::NULL_ENTITY; e = node(h, e).parent)
            {
                if (e == child)
                {
                    TAU_LOG_WARN("TRANSFORM", "Can't parent an entity to itself or one of its children");
                    return;
                }
            }

            const ecs::entity_t old_root = n->parent != ecs::NULL_ENTITY ? root_of(h, n->parent) : ecs::NULL_ENTITY;
            touch(h, n->parent);
            unlink(h, child, *n);
            link(h, child, *n, parent, before);
            touch(h, child);

            // a child follows its root's scene, one that becomes a root keeps it
            if (parent != ecs::NULL_ENTITY) { reg.remove<scene_member_t>(child); }
            else if (old_root != ecs::NULL_ENTITY) { copy_member(reg, old_root, child); }

            mark_pending(reg, child);
            n->is_dirty = true;
            enabled_system::mark(reg, child);
        }

        static void on_construct(ecs::registry_t& reg, ecs::entity_t entity)
        {
            hierarchy_t& h = reg.ctx().get<hierarchy_t>();
            const size_t index = entt::to_entity(entity);
            if (index >= h.nodes.size())
            {
                h.nodes.resize(std::max(index + 1, h.nodes.size() * 3 / 2));
                h.subtree_versions.resize(h.nodes.size());
            }

            node_t& n = h.nodes[index];
            n = {};
            n.entity = entity;
            h.subtree_versions[index] = 0;
            n.has_shown = reg.all_of<shown_pose_t>(entity);

            link(h, entity, n, ecs::NULL_ENTITY, ecs::NULL_ENTITY);
            // a new root: the tree's version, not a subtree's
            touch(h, ecs::NULL_ENTITY);
            mark_pending(reg, entity);
        }

        // the children move up to its parent in its place, keeping their world pose
        static void lift_children(ecs::registry_t& reg, hierarchy_t& h, ecs::entity_t entity, node_t& n)
        {
            if (n.first_child == ecs::NULL_ENTITY) { return; }
            touch(h, entity);

            auto& transforms = reg.storage<transform_t>();
            const transform_t& t = transforms.get(entity);
            const mat4 local = trs(t.local_position, t.local_rotation, t.local_scale);

            for (ecs::entity_t child = n.first_child; child != ecs::NULL_ENTITY;)
            {
                node_t& c = node(h, child);
                const ecs::entity_t next = c.next_sibling;

                transform_t& ct = transforms.get(child);
                decompose(local * trs(ct.local_position, ct.local_rotation, ct.local_scale), ct.local_position,
                          ct.local_rotation, ct.local_scale);

                unlink(h, child, c);
                link(h, child, c, n.parent, entity);
                if (n.parent == ecs::NULL_ENTITY) { copy_member(reg, entity, child); }
                c.is_dirty = true;
                mark_pending(reg, child);
                enabled_system::mark(reg, child);
                child = next;
            }
        }

        static void free_node(ecs::registry_t& reg, node_t& n)
        {
            table_t* table = reg.ctx().find<table_t>();
            if (table && n.row < table->entity.size()) { clear_row(*table, n.row); }
            n = {};
        }

        // a batch's nodes were unlinked with their subtree root; else (a removal, a plain reg.destroy) the children
        // move up in its place
        static void on_destroy(ecs::registry_t& reg, ecs::entity_t entity)
        {
            hierarchy_t& h = reg.ctx().get<hierarchy_t>();
            node_t* n = find_node(h, entity);
            if (!n) { return; }
            if (n->doomed)
            {
                free_node(reg, *n);
                return;
            }

#ifndef NDEBUG
            if (n->first_child != ecs::NULL_ENTITY) { h.lifted.push_back(entity); }
#endif
            lift_children(reg, h, entity, *n);
            // a removed transform leaves a root without one: its root's scene, applied later (this may be its destroy)
            if (n->parent != ecs::NULL_ENTITY)
            {
                if (const scene_member_t* member = reg.try_get<scene_member_t>(root_of(h, n->parent)))
                {
                    scene::detail::defer_member(reg, entity, member->scene);
                }
            }
            touch(h, n->parent);
            unlink(h, entity, *n);
            free_node(reg, *n);
            // a removed transform: no parent to be off under any more
            enabled_system::mark(reg, entity);
        }

        static void destroy(ecs::registry_t& reg, std::span<const ecs::entity_t> roots)
        {
            hierarchy_t& h = reg.ctx().get<hierarchy_t>();
            std::vector<ecs::entity_t>& batch = h.batch;
            batch.clear();

            bool flat_roots = false;
            for (const ecs::entity_t root : roots)
            {
                if (!reg.valid(root)) { continue; }
                node_t* n = find_node(h, root);
                if (!n)
                {
                    batch.push_back(root);
                    flat_roots = true;
                    continue;
                }
                // in an earlier root's subtree, or a repeat
                if (n->doomed) { continue; }

                touch(h, n->parent);
                unlink(h, root, *n);

                // a root met later inside this subtree is skipped; one met earlier was unlinked from it
                const size_t first = batch.size();
                n->doomed = true;
                batch.push_back(root);
                for (size_t i = first; i < batch.size(); i++)
                {
                    for (ecs::entity_t c = node(h, batch[i]).first_child; c != ecs::NULL_ENTITY;
                         c = node(h, c).next_sibling)
                    {
                        node(h, c).doomed = true;
                        batch.push_back(c);
                    }
                }
            }
            if (batch.empty()) { return; }

            // transform-less repeats; the range destroy needs each entity once
            if (flat_roots)
            {
                std::sort(batch.begin(), batch.end());
                batch.erase(std::unique(batch.begin(), batch.end()), batch.end());
            }
            reg.destroy(batch.begin(), batch.end());
            batch.clear();
        }

        static void destroy_all(ecs::registry_t& reg)
        {
            hierarchy_t& h = reg.ctx().emplace<hierarchy_t>();
            h.nodes.clear();
            h.subtree_versions.clear();
            h.first_root = ecs::NULL_ENTITY;
            h.last_root = ecs::NULL_ENTITY;
            h.version++;
#ifndef NDEBUG
            h.lifted.clear();
#endif

            table_t& table = reg.ctx().emplace<table_t>();
            table.entity.clear();
            table.parent.clear();
            table.world.clear();
            table.local.clear();
            table.dirty.clear();
            table.changed.clear();
            table.pending.clear();
            table.first_dirty = NO_ROW;
            table.holes = 0;

            // the hook finds no nodes
            reg.clear();
        }

#ifndef NDEBUG
        // after a plain reg.destroy the children survive at the top: almost never what a game meant
        static void check_lifted(const ecs::registry_t& reg, hierarchy_t& h)
        {
            for (const ecs::entity_t entity : h.lifted)
            {
                if (reg.valid(entity)) { continue; }
                TAU_LOG_WARN("TRANSFORM",
                             "Entity {} went with a plain registry destroy: its children moved up. "
                             "entity_ref_t::destroy takes them along, .keep_children moves them up on purpose",
                             entt::to_integral(entity));
            }
            h.lifted.clear();
        }
#endif

        static void on_shown_construct(ecs::registry_t& reg, ecs::entity_t entity)
        {
            if (node_t* n = find_node(reg.ctx().get<hierarchy_t>(), entity)) { n->has_shown = true; }
        }

        static void on_shown_destroy(ecs::registry_t& reg, ecs::entity_t entity)
        {
            if (node_t* n = find_node(reg.ctx().get<hierarchy_t>(), entity)) { n->has_shown = false; }
        }

#ifndef NDEBUG
        // the sibling chain against first / last and the back links
        static void check_children(hierarchy_t& h, ecs::entity_t entity, const node_t& n)
        {
            ecs::entity_t prev = ecs::NULL_ENTITY;
            for (ecs::entity_t child = n.first_child; child != ecs::NULL_ENTITY; child = node(h, child).next_sibling)
            {
                const node_t& c = node(h, child);
                if (c.parent != entity || c.prev_sibling != prev) { TAU_LOG_ERROR("TRANSFORM", "Child links broken"); }
                prev = child;
            }
            if (prev != n.last_child) { TAU_LOG_ERROR("TRANSFORM", "last_child out of date"); }
        }
#endif

        // new hierarchy order; rows that existed keep their matrices, new ones are built in the compare pass
        static void rebuild_order(ecs::registry_t& reg, hierarchy_t& h, table_t& table)
        {
            ZoneScoped;

            const size_t count = reg.storage<transform_t>().size();

            table.next_entity.clear();
            table.next_parent.clear();
            table.next_world.clear();
            table.next_local.clear();

            // headroom for the rows appended until the next re-sort, so churn does not reallocate
            const size_t capacity = count + count / 4 + 64;
            table.next_entity.reserve(capacity);
            table.next_parent.reserve(capacity);
            table.next_world.reserve(capacity);
            table.next_local.reserve(capacity);
            table.dirty.reserve(capacity);

            for (ecs::entity_t root = h.first_root; root != ecs::NULL_ENTITY; root = node(h, root).next_sibling)
            {
                table.stack.clear();
                table.stack.push_back(root);

                // preorder, siblings in order
                while (!table.stack.empty())
                {
                    const ecs::entity_t entity = table.stack.back();
                    table.stack.pop_back();

                    node_t& n = node(h, entity);
                    const u32 row = static_cast<u32>(table.next_entity.size());
                    const u32 old_row = n.row;

                    table.next_entity.push_back(entity);
                    table.next_parent.push_back(n.parent != ecs::NULL_ENTITY ? node(h, n.parent).row : NO_ROW);
                    if (old_row != NO_ROW)
                    {
                        table.next_world.push_back(table.world[old_row]);
                        table.next_local.push_back(table.local[old_row]);
                    }
                    else
                    {
                        table.next_world.emplace_back();
                        table.next_local.emplace_back();
                        n.is_dirty = true;
                    }
                    n.row = row;

#ifndef NDEBUG
                    check_children(h, entity, n);
#endif
                    for (ecs::entity_t child = n.last_child; child != ecs::NULL_ENTITY;
                         child = node(h, child).prev_sibling)
                    {
                        table.stack.push_back(child);
                    }
                }
            }

            if (table.next_entity.size() != count)
            {
                TAU_LOG_WARN("TRANSFORM", "{} transforms, {} reachable from the roots", count,
                             table.next_entity.size());
                for (node_t& n : h.nodes)
                {
                    if (n.entity != ecs::NULL_ENTITY &&
                        (n.row >= table.next_entity.size() || table.next_entity[n.row] != n.entity))
                    {
                        n.row = NO_ROW;
                    }
                }
            }

            table.entity.swap(table.next_entity);
            table.parent.swap(table.next_parent);
            table.world.swap(table.next_world);
            table.local.swap(table.next_local);
            table.dirty.assign(table.entity.size(), 0);
            table.first_dirty = NO_ROW;
            table.pending.clear();
            table.holes = 0;
        }

        // the entity and everything below it to the end, the old rows become holes
        static void relocate(hierarchy_t& h, table_t& table, ecs::entity_t root)
        {
            table.stack.clear();
            table.stack.push_back(root);
            while (!table.stack.empty())
            {
                const ecs::entity_t entity = table.stack.back();
                table.stack.pop_back();

                node_t& n = node(h, entity);
                const u32 parent = n.parent != ecs::NULL_ENTITY ? node(h, n.parent).row : NO_ROW;
                const u32 old_row = n.row;
                if (old_row != NO_ROW)
                {
                    const mat4 world = table.world[old_row];
                    const mat4 local = table.local[old_row];
                    clear_row(table, old_row);
                    append_row(table, entity, parent, world, local);
                }
                else
                {
                    append_row(table, entity, parent, mat4{}, mat4{});
                    n.is_dirty = true;
                }
                n.row = static_cast<u32>(table.entity.size() - 1);

                for (ecs::entity_t child = n.first_child; child != ecs::NULL_ENTITY;
                     child = node(h, child).next_sibling)
                {
                    table.stack.push_back(child);
                }
            }
        }

        static void reserve(table_t& table, size_t capacity)
        {
            table.entity.reserve(capacity);
            table.parent.reserve(capacity);
            table.world.reserve(capacity);
            table.local.reserve(capacity);
            table.dirty.reserve(capacity);
        }

        // holes squeezed out in place, the order kept; linear over the table
        static void compact(hierarchy_t& h, table_t& table)
        {
            ZoneScoped;

            const u32 rows = static_cast<u32>(table.entity.size());
            table.next_parent.resize(rows);
            u32* remap = table.next_parent.data();

            u32 kept = 0;
            for (u32 row = 0; row < rows; row++)
            {
                const ecs::entity_t entity = table.entity[row];
                if (entity == ecs::NULL_ENTITY)
                {
                    remap[row] = NO_ROW;
                    continue;
                }
                remap[row] = kept;
                const u32 parent = table.parent[row];
                table.entity[kept] = entity;
                table.parent[kept] = parent == NO_ROW ? NO_ROW : remap[parent];
                table.world[kept] = table.world[row];
                table.local[kept] = table.local[row];
                node(h, entity).row = kept;
                kept++;
            }
            table.entity.resize(kept);
            table.parent.resize(kept);
            table.world.resize(kept);
            table.local.resize(kept);
            table.dirty.resize(kept);
            table.holes = 0;
        }

        // keeps a parent's row before its children's
        static void place(hierarchy_t& h, table_t& table, ecs::entity_t entity)
        {
            node_t& n = node(h, entity);

            if (n.parent != ecs::NULL_ENTITY && node(h, n.parent).row == NO_ROW)
            {
                // a new parent takes its whole subtree along, this one included
                place(h, table, n.parent);
                return;
            }

            const u32 parent = n.parent != ecs::NULL_ENTITY ? node(h, n.parent).row : NO_ROW;
            if (n.row != NO_ROW && (parent == NO_ROW || parent < n.row))
            {
                table.parent[n.row] = parent;
                return;
            }
            relocate(h, table, entity);
        }

        static void place_pending(hierarchy_t& h, table_t& table)
        {
            ZoneScoped;

            for (const ecs::entity_t entity : table.pending)
            {
                if (find_node(h, entity)) { place(h, table, entity); }
            }
            table.pending.clear();
        }

        // locals (or the shown pose) against what the local matrix was built from, in storage order
        static void compare(ecs::registry_t& reg, hierarchy_t& h, table_t& table)
        {
            ZoneScoped;

            auto& shown = reg.storage<shown_pose_t>();

            for (auto [entity, transform] : reg.storage<transform_t>().each())
            {
                node_t* n = find_node(h, entity);
                if (!n || n->row == NO_ROW) { continue; }

                const shown_pose_t* pose = n->has_shown ? &shown.get(entity) : nullptr;
                const vec3& position = pose ? pose->position : transform.local_position;
                const quat& rotation = pose ? pose->rotation : transform.local_rotation;
                const vec3& scale = transform.local_scale;

                if (!n->is_dirty && same_bits(position, n->built_position) &&
                    std::memcmp(&rotation, n->built_rotation, sizeof(quat)) == 0 && same_bits(scale, n->built_scale))
                {
                    continue;
                }

                n->built_position = position;
                std::memcpy(n->built_rotation, &rotation, sizeof(quat));
                n->built_scale = scale;
                n->is_dirty = false;
                table.local[n->row] = trs(position, rotation, scale);
                table.dirty[n->row] = 1;
                table.first_dirty = std::min(table.first_dirty, n->row);
            }
        }

        // a row is rebuilt when it or its parent changed, in hierarchy order
        static void propagate(table_t& table, bool again)
        {
            ZoneScoped;

            if (!again) { table.changed.clear(); }
            if (table.first_dirty == NO_ROW) { return; }

            const u32 count = static_cast<u32>(table.entity.size());
            for (u32 row = table.first_dirty; row < count; row++)
            {
                const u32 parent = table.parent[row];
                if (!table.dirty[row] && (parent == NO_ROW || !table.dirty[parent])) { continue; }

                table.dirty[row] = 1;
                table.world[row] = parent == NO_ROW ? table.local[row] : table.world[parent] * table.local[row];
                table.changed.push_back(table.entity[row]);
            }

            std::fill(table.dirty.begin() + table.first_dirty, table.dirty.end(), u8{0});
            table.first_dirty = NO_ROW;
        }

        static void update(ecs::registry_t& reg, bool again)
        {
            ZoneScoped;

            hierarchy_t& h = reg.ctx().emplace<hierarchy_t>();
            table_t& table = reg.ctx().emplace<table_t>();
#ifndef NDEBUG
            if (!again && !h.lifted.empty()) { check_lifted(reg, h); }
#endif
            const size_t rows = table.entity.size();
            // bulk changes (loads): a full re-sort for locality; else compact the holes, place the rest
            if (table.pending.size() * 4 > rows) { rebuild_order(reg, h, table); }
            else
            {
                // compacting is linear and keeps the order; a table without many holes grows instead
                const bool full = rows + table.pending.size() > table.entity.capacity();
                if (table.holes * 4 > rows || (full && table.holes * 8 >= rows)) { compact(h, table); }
                else if (full) { reserve(table, rows + rows / 2 + 64); }
                if (!table.pending.empty()) { place_pending(h, table); }
            }

            compare(reg, h, table);
            propagate(table, again);
        }

        // the locals up the parent chain, now
        static mat4 compose(const ecs::registry_t& reg, ecs::entity_t entity)
        {
            const hierarchy_t* h = reg.ctx().find<hierarchy_t>();
            mat4 world;
            for (ecs::entity_t e = entity; e != ecs::NULL_ENTITY;)
            {
                const transform_t* t = reg.try_get<transform_t>(e);
                if (!t) { break; }
                world = trs(t->local_position, t->local_rotation, t->local_scale) * world;
                const node_t* n = h ? find_node(*h, e) : nullptr;
                e = n ? n->parent : ecs::NULL_ENTITY;
            }
            return world;
        }

        static mat4 shown(const ecs::registry_t& reg, ecs::entity_t entity)
        {
            const node_t* n = node_of(reg, entity);
            const table_t* table = reg.ctx().find<table_t>();
            if (n && table && n->row < table->world.size()) { return table->world[n->row]; }
            return compose(reg, entity);
        }

        // the parent's true world matrix, null without a parent
        static bool parent_world(const ecs::registry_t& reg, ecs::entity_t entity, mat4& out)
        {
            const node_t* n = node_of(reg, entity);
            if (!n || n->parent == ecs::NULL_ENTITY) { return false; }
            out = compose(reg, n->parent);
            return true;
        }
    };

    mat4 world_matrix(const ecs::registry_t& reg, ecs::entity_t entity) { return internal_t::compose(reg, entity); }

    // a root's locals are its world pose
    vec3 world_position(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const transform_t* t = reg.try_get<transform_t>(entity);
        if (t && parent(reg, entity) == ecs::NULL_ENTITY) { return t->local_position; }
        return translation_of(world_matrix(reg, entity));
    }

    quat world_rotation(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const transform_t* t = reg.try_get<transform_t>(entity);
        if (t && parent(reg, entity) == ecs::NULL_ENTITY) { return t->local_rotation; }
        return rotation_of(world_matrix(reg, entity));
    }

    vec3 world_scale(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const transform_t* t = reg.try_get<transform_t>(entity);
        if (t && parent(reg, entity) == ecs::NULL_ENTITY) { return t->local_scale; }
        return scale_of(world_matrix(reg, entity));
    }

    mat4 shown_world_matrix(const ecs::registry_t& reg, ecs::entity_t entity) { return internal_t::shown(reg, entity); }

    vec3 shown_world_position(const ecs::registry_t& reg, ecs::entity_t entity)
    { return translation_of(shown_world_matrix(reg, entity)); }

    quat shown_world_rotation(const ecs::registry_t& reg, ecs::entity_t entity)
    { return rotation_of(shown_world_matrix(reg, entity)); }

    vec3 shown_world_scale(const ecs::registry_t& reg, ecs::entity_t entity)
    { return scale_of(shown_world_matrix(reg, entity)); }

    void set_world_position(ecs::registry_t& reg, ecs::entity_t entity, vec3 position)
    {
        transform_t& t = reg.get<transform_t>(entity);
        mat4 up;
        t.local_position =
            internal_t::parent_world(reg, entity, up) ? transform_point(inverse(up), position) : position;
    }

    void set_world_rotation(ecs::registry_t& reg, ecs::entity_t entity, quat rotation)
    {
        transform_t& t = reg.get<transform_t>(entity);
        mat4 up;
        t.local_rotation =
            normalize(internal_t::parent_world(reg, entity, up) ? inverse(rotation_of(up)) * rotation : rotation);
    }

    void set_world_pose(ecs::registry_t& reg, ecs::entity_t entity, vec3 position, quat rotation)
    {
        transform_t& t = reg.get<transform_t>(entity);
        mat4 up;
        if (!internal_t::parent_world(reg, entity, up))
        {
            t.local_position = position;
            t.local_rotation = normalize(rotation);
            return;
        }
        t.local_position = transform_point(inverse(up), position);
        t.local_rotation = normalize(inverse(rotation_of(up)) * rotation);
    }

    void set_parent(ecs::registry_t& reg, ecs::entity_t child, ecs::entity_t parent, ecs::entity_t before)
    { internal_t::set_parent(reg, child, parent, before); }

    void set_parent_keep_world(ecs::registry_t& reg, ecs::entity_t child, ecs::entity_t new_parent,
                               ecs::entity_t before)
    {
        const mat4 world = world_matrix(reg, child);
        const vec3 scale = scale_of(world);

        internal_t::set_parent(reg, child, new_parent, before);
        if (parent(reg, child) != new_parent) { return; }

        set_world_pose(reg, child, translation_of(world), rotation_of(world));

        // per axis, exact under a uniformly scaled parent
        const vec3 parent_scale =
            new_parent != ecs::NULL_ENTITY ? world_scale(reg, new_parent) : vec3{1.0f, 1.0f, 1.0f};
        auto ratio = [](f32 a, f32 b) { return std::fabs(b) > 1e-6f ? a / b : a; };
        reg.get<transform_t>(child).local_scale = {ratio(scale.x, parent_scale.x), ratio(scale.y, parent_scale.y),
                                                   ratio(scale.z, parent_scale.z)};
    }

    std::span<const ecs::entity_t> changed(const ecs::registry_t& reg)
    {
        const table_t* table = reg.ctx().find<table_t>();
        return table ? std::span<const ecs::entity_t>(table->changed) : std::span<const ecs::entity_t>();
    }

    u32 subtree_version(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const hierarchy_t* h = reg.ctx().find<hierarchy_t>();
        return h && find_node(*h, entity) ? h->subtree_versions[entt::to_entity(entity)] : 0;
    }

    u32 version(const ecs::registry_t& reg)
    {
        const hierarchy_t* h = reg.ctx().find<hierarchy_t>();
        return h ? h->version : 0;
    }

    ecs::entity_t first_root(const ecs::registry_t& reg)
    {
        const hierarchy_t* h = reg.ctx().find<hierarchy_t>();
        return h ? h->first_root : ecs::NULL_ENTITY;
    }

    links_view_t links_view(const ecs::registry_t& reg) { return {reg.ctx().find<hierarchy_t>()}; }

    links_t links(const links_view_t& view, ecs::entity_t entity)
    {
        const node_t* n =
            view.hierarchy ? find_node(*static_cast<const hierarchy_t*>(view.hierarchy), entity) : nullptr;
        return n ? links_t{n->parent, n->first_child, n->next_sibling} : links_t{};
    }

    ecs::entity_t parent(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const node_t* n = node_of(reg, entity);
        return n ? n->parent : ecs::NULL_ENTITY;
    }

    ecs::entity_t first_child(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const node_t* n = node_of(reg, entity);
        return n ? n->first_child : ecs::NULL_ENTITY;
    }

    ecs::entity_t next_sibling(const ecs::registry_t& reg, ecs::entity_t entity)
    {
        const node_t* n = node_of(reg, entity);
        return n ? n->next_sibling : ecs::NULL_ENTITY;
    }

    void destroy(ecs::registry_t& reg, std::span<const ecs::entity_t> roots) { internal_t::destroy(reg, roots); }

    void lift_children(ecs::registry_t& reg, ecs::entity_t entity)
    {
        hierarchy_t& h = reg.ctx().get<hierarchy_t>();
        if (node_t* n = find_node(h, entity)) { internal_t::lift_children(reg, h, entity, *n); }
    }

    void destroy_all(ecs::registry_t& reg) { internal_t::destroy_all(reg); }

    void connect(ecs::registry_t& reg)
    {
        reg.ctx().emplace<hierarchy_t>();
        reg.ctx().emplace<table_t>();
        reg.on_construct<transform_t>().connect<&internal_t::on_construct>();
        reg.on_destroy<transform_t>().connect<&internal_t::on_destroy>();
        reg.on_construct<shown_pose_t>().connect<&internal_t::on_shown_construct>();
        reg.on_destroy<shown_pose_t>().connect<&internal_t::on_shown_destroy>();
    }

    void update(ecs::registry_t& reg, bool again) { internal_t::update(reg, again); }
} // namespace tau::transform_system
