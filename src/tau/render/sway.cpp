#include "sway.h"

#include "tau/components/renderer.h"
#include "tau/components/transform.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/frame.h"
#include "tau/render/geometry.h"
#include "tau/render/materials.h"
#include "tau/render/scene.h"
#include "tau/render/stats.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/force_field.h"
#include "tau/systems/transform.h"
#include "tau/time.h"
#include "tau/world.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>

namespace tau::renderer::sway
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/sway.slang";
        constexpr u32 INITIAL_PLANTS = 64;
        constexpr u32 GROUP = 64;
        constexpr f32 RADIANS = 3.14159265f / 180.0f;
        // the wind sway_t's fields are given for
        constexpr f32 GIVEN_AT = 5.0f;
        // of a swing: a plant counts as at rest once this is left
        constexpr f32 AT_REST = 0.01f;
        // frames the shadows still catch up in once the world stands still
        constexpr u32 CATCH_UP = 4;
        // of the distance: a plant that swings goes on a little further out
        constexpr f32 KEEP = 1.1f;

        struct stats_t
        {
            u32 plants = 0;
            u32 swinging = 0;
        };

        pipelines::pipeline_h g_pipeline;
        pipelines::pipeline_h g_rays_pipeline;
        stats_t g_stats;
        u32 g_starts = 0;

        struct step_t
        { gpu::SwayParams params; };

        void record_rays(const graph::record_ctx_t& rc, const void* data)
        {
            const gpu::SwayRayParams& params = *static_cast<const gpu::SwayRayParams*>(data);
            if (!pipelines::bind(rc, g_rays_pipeline, frame::view_globals_offset(0))) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&params, sizeof(params)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (params.count + GROUP - 1) / GROUP, 1, 1);
            // the TLAS build and the hits
            graph::memory_barrier(rc.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
        }

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const step_t& step = *static_cast<const step_t*>(data);
            if (!pipelines::bind(rc, g_pipeline, frame::view_globals_offset(0))) { return; }
            // last frame's vertex fetches are through; this frame's wait
            graph::memory_barrier(rc.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
            pipelines::push(rc.cmd, {upload_frame_data(&step.params, sizeof(step.params)), 0, 0, 0});
            vkCmdDispatch(rc.cmd, (step.params.count + GROUP - 1) / GROUP, 1, 1);
            graph::memory_barrier(rc.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
        }

        // something moves it: air where sway.slang feels it, a body, its own way
        bool in_motion(std::span<const gpu::ForceField> fields, const gpu::Instance& inst, const plant_t& plant)
        {
            if ((inst.flags & TAU_INSTANCE_MOVING) != 0) { return true; }
            const mat4 m = from_mat3x4(inst.world);
            const vec3 root = transform_point(m, plant.root);
            const vec3 stem = transform_dir(m, plant.top);
            return force_field_system::stirs(fields, root + stem * TAU_SWAY_FEELS_AT) ||
                   force_field_system::presses(fields, root, length(stem) * plant.reach);
        }

        bool has_volume(const mat4& m)
        {
            const vec3 s = scale_of(m);
            return std::min({s.x, s.y, s.z}) > 1e-6f;
        }

        // the most sway.slang lets one lean
        f32 lean_limit(f32 bend)
        {
            return std::min(TAU_SWAY_MAX_LEAN,
                            1.3f * TAU_SWAY_MAX_LEAN * (1.0f - std::exp(-bend * TAU_SWAY_STORM / TAU_SWAY_MAX_LEAN)));
        }

        u32 find(const plants_t& p, ecs::entity_t e)
        {
            const u32 k = static_cast<u32>(entt::to_entity(e));
            const u32 i = k < p.index.size() ? p.index[k] : table::NO_SLOT;
            return i < p.plants.size() && p.plants[i].entity == e ? i : table::NO_SLOT;
        }

        void add(plants_t& p, ecs::entity_t e)
        {
            const u32 k = static_cast<u32>(entt::to_entity(e));
            if (k >= p.index.size()) { p.index.resize(k + 1 + k / 2, table::NO_SLOT); }
            p.index[k] = static_cast<u32>(p.plants.size());
            plant_t plant;
            plant.entity = e;
            plant.row = table::alloc(p.table, 1);
            p.plants.push_back(std::move(plant));
        }

        // an instance no longer under it
        void unname(const table::locked_t<table::table_t>& rows, u32 slot, u32 row)
        {
            if (slot >= rows.slots()) { return; }
            gpu::Instance* inst = rows.row<gpu::Instance>(0, slot);
            if ((inst->flags & TAU_INSTANCE_SWAYS) == 0 || inst->deform != row) { return; }
            inst->flags &= ~TAU_INSTANCE_SWAYS;
            inst->deform = 0;
            rows.mark_dirty(slot);
        }

        void release_row(plants_t& p, u32 row)
        {
            gpu::SwayPlant gone = {};
            gone.instance = TAU_INSTANCE_NONE;
            table::write(p.table, 0, row, &gone);
            table::release(p.table, row, 1);
        }

        void set_twin(plants_t& p, u32 slot, u32 twin)
        {
            if (slot >= p.twin_of.size()) { p.twin_of.resize(slot + 1 + slot / 2, table::NO_SLOT); }
            p.twin_of[slot] = twin;
        }

        void drop_twins(render_scene_t& s, plant_t& plant, bool at_once)
        {
            for (size_t k = 0; k < plant.twins.size(); k++)
            {
                set_twin(s.sways, plant.slots[k], table::NO_SLOT);
                scene::drop_ray_twin(s, plant.twins[k], at_once);
                s.sways.twins_changed = true;
            }
            plant.twins.clear();
        }

        // a row for rays beside each instance, written anew
        void sync_twins(render_scene_t& s, plant_t& plant)
        {
            plants_t& p = s.sways;
            if (!ctx.caps.ray_query) { return; }
            while (plant.twins.size() > plant.slots.size())
            {
                scene::drop_ray_twin(s, plant.twins.back(), false);
                plant.twins.pop_back();
            }
            while (plant.twins.size() < plant.slots.size()) { plant.twins.push_back(table::alloc(s.instances, 1)); }
            const auto rows = table::lock(s.instances);
            for (size_t k = 0; k < plant.slots.size(); k++)
            {
                scene::write_ray_twin(s, rows, plant.slots[k], plant.twins[k]);
                set_twin(p, plant.slots[k], plant.twins[k]);
            }
            p.twins_changed = true;
        }

        void remove(render_scene_t& s, const table::locked_t<table::table_t>& rows, u32 i)
        {
            plants_t& p = s.sways;
            plant_t& plant = p.plants[i];
            for (const u32 slot : plant.slots) { unname(rows, slot, plant.row); }
            release_row(p, plant.row);
            p.index[static_cast<u32>(entt::to_entity(plant.entity))] = table::NO_SLOT;
            const u32 last = static_cast<u32>(p.plants.size()) - 1;
            if (i != last)
            {
                plant = std::move(p.plants[last]);
                p.index[static_cast<u32>(entt::to_entity(plant.entity))] = i;
            }
            p.plants.pop_back();
        }

        // the renderers at and under it name its row, their boxes give its stem
        void link(render_scene_t& s, const ecs::registry_t& reg, const table::locked_t<table::table_t>& rows,
                  plant_t& plant, std::vector<ecs::entity_t>& stack, std::vector<u32>& slots)
        {
            plants_t& p = s.sways;
            const mat4 world = transform_system::shown_world_matrix(reg, plant.entity);
            plant.flat = !has_volume(world);
            const mat4 to_plant = plant.flat ? mat4{} : inverse(world);
            const geometry::parts_lock_t parts = geometry::lock_parts();
            const materials::rows_lock_t materials = materials::lock_rows();
            vec3 lo = {1e30f, 1e30f, 1e30f};
            vec3 hi = {-1e30f, -1e30f, -1e30f};
            slots.clear();
            stack.clear();
            if (!plant.flat) { stack.push_back(plant.entity); }
            // the first instance its row can hang on
            u32 stem = table::NO_SLOT;
            while (!stack.empty())
            {
                const ecs::entity_t e = stack.back();
                stack.pop_back();
                for (ecs::entity_t c = transform_system::first_child(reg, e); c != ecs::NULL_ENTITY;
                     c = transform_system::next_sibling(reg, c))
                {
                    if (!reg.all_of<sway_t>(c)) { stack.push_back(c); }
                }
                const u32 k = static_cast<u32>(entt::to_entity(e));
                const u32 i = k < s.renderer_index.size() ? s.renderer_index[k] : table::NO_SLOT;
                if (i >= s.renderers.size() || s.renderer_entities[i] != e) { continue; }
                const render_scene_t::renderer_t& r = s.renderers[i];
                for (u32 n = 0; n < r.count; n++)
                {
                    const gpu::Instance* inst = rows.row<gpu::Instance>(0, r.first + n);
                    const geometry::part_cull_t part = parts.cull(inst->part);
                    // skinned; only the glass passes draw it, at rest
                    const u32 domain = materials.flags(inst->material) & TAU_MATERIAL_DOMAIN_MASK;
                    if ((inst->flags & TAU_INSTANCE_DEFORMED) != 0 || part.meshlets == 0 ||
                        domain == TAU_MATERIAL_DOMAIN_TRANSPARENT || domain == TAU_MATERIAL_DOMAIN_DECAL)
                    {
                        continue;
                    }
                    const mat4 m = to_plant * from_mat3x4(inst->world);
                    for (u32 c = 0; c < 8; c++)
                    {
                        const vec3 at = transform_point(m, {(c & 1) != 0 ? part.aabb_max.x : part.aabb_min.x,
                                                            (c & 2) != 0 ? part.aabb_max.y : part.aabb_min.y,
                                                            (c & 4) != 0 ? part.aabb_max.z : part.aabb_min.z});
                        for (i32 a = 0; a < 3; a++)
                        {
                            lo[a] = std::min(lo[a], at[a]);
                            hi[a] = std::max(hi[a], at[a]);
                        }
                    }
                    slots.push_back(r.first + n);
                    if (stem == table::NO_SLOT && has_volume(from_mat3x4(inst->world))) { stem = slots.back(); }
                }
            }
            if (stem == table::NO_SLOT)
            {
                plant.flat = !slots.empty() || plant.flat;
                slots.clear();
            }
            else
            {
                std::swap(*std::ranges::find(slots, stem), slots.front());
            }

            for (const u32 slot : plant.slots)
            {
                set_twin(p, slot, table::NO_SLOT);
                if (std::ranges::find(slots, slot) != slots.end()) { continue; }
                unname(rows, slot, plant.row);
                // rays see the instance itself again
                if (slot < rows.slots()) { rows.mark_dirty(slot); }
            }
            for (const u32 slot : slots)
            {
                gpu::Instance* inst = rows.row<gpu::Instance>(0, slot);
                inst->flags |= TAU_INSTANCE_SWAYS;
                inst->deform = plant.row;
                rows.mark_dirty(slot);
            }
            plant.slots.assign(slots.begin(), slots.end());

            gpu::SwayPlant row = {};
            row.instance = TAU_INSTANCE_NONE;
            if (p.margins.size() <= plant.row) { p.margins.resize(plant.row + 1 + plant.row / 2); }
            p.margins[plant.row] = {};
            if (!slots.empty())
            {
                const vec3 scale = scale_of(world);
                f32 top = std::abs(lo.y) > std::abs(hi.y) ? lo.y : hi.y;
                if (std::abs(top) < 1e-4f) { top = 1e-4f; }
                const f32 height = std::max(std::abs(top) * scale.y, 1e-6f);
                const f32 wide = std::max(std::max(std::abs(lo.x), std::abs(hi.x)) * scale.x,
                                          std::max(std::abs(lo.z), std::abs(hi.z)) * scale.z) /
                                 height;
                row.instance = slots.front();
                const mat4 m = inverse(from_mat3x4(rows.row<gpu::Instance>(0, row.instance)->world)) * world;
                row.root = translation_of(m);
                row.top = transform_dir(m, {0.0f, top, 0.0f});
                row.reach = std::max(wide, 1.0f);
                plant.root = row.root;
                plant.top = row.top;
                plant.reach = row.reach;
                row.bend = std::max(plant.as.bend, 0.0f) * RADIANS / GIVEN_AT;
                row.frequency = std::max(plant.as.frequency, 0.0f);
                row.flutter = std::max(plant.as.flutter, 0.0f) / GIVEN_AT;
                const f32 swings = row.frequency > 0.0f ? row.frequency : TAU_SWAY_SWINGS / std::sqrt(height);
                plant.settles = -std::log(AT_REST) /
                                (TAU_SWAY_DAMPING * 2.0f * std::numbers::pi_v<f32> * TAU_SWAY_LEAST_SWINGS * swings);
                // a chord of the arc, and what stands off the stem turned along
                const f32 lean = lean_limit(row.bend);
                p.margins[plant.row] = {lean * (0.5f + wide), 2.0f * row.flutter * TAU_SWAY_MOST_AIR};
            }
            gpu::SwayPlant before;
            table::read(p.table, 0, plant.row, &before);
            // new, or it had nothing to bend: at rest in the air of now
            row.start = before.start != 0 && before.instance != TAU_INSTANCE_NONE ? before.start : ++g_starts;
            table::write(p.table, 0, plant.row, &row);
            plant.relink = false;
        }

        void retire(VkBuffer& buffer, VmaAllocation& allocation)
        {
            if (buffer != VK_NULL_HANDLE) { deletion::retire(deletion::buffer(buffer, allocation)); }
            buffer = VK_NULL_HANDLE;
            allocation = VK_NULL_HANDLE;
        }

        // room for every row; the next step reads the old buffer
        bool make_room(plants_t& p)
        {
            if (p.table.slots <= p.capacity) { return true; }
            const u32 capacity = std::max(p.table.slots + p.table.slots / 2, INITIAL_PLANTS);
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = VkDeviceSize(capacity) * sizeof(gpu::Sway),
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            };
            const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
            if (device::create_buffer(info, alloc, {device::memory_category::SCENE_TABLES, "sways"}, buffer,
                                      allocation) != VK_SUCCESS)
            {
                if (!std::exchange(p.out_of_memory, true))
                {
                    TAU_LOG_ERROR("RENDERER", "Out of device memory for {} swaying plants: they stand still", capacity);
                }
                return false;
            }
            device::name(buffer, VK_OBJECT_TYPE_BUFFER, "Sways");
            if (p.old == VK_NULL_HANDLE)
            {
                p.old = p.buffer;
                p.old_allocation = p.allocation;
            }
            else
            {
                // grown again before a step wrote it
                retire(p.buffer, p.allocation);
            }
            p.buffer = buffer;
            p.allocation = allocation;
            p.address = get_buffer_address(buffer);
            p.capacity = capacity;
            p.out_of_memory = false;
            return true;
        }
    } // namespace

    void init()
    {
        g_pipeline = pipelines::find(SHADER_PATH, "cs_sway");
        g_rays_pipeline = pipelines::find(SHADER_PATH, "cs_sway_rays");
    }

    void shutdown()
    {
        g_pipeline = {};
        g_rays_pipeline = {};
        g_stats = {};
    }

    void sync(render_scene_t& s, world_t& world)
    {
        ecs::registry_t& reg = world.registry;
        plants_t& p = s.sways;
        const auto view = reg.view<const sway_t, const transform_t>();
        if (p.plants.empty() && view.begin() == view.end())
        {
            p.resolved.clear();
            return;
        }
        ZoneScopedN("Sway");
        if (!p.created)
        {
            table::create(p.table, "Sways",
                          {
                              {"SwayPlants", sizeof(gpu::SwayPlant)}
            },
                          INITIAL_PLANTS);
            p.created = true;
        }
        p.owed += world.simulating() ? world.tick().dt : static_cast<f32>(time::get_dt());

        for (plant_t& plant : p.plants) { plant.seen = false; }
        const u32 version = transform_system::version(reg);
        const bool trees = version != p.links_version;
        p.links_version = version;
        for (const auto [e, sway, transform] : view.each())
        {
            u32 i = find(p, e);
            if (i == table::NO_SLOT)
            {
                i = static_cast<u32>(p.plants.size());
                add(p, e);
                // takes its meshes from one further up
                p.resolved.push_back(transform_system::parent(reg, e));
            }
            plant_t& plant = p.plants[i];
            plant.seen = true;
            const u32 tree = trees ? transform_system::subtree_version(reg, e) : plant.tree;
            plant.relink |= plant.flat || tree != plant.tree || sway.bend != plant.as.bend ||
                            sway.frequency != plant.as.frequency || sway.flutter != plant.as.flutter;
            plant.tree = tree;
            plant.as = sway;
        }
        for (const plant_t& plant : p.plants)
        {
            // gives them back
            if (!plant.seen) { p.resolved.push_back(plant.entity); }
        }
        // the nearest one at or above each
        for (ecs::entity_t e : p.resolved)
        {
            while (reg.valid(e) && !reg.all_of<sway_t>(e)) { e = transform_system::parent(reg, e); }
            if (const u32 i = reg.valid(e) ? find(p, e) : table::NO_SLOT; i != table::NO_SLOT)
            {
                p.plants[i].relink = true;
            }
        }
        p.resolved.clear();

        if (std::ranges::none_of(p.plants, [](const plant_t& plant) { return plant.relink || !plant.seen; }))
        {
            return;
        }
        for (plant_t& plant : p.plants)
        {
            if (!plant.seen) { drop_twins(s, plant, false); }
        }
        std::vector<ecs::entity_t> stack;
        std::vector<u32> slots;
        std::vector<u32> linked;
        {
            const auto rows = table::lock(s.instances);
            for (u32 i = 0; i < p.plants.size();)
            {
                if (p.plants[i].seen) { i++; }
                else
                {
                    remove(s, rows, i);
                }
            }
            // no instance names a row before there is one
            if (!make_room(p)) { return; }
            for (u32 i = 0; i < p.plants.size(); i++)
            {
                if (!p.plants[i].relink) { continue; }
                link(s, reg, rows, p.plants[i], stack, slots);
                linked.push_back(i);
            }
        }
        for (const u32 i : linked) { sync_twins(s, p.plants[i]); }
    }

    void clear(render_scene_t& s)
    {
        plants_t& p = s.sways;
        for (plant_t& plant : p.plants)
        {
            drop_twins(s, plant, true);
            release_row(p, plant.row);
        }
        p.plants.clear();
        p.twin_of.clear();
        p.index.clear();
        p.resolved.clear();
        p.swinging.clear();
        p.boxes.clear();
        p.stirred = false;
        p.owed = 0.0f;
    }

    void destroy(render_scene_t& s)
    {
        plants_t& p = s.sways;
        retire(p.buffer, p.allocation);
        retire(p.old, p.old_allocation);
        p.address = 0;
        p.capacity = 0;
        if (p.created) { table::destroy(p.table); }
        p.created = false;
    }

    void detach(render_scene_t& s)
    {
        for (plant_t& plant : s.sways.plants) { plant.relink = true; }
        s.sways.links_version = 0;
    }

    f32 margin(const render_scene_t& s, std::span<const gpu::Instance> instances, u32 row)
    {
        const plants_t& p = s.sways;
        if (row >= p.margins.size()) { return 0.0f; }
        gpu::SwayPlant plant;
        table::read(p.table, 0, row, &plant);
        if (plant.instance >= instances.size()) { return 0.0f; }
        const vec4* m = instances[plant.instance].world.rows;
        const vec3 top = {dot(m[0].xyz(), plant.top), dot(m[1].xyz(), plant.top), dot(m[2].xyz(), plant.top)};
        return p.margins[row].heights * length(top) + p.margins[row].metres;
    }

    u32 ray_twin(const render_scene_t& s, u32 slot)
    { return slot < s.sways.twin_of.size() ? s.sways.twin_of[slot] : table::NO_SLOT; }

    void stir(render_scene_t& s, const world_t& world, const vec3* eye, f32 distance)
    {
        plants_t& p = s.sways;
        p.swinging.clear();
        p.boxes.clear();
        p.stirred = false;
        if (p.plants.empty()) { return; }
        p.held = p.owed > 0.0f ? 0 : p.held + 1;
        if (p.held > CATCH_UP) { return; }
        ZoneScopedN("Stir");
        const std::span<const gpu::ForceField> fields = force_field_system::fields(world.registry);
        const auto rows = table::lock(std::as_const(s.instances));
        if (eye) { g_stats.swinging = 0; }
        for (plant_t& plant : p.plants)
        {
            const bool swung = std::exchange(plant.swings, false);
            if (plant.slots.empty()) { continue; }
            const gpu::Instance& inst = *rows.row<gpu::Instance>(0, plant.slots.front());
            plant.stirred = in_motion(fields, inst, plant) ? plant.settles : std::max(plant.stirred - p.owed, 0.0f);
            if (plant.stirred <= 0.0f) { continue; }
            p.stirred = true;
            if (!eye) { continue; }
            const vec3 to = translation_of(from_mat3x4(inst.world)) - *eye;
            const f32 far = swung ? distance * KEEP : distance;
            if (dot(to, to) > far * far) { continue; }
            plant.swings = true;
            g_stats.swinging++;
            p.swinging.insert(p.swinging.end(), plant.slots.begin(), plant.slots.end());
            plants_t::box_t box = {
                {1e30f,  1e30f,  1e30f },
                {-1e30f, -1e30f, -1e30f}
            };
            for (const u32 slot : plant.slots)
            {
                const gpu::CullRecord& rec = *rows.row<gpu::CullRecord>(2, slot);
                if (rec.bucket == TAU_CULL_BUCKET_NONE ||
                    (rows.row<gpu::Instance>(0, slot)->flags & TAU_INSTANCE_NO_SHADOW) != 0)
                {
                    continue;
                }
                for (i32 k = 0; k < 3; k++)
                {
                    box.lo[k] = std::min(box.lo[k], rec.aabb_min[k]);
                    box.hi[k] = std::max(box.hi[k], rec.aabb_max[k]);
                }
            }
            if (box.lo.x <= box.hi.x) { p.boxes.push_back(box); }
        }
    }

    void build(render_scene_t& s, const world_t& world, graph::graph_t& g)
    {
        plants_t& p = s.sways;
        p.pass = {};
        g_stats.plants = static_cast<u32>(p.plants.size());
        if (!p.created || p.plants.empty()) { return; }
        table::build(p.table, g);
        if (p.address == 0) { return; }

        const std::span<const gpu::ForceField> fields = force_field_system::fields(world.registry);
        step_t step;
        step.params = {
            .plants = table::address(p.table, 0),
            .before = p.before,
            .sways = p.address,
            .fields = fields.empty() ? 0 : upload_frame_data(fields.data(), fields.size_bytes()),
            .instances = table::address(s.instances, 0),
            .field_count = static_cast<u32>(fields.size()),
            .count = std::min(p.table.slots, p.capacity),
            .dt = p.owed,
            .kept = p.kept,
        };
        p.pass = graph::add_pass(g, "Sway", &record, step, graph::PASS_SIDE_EFFECT);
        graph::use(g, p.pass, table::buffer(p.table, 0), graph::access_e::STORAGE_READ);
        graph::use(g, p.pass, table::buffer(s.instances, 0), graph::access_e::STORAGE_READ);

        if (std::exchange(p.twins_changed, false))
        {
            p.twins.clear();
            for (const plant_t& plant : p.plants)
            {
                for (size_t k = 0; k < plant.twins.size(); k++)
                {
                    p.twins.push_back({.instance = plant.slots[k], .twin = plant.twins[k], .sway = plant.row});
                }
            }
        }
        if (p.twins.empty()) { return; }
        // every frame: an uploaded row is upright again
        const gpu::SwayRayParams rays = {
            .twins = upload_frame_data(p.twins.data(), p.twins.size() * sizeof(gpu::SwayTwin)),
            .sways = p.address,
            .instances = table::address(s.instances, 0),
            .tlas_rows = table::address(s.instances, 1),
            .count = static_cast<u32>(p.twins.size()),
        };
        const graph::pass_h pass = graph::add_pass(g, "SwayRays", &record_rays, rays, graph::PASS_SIDE_EFFECT);
        graph::use(g, pass, table::buffer(s.instances, 0), graph::access_e::STORAGE_READ_WRITE);
        graph::use(g, pass, table::buffer(s.instances, 1), graph::access_e::STORAGE_WRITE);
        if (p.stirred)
        {
            s.tlas.moved = true;
            s.casters_version++;
        }
    }

    void commit(render_scene_t& s, const graph::graph_t& world)
    {
        plants_t& p = s.sways;
        if (!p.created || p.plants.empty()) { return; }
        table::commit(p.table, world);
        if (!p.pass.valid()) { return; }
        // a step that did not run is made up by the next
        if (graph::failed(world, p.pass)) { return; }
        p.owed = 0.0f;
        p.before = p.address;
        p.kept = p.capacity;
        retire(p.old, p.old_allocation);
    }

    VkDeviceAddress address(const render_scene_t& s) { return s.sways.plants.empty() ? 0 : s.sways.address; }

    void write_stats(u32, stats::sink_t& out)
    {
        if (g_stats.plants == 0) { return; }
        out.line("sway: {} plants, the shadows of {} follow", g_stats.plants, g_stats.swinging);
    }
} // namespace tau::renderer::sway
