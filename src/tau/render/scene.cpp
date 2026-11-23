#include "scene.h"

#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/components/camera.h"
#include "tau/components/light.h"
#include "tau/components/profile_volume.h"
#include "tau/components/renderer.h"
#include "tau/components/transform.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/frame.h"
#include "tau/render/geometry.h"
#include "tau/render/materials.h"
#include "tau/rhi/context.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/camera.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace tau::renderer::scene
{
    namespace
    {
        constexpr u32_t INITIAL_INSTANCES = 1024;
        constexpr u32_t INITIAL_LIGHTS = 64;
        // a moved, added or re-materialed instance carries TAU_INSTANCE_MOVING this many frames
        constexpr u32_t MOVING_FRAMES = 2;
        // a removed slot stays REMOVED a frame longer than the frames in flight: histories name it a frame late
        constexpr u32_t REMOVED_EXTRA_FRAMES = 1;

        void release_instances(render_scene_t& s, u32_t first, u32_t count);
        void release_light(render_scene_t& s, u32_t slot);

        render_scene_t* scene_of(ecs::registry_t& reg)
        {
            render_scene_t** scene = reg.ctx().find<render_scene_t*>();
            return scene ? *scene : nullptr;
        }

        void on_renderer_added(ecs::registry_t& reg, ecs::entity_t e)
        {
            if (render_scene_t* s = scene_of(reg)) { s->added_renderers.push_back(e); }
        }

        void on_renderer_removed(ecs::registry_t& reg, ecs::entity_t e)
        {
            render_scene_t* s = scene_of(reg);
            if (!s) { return; }
            const auto it = s->renderers.find(e);
            if (it == s->renderers.end()) { return; }
            // without a guid nothing can take the slots back
            if (it->second.guid == 0) { release_instances(*s, it->second.first, it->second.count); }
            else
            {
                s->renderer_orphans[it->second.guid] = std::move(it->second);
            }
            s->renderers.erase(it);
        }

        void on_light_added(ecs::registry_t& reg, ecs::entity_t e)
        {
            if (render_scene_t* s = scene_of(reg)) { s->added_lights.push_back(e); }
        }

        void on_light_removed(ecs::registry_t& reg, ecs::entity_t e)
        {
            render_scene_t* s = scene_of(reg);
            if (!s) { return; }
            const auto it = s->light_states.find(e);
            if (it == s->light_states.end()) { return; }
            if (it->second.guid == 0) { release_light(*s, it->second.slot); }
            else
            {
                s->light_orphans[it->second.guid] = it->second;
            }
            s->light_states.erase(it);
        }

        void connect(render_scene_t& s, ecs::registry_t& reg)
        {
            reg.ctx().insert_or_assign<render_scene_t*>(&s);
            reg.on_construct<mesh_renderer_t>().connect<&on_renderer_added>();
            reg.on_destroy<mesh_renderer_t>().connect<&on_renderer_removed>();
            reg.on_construct<light_t>().connect<&on_light_added>();
            reg.on_destroy<light_t>().connect<&on_light_removed>();
            s.registry = &reg;
        }

        void disconnect(render_scene_t& s)
        {
            if (!s.registry) { return; }
            ecs::registry_t& reg = *s.registry;
            reg.on_construct<mesh_renderer_t>().disconnect<&on_renderer_added>();
            reg.on_destroy<mesh_renderer_t>().disconnect<&on_renderer_removed>();
            reg.on_construct<light_t>().disconnect<&on_light_added>();
            reg.on_destroy<light_t>().disconnect<&on_light_removed>();
            reg.ctx().erase<render_scene_t*>();
            s.registry = nullptr;
        }

        render_scene_t* create(world_t& world)
        {
            render_scene_t* s = new render_scene_t();
            table::create(s->instances, "Instances",
                          {
                              {"Instances", sizeof(gpu::Instance)},
                              {"TlasInstances", sizeof(VkAccelerationStructureInstanceKHR),
                               ctx.caps.ray_query ? VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                                  : VkBufferUsageFlags(0)}
            },
                          INITIAL_INSTANCES);
            table::create(s->lights, "Lights",
                          {
                              {"Lights",      sizeof(gpu::Light)     },
                              {"LightShapes", sizeof(gpu::LightShape)}
            },
                          INITIAL_LIGHTS);
            connect(*s, world.registry);
            s->rescan = true;
            return s;
        }

        gpu::Instance make_row(const mat4& world, const mat4& prev, u32_t part, u32_t material, u32_t flags)
        {
            gpu::Instance r = {};
            r.world = to_mat3x4(world);
            r.normal = to_mat3x4(transpose(inverse(world)));
            r.prev_world = to_mat3x4(prev);
            r.part = part;
            r.material = material;
            r.flags = flags;
            return r;
        }

        mat4 from_rows(const mat3x4& m)
        {
            mat4 out;
            for (int row = 0; row < 3; row++)
            {
                for (int col = 0; col < 4; col++) { out[col][row] = m.rows[row][col]; }
            }
            return out;
        }

        void mark_moving(render_scene_t& s, u32_t slot)
        {
            for (auto& [moving_slot, left] : s.moving)
            {
                if (moving_slot == slot)
                {
                    left = MOVING_FRAMES;
                    return;
                }
            }
            s.moving.push_back({slot, MOVING_FRAMES});
        }

        // REMOVED rows, the slots back after the frames in flight and one more
        void release_instances(render_scene_t& s, u32_t first, u32_t count)
        {
            if (first == table::NO_SLOT || count == 0) { return; }
            gpu::Instance removed = {};
            removed.flags = TAU_INSTANCE_REMOVED;
            for (u32_t i = 0; i < count; i++) { table::write(s.instances, 0, first + i, &removed); }
            std::erase_if(s.moving, [&](const auto& m) { return m.first >= first && m.first < first + count; });
            table::release(s.instances, first, count, REMOVED_EXTRA_FRAMES);
        }

        u32_t material_row(asset_handle_t handle, bool& pending)
        {
            if (const material_t* m = assets::get(asset_t<material_t>(handle)); m && m->row != table::NO_SLOT)
            {
                return m->row;
            }
            if (handle.is_valid()) { pending = true; }
            const material_t* fallback = assets::get(frame::fallbacks().material);
            return fallback ? fallback->row : 0;
        }

        // the entity's instances from its component: one per mesh part
        void resolve(render_scene_t& s, ecs::registry_t& reg, ecs::entity_t e, render_scene_t::renderer_t& r,
                     const mesh_renderer_t& mr)
        {
            r.mesh = mr.mesh;
            r.materials.assign(mr.materials.begin(), mr.materials.end());
            r.active = mr.active;
            r.casts_shadow = mr.casts_shadow;

            const mesh_t* mesh = assets::get(mr.mesh);
            if (!mesh)
            {
                release_instances(s, r.first, r.count);
                r.first = table::NO_SLOT;
                r.count = 0;
                r.part_materials.clear();
                r.pending = mr.mesh.is_valid();
                return;
            }

            const u32_t count = static_cast<u32_t>(mesh->parts.size());
            if (count != r.count)
            {
                release_instances(s, r.first, r.count);
                r.first = table::alloc(s.instances, count);
                r.count = count;
            }

            u32_t flags = TAU_INSTANCE_MOVING;
            if (!mr.active) { flags |= TAU_INSTANCE_HIDDEN; }
            if (!mr.casts_shadow) { flags |= TAU_INSTANCE_NO_SHADOW; }

            const mat4 world = transform_system::world_matrix(reg, e);
            bool pending = false;
            r.part_materials.resize(count);
            for (u32_t i = 0; i < count; i++)
            {
                const mesh_part_t& part = mesh->parts[i];
                const asset_t<material_t> material = slot_material(mr, mesh, part.submesh);
                r.part_materials[i] = material;
                const gpu::Instance row =
                    make_row(world, world, mesh->first_part_slot + i, material_row(material, pending), flags);
                table::write(s.instances, 0, r.first + i, &row);
                mark_moving(s, r.first + i);
            }
            r.pending = pending;
        }

        bool same_materials(const std::vector<asset_t<material_t>>& a, const std::vector<asset_handle_t>& b)
        {
            if (a.size() != b.size()) { return false; }
            for (std::size_t i = 0; i < a.size(); i++)
            {
                if (a[i].handle != b[i]) { return false; }
            }
            return true;
        }

        // a hash of what a light's record is built from: its component and its world matrix
        u64_t light_hash(const light_t& l, const mat4& world)
        {
            u64_t h = 14695981039346656037ull;
            auto mix = [&h](const void* data, std::size_t size)
            {
                const u8_t* bytes = static_cast<const u8_t*>(data);
                for (std::size_t i = 0; i < size; i++) { h = (h ^ bytes[i]) * 1099511628211ull; }
            };
            mix(&l.type, sizeof(l.type));
            mix(&l.color, sizeof(l.color));
            mix(&l.intensity, sizeof(l.intensity));
            mix(&l.range, sizeof(l.range));
            mix(&l.inner_angle, sizeof(l.inner_angle));
            mix(&l.outer_angle, sizeof(l.outer_angle));
            mix(&l.size, sizeof(l.size));
            mix(&l.shadows, sizeof(l.shadows));
            mix(&world, sizeof(world));
            return h;
        }

        // physical units into the record (Part 6 may rescale): candela for point / spot, nits for area lights
        void light_rows(const light_t& l, const mat4& world, gpu::Light& out, gpu::LightShape& shape)
        {
            constexpr f32 PI = 3.14159265358979f;
            const vec3 right = normalize(world[0].xyz());
            const vec3 forward = -normalize(world[2].xyz());

            out = {};
            shape = {};
            out.position = translation_of(world);
            out.range = l.range;
            out.direction = forward;
            out.shadow_tile = TAU_LIGHT_SHADOW_NONE;
            if (l.shadows == light_shadows_e::OFF) { out.flags |= TAU_LIGHT_NO_SHADOW; }

            f32 scale = l.intensity / (4.0f * PI);
            switch (l.type)
            {
            case light_type_e::SPOT:
            {
                out.flags |= TAU_LIGHT_SPOT;
                const f32 cos_outer = std::cos(l.outer_angle * PI / 180.0f);
                const f32 cos_inner = std::cos(std::min(l.inner_angle, l.outer_angle) * PI / 180.0f);
                out.spot_scale = 1.0f / std::max(cos_inner - cos_outer, 1e-4f);
                out.spot_offset = -cos_outer * out.spot_scale;
                break;
            }
            case light_type_e::RECT:
            {
                out.flags |= TAU_LIGHT_RECT;
                const f32 area = std::max(l.size.x * l.size.y, 1e-6f);
                out.spot_scale = area;
                out.radius = std::sqrt(area / PI);
                scale = l.intensity / (PI * area);
                shape.axis = right * (l.size.x * 0.5f);
                shape.half_height = l.size.y * 0.5f;
                break;
            }
            case light_type_e::TUBE:
            {
                out.flags |= TAU_LIGHT_TUBE;
                const f32 r = l.size.y;
                const f32 area = std::max(2.0f * PI * r * l.size.x + 4.0f * PI * r * r, 1e-6f);
                out.direction = right;
                out.spot_scale = area;
                out.radius = r;
                scale = l.intensity / (PI * area);
                shape.axis = right * (l.size.x * 0.5f);
                shape.half_height = r;
                break;
            }
            case light_type_e::POINT:
            case light_type_e::SUN: break;
            }
            out.color = l.color * scale;
        }

        void write_light(render_scene_t& s, render_scene_t::light_state_t& st, const light_t& l, const mat4& world)
        {
            gpu::Light row;
            gpu::LightShape shape;
            light_rows(l, world, row, shape);
            table::write(s.lights, 0, st.slot, &row);
            table::write(s.lights, 1, st.slot, &shape);
            st.built_hash = light_hash(l, world);
        }

        // an inert record: no colour, no range
        void release_light(render_scene_t& s, u32_t slot)
        {
            if (slot == table::NO_SLOT) { return; }
            gpu::Light row = {};
            row.shadow_tile = TAU_LIGHT_SHADOW_NONE;
            const gpu::LightShape shape = {};
            table::write(s.lights, 0, slot, &row);
            table::write(s.lights, 1, slot, &shape);
            table::release(s.lights, slot, 1);
        }

        // a load: the histories start over, so the slots are free at once (no table doubling)
        void clear(render_scene_t& s)
        {
            gpu::Instance removed = {};
            removed.flags = TAU_INSTANCE_REMOVED;
            const auto drop = [&](const render_scene_t::renderer_t& r)
            {
                if (r.first == table::NO_SLOT) { return; }
                for (u32_t i = 0; i < r.count; i++) { table::write(s.instances, 0, r.first + i, &removed); }
                table::release_immediately(s.instances, r.first, r.count);
            };
            const auto drop_light = [&](u32_t slot)
            {
                if (slot == table::NO_SLOT) { return; }
                gpu::Light row = {};
                row.shadow_tile = TAU_LIGHT_SHADOW_NONE;
                const gpu::LightShape shape = {};
                table::write(s.lights, 0, slot, &row);
                table::write(s.lights, 1, slot, &shape);
                table::release_immediately(s.lights, slot, 1);
            };
            for (auto& [e, r] : s.renderers) { drop(r); }
            for (auto& [guid, r] : s.renderer_orphans) { drop(r); }
            for (auto& [e, l] : s.light_states) { drop_light(l.slot); }
            for (auto& [guid, l] : s.light_orphans) { drop_light(l.slot); }
            s.renderers.clear();
            s.renderer_orphans.clear();
            s.light_states.clear();
            s.light_orphans.clear();
            s.moving.clear();
            s.teleported.clear();
        }

        void sync_renderers(render_scene_t& s, ecs::registry_t& reg)
        {
            ZoneScopedN("Instances");

            // added entities first: a destroyed one with the same guid gives its slots back
            for (const ecs::entity_t e : s.added_renderers)
            {
                if (!reg.valid(e) || !reg.all_of<mesh_renderer_t>(e) || s.renderers.contains(e)) { continue; }
                const u64_t guid = guid_system::of(reg, e);
                render_scene_t::renderer_t r;
                if (const auto it = guid != 0 ? s.renderer_orphans.find(guid) : s.renderer_orphans.end();
                    it != s.renderer_orphans.end())
                {
                    r = std::move(it->second);
                    s.renderer_orphans.erase(it);
                    // compared below like any other: an equal component keeps its rows untouched
                }
                r.guid = guid;
                s.renderers[e] = std::move(r);
            }
            s.added_renderers.clear();

            for (auto& [guid, r] : s.renderer_orphans) { release_instances(s, r.first, r.count); }
            s.renderer_orphans.clear();

            // assets that finished loading or reloaded: whoever uses them resolves again
            std::unordered_set<u64_t> ready;
            for (const asset_handle_t h : assets::ready_this_frame()) { ready.insert(h.guid); }

            for (auto& [e, r] : s.renderers)
            {
                const mesh_renderer_t& mr = reg.get<mesh_renderer_t>(e);
                bool again = r.pending || mr.mesh.handle != r.mesh || !same_materials(mr.materials, r.materials) ||
                             mr.active != r.active || mr.casts_shadow != r.casts_shadow;
                if (!again && !ready.empty())
                {
                    again = ready.contains(r.mesh.guid) ||
                            std::any_of(r.part_materials.begin(), r.part_materials.end(),
                                        [&](asset_handle_t h) { return ready.contains(h.guid); });
                }
                if (again) { resolve(s, reg, e, r, mr); }
            }

            // moves: the transform system's changed list
            for (const ecs::entity_t e : transform_system::changed(reg))
            {
                const auto it = s.renderers.find(e);
                if (it == s.renderers.end() || it->second.count == 0) { continue; }
                const mat4 world = transform_system::world_matrix(reg, e);
                for (u32_t i = 0; i < it->second.count; i++)
                {
                    const u32_t slot = it->second.first + i;
                    gpu::Instance row;
                    table::read(s.instances, 0, slot, &row);
                    // recreated entities (Play / Stop) are in the list too: only a real change moves
                    const mat3x4 now = to_mat3x4(world);
                    if (std::memcmp(&now, &row.world, sizeof(now)) == 0) { continue; }
                    row =
                        make_row(world, from_rows(row.world), row.part, row.material, row.flags | TAU_INSTANCE_MOVING);
                    table::write(s.instances, 0, slot, &row);
                    mark_moving(s, slot);
                }
            }

            // a jump: no motion vectors for it
            for (const ecs::entity_t e : s.teleported)
            {
                const auto it = s.renderers.find(e);
                if (it == s.renderers.end()) { continue; }
                for (u32_t i = 0; i < it->second.count; i++)
                {
                    gpu::Instance row;
                    table::read(s.instances, 0, it->second.first + i, &row);
                    row.prev_world = row.world;
                    table::write(s.instances, 0, it->second.first + i, &row);
                }
            }
            s.teleported.clear();
        }

        // the frame after a move the previous matrix catches up; the flag goes after MOVING_FRAMES
        void age_moving(render_scene_t& s)
        {
            for (auto& [slot, left] : s.moving)
            {
                left--;
                gpu::Instance row;
                table::read(s.instances, 0, slot, &row);
                row.prev_world = row.world;
                if (left == 0) { row.flags &= ~TAU_INSTANCE_MOVING; }
                table::write(s.instances, 0, slot, &row);
            }
            std::erase_if(s.moving, [](const auto& m) { return m.second == 0; });
        }

        void sync_lights(render_scene_t& s, ecs::registry_t& reg)
        {
            ZoneScopedN("Lights");

            for (const ecs::entity_t e : s.added_lights)
            {
                if (!reg.valid(e) || !reg.all_of<light_t>(e) || s.light_states.contains(e)) { continue; }
                const u64_t guid = guid_system::of(reg, e);
                render_scene_t::light_state_t st;
                if (const auto it = guid != 0 ? s.light_orphans.find(guid) : s.light_orphans.end();
                    it != s.light_orphans.end())
                {
                    st = it->second;
                    s.light_orphans.erase(it);
                }
                st.guid = guid;
                s.light_states[e] = st;
            }
            s.added_lights.clear();
            for (auto& [guid, st] : s.light_orphans) { release_light(s, st.slot); }
            s.light_orphans.clear();

            // a handful: compared every frame
            s.sun = {};
            for (auto& [e, st] : s.light_states)
            {
                const light_t& l = reg.get<light_t>(e);
                const mat4 world = transform_system::world_matrix(reg, e);
                if (l.type == light_type_e::SUN)
                {
                    if (st.slot != table::NO_SLOT)
                    {
                        release_light(s, st.slot);
                        st.slot = table::NO_SLOT;
                    }
                    if (!s.sun.valid)
                    {
                        s.sun = {true, normalize(world[2].xyz()), l.color * l.intensity,
                                 l.shadows == light_shadows_e::ON};
                    }
                    continue;
                }
                if (st.slot == table::NO_SLOT)
                {
                    st.slot = table::alloc(s.lights, 1);
                    st.built_hash = 0;
                }
                if (light_hash(l, world) != st.built_hash) { write_light(s, st, l, world); }
            }
        }

        void sync_view_data(render_scene_t& s, ecs::registry_t& reg)
        {
            s.camera = {};
            const ecs::entity_t cam = camera_system::get_active_camera(reg);
            if (cam != ecs::NULL_ENTITY && reg.all_of<camera_t, transform_t>(cam))
            {
                const camera_t& c = reg.get<camera_t>(cam);
                s.camera = {
                    true,      c.view,       c.projection, c.view_proj, transform_system::get_world_position(reg, cam),
                    c.fov_deg, c.near_plane, c.far_plane,  c.profile,   c.effects};
            }

            s.volumes.clear();
            auto volumes = reg.view<profile_volume_t, transform_t>();
            for (const ecs::entity_t e : volumes)
            {
                const profile_volume_t& v = volumes.get<profile_volume_t>(e);
                s.volumes.push_back({v.profile, v.effect_overrides, v.is_global, v.extents, v.blend_distance, v.weight,
                                     v.priority, transform_system::get_world_position(reg, e)});
            }
        }

        // an instance row as the TLAS sees it; zero (inactive) when removed, hidden or without a BLAS yet
        VkAccelerationStructureInstanceKHR tlas_row(const gpu::Instance& inst, u32_t slot)
        {
            VkAccelerationStructureInstanceKHR out = {};
            if ((inst.flags & (TAU_INSTANCE_REMOVED | TAU_INSTANCE_HIDDEN)) != 0) { return out; }
            const VkDeviceAddress blas = geometry::blas_address(inst.part);
            if (blas == 0) { return out; }
            static_assert(sizeof(out.transform) == sizeof(inst.world));
            std::memcpy(&out.transform, &inst.world, sizeof(out.transform));
            const u32_t alpha = materials::read(inst.material).flags & TAU_MATERIAL_ALPHA_MASK;
            out.instanceCustomIndex = slot;
            out.mask = alpha == TAU_MATERIAL_ALPHA_BLEND ? TAU_RAY_MASK_TRANSPARENT : TAU_RAY_MASK_OPAQUE;
            // alpha masking through any-hit evaluation comes with Part 4
            out.flags =
                VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR | VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR;
            out.accelerationStructureReference = blas;
            return out;
        }

        // re-derives the changed slots' TLAS rows (every slot after a BLAS or material change)
        // anything but a transform change needs a rebuild, a transform change alone a refit
        void derive_tlas_rows(render_scene_t& s)
        {
            ZoneScoped;
            const u64_t blas_changes = geometry::blas_changes();
            const u64_t material_changes = materials::changes();
            const bool all = blas_changes != s.tlas_blas_changes || material_changes != s.tlas_material_changes;
            s.tlas_blas_changes = blas_changes;
            s.tlas_material_changes = material_changes;

            table::table_t& t = s.instances;
            std::scoped_lock lock(t.mutex);
            const table::column_t& rows = t.columns[0];
            table::column_t& tlas_rows = t.columns[1];
            auto derive = [&](u32_t slot)
            {
                gpu::Instance inst;
                std::memcpy(&inst, rows.rows.data() + std::size_t(slot) * sizeof(gpu::Instance), sizeof(inst));
                const VkAccelerationStructureInstanceKHR next = tlas_row(inst, slot);
                auto* const at = reinterpret_cast<VkAccelerationStructureInstanceKHR*>(tlas_rows.rows.data()) + slot;
                const VkAccelerationStructureInstanceKHR prev = *at;
                if (std::memcmp(&prev, &next, sizeof(next)) == 0) { return false; }
                const bool same_structure =
                    prev.accelerationStructureReference == next.accelerationStructureReference &&
                    next.accelerationStructureReference != 0 &&
                    std::memcmp(reinterpret_cast<const u8_t*>(&prev) + sizeof(prev.transform),
                                reinterpret_cast<const u8_t*>(&next) + sizeof(next.transform),
                                sizeof(next) - sizeof(next.transform)) == 0;
                if (same_structure) { s.tlas.moved = true; }
                else
                {
                    s.tlas.structure_changed = true;
                }
                *at = next;
                return true;
            };

            if (all)
            {
                for (u32_t slot = 0; slot < t.slots; slot++)
                {
                    if (derive(slot)) { t.dirty.push_back(slot); }
                }
            }
            else
            {
                // the table's own dirty list carries both columns to the GPU
                for (const u32_t slot : t.dirty) { derive(slot); }
            }
        }
    } // namespace

    void sync(world_t& world)
    {
        ZoneScopedN("Render sync");
        if (!world.render_scene) { world.render_scene = create(world); }
        render_scene_t& s = *world.render_scene;
        ecs::registry_t& reg = world.registry;

        const content_e content = std::exchange(world.pending_content, content_e::NONE);
        if (content == content_e::LOAD)
        {
            // every slot reassigned in bulk
            clear(s);
            s.loads++;
            s.rescan = true;
        }
        if (s.rescan)
        {
            // everything that is there now counts as added (a load, a hand over, the first sync)
            s.added_renderers.clear();
            for (const ecs::entity_t e : reg.view<mesh_renderer_t>()) { s.added_renderers.push_back(e); }
            s.added_lights.clear();
            for (const ecs::entity_t e : reg.view<light_t>()) { s.added_lights.push_back(e); }
            s.rescan = false;
        }

        age_moving(s);
        sync_renderers(s, reg);
        sync_lights(s, reg);
        sync_view_data(s, reg);
    }

    void destroy(world_t& world)
    {
        render_scene_t* s = world.render_scene;
        if (!s) { return; }
        disconnect(*s);
        table::destroy(s->instances);
        table::destroy(s->lights);
        tlas::destroy(s->tlas);
        delete s;
        world.render_scene = nullptr;
    }

    render_scene_t* detach(world_t& world)
    {
        render_scene_t* s = std::exchange(world.render_scene, nullptr);
        if (!s) { return nullptr; }
        disconnect(*s);
        // the old world's entities: their guids wait for the new world's
        for (auto& [e, r] : s->renderers)
        {
            if (r.guid == 0) { release_instances(*s, r.first, r.count); }
            else
            {
                s->renderer_orphans[r.guid] = std::move(r);
            }
        }
        s->renderers.clear();
        for (auto& [e, st] : s->light_states)
        {
            if (st.guid == 0) { release_light(*s, st.slot); }
            else
            {
                s->light_orphans[st.guid] = st;
            }
        }
        s->light_states.clear();
        s->added_renderers.clear();
        s->added_lights.clear();
        s->teleported.clear();
        return s;
    }

    void attach(world_t& world, render_scene_t* scene)
    {
        world.render_scene = scene;
        connect(*scene, world.registry);
        scene->rescan = true;
        world.announce(content_e::REPLACED);
    }

    void teleport(world_t& world, ecs::entity_t entity)
    {
        if (world.render_scene) { world.render_scene->teleported.push_back(entity); }
    }

    void build(render_scene_t& s, graph::graph_t& g)
    {
        if (ctx.caps.ray_query) { derive_tlas_rows(s); }
        const u32_t slots = s.instances.slots;
        table::build(s.instances, g);
        table::build(s.lights, g);
        tlas::build(s.tlas, g, table::address(s.instances, 1), slots);
    }

    VkDeviceAddress tlas_address(const render_scene_t& s) { return s.tlas.built ? s.tlas.address : 0; }

    graph::buffer_h instances(const render_scene_t& s) { return table::buffer(s.instances, 0); }
    graph::buffer_h lights(const render_scene_t& s) { return table::buffer(s.lights, 0); }

    owner_t instance_owner(const world_t& world, u32_t slot)
    {
        const render_scene_t* s = world.render_scene;
        if (!s || slot == table::NO_SLOT) { return {}; }
        for (const auto& [e, r] : s->renderers)
        {
            if (r.first != table::NO_SLOT && slot >= r.first && slot - r.first < r.count)
            {
                return {e, r.guid, slot - r.first};
            }
        }
        return {};
    }

    stats_t stats(const world_t& world)
    {
        const render_scene_t* s = world.render_scene;
        if (!s) { return {}; }
        stats_t out;
        out.instances = s->instances.used;
        out.instance_capacity = s->instances.gpu_slots;
        out.entities = static_cast<u32_t>(s->renderers.size());
        for (const auto& [e, r] : s->renderers) { out.pending += r.pending ? 1 : 0; }
        out.lights = s->lights.used;
        out.moving = static_cast<u32_t>(s->moving.size());
        out.tlas_rebuilds = s->tlas.rebuilds;
        out.tlas_refits = s->tlas.refits;
        return out;
    }
} // namespace tau::renderer::scene
