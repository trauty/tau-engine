#include "scene.h"

#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/components/camera.h"
#include "tau/components/clip_plane.h"
#include "tau/components/decal.h"
#include "tau/components/environment.h"
#include "tau/components/fog_volume.h"
#include "tau/components/irradiance_volume.h"
#include "tau/components/light.h"
#include "tau/components/profile_volume.h"
#include "tau/components/reflection_probe.h"
#include "tau/components/renderer.h"
#include "tau/components/skinning.h"
#include "tau/components/transform.h"
#include "tau/components/view_link.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/decals.h"
#include "tau/render/frame.h"
#include "tau/render/geometry.h"
#include "tau/render/materials.h"
#include "tau/render/settings.h"
#include "tau/rhi/context.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/camera.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/time.h"
#include "tau/world.h"
#include "tau/world_internal.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>
#include <unordered_set>
#include <utility>

namespace tau::renderer::scene
{
    namespace
    {
        constexpr u32 INITIAL_INSTANCES = 1024;
        constexpr u32 INITIAL_LIGHTS = 64;
        constexpr u32 INITIAL_DECALS = 64;
        // a moved, added or re-materialed instance carries TAU_INSTANCE_MOVING this many frames
        constexpr u32 MOVING_FRAMES = 2;
        // a removed slot stays REMOVED a frame longer than the frames in flight: histories name it a frame late
        constexpr u32 REMOVED_EXTRA_FRAMES = 1;
        // a load's exposure restarts end here even while loads stream on (a game streaming its world)
        constexpr f64 LOAD_STREAM_SECONDS = 10.0;
        // a released slot's moving frames run out before the slot comes back
        static_assert(MOVING_FRAMES <= MAX_FRAMES_IN_FLIGHT + REMOVED_EXTRA_FRAMES);
        // the last render_scene_t::generation handed out
        u64 g_generation = 0;
        constexpr u32 NO_INDEX = table::NO_SLOT;

        u32 key_of(ecs::entity_t e) { return static_cast<u32>(entt::to_entity(e)); }

        // lo / hi take in the box b_lo / b_hi
        void grow(vec3& lo, vec3& hi, const vec3& b_lo, const vec3& b_hi)
        {
            for (i32 k = 0; k < 3; k++)
            {
                lo[k] = std::min(lo[k], b_lo[k]);
                hi[k] = std::max(hi[k], b_hi[k]);
            }
        }

        // never 0
        u64 hash_key(std::initializer_list<u64> values)
        {
            u64 h = 0x9E3779B97F4A7C15ull;
            for (const u64 v : values)
            {
                h = (h ^ v) * 0xBF58476D1CE4E5B9ull;
                h ^= h >> 31;
            }
            return h | 1u;
        }

        // what probe rays see of an instance's TLAS row (0: nothing); not the BLAS address (a compaction moves it)
        u64 gi_key(const gpu::Instance& inst, const VkAccelerationStructureInstanceKHR& row)
        {
            if ((row.mask & TAU_RAY_MASK_GI) == 0 || row.accelerationStructureReference == 0) { return 0; }
            return hash_key({inst.part, inst.material, row.flags});
        }

        // a masked instance's alpha test (0: none)
        u64 cutout_key(const materials::rows_lock_t& material_rows, const gpu::Instance& inst)
        {
            if ((inst.flags & TAU_INSTANCE_REMOVED) != 0) { return 0; }
            const gpu::MaterialRow row = material_rows.row(inst.material);
            if ((row.flags & TAU_MATERIAL_DOMAIN_MASK) != TAU_MATERIAL_DOMAIN_MASKED) { return 0; }
            return hash_key({row.alpha_tex, row.alpha_sampler, std::bit_cast<u32>(row.alpha_scale),
                             std::bit_cast<u32>(row.alpha_cutoff)});
        }

        u32 find_index(const render_scene_t& s, ecs::entity_t e)
        {
            const u32 k = key_of(e);
            if (k >= s.renderer_index.size()) { return NO_INDEX; }
            const u32 i = s.renderer_index[k];
            return i < s.renderers.size() && s.renderer_entities[i] == e ? i : NO_INDEX;
        }

        void set_owner(render_scene_t& s, u32 first, u32 count, ecs::entity_t e)
        {
            if (first == table::NO_SLOT || count == 0) { return; }
            if (s.slot_owner.size() < first + count)
            {
                s.slot_owner.resize(std::max<size_t>(first + count, s.instances.slots), ecs::NULL_ENTITY);
            }
            std::fill_n(s.slot_owner.begin() + first, count, e);
        }

        void add_renderer(render_scene_t& s, ecs::entity_t e, render_scene_t::orphan_t&& r)
        {
            set_owner(s, r.renderer.first, r.renderer.count, e);
            const u32 k = key_of(e);
            if (k >= s.renderer_index.size()) { s.renderer_index.resize(k + 1 + k / 2, NO_INDEX); }
            s.renderer_index[k] = static_cast<u32>(s.renderers.size());
            s.renderer_entities.push_back(e);
            s.renderer_hot.push_back(r.hot);
            s.renderers.push_back(std::move(r.renderer));
        }

        // swap with the last, as the component pool does
        void remove_renderer(render_scene_t& s, u32 i)
        {
            const u32 last = static_cast<u32>(s.renderers.size()) - 1;
            s.renderer_index[key_of(s.renderer_entities[i])] = NO_INDEX;
            if (i != last)
            {
                s.renderer_entities[i] = s.renderer_entities[last];
                s.renderer_hot[i] = s.renderer_hot[last];
                s.renderers[i] = std::move(s.renderers[last]);
                s.renderer_index[key_of(s.renderer_entities[i])] = i;
            }
            s.renderer_entities.pop_back();
            s.renderer_hot.pop_back();
            s.renderers.pop_back();
        }

        void swap_renderers(render_scene_t& s, u32 a, u32 b)
        {
            std::swap(s.renderer_entities[a], s.renderer_entities[b]);
            std::swap(s.renderer_hot[a], s.renderer_hot[b]);
            std::swap(s.renderers[a], s.renderers[b]);
            s.renderer_index[key_of(s.renderer_entities[a])] = a;
            s.renderer_index[key_of(s.renderer_entities[b])] = b;
        }

        void unlink(render_scene_t& s, u32 slot)
        {
            if (slot >= s.links.size() || s.links[slot].part == NO_INDEX) { return; }
            render_scene_t::link_t& l = s.links[slot];
            std::vector<u32>& parts = s.by_part[l.part];
            parts[l.part_at] = parts.back();
            s.links[parts[l.part_at]].part_at = l.part_at;
            parts.pop_back();
            std::vector<u32>& materials = s.by_material[l.material];
            materials[l.material_at] = materials.back();
            s.links[materials[l.material_at]].material_at = l.material_at;
            materials.pop_back();
            l = {};
        }

        void link(render_scene_t& s, u32 slot, u32 part, u32 material)
        {
            unlink(s, slot);
            if (slot >= s.links.size()) { s.links.resize(std::max<size_t>(slot + 1, s.instances.slots)); }
            if (part >= s.by_part.size()) { s.by_part.resize(part + 1 + part / 2); }
            if (material >= s.by_material.size()) { s.by_material.resize(material + 1 + material / 2); }
            s.links[slot] = {part, material, static_cast<u32>(s.by_part[part].size()),
                             static_cast<u32>(s.by_material[material].size())};
            s.by_part[part].push_back(slot);
            s.by_material[material].push_back(slot);
        }

        void release_instances(render_scene_t& s, u32 first, u32 count);
        void release_light(render_scene_t& s, u32 slot);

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
            const u32 i = find_index(*s, e);
            if (i == NO_INDEX) { return; }
            render_scene_t::renderer_t& r = s->renderers[i];
            // a plant it was a part of lets its slots go
            s->sways.resolved.push_back(e);
            // without a guid nothing can take the slots back
            if (r.guid == 0)
            {
                release_instances(*s, r.first, r.count);
                skinning::destroy(r.copy);
            }
            else
            {
                s->renderer_orphans[r.guid] = {std::move(r), s->renderer_hot[i]};
            }
            remove_renderer(*s, i);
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

        void on_skin_changed(ecs::registry_t& reg, ecs::entity_t e)
        {
            if (render_scene_t* s = scene_of(reg)) { s->reskinned.push_back(e); }
        }

        void connect(render_scene_t& s, ecs::registry_t& reg)
        {
            reg.ctx().insert_or_assign<render_scene_t*>(&s);
            reg.on_construct<mesh_renderer_t>().connect<&on_renderer_added>();
            reg.on_destroy<mesh_renderer_t>().connect<&on_renderer_removed>();
            reg.on_construct<light_t>().connect<&on_light_added>();
            reg.on_destroy<light_t>().connect<&on_light_removed>();
            reg.on_construct<skinned_mesh_t>().connect<&on_skin_changed>();
            reg.on_destroy<skinned_mesh_t>().connect<&on_skin_changed>();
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
            reg.on_construct<skinned_mesh_t>().disconnect<&on_skin_changed>();
            reg.on_destroy<skinned_mesh_t>().disconnect<&on_skin_changed>();
            reg.ctx().erase<render_scene_t*>();
            s.registry = nullptr;
        }

        render_scene_t* create(world_t& world)
        {
            render_scene_t* s = new render_scene_t();
            s->generation = ++g_generation;
            table::create(s->instances, "Instances",
                          {
                              {"Instances", sizeof(gpu::Instance)},
                              {"TlasInstances", sizeof(VkAccelerationStructureInstanceKHR), device::as_input_usage()},
                              {"CullRecords", sizeof(gpu::CullRecord)},
                              {"ClipPlanes", sizeof(vec4)},
            },
                          INITIAL_INSTANCES);
            table::create(s->lights, "Lights",
                          {
                              {"Lights",       sizeof(gpu::Light)     },
                              {"LightShapes",  sizeof(gpu::LightShape)},
                              {"SteadyLights", sizeof(gpu::Light)     },
            },
                          INITIAL_LIGHTS);
            table::create(s->decals, "Decals",
                          {
                              {"Decals",      sizeof(gpu::DecalRecord)},
                              {"DecalBounds", 2 * sizeof(vec4)        }
            },
                          INITIAL_DECALS);
            connect(*s, world.registry);
            s->rescan = true;
            return s;
        }

        gpu::Instance make_row(const mat4& world, const mat4& prev, u32 part, u32 material, u32 flags)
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

        void mark_moving(render_scene_t& s, u32 slot)
        {
            if (slot >= s.moving_left.size()) { s.moving_left.resize(std::max<size_t>(slot + 1, s.instances.slots)); }
            if (s.moving_left[slot] == 0) { s.moving.push_back(slot); }
            s.moving_left[slot] = MOVING_FRAMES;
        }

        // REMOVED rows, the slots back after the frames in flight and one more
        void release_instances(render_scene_t& s, u32 first, u32 count)
        {
            if (first == table::NO_SLOT || count == 0) { return; }
            gpu::Instance removed = {};
            removed.flags = TAU_INSTANCE_REMOVED;
            for (u32 i = 0; i < count; i++)
            {
                table::write(s.instances, 0, first + i, &removed);
                unlink(s, first + i);
            }
            set_owner(s, first, count, ecs::NULL_ENTITY);
            table::release(s.instances, first, count, REMOVED_EXTRA_FRAMES);
        }

        u64 hash_materials(const std::vector<asset_t<material_t>>& materials)
        {
            u64 h = 0x9E3779B97F4A7C15ull;
            for (const asset_t<material_t>& m : materials)
            {
                h ^= m.handle.guid + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
                h *= 0xBF58476D1CE4E5B9ull;
            }
            return h;
        }

        u32 material_row(asset_handle_t handle, bool& pending)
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
                     render_scene_t::renderer_hot_t& hot, const mesh_renderer_t& mr)
        {
            hot.mesh = mr.mesh.handle.guid;
            hot.materials = hash_materials(mr.materials);
            hot.material_count = static_cast<u32>(mr.materials.size());
            hot.casts_shadow = mr.casts_shadow;
            hot.contributes_gi = mr.contributes_gi;

            const mesh_t* mesh = assets::get(mr.mesh);
            if (!mesh)
            {
                release_instances(s, r.first, r.count);
                skinning::destroy(r.copy);
                r.first = table::NO_SLOT;
                r.count = 0;
                r.part_materials.clear();
                hot.pending = mr.mesh.is_valid();
                s.sways.resolved.push_back(e);
                return;
            }

            const bool deformed = mesh->deformable() && reg.all_of<skinned_mesh_t>(e);
            if (!deformed || r.copy.mesh != mr.mesh.handle.guid || r.copy.source != mesh->buffer)
            {
                skinning::destroy(r.copy);
            }
            if (deformed && r.copy.buffer == VK_NULL_HANDLE) { skinning::create(*mesh, mr.mesh.handle.guid, r.copy); }
            const bool has_copy = r.copy.buffer != VK_NULL_HANDLE;
            r.copy.version = ~0ull;

            const u32 count = static_cast<u32>(mesh->parts.size());
            if (count != r.count)
            {
                release_instances(s, r.first, r.count);
                r.first = table::alloc(s.instances, count);
                r.count = count;
            }
            set_owner(s, r.first, r.count, e);

            u32 flags = TAU_INSTANCE_MOVING;
            if (has_copy) { flags |= TAU_INSTANCE_DEFORMED | TAU_INSTANCE_DYNAMIC; }
            if (r.dynamic) { flags |= TAU_INSTANCE_DYNAMIC; }
            if (!mr.casts_shadow) { flags |= TAU_INSTANCE_NO_SHADOW; }
            if (!mr.contributes_gi) { flags |= TAU_INSTANCE_NO_GI; }

            const mat4 world = transform_system::shown_world_matrix(reg, e);
            bool pending = false;
            r.part_materials.resize(count);
            for (u32 i = 0; i < count; i++)
            {
                const mesh_part_t& part = mesh->parts[i];
                const asset_t<material_t> material = slot_material(mr, mesh, part.submesh);
                r.part_materials[i] = material;
                const u32 part_slot = has_copy ? r.copy.first_slot + i : mesh->first_part_slot + i;
                gpu::Instance row = make_row(world, world, part_slot, material_row(material, pending), flags);
                row.deform = has_copy ? r.copy.vertex_count : 0;
                table::write(s.instances, 0, r.first + i, &row);
                link(s, r.first + i, row.part, row.material);
                mark_moving(s, r.first + i);
            }
            hot.pending = pending;
            s.sways.resolved.push_back(e);
        }

        // a hash of what a light's record is built from: its component, its world matrix, how bright it is on the
        // average
        u64 light_hash(const light_t& l, const mat4& world, f32 steady)
        {
            u64 h = 14695981039346656037ull;
            auto mix = [&h](const void* data, size_t size)
            {
                const u8* bytes = static_cast<const u8*>(data);
                for (size_t i = 0; i < size; i++) { h = (h ^ bytes[i]) * 1099511628211ull; }
            };
            mix(&l.type, sizeof(l.type));
            mix(&l.color, sizeof(l.color));
            mix(&l.intensity, sizeof(l.intensity));
            mix(&l.range, sizeof(l.range));
            mix(&l.inner_angle, sizeof(l.inner_angle));
            mix(&l.outer_angle, sizeof(l.outer_angle));
            mix(&l.size, sizeof(l.size));
            mix(&l.radius, sizeof(l.radius));
            mix(&l.shadows, sizeof(l.shadows));
            mix(&l.volumetric, sizeof(l.volumetric));
            mix(&l.volumetric_mode, sizeof(l.volumetric_mode));
            mix(&world, sizeof(world));
            mix(&steady, sizeof(steady));
            return h;
        }

        // physical units into the record: candela for point / spot (I = lumens / 4 pi), face-on candela for area lights
        // (rect I = lumens / pi, tube I = lumens / pi^2; the shader divides by the area for the radiance)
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
            out.radius = std::max(l.radius, 0.0f);
            // light_shadows sets both every frame (the atlas, or full rays)
            out.shadow_tile = TAU_LIGHT_SHADOW_NONE;
            out.shadow_fade = 1.0f;
            if (l.shadows == light_shadows_e::OFF) { out.flags |= TAU_LIGHT_NO_SHADOW; }
            if (l.volumetric_mode == light_volumetric_e::PER_PIXEL) { out.flags |= TAU_LIGHT_VOLUMETRIC_PIXEL; }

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
                const f32 hw = l.size.x * 0.5f;
                const f32 hh = l.size.y * 0.5f;
                out.spot_scale = 4.0f * hw * hh;
                out.radius = std::sqrt(out.spot_scale / PI);
                scale = l.intensity / PI;
                shape.axis = right * hw;
                shape.half_height = hh;
                break;
            }
            case light_type_e::TUBE:
            {
                // shaded as the 2r wide rectangle facing the point, its caps folded into the length
                out.flags |= TAU_LIGHT_TUBE;
                const f32 hl = l.size.x * 0.5f;
                const f32 r = l.size.y;
                out.direction = right;
                out.spot_scale = 4.0f * r * (hl + 0.7853982f * r);
                out.radius = std::sqrt(out.spot_scale / PI);
                scale = l.intensity / (PI * PI);
                shape.axis = right * hl;
                shape.half_height = r;
                break;
            }
            case light_type_e::POINT:
            case light_type_e::DIRECTIONAL: break;
            }
            out.color = l.color * scale;
            shape.volumetric = std::max(l.volumetric, 0.0f);
        }

        // a light slot's reach as a GI change box; nothing for an inert record
        void light_change(render_scene_t& s, u32 slot)
        {
            gpu::Light row;
            gpu::LightShape shape;
            table::read(s.lights, 0, slot, &row);
            table::read(s.lights, 1, slot, &shape);
            if (row.range <= 0.0f) { return; }
            const f32 r = row.range + length(shape.axis) + shape.half_height;
            s.gi_changes.push_back(
                {.lo = row.position - vec3(r, r, r), .hi = row.position + vec3(r, r, r), .light = true});
        }

        void write_light_rows(render_scene_t& s, u32 slot, const gpu::Light& row, const gpu::Light& steady,
                              const gpu::LightShape& shape)
        {
            table::write(s.lights, 0, slot, &row);
            table::write(s.lights, 1, slot, &shape);
            table::write(s.lights, 2, slot, &steady);
        }

        // a changed record: the GI's old and new reach
        void change_light_rows(render_scene_t& s, u32 slot, const gpu::Light& row, const gpu::Light& steady,
                               const gpu::LightShape& shape)
        {
            light_change(s, slot);
            write_light_rows(s, slot, row, steady, shape);
            light_change(s, slot);
        }

        void write_light(render_scene_t& s, render_scene_t::light_state_t& st, const light_t& l, const mat4& world)
        {
            gpu::Light row;
            gpu::LightShape shape;
            light_rows(l, world, row, shape);
            gpu::Light steady = row;
            st.color = row.color;
            st.shown = st.level;
            row.color = st.color * st.level;
            steady.color = st.color * st.steady;
            change_light_rows(s, st.slot, row, steady, shape);
            st.built_hash = light_hash(l, world, st.steady);
        }

        // it flickers: only its light of now, nothing is told to the GI
        void dim_light(render_scene_t& s, render_scene_t::light_state_t& st)
        {
            const auto rows = table::lock(s.lights);
            rows.row<gpu::Light>(0, st.slot)->color = st.color * st.level;
            rows.mark_dirty(st.slot, true);
            st.shown = st.level;
        }

        // an inert record: no colour, no range
        void release_light(render_scene_t& s, u32 slot)
        {
            if (slot == table::NO_SLOT) { return; }
            light_change(s, slot);
            gpu::Light row = {};
            row.shadow_tile = TAU_LIGHT_SHADOW_NONE;
            write_light_rows(s, slot, row, row, {});
            table::release(s.lights, slot, 1);
        }

        // a load: the histories start over, so the slots are free at once (no table doubling)
        void clear(render_scene_t& s)
        {
            gpu::Instance removed = {};
            removed.flags = TAU_INSTANCE_REMOVED;
            const auto drop = [&](render_scene_t::renderer_t& r)
            {
                skinning::destroy(r.copy);
                if (r.first == table::NO_SLOT) { return; }
                for (u32 i = 0; i < r.count; i++) { table::write(s.instances, 0, r.first + i, &removed); }
                set_owner(s, r.first, r.count, ecs::NULL_ENTITY);
                table::release_immediately(s.instances, r.first, r.count);
            };
            const auto drop_light = [&](u32 slot)
            {
                if (slot == table::NO_SLOT) { return; }
                gpu::Light row = {};
                row.shadow_tile = TAU_LIGHT_SHADOW_NONE;
                write_light_rows(s, slot, row, row, {});
                table::release_immediately(s.lights, slot, 1);
            };
            for (render_scene_t::renderer_t& r : s.renderers) { drop(r); }
            for (auto& [guid, o] : s.renderer_orphans) { drop(o.renderer); }
            for (auto& [e, l] : s.light_states) { drop_light(l.slot); }
            for (auto& [guid, l] : s.light_orphans) { drop_light(l.slot); }
            for (auto& [key, l] : s.decal_lights) { drop_light(l.slot); }
            s.renderers.clear();
            s.renderer_hot.clear();
            s.renderer_entities.clear();
            s.renderer_index.clear();
            s.renderer_orphans.clear();
            s.light_states.clear();
            s.light_orphans.clear();
            s.decal_lights.clear();
            for (const u32 slot : s.moving) { s.moving_left[slot] = 0; }
            s.moving.clear();
            s.gi_keys.clear();
            s.gi_power.clear();
            s.gi_reloaded.clear();
            s.move_anchors.clear();
            s.transparent.clear();
            s.transparent_at.clear();
            s.clipped.clear();
            s.clip_derived.clear();
            sway::clear(s);
            flicker::clear(s);
            s.cutouts.clear();
            s.links.clear();
            s.by_part.clear();
            s.by_material.clear();
            s.teleported.clear();
            s.reskinned.clear();
        }

        void sync_renderers(render_scene_t& s, ecs::registry_t& reg)
        {
            ZoneScopedN("Instances");

            // added entities first: a destroyed one with the same guid gives its slots back
            for (const ecs::entity_t e : s.added_renderers)
            {
                if (!reg.valid(e) || !reg.all_of<mesh_renderer_t>(e) || find_index(s, e) != NO_INDEX) { continue; }
                const u64 guid = guid_system::of(reg, e);
                render_scene_t::orphan_t r;
                if (const auto it = guid != 0 ? s.renderer_orphans.find(guid) : s.renderer_orphans.end();
                    it != s.renderer_orphans.end())
                {
                    r = std::move(it->second);
                    s.renderer_orphans.erase(it);
                    // compared below like any other: an equal component keeps its rows untouched
                }
                r.renderer.guid = guid;
                const bool fresh = r.renderer.first == table::NO_SLOT && r.hot.pending;
                add_renderer(s, e, std::move(r));
                // a new one resolves at once, later only when something it waits for finished loading
                const u32 i = static_cast<u32>(s.renderers.size()) - 1;
                if (fresh) { resolve(s, reg, e, s.renderers[i], s.renderer_hot[i], reg.get<mesh_renderer_t>(e)); }
            }
            s.added_renderers.clear();

            for (auto& [guid, o] : s.renderer_orphans)
            {
                release_instances(s, o.renderer.first, o.renderer.count);
                skinning::destroy(o.renderer.copy);
            }
            s.renderer_orphans.clear();

            for (const ecs::entity_t e : s.reskinned)
            {
                const u32 i = reg.valid(e) && reg.all_of<mesh_renderer_t>(e) ? find_index(s, e) : NO_INDEX;
                if (i != NO_INDEX)
                {
                    resolve(s, reg, e, s.renderers[i], s.renderer_hot[i], reg.get<mesh_renderer_t>(e));
                }
            }
            s.reskinned.clear();

            // pending ones try again when anything finished loading; a reload re-resolves whoever uses it
            const bool any_ready = !assets::ready_this_frame().empty();
            std::unordered_set<u64> reloaded;
            for (const asset_handle_t h : assets::reloaded_this_frame()) { reloaded.insert(h.guid); }

            // the pool and the snapshots walked in step; a structural change reorders the snapshots once
            auto& pool = reg.storage<mesh_renderer_t>();
            auto component = pool.rbegin();
            for (u32 i = 0; i < pool.size(); i++, ++component)
            {
                const ecs::entity_t e = pool[i];
                if (i >= s.renderers.size() || s.renderer_entities[i] != e)
                {
                    u32 j = find_index(s, e);
                    if (j == NO_INDEX)
                    {
                        render_scene_t::orphan_t r;
                        r.renderer.guid = guid_system::of(reg, e);
                        add_renderer(s, e, std::move(r));
                        j = static_cast<u32>(s.renderers.size()) - 1;
                        const mesh_renderer_t& added = pool.get(e);
                        resolve(s, reg, e, s.renderers[j], s.renderer_hot[j], added);
                    }
                    swap_renderers(s, i, j);
                }
#ifndef NDEBUG
                if (&*component != &pool.get(e))
                {
                    TAU_LOG_ERROR("RENDERER", "Mesh renderer pool walked out of order");
                }
#endif

                render_scene_t::renderer_hot_t& hot = s.renderer_hot[i];
                const mesh_renderer_t& mr = *component;
                bool again = (hot.pending && any_ready) || mr.mesh.handle.guid != hot.mesh ||
                             mr.materials.size() != hot.material_count || mr.casts_shadow != hot.casts_shadow ||
                             mr.contributes_gi != hot.contributes_gi ||
                             (hot.material_count > 0 && hash_materials(mr.materials) != hot.materials);
                if (!again && !reloaded.empty())
                {
                    const render_scene_t::renderer_t& r = s.renderers[i];
                    again = reloaded.contains(hot.mesh) ||
                            std::any_of(r.part_materials.begin(), r.part_materials.end(),
                                        [&](asset_handle_t h) { return reloaded.contains(h.guid); });
                }
                if (again) { resolve(s, reg, e, s.renderers[i], hot, mr); }
                // reloaded in place (same parts and rows): the GI sees it anew
                if (!reloaded.empty())
                {
                    const render_scene_t::renderer_t& r = s.renderers[i];
                    const bool reload = reloaded.contains(hot.mesh) ||
                                        std::any_of(r.part_materials.begin(), r.part_materials.end(),
                                                    [&](asset_handle_t h) { return reloaded.contains(h.guid); });
                    if (reload && r.first != table::NO_SLOT)
                    {
                        if (s.gi_reloaded.size() < r.first + r.count) { s.gi_reloaded.resize(r.first + r.count, 0); }
                        std::fill_n(s.gi_reloaded.begin() + r.first, r.count, u8(1));
                    }
                }
            }

            auto rows = table::lock(s.instances);

            // moves: the transform system's changed list
            for (const ecs::entity_t e : transform_system::changed(reg))
            {
                const u32 i = find_index(s, e);
                if (i == NO_INDEX || s.renderers[i].count == 0) { continue; }
                render_scene_t::renderer_t& r = s.renderers[i];
                const mat4 world = transform_system::shown_world_matrix(reg, e);
                const mat3x4 now = to_mat3x4(world);
                const mat3x4 normal = to_mat3x4(transpose(inverse(world)));
                for (u32 k = 0; k < r.count; k++)
                {
                    const u32 slot = r.first + k;
                    gpu::Instance* row = rows.row<gpu::Instance>(0, slot);
                    // recreated entities (Play / Stop) are in the list too: only a real change moves
                    if (std::memcmp(&now, &row->world, sizeof(now)) == 0) { continue; }
                    row->prev_world = row->world;
                    row->world = now;
                    row->normal = normal;
                    row->flags |= TAU_INSTANCE_MOVING;
                    // moved in the game, not by an edit: dynamic decals only from now on
                    if (s.simulating)
                    {
                        row->flags |= TAU_INSTANCE_DYNAMIC;
                        r.dynamic = true;
                    }
                    rows.mark_dirty(slot);
                    mark_moving(s, slot);
                }
            }

            // a jump under each teleported entity: no motion vectors for it, or last frame's transform carried along
            // (sync_view_data takes the camera, then clears the list)
            std::vector<ecs::entity_t> stack;
            for (const render_scene_t::teleport_t& t : s.teleported)
            {
                if (!reg.valid(t.entity)) { continue; }
                stack.assign(1, t.entity);
                while (!stack.empty())
                {
                    const ecs::entity_t e = stack.back();
                    stack.pop_back();
                    for (ecs::entity_t c = transform_system::first_child(reg, e); c != ecs::NULL_ENTITY;
                         c = transform_system::next_sibling(reg, c))
                    {
                        stack.push_back(c);
                    }
                    const u32 i = find_index(s, e);
                    if (i == NO_INDEX) { continue; }
                    for (u32 k = 0; k < s.renderers[i].count; k++)
                    {
                        const u32 slot = s.renderers[i].first + k;
                        gpu::Instance* row = rows.row<gpu::Instance>(0, slot);
                        row->prev_world = t.carried ? to_mat3x4(t.carry * from_mat3x4(row->prev_world)) : row->world;
                        rows.mark_dirty(slot);
                    }
                }
            }
        }

        // a new pose deforms the renderer's copy, the frame after once more so its previous positions catch up,
        // its rows carry TAU_INSTANCE_MOVING meanwhile (histories)
        void sync_deformed(render_scene_t& s, ecs::registry_t& reg)
        {
            ZoneScopedN("Deformed");
            auto view = reg.view<skinned_mesh_t, mesh_renderer_t>();
            for (const ecs::entity_t e : view)
            {
                const u32 i = find_index(s, e);
                if (i == NO_INDEX) { continue; }
                render_scene_t::renderer_t& r = s.renderers[i];
                if (r.copy.buffer == VK_NULL_HANDLE) { continue; }
                const skinned_mesh_t& sm = view.get<skinned_mesh_t>(e);
                const bool changed = sm.pose_version != r.copy.version || sm.morph_weights != r.copy.weights;
                if (!changed && !r.copy.settle) { continue; }
                r.copy.bounds_min = sm.bounds_min;
                r.copy.bounds_max = sm.bounds_max;
                const mesh_t* mesh = assets::get(view.get<mesh_renderer_t>(e).mesh);
                if (!mesh) { continue; }

                skinning::deform(r.copy, *mesh, sm.palette, sm.morph_weights);
                r.copy.settle = changed;
                r.copy.version = sm.pose_version;
                auto rows = table::lock(s.instances);
                for (u32 k = 0; k < r.count; k++)
                {
                    gpu::Instance* row = rows.row<gpu::Instance>(0, r.first + k);
                    row->flags |= TAU_INSTANCE_MOVING;
                    rows.mark_dirty(r.first + k);
                    mark_moving(s, r.first + k);
                }
            }
        }

        // each clip_plane_t's world plane into the rows of the renderers under it (one further down decides for its
        // own subtree); the slots no longer under one lose the flag
        void sync_clip_planes(render_scene_t& s, ecs::registry_t& reg)
        {
            const auto view = reg.view<clip_plane_t>();
            if (s.clipped.empty() && view.begin() == view.end()) { return; }
            ZoneScopedN("Clip planes");
            std::vector<u32> last = std::move(s.clipped);
            s.clipped.clear();
            auto rows = table::lock(s.instances);
            std::vector<ecs::entity_t> stack;
            for (auto [e, c] : view.each())
            {
                if (!c.enabled || !reg.valid(c.plane) || !reg.all_of<transform_t>(c.plane)) { continue; }
                const mat4 m = transform_system::shown_world_matrix(reg, c.plane);
                const vec3 n = normalize(m[2].xyz());
                const vec4 plane = vec4(n, -dot(n, m[3].xyz()));
                stack.assign(1, e);
                while (!stack.empty())
                {
                    const ecs::entity_t x = stack.back();
                    stack.pop_back();
                    for (ecs::entity_t ch = transform_system::first_child(reg, x); ch != ecs::NULL_ENTITY;
                         ch = transform_system::next_sibling(reg, ch))
                    {
                        if (!reg.all_of<clip_plane_t>(ch)) { stack.push_back(ch); }
                    }
                    const u32 i = find_index(s, x);
                    if (i == NO_INDEX) { continue; }
                    for (u32 k = 0; k < s.renderers[i].count; k++)
                    {
                        const u32 slot = s.renderers[i].first + k;
                        gpu::Instance* row = rows.row<gpu::Instance>(0, slot);
                        vec4* at = rows.row<vec4>(3, slot);
                        s.clipped.push_back(slot);
                        if ((row->flags & TAU_INSTANCE_CLIPPED) != 0 && std::memcmp(at, &plane, sizeof(plane)) == 0)
                        {
                            continue;
                        }
                        row->flags |= TAU_INSTANCE_CLIPPED;
                        *at = plane;
                        rows.mark_dirty(slot);
                    }
                }
            }
            std::sort(s.clipped.begin(), s.clipped.end());
            for (const u32 slot : last)
            {
                if (std::binary_search(s.clipped.begin(), s.clipped.end(), slot) || slot >= rows.slots()) { continue; }
                gpu::Instance* row = rows.row<gpu::Instance>(0, slot);
                if ((row->flags & TAU_INSTANCE_CLIPPED) == 0) { continue; }
                row->flags &= ~TAU_INSTANCE_CLIPPED;
                rows.mark_dirty(slot);
            }
        }

        // simulation stopped: the instances it moved are static again
        void reset_dynamic(render_scene_t& s)
        {
            auto rows = table::lock(s.instances);
            const auto reset = [&](render_scene_t::renderer_t& r)
            {
                if (!r.dynamic) { return; }
                r.dynamic = false;
                for (u32 k = 0; k < r.count; k++)
                {
                    gpu::Instance* row = rows.row<gpu::Instance>(0, r.first + k);
                    if ((row->flags & TAU_INSTANCE_DEFORMED) == 0) { row->flags &= ~TAU_INSTANCE_DYNAMIC; }
                    rows.mark_dirty(r.first + k);
                }
            };
            for (render_scene_t::renderer_t& r : s.renderers) { reset(r); }
            // Stop recreates the entities: they take these back
            for (auto& [guid, o] : s.renderer_orphans) { reset(o.renderer); }
        }

        // the frame after a move the previous matrix catches up; the flag goes after MOVING_FRAMES, and a mover that
        // settles leaves the GI a box over its last stretch (the anchor) and where it stopped
        void age_moving(render_scene_t& s)
        {
            if (s.moving.empty()) { return; }
            auto rows = table::lock(s.instances);
            for (const u32 slot : s.moving)
            {
                const u8 left = --s.moving_left[slot];
                gpu::Instance* row = rows.row<gpu::Instance>(0, slot);
                render_scene_t::move_anchor_t* anchor = slot < s.move_anchors.size() ? &s.move_anchors[slot] : nullptr;
                if (left == 0 && anchor && anchor->active)
                {
                    anchor->active = false;
                    const gpu::CullRecord& cull = *rows.row<gpu::CullRecord>(2, slot);
                    if (cull.bucket != TAU_CULL_BUCKET_NONE && (row->flags & TAU_INSTANCE_REMOVED) == 0)
                    {
                        const vec3 size = cull.aabb_max - cull.aabb_min;
                        render_scene_t::gi_change_t c = {cull.aabb_min, cull.aabb_max,
                                                         std::max({size.x, size.y, size.z})};
                        grow(c.lo, c.hi, anchor->lo, anchor->hi);
                        s.gi_changes.push_back(c);
                    }
                }
                if ((row->flags & TAU_INSTANCE_REMOVED) != 0) { continue; }
                row->prev_world = row->world;
                if (left == 0) { row->flags &= ~TAU_INSTANCE_MOVING; }
                rows.mark_dirty(slot);
            }
            std::erase_if(s.moving, [&](u32 slot) { return s.moving_left[slot] == 0; });
        }

        void add_lights(render_scene_t& s, ecs::registry_t& reg)
        {
            for (const ecs::entity_t e : s.added_lights)
            {
                if (!reg.valid(e) || !reg.all_of<light_t>(e) || s.light_states.contains(e)) { continue; }
                const u64 guid = guid_system::of(reg, e);
                render_scene_t::light_state_t st;
                if (const auto it = guid != 0 ? s.light_orphans.find(guid) : s.light_orphans.end();
                    it != s.light_orphans.end())
                {
                    st = it->second;
                    // flicker::sync sets them anew
                    st.level = st.steady = 1.0f;
                    s.light_orphans.erase(it);
                }
                st.guid = guid;
                if (st.slot == table::NO_SLOT && reg.get<light_t>(e).type != light_type_e::DIRECTIONAL)
                {
                    st.slot = table::alloc(s.lights, 1);
                    st.built_hash = 0;
                }
                s.light_states[e] = st;
            }
            s.added_lights.clear();
            for (auto& [guid, st] : s.light_orphans) { release_light(s, st.slot); }
            s.light_orphans.clear();
        }

        void sync_lights(render_scene_t& s, ecs::registry_t& reg)
        {
            ZoneScopedN("Lights");

            environment_t env;
            if (const auto envs = reg.view<environment_t>(); envs.begin() != envs.end())
            {
                env = envs.get<environment_t>(*envs.begin());
            }
            s.environment = {};
            s.environment.sky_radiance = env.sky_color * env.sky_intensity;
            s.environment.sky_texture = env.sky_texture;
            s.environment.sky_rotation = radians(env.sky_rotation);
            s.environment.shadow_distance = env.shadow_distance;
            s.environment.probe_spacing = env.probe_spacing;
            s.environment.fog_density = std::max(env.fog_density, 0.0f);
            s.environment.fog_falloff = std::max(env.fog_falloff, 0.0f);
            s.environment.fog_base_height = env.fog_base_height;
            s.environment.fog_albedo = env.fog_albedo;
            s.environment.fog_anisotropy = std::clamp(env.fog_anisotropy, -0.95f, 0.95f);
            s.environment.fog_emission = env.fog_emission_color * std::max(env.fog_emission, 0.0f);
            s.environment.fog_distance = std::max(env.fog_distance, 1.0f);

            // a handful: compared every frame
            s.dir_light = {};
            f32 dir_light_luminance = -1.0f;
            const auto dir_light_of = [&](const light_t& l, const mat4& world) -> scene_dir_light_t
            {
                return {true,
                        normalize(world[2].xyz()),
                        l.color * l.intensity,
                        l.shadows == light_shadows_e::ON,
                        std::cos(radians(std::max(l.angular_diameter, 0.0f) * 0.5f)),
                        std::max(l.volumetric, 0.0f)};
            };
            s.area_lights = 0;
            for (auto& [e, st] : s.light_states)
            {
                const light_t& l = reg.get<light_t>(e);
                const mat4 world = transform_system::shown_world_matrix(reg, e);
                if (l.type == light_type_e::RECT || l.type == light_type_e::TUBE) { s.area_lights++; }
                if (l.type == light_type_e::DIRECTIONAL)
                {
                    if (st.slot != table::NO_SLOT)
                    {
                        release_light(s, st.slot);
                        st.slot = table::NO_SLOT;
                    }
                    if (e == env.dir_light)
                    {
                        s.dir_light = dir_light_of(l, world);
                        dir_light_luminance = INFINITY;
                    }
                    else if (const f32 lum = dot(l.color, vec3(0.2126f, 0.7152f, 0.0722f)) * l.intensity;
                             lum > dir_light_luminance)
                    {
                        s.dir_light = dir_light_of(l, world);
                        dir_light_luminance = lum;
                    }
                    continue;
                }
                if (st.slot == table::NO_SLOT)
                {
                    st.slot = table::alloc(s.lights, 1);
                    st.built_hash = 0;
                }
                if (light_hash(l, world, st.steady) != st.built_hash) { write_light(s, st, l, world); }
                else if (st.level != st.shown) { dim_light(s, st); }
            }
        }

        void sync_gi_volumes(render_scene_t& s, ecs::registry_t& reg)
        {
            s.gi_volumes.clear();
            for (auto [e, v, t] : reg.view<irradiance_volume_t, transform_t>().each())
            {
                render_scene_t::gi_volume_t out;
                const u64 guid = guid_system::of(reg, e);
                out.key = guid != 0 ? guid : (u64(static_cast<u32>(e)) | (1ull << 63));
                out.world = transform_system::shown_world_matrix(reg, e);
                const u32 in[3] = {v.probes_x, v.probes_y, v.probes_z};
                for (i32 k = 0; k < 3; k++)
                {
                    out.dims[k] = std::clamp(in[k], TAU_GI_VOLUME_MIN_DIM, TAU_GI_VOLUME_MAX_DIM);
                }
                s.gi_volumes.push_back(out);
            }
        }

        void sync_refl_probes(render_scene_t& s, ecs::registry_t& reg)
        {
            s.refl_probes.clear();
            for (auto [e, p, t] : reg.view<reflection_probe_t, transform_t>().each())
            {
                render_scene_t::refl_probe_t out;
                const u64 guid = guid_system::of(reg, e);
                out.key = guid != 0 ? guid : (u64(static_cast<u32>(e)) | (1ull << 63));
                const mat4 world = transform_system::shown_world_matrix(reg, e);
                out.box_to_world = world;
                for (i32 k = 0; k < 3; k++) { out.box_to_world[k] = world[k] * 0.5f; }
                // the offset along the box's axes, unscaled
                out.capture = world[3].xyz();
                const f32 offset[3] = {p.capture_offset.x, p.capture_offset.y, p.capture_offset.z};
                for (i32 k = 0; k < 3; k++)
                {
                    const vec3 axis = world[k].xyz();
                    const f32 len = length(axis);
                    if (len > 0.0f) { out.capture = out.capture + axis * (offset[k] / len); }
                }
                out.fade = std::max(p.fade, 0.0f);
                s.refl_probes.push_back(out);
            }
        }

        // the dense volume's box: its voxels (voxel_size per axis), its bake inputs
        void derive_dense(render_scene_t::dense_volume_t& out, const fog_volume_t& v, const gpu::FogVolume& a,
                          const mat4& box)
        {
            const f32 voxel = std::max(v.voxel_size, 0.01f);
            const u32 most = v.mode == fog_mode_e::SIMULATED ? TAU_FOG_SIM_MAX_VOXELS : TAU_FOG_DENSE_MAX_VOXELS;
            f32 largest = 0.0f;
            for (i32 k = 0; k < 3; k++)
            {
                const f32 len = 2.0f * length(box[k].xyz());
                out.dims[k] = std::clamp(static_cast<u32>(std::ceil(len / voxel)), 2u, most);
                largest = std::max(largest, len / static_cast<f32>(out.dims[k]));
            }
            gpu::FogDenseVolume& d = out.gpu;
            std::copy_n(a.world_to_local, 3, d.world_to_local);
            d.albedo = a.albedo;
            d.density = a.density;
            d.emission = a.emission;
            d.anisotropy = a.anisotropy;
            d.aabb_lo = a.aabb_lo;
            d.aabb_hi = a.aabb_hi;
            d.dims = {out.dims[0], out.dims[1], out.dims[2]};
            d.voxel = largest;
            out.box_to_world = box;
            out.shape = a.shape;
            out.edge = a.edge;
            out.frequency = a.noise_freq;
            out.amount = a.noise_amount;
            out.coverage = std::clamp(v.coverage, 0.0f, 1.0f);
            out.detail = std::clamp(v.detail, 0.0f, 1.0f);
            out.height_gradient = std::clamp(v.height_gradient, 0.0f, 1.0f);
            out.octaves = std::clamp(v.octaves, 1u, 6u);
            out.wind = v.wind;
            out.evolution = v.evolution;
            if (v.mode == fog_mode_e::SIMULATED)
            {
                out.simulation = {.on = true,
                                  .cell = v.cell_size,
                                  .weight = v.weight,
                                  .friction = v.friction,
                                  .drag = v.drag,
                                  .fade = v.fade_time,
                                  .prewarm = v.prewarm};
            }
            // the density too: the light's grids hold its extinction
            const f32 fields[] = {out.edge,   out.frequency,       out.amount, out.coverage,
                                  out.detail, out.height_gradient, a.density};
            u64 h = hash_bytes64(1469598103934665603ull, &box, sizeof(box));
            h = hash_bytes64(h, out.dims, sizeof(out.dims));
            h = hash_bytes64(h, fields, sizeof(fields));
            h = hash_bytes64(h, &out.octaves, sizeof(out.octaves));
            out.hash = hash_bytes64(h, &out.shape, sizeof(out.shape));
        }

        // the [-1, 1]^3 of the box (the unit cube scaled by the transform) to world, inverted into rows; world bounds
        // of the box (an ellipsoid's are inside them)
        void sync_fog_volumes(render_scene_t& s, const world_t& world, ecs::registry_t& reg)
        {
            s.fog_volumes.clear();
            s.dense_volumes.clear();
            s.fog_sources.clear();
            s.fog_time += world.simulating() ? world.tick().dt : time::get_dt();
            for (auto [e, v, t] : reg.view<fog_volume_t, transform_t>().each())
            {
                // a simulated one goes on unseen
                if (v.density <= 0.0f && v.mode != fog_mode_e::SIMULATED) { continue; }
                mat4 box = transform_system::shown_world_matrix(reg, e);
                for (i32 k = 0; k < 3; k++) { box[k] = box[k] * 0.5f; }
                if (std::abs(dot(box[0].xyz(), cross(box[1].xyz(), box[2].xyz()))) < 1e-12f) { continue; }
                const mat4 inv = inverse(box);
                gpu::FogVolume out = {};
                for (i32 r = 0; r < 3; r++) { out.world_to_local[r] = {inv[0][r], inv[1][r], inv[2][r], inv[3][r]}; }
                const vec3 c = box[3].xyz();
                vec3 half = {};
                for (i32 k = 0; k < 3; k++)
                {
                    const vec3 a = box[k].xyz();
                    half = half + vec3(std::abs(a.x), std::abs(a.y), std::abs(a.z));
                }
                out.aabb_lo = c - half;
                out.aabb_hi = c + half;
                out.density = std::max(v.density, 0.0f);
                out.albedo = v.albedo;
                out.emission = v.emission_color * std::max(v.emission, 0.0f);
                out.anisotropy = std::clamp(v.anisotropy, -0.95f, 0.95f);
                out.edge = std::max(v.edge, 0.0f);
                out.shape = v.shape == fog_shape_e::ELLIPSOID ? TAU_FOG_SHAPE_ELLIPSOID : TAU_FOG_SHAPE_BOX;
                out.noise_freq = std::max(v.noise_frequency, 0.0f);
                out.noise_amount = std::clamp(v.noise_amount, 0.0f, 1.0f);
                if (v.mode == fog_mode_e::ANALYTIC)
                {
                    s.fog_volumes.push_back(out);
                    continue;
                }
                if (s.dense_volumes.size() >= TAU_FOG_DENSE_MAX)
                {
                    static bool reported = false;
                    if (!std::exchange(reported, true))
                    {
                        TAU_LOG_WARN("RENDERER",
                                     "More than {} dense fog volumes: the rest are not drawn (the lights' "
                                     "masks hold 32)",
                                     TAU_FOG_DENSE_MAX);
                    }
                    continue;
                }
                render_scene_t::dense_volume_t& d = s.dense_volumes.emplace_back();
                const u64 guid = guid_system::of(reg, e);
                d.key = guid != 0 ? guid : (u64(static_cast<u32>(e)) | (1ull << 63));
                derive_dense(d, v, out, box);
            }
            for (auto [e, v, t] : reg.view<fog_source_t, transform_t>().each())
            {
                if (v.amount == 0.0f) { continue; }
                mat4 box = transform_system::shown_world_matrix(reg, e);
                for (i32 k = 0; k < 3; k++) { box[k] = box[k] * 0.5f; }
                const f32 volume = dot(box[0].xyz(), cross(box[1].xyz(), box[2].xyz()));
                if (std::abs(volume) < 1e-12f) { continue; }
                const mat4 inv = inverse(box);
                gpu::FogSource& out = s.fog_sources.emplace_back();
                for (i32 r = 0; r < 3; r++) { out.world_to_local[r] = {inv[0][r], inv[1][r], inv[2][r], inv[3][r]}; }
                // the amount over the volume it fills, less towards its edge: both shapes grow with the distance cubed
                const f32 edge = std::clamp(v.edge, 1e-3f, 1.0f);
                const f32 core = (1.0f - edge) * (1.0f - edge) * (1.0f - edge);
                const f32 filled = core + (0.25f - core * (0.25f + 0.75f * edge)) / edge;
                const f32 round = v.shape == fog_shape_e::ELLIPSOID ? std::numbers::pi_v<f32> / 6.0f : 1.0f;
                out.rate = v.amount / (8.0f * std::abs(volume) * round * filled);
                out.inv_edge = 1.0f / edge;
                out.shape = v.shape == fog_shape_e::ELLIPSOID ? TAU_FOG_SHAPE_ELLIPSOID : TAU_FOG_SHAPE_BOX;
            }
        }

        void sync_view_links(render_scene_t& s, ecs::registry_t& reg)
        {
            std::vector<scene_view_link_t> last = std::move(s.view_links);
            s.view_links.clear();
            for (auto [e, link] : reg.view<view_link_t>().each())
            {
                if (!link.enabled || !reg.valid(link.exit) || !reg.all_of<transform_t>(link.exit)) { continue; }
                const u32 i = find_index(s, e);
                if (i == NO_INDEX || s.renderers[i].count == 0) { continue; }
                const mesh_t* mesh = assets::get(reg.get<mesh_renderer_t>(e).mesh);
                if (!mesh) { continue; }
                const mat4 world = transform_system::shown_world_matrix(reg, e);
                const mat4 surface = view_link_frame(world);
                scene_view_link_t& out = s.view_links.emplace_back();
                const u64 guid = guid_system::of(reg, e);
                out.key = guid != 0 ? guid : (u64(static_cast<u32>(e)) | (1ull << 63));
                out.through = view_link_through(world, transform_system::shown_world_matrix(reg, link.exit));
                out.prev_through = out.through;
                for (const scene_view_link_t& l : last)
                {
                    if (l.key == out.key) { out.prev_through = l.through; }
                }
                out.center = surface[3].xyz();
                out.normal = surface[2].xyz();
                vec3 lo = {1e30f, 1e30f, 1e30f};
                vec3 hi = {-1e30f, -1e30f, -1e30f};
                for (const mesh_part_t& p : mesh->parts)
                {
                    for (i32 k = 0; k < 3; k++)
                    {
                        lo[k] = std::min(lo[k], p.aabb_min[k]);
                        hi[k] = std::max(hi[k], p.aabb_max[k]);
                    }
                }
                const vec3 local[4] = {
                    {lo.x, lo.y, 0.0f},
                    {hi.x, lo.y, 0.0f},
                    {hi.x, hi.y, 0.0f},
                    {lo.x, hi.y, 0.0f}
                };
                for (u32 c = 0; c < 4; c++) { out.corners[c] = transform_point(world, local[c]); }
                out.first_slot = s.renderers[i].first;
                out.slot_count = s.renderers[i].count;
            }
        }

        // a rigid transform that moves nothing (rounding aside)
        bool rigid_identity(const mat4& m)
        {
            for (i32 c = 0; c < 3; c++)
            {
                for (i32 r = 0; r < 3; r++)
                {
                    if (std::abs(m[c][r] - (c == r ? 1.0f : 0.0f)) > 1e-4f) { return false; }
                }
            }
            return length(m[3].xyz()) < 1e-3f;
        }

        void sync_view_data(render_scene_t& s, world_t& world)
        {
            ecs::registry_t& reg = world.registry;
            s.camera = {};
            const ecs::entity_t cam = camera_system::active(world).id;
            if (cam != ecs::NULL_ENTITY)
            {
                const camera_t& c = reg.get<camera_t>(cam);
                const mat4 pose = transform_system::shown_world_matrix(reg, cam);
                s.camera.valid = true;
                // looks down its -Z
                s.camera.position = translation_of(pose);
                s.camera.forward = -pose[2].xyz();
                s.camera.up = pose[1].xyz();
                s.camera.fov_deg = c.fov_deg;
                s.camera.near_plane = c.near_plane;
                s.camera.profile = c.profile;
                s.camera.effects = c.effects;
                s.camera.entity_key = u64(ecs::get_entity_id(cam)) + 1;
                // teleported with an ancestor or itself: the carries in order, a cut among them wins
                for (const render_scene_t::teleport_t& t : s.teleported)
                {
                    ecs::entity_t a = cam;
                    while (a != ecs::NULL_ENTITY && a != t.entity) { a = transform_system::parent(reg, a); }
                    if (a == ecs::NULL_ENTITY) { continue; }
                    if (!t.carried) { s.camera.cut = true; }
                    else
                    {
                        s.camera.carry = s.camera.carried ? t.carry * s.camera.carry : t.carry;
                    }
                    s.camera.carried = !s.camera.cut;
                }
                // carries that cancel (carried there and back within the frame): no jump at all
                if (s.camera.carried && rigid_identity(s.camera.carry)) { s.camera.carried = false; }
            }
            s.teleported.clear();

            // as the fog volumes' boxes; a local box without volume is left out
            s.profile_volumes.clear();
            for (auto [e, v, t] : reg.view<profile_volume_t, transform_t>().each())
            {
                scene_profile_volume_t out = {.profile = v.profile,
                                              .effect_overrides = v.effect_overrides,
                                              .is_global = v.is_global,
                                              .blend_distance = v.blend_distance,
                                              .weight = v.weight,
                                              .priority = v.priority};
                if (!v.is_global)
                {
                    mat4 box = transform_system::shown_world_matrix(reg, e);
                    for (i32 k = 0; k < 3; k++) { box[k] = box[k] * 0.5f; }
                    if (std::abs(dot(box[0].xyz(), cross(box[1].xyz(), box[2].xyz()))) < 1e-12f) { continue; }
                    const mat4 inv = inverse(box);
                    for (i32 r = 0; r < 3; r++)
                    {
                        out.world_to_box[r] = {inv[0][r], inv[1][r], inv[2][r], inv[3][r]};
                        out.half_size[r] = length(box[r].xyz());
                    }
                }
                s.profile_volumes.push_back(std::move(out));
            }
        }

        // an instance row as the TLAS sees it; zero (inactive) when removed or without a BLAS yet
        VkAccelerationStructureInstanceKHR tlas_row(const geometry::parts_lock_t& parts,
                                                    const materials::rows_lock_t& material_rows,
                                                    const gpu::Instance& inst, u32 slot)
        {
            VkAccelerationStructureInstanceKHR out = {};
            if ((inst.flags & TAU_INSTANCE_REMOVED) != 0) { return out; }
            const VkDeviceAddress blas = parts.trace_root(inst.part);
            if (blas == 0) { return out; }
            static_assert(sizeof(out.transform) == sizeof(inst.world));
            std::memcpy(&out.transform, &inst.world, sizeof(out.transform));
            const u32 domain = material_rows.flags(inst.material) & TAU_MATERIAL_DOMAIN_MASK;
            out.instanceCustomIndex = slot;
            out.mask = domain == TAU_MATERIAL_DOMAIN_TRANSPARENT ? TAU_RAY_MASK_TRANSPARENT : TAU_RAY_MASK_OPAQUE;
            if (out.mask == TAU_RAY_MASK_OPAQUE)
            {
                if ((inst.flags & TAU_INSTANCE_NO_SHADOW) == 0) { out.mask |= TAU_RAY_MASK_SHADOW; }
                if ((inst.flags & TAU_INSTANCE_NO_GI) == 0) { out.mask |= TAU_RAY_MASK_GI; }
            }
            if ((inst.flags & (TAU_INSTANCE_SWAYS | TAU_INSTANCE_RAYS_ONLY)) == 0) { out.mask |= TAU_RAY_MASK_AIR; }
            // masked: candidates for the tracer's alpha test
            out.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR |
                        (domain == TAU_MATERIAL_DOMAIN_MASKED ? VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR
                                                              : VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR);
            out.accelerationStructureReference = blas;
            return out;
        }

        // a glowing instance's change below this share is not told to the GI until it adds up
        constexpr f32 GLOW_STEP = 0.05f;

        f32 brightest(const vec3& c) { return std::max({c.x, c.y, c.z}); }

        // the largest face of its world box (m^2)
        f32 largest_face(const gpu::CullRecord& cull)
        {
            const vec3 d = cull.aabb_max - cull.aabb_min;
            return std::max({d.x * d.y, d.y * d.z, d.z * d.x});
        }

        // what the cached cascades redraw of a caster that changed: where it was and where it is, one box while they
        // touch
        void add_caster_boxes(render_scene_t& s, const gpu::CullRecord& was, const gpu::CullRecord& is)
        {
            const bool had = was.bucket != TAU_CULL_BUCKET_NONE;
            const bool has = is.bucket != TAU_CULL_BUCKET_NONE;
            render_scene_t::caster_box_t both;
            bool touch = had && has;
            for (i32 k = 0; k < 3; k++)
            {
                both.lo[k] = std::min(was.aabb_min[k], is.aabb_min[k]);
                both.hi[k] = std::max(was.aabb_max[k], is.aabb_max[k]);
                touch = touch && was.aabb_min[k] <= is.aabb_max[k] && is.aabb_min[k] <= was.aabb_max[k];
            }
            if (touch)
            {
                s.caster_boxes.push_back(both);
                return;
            }
            if (had) { s.caster_boxes.push_back({was.aabb_min, was.aabb_max}); }
            if (has) { s.caster_boxes.push_back({is.aabb_min, is.aabb_max}); }
        }

        // a glowing instance lights its surroundings: a change or a move is told to the GI like a light's
        void tell_glow(render_scene_t& s, u32 slot, const vec3& glow, bool moved, const gpu::CullRecord& was,
                       const gpu::CullRecord& is)
        {
            const f32 power = brightest(glow);
            const f32 told = brightest(s.gi_power[slot]);
            const vec3 d = glow - s.gi_power[slot];
            const bool changed = std::max(brightest(d), brightest(-d)) > GLOW_STEP * std::max(power, told);
            if (!changed && !(moved && power > 0.0f)) { return; }

            if (told > 0.0f && was.bucket != TAU_CULL_BUCKET_NONE)
            {
                s.gi_changes.push_back({.lo = was.aabb_min, .hi = was.aabb_max, .power = std::max(told, power)});
            }
            if (power > 0.0f) { s.gi_changes.push_back({.lo = is.aabb_min, .hi = is.aabb_max, .power = power}); }
            s.gi_power[slot] = glow;
        }

        // the culling side of an instance row: world box (grown by margin), bucket, scale
        gpu::CullRecord cull_record(const geometry::parts_lock_t& parts, const materials::rows_lock_t& material_rows,
                                    const gpu::Instance& inst, f32 margin)
        {
            gpu::CullRecord out = {};
            out.bucket = TAU_CULL_BUCKET_NONE;
            if ((inst.flags & (TAU_INSTANCE_REMOVED | TAU_INSTANCE_RAYS_ONLY)) != 0) { return out; }
            const geometry::part_cull_t part = parts.cull(inst.part);
            if (part.meshlets == 0) { return out; }
            const gpu::MaterialRow row = material_rows.row(inst.material);
            const u32 domain = row.flags & TAU_MATERIAL_DOMAIN_MASK;
            // transparent: transparency.h draws them, decals: decals.h
            if (domain == TAU_MATERIAL_DOMAIN_TRANSPARENT || domain == TAU_MATERIAL_DOMAIN_DECAL) { return out; }

            const vec4* m = inst.world.rows;
            const vec3 center = (part.aabb_min + part.aabb_max) * 0.5f;
            const vec3 half = (part.aabb_max - part.aabb_min) * 0.5f;
            vec3 axis_sq = {};
            for (i32 r = 0; r < 3; r++)
            {
                const vec3 row3 = {m[r].x, m[r].y, m[r].z};
                const f32 c = dot(row3, center) + m[r].w;
                const f32 e = std::abs(row3.x) * half.x + std::abs(row3.y) * half.y + std::abs(row3.z) * half.z;
                out.aabb_min[r] = c - e - margin;
                out.aabb_max[r] = c + e + margin;
                axis_sq.x += row3.x * row3.x;
                axis_sq.y += row3.y * row3.y;
                axis_sq.z += row3.z * row3.z;
            }
            const f32 lo = std::sqrt(std::min({axis_sq.x, axis_sq.y, axis_sq.z}));
            const f32 hi = std::sqrt(std::max({axis_sq.x, axis_sq.y, axis_sq.z}));
            out.scale = hi;
            out.meshlets = part.meshlets;
            if ((inst.flags & TAU_INSTANCE_DEFORMED) != 0) { out.flags |= TAU_CULL_DEFORMED; }
            if ((inst.flags & TAU_INSTANCE_SWAYS) != 0) { out.flags |= TAU_CULL_SWAYS; }
            if (hi - lo > hi * 1e-3f) { out.flags |= TAU_CULL_NON_UNIFORM; }

            const f32 det = m[0].x * (m[1].y * m[2].z - m[1].z * m[2].y) -
                            m[0].y * (m[1].x * m[2].z - m[1].z * m[2].x) + m[0].z * (m[1].x * m[2].y - m[1].y * m[2].x);
            const u32 mode = (row.flags & TAU_MATERIAL_DOUBLE_SIDED) != 0 ? TAU_CULL_TWO_SIDED_MODE
                             : det < 0.0f                                 ? 1u
                                                                          : 0u;
            // a masked material without a class has no alpha test
            const bool masked = domain == TAU_MATERIAL_DOMAIN_MASKED && row.material_class < TAU_MATERIAL_CLASS_MAX;
            const u32 kind = (inst.flags & TAU_INSTANCE_CLIPPED) != 0 ? TAU_CULL_KIND_CLIPPED
                             : masked                                 ? 1u + row.material_class
                                                                      : 0u;
            out.bucket = mode * TAU_CULL_KINDS + kind;
            return out;
        }

        // software rays: an instance's world box for the top level, a deformed copy's from its pose's bounds
        bvh::box_t trace_box(const render_scene_t& s, const geometry::parts_lock_t& parts, const gpu::Instance& inst,
                             u32 slot)
        {
            const geometry::part_cull_t part = parts.cull(inst.part);
            vec3 lo = part.aabb_min;
            vec3 hi = part.aabb_max;
            if ((inst.flags & TAU_INSTANCE_DEFORMED) != 0 && slot < s.slot_owner.size())
            {
                const u32 i = find_index(s, s.slot_owner[slot]);
                if (i != NO_INDEX && s.renderers[i].copy.bounds_min.x <= s.renderers[i].copy.bounds_max.x)
                {
                    lo = s.renderers[i].copy.bounds_min;
                    hi = s.renderers[i].copy.bounds_max;
                }
            }
            const vec4* m = inst.world.rows;
            const vec3 center = (lo + hi) * 0.5f;
            const vec3 half = (hi - lo) * 0.5f;
            bvh::box_t out;
            for (i32 r = 0; r < 3; r++)
            {
                const f32 c = m[r].x * center.x + m[r].y * center.y + m[r].z * center.z + m[r].w;
                const f32 e = std::abs(m[r].x) * half.x + std::abs(m[r].y) * half.y + std::abs(m[r].z) * half.z;
                out.lo[r] = c - e;
                out.hi[r] = c + e;
            }
            return out;
        }

        // drawn by transparency.h
        bool transparent_row(const geometry::parts_lock_t& parts, const materials::rows_lock_t& material_rows,
                             const gpu::Instance& inst)
        {
            if ((inst.flags & (TAU_INSTANCE_REMOVED | TAU_INSTANCE_RAYS_ONLY)) != 0) { return false; }
            if ((material_rows.flags(inst.material) & TAU_MATERIAL_DOMAIN_MASK) != TAU_MATERIAL_DOMAIN_TRANSPARENT)
            {
                return false;
            }
            return parts.cull(inst.part).level0_meshlets > 0;
        }

        void list_transparent(render_scene_t& s, u32 slot, bool listed)
        {
            if (s.transparent_at.size() <= slot) { s.transparent_at.resize(slot + 1, 0); }
            if ((s.transparent_at[slot] != 0) == listed) { return; }
            s.transparent_at[slot] = listed ? 1 : 0;
            if (listed) { s.transparent.push_back(slot); }
            else
            {
                s.transparent.erase(std::find(s.transparent.begin(), s.transparent.end(), slot));
            }
        }

        void count_cull(render_scene_t& s, const gpu::CullRecord& r, i64 sign)
        {
            if (r.bucket >= TAU_CULL_BUCKETS || r.meshlets == 0) { return; }
            s.cull_meshlets[r.bucket] = static_cast<u32>(s.cull_meshlets[r.bucket] + sign * r.meshlets);
            s.cull_batches = static_cast<u64>(static_cast<i64>(s.cull_batches) +
                                              sign * ((r.meshlets + TAU_CULL_BATCH - 1) / TAU_CULL_BATCH));
        }

        // re-derives the TLAS rows of the slots written this frame and of the instances whose BLAS or material row
        // changed; every row only when a change log no longer reaches back
        // anything but a transform change needs a rebuild, a transform change alone a refit
        void derive_tlas_rows(render_scene_t& s, u32 boost_frames)
        {
            ZoneScoped;
            bool any_cull = false;
            bool blas_complete = false;
            bool material_complete = false;
            s.derive_ids.clear();
            s.caster_changes.clear();
            s.caster_boxes.clear();
            s.derives++;
            s.tlas_blas_cursor = geometry::trace_changed_since(s.tlas_blas_cursor, s.derive_ids, blas_complete);
            const size_t blas_ids = s.derive_ids.size();
            s.tlas_material_cursor = materials::changed_since(s.tlas_material_cursor, s.derive_ids, material_complete);

            table::table_t& t = s.instances;
            auto rows = table::lock(t);
            const geometry::parts_lock_t parts = geometry::lock_parts();
            const materials::rows_lock_t material_rows = materials::lock_rows();
            if (s.gi_keys.size() < t.slots) { s.gi_keys.resize(t.slots, 0); }
            if (s.gi_power.size() < t.slots) { s.gi_power.resize(t.slots); }
            const materials::emission_lock_t emission = materials::lock_emission();
            if (s.gi_reloaded.size() < t.slots) { s.gi_reloaded.resize(t.slots, 0); }
            if (s.move_anchors.size() < t.slots) { s.move_anchors.resize(t.slots); }
            if (!ctx.caps.ray_query && s.trace_boxes.size() < t.slots) { s.trace_boxes.resize(t.slots); }
            if (s.clip_derived.size() < t.slots) { s.clip_derived.resize(t.slots, vec4{}); }
            if (s.cutouts.size() < t.slots) { s.cutouts.resize(t.slots, 0); }
            const u64 window = std::max(boost_frames, 1u);
            // edited: its material row changed in place
            auto derive = [&](u32 slot, bool edited)
            {
                const gpu::Instance& inst = *rows.row<gpu::Instance>(0, slot);
                gpu::CullRecord* const cull_at = rows.row<gpu::CullRecord>(2, slot);
                const f32 margin = (inst.flags & TAU_INSTANCE_SWAYS) != 0
                                       ? sway::margin(s, {rows.row<gpu::Instance>(0, 0), t.slots}, inst.deform)
                                       : 0.0f;
                const gpu::CullRecord cull = cull_record(parts, material_rows, inst, margin);
                const gpu::CullRecord old_cull = *cull_at;
                list_transparent(s, slot, transparent_row(parts, material_rows, inst));
                const bool cull_changed = std::memcmp(cull_at, &cull, sizeof(cull)) != 0;
                const bool box_changed = cull_changed && (std::memcmp(&cull_at->aabb_min, &cull.aabb_min, 12) != 0 ||
                                                          std::memcmp(&cull_at->aabb_max, &cull.aabb_max, 12) != 0);
                if (cull_changed)
                {
                    count_cull(s, *cull_at, -1);
                    count_cull(s, cull, 1);
                    *cull_at = cull;
                    any_cull = true;
                    s.casters_version++;
                }
                VkAccelerationStructureInstanceKHR* const at = rows.row<VkAccelerationStructureInstanceKHR>(1, slot);
                VkAccelerationStructureInstanceKHR next = tlas_row(parts, material_rows, inst, slot);
                const u64 key = cull.bucket != TAU_CULL_BUCKET_NONE ? gi_key(inst, next) : 0;
                // its row for rays stands there instead
                const bool twin = sway::ray_twin(s, slot) != NO_INDEX;
                const bool traces = next.accelerationStructureReference != 0;
                if (twin) { next.accelerationStructureReference = 0; }
                const VkAccelerationStructureInstanceKHR prev = *at;
                // software rays: the top level's box; its move alone refits
                if (!ctx.caps.ray_query)
                {
                    const bvh::box_t box = trace_box(s, parts, inst, slot);
                    bvh::box_t& seen_box = s.trace_boxes[slot];
                    if (std::memcmp(&seen_box, &box, sizeof(box)) != 0)
                    {
                        seen_box = box;
                        if (next.accelerationStructureReference != 0) { s.tlas.moved = true; }
                    }
                }
                // a skinned pose changes neither row; a BLAS finishing changes only the TLAS row (no caster change)
                constexpr u32 REPOSED = TAU_INSTANCE_DEFORMED | TAU_INSTANCE_MOVING;
                // the shadow maps draw a moved clip plane's cut again
                const vec4 plane = (inst.flags & TAU_INSTANCE_CLIPPED) != 0 ? *rows.row<vec4>(3, slot) : vec4{};
                const bool reclipped = std::memcmp(&s.clip_derived[slot], &plane, sizeof(plane)) != 0;
                if (reclipped)
                {
                    s.clip_derived[slot] = plane;
                    s.casters_version++;
                }
                const bool transformed = (inst.flags & REPOSED) == REPOSED ||
                                         std::memcmp(&prev.transform, &next.transform, sizeof(next.transform)) != 0;
                const bool moved = box_changed || reclipped || transformed;
                // an edit, or the texture that came for the fallback, changes no row above
                const u64 cutout = cutout_key(material_rows, inst);
                const bool recut = std::exchange(s.cutouts[slot], cutout) != cutout;
                if (moved || cull_changed || recut || prev.mask != next.mask)
                {
                    s.caster_changes.push_back({slot, moved});
                }
                const bool unseen = (inst.flags & TAU_INSTANCE_NO_SHADOW) != 0u && prev.mask == next.mask;
                if (!unseen && (moved || cull_changed || recut || std::memcmp(&prev, &next, sizeof(next)) != 0))
                {
                    add_caster_boxes(s, old_cull, cull);
                }

                // the GI: what probe rays see changed (moves leave a box once they settle, age_moving)
                u64& seen = s.gi_keys[slot];
                edited = edited || std::exchange(s.gi_reloaded[slot], u8(0)) != 0;
                if (key != seen && seen != 0 && old_cull.bucket != TAU_CULL_BUCKET_NONE)
                {
                    s.gi_changes.push_back({old_cull.aabb_min, old_cull.aabb_max});
                }
                if (key != 0 && (key != seen || edited)) { s.gi_changes.push_back({cull.aabb_min, cull.aabb_max}); }
                seen = key;
                // a real move: traced before and now (a new or re-made instance carries MOVING too, a BLAS that came
                // gives the row its transform)
                const bool traced = (prev.accelerationStructureReference != 0 || twin) &&
                                    old_cull.bucket != TAU_CULL_BUCKET_NONE && traces &&
                                    cull.bucket != TAU_CULL_BUCKET_NONE;
                if (traced && transformed)
                {
                    render_scene_t::move_anchor_t& a = s.move_anchors[slot];
                    if (!a.active || s.syncs - a.frame >= window)
                    {
                        a = {old_cull.aabb_min, old_cull.aabb_max, s.syncs, true};
                    }
                }
                const vec3 glow =
                    key != 0 ? emission.of(inst.material) * (largest_face(cull) * flicker::steady_glow(inst.flags))
                             : vec3{};
                tell_glow(s, slot, glow, traced && transformed, old_cull, cull);
                if (std::memcmp(&prev, &next, sizeof(next)) == 0) { return cull_changed; }
                const bool same_structure =
                    prev.accelerationStructureReference == next.accelerationStructureReference &&
                    next.accelerationStructureReference != 0 &&
                    std::memcmp(reinterpret_cast<const u8*>(&prev) + sizeof(prev.transform),
                                reinterpret_cast<const u8*>(&next) + sizeof(next.transform),
                                sizeof(next) - sizeof(next.transform)) == 0;
                if (same_structure) { s.tlas.moved = true; }
                else if (prev.accelerationStructureReference != 0 || next.accelerationStructureReference != 0)
                {
                    s.tlas.structure_changed = true;
                }
                *at = next;
                s.casters_version++;
                return true;
            };
            // the boxes union again once one changed
            const auto rebound = [&]()
            {
                if (!any_cull) { return; }
                s.bounds_min = {1e30f, 1e30f, 1e30f};
                s.bounds_max = {-1e30f, -1e30f, -1e30f};
                for (u32 slot = 0; slot < t.slots; slot++)
                {
                    const gpu::CullRecord& r = *rows.row<gpu::CullRecord>(2, slot);
                    if (r.bucket == TAU_CULL_BUCKET_NONE) { continue; }
                    for (i32 k = 0; k < 3; k++)
                    {
                        s.bounds_min[k] = std::min(s.bounds_min[k], r.aabb_min[k]);
                        s.bounds_max[k] = std::max(s.bounds_max[k], r.aabb_max[k]);
                    }
                }
            };

            if (!blas_complete || !material_complete)
            {
                for (u32 slot = 0; slot < t.slots; slot++)
                {
                    if (derive(slot, true)) { rows.mark_dirty(slot); }
                }
                rebound();
                return;
            }

            // the table's own dirty list carries both columns to the GPU
            s.derive_slots.assign(t.dirty.begin(), t.dirty.end());
            for (const u32 slot : s.derive_slots) { derive(slot, false); }
            for (size_t k = 0; k < s.derive_ids.size(); k++)
            {
                const u32 id = s.derive_ids[k];
                const bool blas = k < blas_ids;
                const std::vector<std::vector<u32>>& lists = blas ? s.by_part : s.by_material;
                if (id >= lists.size()) { continue; }
                for (const u32 slot : lists[id])
                {
                    // a BLAS change is a build, compaction or rebuild: what came or went shows in the key
                    if (derive(slot, !blas)) { rows.mark_dirty(slot); }
                }
            }
            rebound();
        }
    } // namespace

    void sync(world_t& world)
    {
        ZoneScopedN("Render sync");
        if (!of(world)) { world_access_t::render_scene(world) = create(world); }
        render_scene_t& s = *of(world);
        ecs::registry_t& reg = world.registry;
        s.syncs++;
        s.gi_changes.clear();

        const content_e content = world_access_t::take_pending_content(world);
        if (content == content_e::LOAD)
        {
            // every slot reassigned in bulk
            clear(s);
            s.generation = ++g_generation;
            s.rescan = true;
            s.load_streaming = true;
            s.load_time = time::get_time();
            s.fog_run++;
        }
        // the frame that sees no load in flight restarts too: the meter on the complete content
        s.exposure_restart = s.load_streaming;
        if (s.load_streaming && (assets::in_flight() == 0 || time::get_time() - s.load_time > LOAD_STREAM_SECONDS))
        {
            s.load_streaming = false;
        }
        if (s.rescan)
        {
            // everything that is there now counts as added (a load, a hand over, the first sync)
            s.added_renderers.clear();
            for (const ecs::entity_t e : reg.view<mesh_renderer_t>()) { s.added_renderers.push_back(e); }
            // creation order (a view walks the newest first): the slots follow the scene's light order
            const auto lights = reg.view<light_t>();
            s.added_lights.assign(lights.rbegin(), lights.rend());
            s.rescan = false;
        }

        const bool stopped = s.simulating && !world.simulating();
        if (s.simulating != world.simulating()) { s.fog_run++; }
        s.simulating = world.simulating();

        age_moving(s);
        sync_renderers(s, reg);
        if (stopped) { reset_dynamic(s); }
        sync_deformed(s, reg);
        sway::sync(s, world);
        add_lights(s, reg);
        flicker::sync(s, world);
        sync_clip_planes(s, reg);
        sync_lights(s, reg);
        decals::sync(s, reg);
        sync_gi_volumes(s, reg);
        sync_refl_probes(s, reg);
        sync_fog_volumes(s, world, reg);
        sync_view_links(s, reg);
        sync_view_data(s, world);
    }

    void destroy(world_t& world)
    {
        render_scene_t* s = of(world);
        if (!s) { return; }
        disconnect(*s);
        for (render_scene_t::renderer_t& r : s->renderers) { skinning::destroy(r.copy); }
        for (auto& [guid, o] : s->renderer_orphans) { skinning::destroy(o.renderer.copy); }
        sway::destroy(*s);
        table::destroy(s->instances);
        table::destroy(s->lights);
        table::destroy(s->decals);
        tlas::destroy(s->tlas);
        delete s;
        world_access_t::render_scene(world) = nullptr;
    }

    render_scene_t* detach(world_t& world)
    {
        render_scene_t* s = std::exchange(world_access_t::render_scene(world), nullptr);
        if (!s) { return nullptr; }
        disconnect(*s);
        // the old world's entities: their guids wait for the new world's
        for (size_t i = 0; i < s->renderers.size(); i++)
        {
            render_scene_t::renderer_t& r = s->renderers[i];
            if (r.guid == 0) { release_instances(*s, r.first, r.count); }
            else
            {
                s->renderer_orphans[r.guid] = {std::move(r), s->renderer_hot[i]};
            }
        }
        s->renderers.clear();
        s->renderer_hot.clear();
        s->renderer_entities.clear();
        s->renderer_index.clear();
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
        sway::detach(*s);
        return s;
    }

    render_scene_t* of(const world_t& world) { return world_access_t::render_scene(world); }

    void attach(world_t& world, render_scene_t* scene)
    {
        world_access_t::render_scene(world) = scene;
        connect(*scene, world.registry);
        scene->rescan = true;
        world.announce(content_e::REPLACED);
    }

    void teleport(world_t& world, ecs::entity_t entity)
    {
        if (render_scene_t* s = of(world)) { s->teleported.push_back({.entity = entity}); }
    }

    void teleport(world_t& world, ecs::entity_t entity, const mat4& carry)
    {
        if (render_scene_t* s = of(world))
        {
            s->teleported.push_back({.entity = entity, .carried = true, .carry = carry});
        }
    }

    void derive(render_scene_t& s, const view_settings_t& set)
    {
        derive_tlas_rows(s, set.graphics.gi.boost_frames);
        // a refit BLAS keeps its address: the rows stay, the TLAS still updates
        if (geometry::refits_this_frame() > 0)
        {
            s.tlas.moved = true;
            s.casters_version++;
        }
    }

    void build(render_scene_t& s, graph::graph_t& g)
    {
        table::build(s.instances, g);
        table::build(s.lights, g);
        table::build(s.decals, g);
    }

    void build_trace(render_scene_t& s, graph::graph_t& g)
    {
        const u32 slots = s.instances.slots;
        if (ctx.caps.ray_query)
        {
            tlas::build(s.tlas, g, table::address(s.instances, 1), slots, geometry::trace_pass());
            return;
        }
        const auto rows = table::lock(std::as_const(s.instances));
        const VkAccelerationStructureInstanceKHR* first =
            slots > 0 ? rows.row<VkAccelerationStructureInstanceKHR>(1, 0) : nullptr;
        tlas::build_software(s.tlas, g, {first, slots}, s.trace_boxes);
    }

    void commit(render_scene_t& s, const graph::graph_t& world)
    {
        table::commit(s.instances, world);
        table::commit(s.lights, world);
        table::commit(s.decals, world);
        tlas::commit(s.tlas, world);
    }

    void import(render_scene_t& s, graph::graph_t& view)
    {
        table::import(s.instances, view);
        table::import(s.lights, view);
        table::import(s.decals, view);
    }

    VkDeviceAddress trace_root(const render_scene_t& s)
    {
        if (!s.tlas.built) { return 0; }
        return ctx.caps.ray_query ? s.tlas.address : s.tlas.software.address;
    }
    bool traceable(const render_scene_t& s) { return trace_root(s) != 0; }

    void restart_fog(world_t& world)
    {
        if (render_scene_t* s = of(world)) { s->fog_run++; }
    }

    void write_ray_twin(render_scene_t& s, const table::locked_t<table::table_t>& rows, u32 slot, u32 twin)
    {
        gpu::Instance* row = rows.row<gpu::Instance>(0, twin);
        *row = *rows.row<gpu::Instance>(0, slot);
        row->flags = (row->flags & ~(TAU_INSTANCE_SWAYS | TAU_INSTANCE_MOVING)) | TAU_INSTANCE_RAYS_ONLY;
        row->deform = slot;
        link(s, twin, row->part, row->material);
        rows.mark_dirty(slot);
        rows.mark_dirty(twin);
    }

    void drop_ray_twin(render_scene_t& s, u32 twin, bool at_once)
    {
        if (!at_once)
        {
            release_instances(s, twin, 1);
            return;
        }
        gpu::Instance removed = {};
        removed.flags = TAU_INSTANCE_REMOVED;
        table::write(s.instances, 0, twin, &removed);
        table::release_immediately(s.instances, twin, 1);
    }

    graph::buffer_h instances(const render_scene_t& s) { return table::buffer(s.instances, 0); }
    void sync_decal_lights(render_scene_t& s, std::span<const decal_light_desc_t> lights)
    {
        for (auto& [key, l] : s.decal_lights) { l.seen = false; }
        for (const decal_light_desc_t& d : lights)
        {
            render_scene_t::decal_light_t& l = s.decal_lights[d.key];
            l.seen = true;
            if (l.slot == table::NO_SLOT)
            {
                l.slot = table::alloc(s.lights, 1);
                l.built_hash = 0;
            }
            u64 h = 14695981039346656037ull;
            for (const auto& [data, size] : {
                     std::pair<const void*, size_t>{&d.light, sizeof(d.light)},
                     std::pair<const void*, size_t>{&d.shape, sizeof(d.shape)}
            })
            {
                const u8* bytes = static_cast<const u8*>(data);
                for (size_t i = 0; i < size; i++) { h = (h ^ bytes[i]) * 1099511628211ull; }
            }
            if (h != l.built_hash)
            {
                change_light_rows(s, l.slot, d.light, d.light, d.shape);
                l.built_hash = h;
            }
        }
        std::erase_if(s.decal_lights,
                      [&](const auto& kv)
                      {
                          if (kv.second.seen) { return false; }
                          release_light(s, kv.second.slot);
                          return true;
                      });
        s.area_lights += static_cast<u32>(s.decal_lights.size());
    }

    graph::buffer_h lights(const render_scene_t& s) { return table::buffer(s.lights, 0); }
    graph::buffer_h light_shapes(const render_scene_t& s) { return table::buffer(s.lights, 1); }
    graph::buffer_h steady_lights(const render_scene_t& s) { return table::buffer(s.lights, 2); }
    u32 area_lights(const render_scene_t& s) { return s.area_lights; }
    u32 light_slots(const render_scene_t& s) { return s.lights.slots; }
    graph::buffer_h cull_records(const render_scene_t& s) { return table::buffer(s.instances, 2); }
    graph::buffer_h clip_planes(const render_scene_t& s) { return table::buffer(s.instances, 3); }
    vec4 clip_plane(const render_scene_t& s, u32 slot)
    {
        vec4 out;
        table::read(s.instances, 3, slot, &out);
        return out;
    }
    graph::buffer_h decal_records(const render_scene_t& s) { return table::buffer(s.decals, 0); }
    graph::buffer_h decal_bounds(const render_scene_t& s) { return table::buffer(s.decals, 1); }

    owner_t instance_owner(const world_t& world, u32 slot)
    {
        const render_scene_t* s = of(world);
        if (!s || slot >= s->slot_owner.size()) { return {}; }
        const ecs::entity_t e = s->slot_owner[slot];
        const u32 i = e == ecs::NULL_ENTITY ? NO_INDEX : find_index(*s, e);
        if (i == NO_INDEX) { return {}; }
        const render_scene_t::renderer_t& r = s->renderers[i];
        if (r.first == table::NO_SLOT || slot < r.first || slot - r.first >= r.count) { return {}; }
        return {e, r.guid, slot - r.first};
    }

    renderer_info_t renderer_info(const render_scene_t& s, ecs::entity_t e)
    {
        const u32 i = find_index(s, e);
        if (i == NO_INDEX) { return {}; }
        return {true, s.renderer_hot[i].pending, s.renderers[i].first, s.renderers[i].count};
    }

    stats_t stats(const world_t& world)
    {
        const render_scene_t* s = of(world);
        if (!s) { return {}; }
        stats_t out;
        out.instances = s->instances.used;
        out.instance_capacity = s->instances.gpu_slots;
        out.entities = static_cast<u32>(s->renderers.size());
        for (const render_scene_t::renderer_hot_t& h : s->renderer_hot) { out.pending += h.pending ? 1 : 0; }
        out.lights = s->lights.used;
        out.decals = s->decal_count;
        out.moving = static_cast<u32>(s->moving.size());
        out.tlas_rebuilds = s->tlas.rebuilds;
        out.tlas_refits = s->tlas.refits;
        return out;
    }

    bool ready(const world_t& world)
    {
        const render_scene_t* s = of(world);
        if (!s || s->syncs == 0) { return false; }
        for (const render_scene_t::renderer_hot_t& h : s->renderer_hot)
        {
            if (h.pending) { return false; }
        }

        const geometry::parts_lock_t parts = geometry::lock_parts();
        for (const render_scene_t::renderer_t& r : s->renderers)
        {
            if (r.first == table::NO_SLOT) { continue; }
            for (u32 slot = r.first; slot < r.first + r.count; slot++)
            {
                const u32 part = s->links[slot].part;
                if (part != table::NO_SLOT && !parts.traceable(part)) { return false; }
            }
        }
        return true;
    }
} // namespace tau::renderer::scene
