#include "flicker.h"

#include "tau/components/flicker.h"
#include "tau/profiling.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sway.h"
#include "tau/systems/flicker.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <algorithm>
#include <cmath>

namespace tau::renderer::flicker
{
    namespace
    {
        using rows_t = table::locked_t<table::table_t>;

        u32 dim_byte(f32 level)
        { return static_cast<u32>(std::lround((1.0f - std::clamp(level, 0.0f, 1.0f)) * 255.0f)); }

        void set_dim(const rows_t& rows, u32 slot, u32 dim)
        {
            if (slot >= rows.slots()) { return; }
            gpu::Instance* inst = rows.row<gpu::Instance>(0, slot);
            const u32 flags = (inst->flags & ~TAU_INSTANCE_DIM_MASK) | dim;
            if (flags == inst->flags) { return; }
            // a new average tells the GI (scene::derive); the dimming of now is no change of the scene
            const bool steady = ((flags ^ inst->flags) >> TAU_INSTANCE_STEADY_DIM_SHIFT) == 0;
            inst->flags = flags;
            rows.mark_dirty(slot, steady);
        }

        // and its row for rays
        void set_dims(const render_scene_t& s, const rows_t& rows, u32 slot, u32 dim)
        {
            set_dim(rows, slot, dim);
            if (const u32 twin = sway::ray_twin(s, slot); twin != table::NO_SLOT) { set_dim(rows, twin, dim); }
        }
    } // namespace

    void sync(render_scene_t& s, const world_t& world)
    {
        const ecs::registry_t& reg = world.registry;
        const auto view = reg.view<const flicker_t>();
        lamps_t& l = s.lamps;
        if (l.slots.empty() && l.lights.empty() && view.begin() == view.end()) { return; }
        ZoneScopedN("Flicker");

        for (const ecs::entity_t e : l.lights)
        {
            if (const auto it = s.light_states.find(e); it != s.light_states.end())
            {
                it->second.level = it->second.steady = 1.0f;
            }
        }
        l.lights.clear();
        std::swap(l.before, l.slots);
        l.slots.clear();

        const f32 strength = std::clamp(settings::get().lighting.flicker, 0.0f, 1.0f);
        const f64 seconds = flicker_system::seconds(world);
        const rows_t rows = table::lock(s.instances);
        for (const auto [e, f] : view.each())
        {
            const f32 average = flicker_system::average(f);
            const f32 now = flicker_system::level(f, seconds, flicker_system::seed_of(reg, e, f));
            const f32 level = average + (now - average) * strength;
            const f32 steady = average + (level - average) * flicker_system::slowness(f);
            const u32 dim = dim_byte(level) << TAU_INSTANCE_DIM_SHIFT | dim_byte(steady)
                                                                            << TAU_INSTANCE_STEADY_DIM_SHIFT;
            l.stack.assign(1, e);
            while (!l.stack.empty())
            {
                const ecs::entity_t x = l.stack.back();
                l.stack.pop_back();
                for (ecs::entity_t c = transform_system::first_child(reg, x); c != ecs::NULL_ENTITY;
                     c = transform_system::next_sibling(reg, c))
                {
                    if (!reg.all_of<flicker_t>(c)) { l.stack.push_back(c); }
                }
                if (const auto it = s.light_states.find(x); it != s.light_states.end())
                {
                    it->second.level = level;
                    it->second.steady = steady;
                    l.lights.push_back(x);
                }
                const u32 k = static_cast<u32>(entt::to_entity(x));
                const u32 i = k < s.renderer_index.size() ? s.renderer_index[k] : table::NO_SLOT;
                if (i >= s.renderers.size() || s.renderer_entities[i] != x) { continue; }
                const render_scene_t::renderer_t& r = s.renderers[i];
                for (u32 n = 0; n < r.count; n++)
                {
                    set_dims(s, rows, r.first + n, dim);
                    l.slots.push_back(r.first + n);
                }
            }
        }
        std::sort(l.slots.begin(), l.slots.end());
        for (const u32 slot : l.before)
        {
            if (!std::binary_search(l.slots.begin(), l.slots.end(), slot)) { set_dims(s, rows, slot, 0); }
        }
    }

    void clear(render_scene_t& s)
    {
        s.lamps.slots.clear();
        s.lamps.lights.clear();
    }
} // namespace tau::renderer::flicker
