#include "particle_edit.h"

#include "imgui.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/icons.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/scene_edit.h"
#include "tau-editor/widgets.h"
#include "tau/components/particles.h"
#include "tau/ecs.h"
#include "tau/particles/compile.h"
#include "tau/particles/effect.h"
#include "tau/particles/particles.h"
#include "tau/particles/particles_internal.h"
#include "tau/reflection.h"
#include "tau/systems/guid.h"
#include "tau/time.h"
#include "tau/world.h"

#include <string>
#include <vector>

namespace tau::editor::particle_edit
{
    namespace
    {
        bool g_paused = false;
        std::vector<ecs::entity_t> g_playing;

        void source_footer(world_t& world, editor_context_t& ctx, ecs::entity_t)
        {
            if (ctx.mode == editor_mode_e::EDIT)
            {
                if (ImGui::Button(icons::label("loop", "Restart").c_str())) { particles::detail::clear(world); }
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("The selected effects from their start"); }
                ImGui::SameLine();
                if (widgets::icon_button("##pause", g_paused ? "play" : "pause", g_paused ? "Resume" : "Pause",
                                         widgets::button_e::NORMAL, g_paused))
                {
                    g_paused = !g_paused;
                }
                ImGui::SameLine();
                ImGui::AlignTextToFramePadding();
            }
            const particles::stats_t stats = particles::stats(world);
            ImGui::TextDisabled("%u alive", stats.alive);
        }

        std::vector<std::string> source_notes(world_t& world, ecs::entity_t entity)
        {
            const particle_source_t& source = world.registry.get<particle_source_t>(entity);
            if (source.effect.is_valid()) { return {}; }
            return {"No effect: nothing plays"};
        }
    } // namespace

    void init(editor_context_t&)
    {
        panels::add_component_footer(reflection::type_hash<particle_source_t>(), &source_footer);
        panels::add_component_notes(reflection::type_hash<particle_source_t>(), &source_notes);
        data_edit::add({.type_hash = reflection::type_hash<particle_effect_t>(),
                        .before_store = [](void* value)
                        { particles::detail::give_ids(*static_cast<particle_effect_t*>(value)); }});
    }

    void update(world_t& world, editor_context_t& ctx)
    {
        g_playing.clear();
        if (ctx.mode != editor_mode_e::EDIT || ctx.selection.empty())
        {
            g_paused = false;
            return;
        }
        const ecs::registry_t& reg = world.registry;
        for (const ecs::entity_t entity : world.registry.view<particle_source_t>())
        {
            if (ctx.selection.contains(guid_system::of(reg, entity)) || scene_edit::selected_above(world, ctx, entity))
            {
                g_playing.push_back(entity);
            }
        }
        particles::detail::preview(world, g_playing, g_paused ? 0.0 : time::get_dt());
    }
} // namespace tau::editor::particle_edit
