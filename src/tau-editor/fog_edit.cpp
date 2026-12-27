#include "fog_edit.h"

#include "tau-editor/editor_context.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/panels/inspector.h"
#include "tau/components/fog_volume.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/reflection.h"
#include "tau/render/scene.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <cmath>
#include <imgui.h>
#include <string>
#include <vector>

namespace tau::editor::fog_edit
{
    namespace
    {
        // the source's shape may touch the volume's box: their world bounds overlap
        bool reaches(ecs::registry_t& reg, ecs::entity_t source, ecs::entity_t volume)
        {
            const mat4 a = transform_system::shown_world_matrix(reg, source);
            const mat4 b = transform_system::shown_world_matrix(reg, volume);
            for (i32 k = 0; k < 3; k++)
            {
                f32 half = 0.0f;
                for (i32 c = 0; c < 3; c++) { half += 0.5f * (std::abs(a[c][k]) + std::abs(b[c][k])); }
                if (std::abs(a[3][k] - b[3][k]) > half) { return false; }
            }
            return true;
        }

        std::vector<std::string> volume_notes(world_t& world, ecs::entity_t entity)
        {
            ecs::registry_t& reg = world.registry;
            if (reg.get<fog_volume_t>(entity).mode != fog_mode_e::SIMULATED) { return {}; }
            for (auto [e, source, t] : reg.view<fog_source_t, transform_t>().each())
            {
                if (source.amount > 0.0f && reaches(reg, e, entity)) { return {}; }
            }
            return {"No Fog Source that gives fog reaches into it: it stays empty"};
        }

        std::vector<std::string> source_notes(world_t& world, ecs::entity_t entity)
        {
            ecs::registry_t& reg = world.registry;
            for (auto [e, volume, t] : reg.view<fog_volume_t, transform_t>().each())
            {
                if (volume.mode == fog_mode_e::SIMULATED && reaches(reg, entity, e)) { return {}; }
            }
            return {"It reaches into no Fog Volume with the mode Simulated: its fog goes nowhere"};
        }

        void volume_footer(world_t& world, editor_context_t& ctx, ecs::entity_t entity)
        {
            fog_volume_t& fog = world.registry.get<fog_volume_t>(entity);
            if (fog.mode != fog_mode_e::SIMULATED) { return; }
            if (ImGui::Button(icons::label("loop", "Restart").c_str())) { renderer::scene::restart_fog(world); }
            if (ImGui::IsItemHovered()) { ImGui::SetTooltip("The simulated fog of the scene from its start"); }
            if (ctx.mode != editor_mode_e::EDIT) { return; }
            ImGui::SameLine();
            if (ImGui::Button("Heavy Fog Values"))
            {
                const history::target_t target = history::entity_target(guid_system::of(world.registry, entity));
                history::begin(world, "Heavy Fog Values", {&target, 1});
                fog.density = 7.0f;
                fog.albedo = {0.92f, 0.94f, 0.96f};
                fog.noise_frequency = 1.1f;
                fog.noise_amount = 0.55f;
                fog.voxel_size = 0.125f;
                fog.octaves = 3;
                fog.coverage = 0.75f;
                fog.detail = 0.35f;
                fog.wind = {0.0f, 0.05f, 0.0f};
                fog.evolution = 0.12f;
                history::end(world);
            }
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip("Dense white billows to begin with: sets the density, the colour and the noise");
            }
        }
    } // namespace

    void init(editor_context_t&)
    {
        panels::add_component_notes(reflection::type_hash<fog_volume_t>(), &volume_notes);
        panels::add_component_notes(reflection::type_hash<fog_source_t>(), &source_notes);
        panels::add_component_footer(reflection::type_hash<fog_volume_t>(), &volume_footer);
    }
} // namespace tau::editor::fog_edit
