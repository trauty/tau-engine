#include "particle_edit.h"

#include "imgui.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/effect_edit.h"
#include "tau-editor/effect_inspector.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/node_edit.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/scene_edit.h"
#include "tau-editor/widgets.h"
#include "tau/assets/data.h"
#include "tau/components/particles.h"
#include "tau/nodes/graph.h"
#include "tau/nodes/library.h"
#include "tau/particles/compile.h"
#include "tau/particles/effect.h"
#include "tau/particles/particles.h"
#include "tau/particles/particles_internal.h"
#include "tau/particles/pixels.h"
#include "tau/particles/programs.h"
#include "tau/reflection.h"
#include "tau/rhi/pipelines.h"
#include "tau/systems/guid.h"
#include "tau/time.h"
#include "tau/vfs.h"
#include "tau/world.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tau::editor::particle_edit
{
    namespace
    {
        namespace detail = particles::detail;

        bool g_paused = false;
        std::vector<ecs::entity_t> g_playing;

        void source_footer(world_t& world, editor_context_t& ctx, ecs::entity_t)
        {
            if (ctx.mode == editor_mode_e::EDIT)
            {
                if (ImGui::Button(icons::label("loop", "Restart").c_str())) { detail::clear(world); }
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
            ImGui::TextDisabled("%s", alive_text(world).c_str());
        }

        // the effect's own value, by the type beside it
        bool draw_number(world_t& world, reflection::ref_t object, const reflection::field_t& field)
        {
            nodes::input_t& input = *object.as<nodes::input_t>();
            const bool changed = node_edit::draw_value(world, field.label, input, input);
            widgets::field_tooltip(reflection::tooltip_of(field));
            return changed;
        }

        std::vector<std::string> source_notes(world_t& world, ecs::entity_t entity)
        {
            const particle_source_t& source = world.registry.get<particle_source_t>(entity);
            if (source.effect.is_valid()) { return {}; }
            return {"No effect: nothing plays"};
        }

        // of the last cooks
        std::vector<asset_cook::graph_issue_t> g_cook_issues;
        u32 g_cooks = 0;

        // what an emitter's graph is made of (particles/compile.h), its steps' of Pixel apart
        struct code_t
        {
            u64 hash = 0;
            bool pixel = false;

            bool operator==(const code_t&) const = default;
            bool is_there() const { return pixel ? detail::is_cooked(hash) : detail::has_kernels(hash); }
        };

        struct checked_t
        {
            u32 version = 0;
            u32 library = 0;
            u32 cooks = 0;
            std::vector<nodes::issue_t> issues;
            std::vector<code_t> code;
        };
        // of the last few effects asked for
        std::unordered_map<asset_guid_t, checked_t> g_checked;
        constexpr size_t MOST_CHECKED = 64;

        // seconds a graph stays as it is before its code is built
        constexpr f64 BUILD_AFTER = 0.08;

        struct build_t
        {
            // edited since their code was last all there
            std::vector<asset_handle_t> effects;
            std::vector<code_t> missing;
            f64 since = 0.0;
            // what a cook was last asked for, how many there had been
            std::vector<code_t> asked;
            u32 cooks = 0;
        };
        build_t g_build;

        void add_issue(std::vector<nodes::issue_t>& to, const nodes::issue_t& issue)
        {
            const auto same = [&](const nodes::issue_t& i) { return i.node == issue.node && i.text == issue.text; };
            if (std::ranges::none_of(to, same)) { to.push_back(issue); }
        }

        // of every emitter and effect in it; code: of the emitters without an issue
        std::vector<nodes::issue_t> compile_all(const particle_effect_t& effect, std::vector<code_t>* code)
        {
            const nodes::library_t& library = nodes::library();
            std::vector<nodes::issue_t> out;
            // what is wrong with all of it every emitter says
            const auto take = [&out](const std::vector<nodes::issue_t>& issues)
            {
                for (const nodes::issue_t& i : issues) { add_issue(out, i); }
            };
            for (u32 i = 0; i < effect.emitters.size(); i++)
            {
                const detail::compiled_t c = detail::compile(effect, i, library);
                take(c.issues);
                if (!code || !c.issues.empty()) { continue; }
                code->push_back({c.plan.hash, false});
                if (c.plan.pixel != 0) { code->push_back({c.plan.pixel, true}); }
            }
            for (u32 i = 0; i < effect.effects.size(); i++) { take(detail::compile_child(effect, i, library).issues); }
            return out;
        }

        const checked_t& checked(asset_handle_t handle, const particle_effect_t& effect)
        {
            const data_asset_t* asset = assets::get(asset_t<data_asset_t>{handle});
            const u32 version = asset ? asset->version : 0;
            const u32 library = nodes::library().version;
            const auto known = g_checked.find(handle.guid);
            if (known != g_checked.end())
            {
                const checked_t& c = known->second;
                if (c.version == version && c.library == library && c.cooks == g_cooks) { return c; }
            }
            else if (g_checked.size() >= MOST_CHECKED) { g_checked.clear(); }

            checked_t& c = g_checked[handle.guid];
            c = {.version = version, .library = library, .cooks = g_cooks};
            c.issues = compile_all(effect, &c.code);
            const std::string path = assets::path_of(handle);
            for (const asset_cook::graph_issue_t& i : g_cook_issues)
            {
                if (i.effect == path && std::ranges::find(c.code, i.code, &code_t::hash) != c.code.end())
                {
                    add_issue(c.issues, {i.node, i.text});
                }
            }
            return c;
        }

        // a changed step or link needs code: once the graph rests, a cook of what the last ones did not have
        void build_changed()
        {
            const auto effect_of = [](asset_handle_t handle)
            { return data::get(data_ref_t<particle_effect_t>{handle}); };
            std::vector<asset_handle_t>& effects = g_build.effects;
            for (const history::doc_t doc : history::dirty_docs())
            {
                const asset_handle_t handle = {doc.id};
                if (doc.kind != history::doc_kind_e::ASSET || !effect_of(handle)) { continue; }
                if (std::ranges::find(effects, handle) == effects.end()) { effects.push_back(handle); }
            }

            std::vector<code_t> missing;
            std::erase_if(effects,
                          [&](asset_handle_t handle)
                          {
                              const particle_effect_t* effect = effect_of(handle);
                              if (!effect) { return true; }
                              const size_t before = missing.size();
                              for (const code_t& c : checked(handle, *effect).code)
                              {
                                  if (!c.is_there()) { missing.push_back(c); }
                              }
                              return missing.size() == before &&
                                     !history::is_dirty({history::doc_kind_e::ASSET, handle.guid});
                          });

            const f64 now = ImGui::GetTime();
            if (missing != g_build.missing)
            {
                g_build.missing = std::move(missing);
                g_build.since = now;
            }
            if (g_build.missing.empty()) { g_build.asked.clear(); }
            // once: what does not compile stays missing
            if (g_build.missing == g_build.asked || now - g_build.since < BUILD_AFTER) { return; }
            g_build.asked = g_build.missing;
            g_build.cooks = g_cooks;
            asset_watch::cook_graphs();
        }

        // itself or through what it plays
        bool plays(asset_handle_t effect, asset_handle_t wanted, u32 depth = 0)
        {
            if (!effect.is_valid() || effect == wanted) { return effect.is_valid(); }
            const particle_effect_t* value = data::get(data_ref_t<particle_effect_t>{effect});
            return value && depth < 8 &&
                   std::ranges::any_of(
                       value->effects,
                       [&](const particle_child_t& c) { return plays(c.effect.handle, wanted, depth + 1); });
        }
    } // namespace

    std::vector<nodes::issue_t> issues_of(const particle_effect_t& effect) { return compile_all(effect, nullptr); }

    const std::vector<nodes::issue_t>& check(asset_handle_t handle, const particle_effect_t& effect)
    { return checked(handle, effect).issues; }

    std::vector<std::string> notes(asset_handle_t handle, const particle_effect_t& effect)
    {
        std::vector<std::string> out;
        for (const nodes::issue_t& i : check(handle, effect))
        {
            const std::string place = detail::place_of(effect, i.node, nodes::library());
            // empty: of a node removed since the cook
            if (!place.empty()) { out.push_back(place + ": " + i.text); }
        }
        return out;
    }

    std::string starter_name(const particle_effect_t& effect, u32 step)
    {
        const std::string place = detail::place_of(effect, step, nodes::library());
        const size_t emitter = place.find(" > ");
        const size_t own = place.rfind(" > ");
        return own == std::string::npos ? "Nothing" : place.substr(0, emitter) + place.substr(own);
    }

    std::vector<std::string_view> unused_fields(const particle_effect_t& effect, const particle_emitter_t& emitter)
    {
        std::vector<std::string_view> out;
        for (const reflection::field_t& field : reflection::type_of<particle_emitter_t>()->fields)
        {
            const auto sets = [&](const nodes::link_t& l) { return l.to == emitter.id && l.input == field.name; };
            if (!detail::applies(effect, emitter, field.name, nodes::library()) &&
                std::ranges::none_of(effect.links, sets))
            {
                out.push_back(field.name);
            }
        }
        return out;
    }

    std::string alive_text(const world_t& world)
    {
        const particles::stats_t stats = particles::stats(world);
        std::string out = std::to_string(stats.alive) + " alive";
        if (stats.started > 0) { out += ", room for " + std::to_string(stats.started) + " they start"; }
        return out;
    }

    bool is_building()
    {
        if (g_build.missing.empty()) { return false; }
        return g_build.missing != g_build.asked || g_build.cooks == g_cooks || renderer::pipelines::refreshing() > 0;
    }

    std::vector<asset_cook::unsaved_t> unsaved()
    {
        std::vector<asset_cook::unsaved_t> out;
        for (const asset_handle_t handle : g_build.effects)
        {
            if (!history::is_dirty({history::doc_kind_e::ASSET, handle.guid})) { continue; }
            std::string text = data_edit::text_of(handle);
            if (!text.empty()) { out.push_back({asset_files::source_of(assets::path_of(handle)), std::move(text)}); }
        }
        return out;
    }

    void init(editor_context_t&)
    {
        panels::add_component_footer(reflection::type_hash<particle_source_t>(), &source_footer);
        panels::add_component_notes(reflection::type_hash<particle_source_t>(), &source_notes);
        panels::add_field_drawer(reflection::type_hash<particle_source_t>(), hash_string("values"),
                                 [](world_t& world, reflection::ref_t object, const reflection::field_t&)
                                 {
                                     particle_source_t& source = *object.as<particle_source_t>();
                                     return effect_inspector::draw_values(world, source.effect, source.values);
                                 });
        panels::add_field_drawer(reflection::type_hash<nodes::input_t>(), hash_string("number"), &draw_number);
        data_edit::add(
            {.type_hash = reflection::type_hash<particle_effect_t>(),
             .open = [](world_t&, editor_context_t& ctx, const std::string& vfs) { effect_edit::open(ctx, vfs); },
             .draw_inspector = &effect_inspector::draw,
             .before_store = [](void* value) { detail::give_ids(*static_cast<particle_effect_t*>(value)); }});
    }

    void cooked(std::string_view name_space, std::span<const asset_cook::graph_issue_t> issues)
    {
        const std::string prefix = vfs::asset_prefix(name_space);
        std::erase_if(g_cook_issues,
                      [&prefix](const asset_cook::graph_issue_t& i) { return i.effect.starts_with(prefix); });
        g_cook_issues.insert(g_cook_issues.end(), issues.begin(), issues.end());
        g_cooks++;
    }

    void update(world_t& world, editor_context_t& ctx)
    {
        effect_inspector::update(world);
        build_changed();
        g_playing.clear();
        const asset_handle_t open = effect_edit::effect();
        const asset_handle_t inspected = ctx.selection.empty() ? assets::find(ctx.inspected_asset) : asset_handle_t{};
        if (ctx.mode != editor_mode_e::EDIT || (ctx.selection.empty() && !open.is_valid() && !inspected.is_valid()))
        {
            g_paused = false;
            return;
        }
        const ecs::registry_t& reg = world.registry;
        for (const auto [entity, source] : world.registry.view<particle_source_t>().each())
        {
            if (ctx.selection.contains(guid_system::of(reg, entity)) ||
                scene_edit::selected_above(world, ctx, entity) ||
                (open.is_valid() && plays(source.effect.handle, open)) ||
                (inspected.is_valid() && plays(source.effect.handle, inspected)))
            {
                g_playing.push_back(entity);
            }
        }
        detail::preview(world, g_playing, g_paused ? 0.0 : time::get_dt());
    }
} // namespace tau::editor::particle_edit
