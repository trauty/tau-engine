#include "tau/asset.h"
#include "tau/assets/sound.h"
#include "tau/audio/audio.h"
#include "tau/audio/audio_internal.h"
#include "tau/components/audio.h"
#include "tau/components/transform.h"
#include "tau/components/view_link.h"
#include "tau/profiling.h"
#include "tau/systems/camera.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <algorithm>
#include <span>
#include <vector>

namespace tau::audio
{
    namespace
    {
        // a sound that changed on disk
        constexpr f32 SWAP_SECONDS = 0.05f;
        // an entity that goes, a component turned off or removed
        constexpr f32 GONE_FADE = 0.03f;

        // a source's voice, beside the component while it plays
        struct source_voice_t
        {
            voice_t voice;
            asset_handle_t sound;
        };

        void on_voice_gone(ecs::registry_t& reg, ecs::entity_t entity)
        { stop(reg.get<source_voice_t>(entity).voice, GONE_FADE); }

        // connected once per world
        struct connected_t
        {
        };

        void connect(ecs::registry_t& reg)
        {
            if (reg.ctx().contains<connected_t>()) { return; }
            reg.ctx().emplace<connected_t>();
            reg.on_destroy<source_voice_t>().connect<&on_voice_gone>();
        }

        bool reloaded(asset_handle_t sound)
        { return std::ranges::find(assets::reloaded_this_frame(), sound) != assets::reloaded_this_frame().end(); }

        void update_source(world_t& world, ecs::entity_t entity, audio_source_t& source)
        {
            ecs::registry_t& reg = world.registry;
            source_voice_t* own = reg.try_get<source_voice_t>(entity);
            if (!source.playing)
            {
                if (own)
                {
                    stop(own->voice, source.fade);
                    reg.remove<source_voice_t>(entity);
                }
                return;
            }

            if (own && own->sound == source.sound && !is_playing(own->voice))
            {
                reg.remove<source_voice_t>(entity);
                source.playing = false;
                return;
            }

            play_desc_t desc = detail::source_desc(source, {&world, entity});
            if (!own)
            {
                desc.fade_in = source.fade;
                if (const voice_t voice = play(source.sound, desc))
                {
                    reg.emplace<source_voice_t>(entity, voice, source.sound);
                }
                return;
            }
            if (own->sound != source.sound)
            {
                own->voice = crossfade(own->voice, source.sound, source.fade, desc);
                own->sound = source.sound;
                // none, or a broken one: again when there is another
                if (!own->voice) { reg.remove<source_voice_t>(entity); }
                return;
            }
            // a voice keeps the samples it started with
            if (source.loop && reloaded(source.sound))
            {
                desc.start = position(own->voice);
                own->voice = crossfade(own->voice, source.sound, SWAP_SECONDS, desc);
                return;
            }
            detail::change(own->voice, desc);
        }
    } // namespace

    voice_t voice_of(entity_ref_t source)
    {
        const source_voice_t* own =
            source.valid() ? source.world->registry.try_get<source_voice_t>(source.id) : nullptr;
        return own ? own->voice : voice_t{};
    }

    namespace detail
    {
        play_desc_t source_desc(const audio_source_t& source, entity_ref_t entity)
        {
            const bool placed = source.spatial && entity.has<transform_t>();
            return {
                .bus = source.bus,
                .volume = source.volume,
                .pitch = source.pitch,
                .loop = source.loop,
                .at = placed ? place_t(entity) : place_t(),
                .radius = source.radius,
                .range = source.range,
            };
        }

        void update_sources(world_t& world)
        {
            ZoneScopedN("Audio sources");
            ecs::registry_t& reg = world.registry;
            const auto voices = reg.view<source_voice_t>();
            if (!world.simulating())
            {
                if (!voices.empty()) { reg.clear<source_voice_t>(); }
                return;
            }
            connect(reg);
            // removed, or off
            for (const ecs::entity_t entity : voices)
            {
                if (!reg.all_of<audio_source_t>(entity)) { reg.remove<source_voice_t>(entity); }
            }
            for (auto [entity, source] : reg.view<audio_source_t>().each()) { update_source(world, entity, source); }
        }

        listener_t find_listener(world_t& world)
        {
            ecs::registry_t& reg = world.registry;
            listener_t out;
            if (const entity_ref_t camera = camera_system::active(world))
            {
                const mat4 frame = camera.shown_world_matrix();
                out = {translation_of(frame), normalize(frame[0].xyz()), true};
            }

            ecs::entity_t ears = ecs::NULL_ENTITY;
            u64 lowest = 0;
            for (const ecs::entity_t entity : reg.view<audio_listener_t, transform_t>())
            {
                // several: always the same one
                const u64 guid = guid_system::of(reg, entity);
                if (ears != ecs::NULL_ENTITY && guid >= lowest) { continue; }
                ears = entity;
                lowest = guid;
            }
            if (ears == ecs::NULL_ENTITY) { return out; }
            const mat4 frame = transform_system::shown_world_matrix(reg, ears);
            out.position = translation_of(frame);
            if (!out.valid) { out.right = normalize(frame[0].xyz()); }
            out.valid = true;
            return out;
        }

        std::span<const opening_t> find_openings(world_t& world)
        {
            static std::vector<opening_t> found;
            found.clear();
            ecs::registry_t& reg = world.registry;
            for (auto [entity, link] : reg.view<view_link_t>().each())
            {
                if (!link.enabled || !link.sounds || !reg.valid(link.exit)) { continue; }
                if (!reg.all_of<transform_t>(entity) || !reg.all_of<transform_t>(link.exit)) { continue; }
                const mat4 surface = transform_system::shown_world_matrix(reg, entity);
                const vec2 scale = {length(surface[0].xyz()), length(surface[1].xyz())};
                plane_rect_t rect = plane_rect(reg, entity);
                rect.lo = rect.lo * scale;
                rect.hi = rect.hi * scale;
                const mat4 frame = view_link_frame(surface);
                found.push_back({
                    .surface = entity,
                    .exit = link.exit,
                    .frame = frame,
                    .to_frame = inverse(frame),
                    .rect = rect,
                    .through = view_link_through(surface, transform_system::shown_world_matrix(reg, link.exit)),
                });
            }
            return found;
        }
    } // namespace detail
} // namespace tau::audio
