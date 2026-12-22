#pragma once

#include "tau/asset.h"
#include "tau/audio/audio.h"
#include "tau/audio/links.h"
#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"

#include <span>
#include <string_view>

namespace tau
{
    struct audio_source_t;
    struct world_t;
} // namespace tau

namespace tau::audio::detail
{
    // where the world is heard from
    struct listener_t
    {
        vec3 position;
        vec3 right = {1.0f, 0.0f, 0.0f};
        // none: sounds with a place are not heard
        bool valid = false;
    };

    // device: open the default one; without it, or when there is none, update() mixes
    void init(bool device);
    // before the assets go
    void shutdown();

    // the project's audio_mixer_t by its vfs path, empty: only the master bus. Its edits are heard at once
    TAU_ENGINE_API void use_mixer(std::string_view path);
    // null: the project has none
    TAU_ENGINE_API asset_handle_t mixer();
    // of the mixer in use, 0 the master; "" past the last one
    TAU_ENGINE_API const char* bus_name(u32 index);
    TAU_ENGINE_API bool has_bus(std::string_view name);
    // of the controls' sounds
    std::string_view ui_bus();

    // the buses as new
    void begin_play();
    // everything ends
    void end_play();
    // after the world's update: what this frame wants, to the mixer
    void update(world_t& world, f64 real_dt);

    // the desc of a playing voice as it is now, but fade_in and start
    void change(voice_t voice, const play_desc_t& desc);

    // sources.cpp: the world's audio_source_t, where it is heard from and through what
    void update_sources(world_t& world);
    play_desc_t source_desc(const audio_source_t& source, entity_ref_t entity);
    listener_t find_listener(world_t& world);
    // the view links sounds pass, until the next call
    std::span<const opening_t> find_openings(world_t& world);

    // false: it rests, out of range or too quiet to be mixed
    TAU_ENGINE_API bool is_mixed(voice_t voice);

    // the editor's: a source of a world that does not simulate, heard as the game would from this pose, with its fields
    // as they are now; goes on while called every frame, none: it ended or cannot play
    TAU_ENGINE_API voice_t audition(world_t& world, ecs::entity_t entity, const mat4& from);
    // nothing is heard, everything goes on
    TAU_ENGINE_API void set_muted(bool muted);
} // namespace tau::audio::detail
