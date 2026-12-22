#pragma once

#include "tau/asset.h"
#include "tau/audio/audio.h"
#include "tau/defines.h"

#include <string>

namespace tau
{
    struct sound_t;

    // plays its sound in Play, from its entity as the frame shows it. The fields may change while it plays; a sound for
    // a moment (a step, a hit) is audio::play with a place instead
    struct TAU_ENGINE_API audio_source_t
    {
        asset_t<sound_t> sound;
        // by its name in the project's mixer, empty: the mixer's default one
        std::string bus;
        // true: plays, from the start of Play when saved so; false stops it. One without loop sets it false at its end
        bool playing = true;
        bool loop = true;
        f32 volume = 1.0f;
        f32 pitch = 1.0f;
        // seconds in and out as playing changes
        f32 fade = 0.0f;
        // off: heard the same everywhere
        bool spatial = true;
        // as play_desc_t's
        f32 radius = 1.0f;
        f32 range = 50.0f;
    };

    // the world is heard from this entity instead of from the active camera; left and right stay the camera's (one high
    // above its player)
    struct TAU_ENGINE_API audio_listener_t
    {
    };

    namespace audio
    {
        // the voice an entity's audio_source_t plays with, none before the frame it starts in ends
        TAU_ENGINE_API voice_t voice_of(entity_ref_t source);
    } // namespace audio
} // namespace tau
