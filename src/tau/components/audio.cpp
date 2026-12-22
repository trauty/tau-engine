#include "tau/components/audio.h"

#include "tau/assets/sound.h"
#include "tau/audio/audio_internal.h"
#include "tau/audio/mixer.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool spatial(const audio_source_t& s) { return s.spatial; }
    } // namespace

    void reflect_audio_source(types_t& types)
    {
        component<audio_source_t>(types, icon("audio_source"),
                                  tooltip("Plays a sound from the entity in Play, heard from the active camera"))
            .field<&audio_source_t::sound>()
            .field<&audio_source_t::bus>(
                choices(&audio::detail::bus_name, audio::MAX_BUSES, "Default"),
                tooltip("The bus of the project's audio mixer it goes into, for its volume and pitch"))
            .field<&audio_source_t::playing>(
                tooltip("Starts with Play. Set by the game to start and stop it; a sound that does not loop turns it "
                        "off at its end"))
            .field<&audio_source_t::loop>()
            .field<&audio_source_t::volume>(min(0.0), tooltip("1 as recorded, 0.5 is 6 dB less"))
            .field<&audio_source_t::pitch>(range(1.0 / 64.0, 4.0), tooltip("2 an octave up and twice as fast"))
            .field<&audio_source_t::fade>(min(0.0), units::SECONDS, tooltip("In as it starts, out as Playing goes off"))
            .field<&audio_source_t::spatial>(tooltip("Off: heard the same everywhere"))
            .field<&audio_source_t::radius>(
                min(0.0), units::METRES, visible_if<&spatial>,
                tooltip("Full volume up to here, and all around the listener inside; 6 dB less at each doubling"))
            .field<&audio_source_t::range>(min(0.0), units::METRES, visible_if<&spatial>,
                                           tooltip("Silent from here, and free of cost"));

        component<audio_listener_t>(types, icon("audio_listener"),
                                    tooltip("The world is heard from here instead of from the active camera; left and "
                                            "right stay the camera's"));
    }
} // namespace tau::reflection
