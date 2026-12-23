#include "tau/components/particles.h"

#include "tau/components/reflect.h"
#include "tau/particles/effect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_particles(types_t& types)
    {
        enumeration<particle_light_e>(types)
            .value<particle_light_e::NONE>(tooltip("Only their emission is seen: sparks, embers"))
            .value<particle_light_e::FLAT>(tooltip("Lit the same all over: dust, splashes"))
            .value<particle_light_e::ROUND>(tooltip("Brighter on the side the light comes from: smoke, clouds"));

        structure<particle_emitter_t>(types, label("Emitter"))
            .field<&particle_emitter_t::id>(hidden)
            .field<&particle_emitter_t::at>(hidden)
            .field<&particle_emitter_t::name>()
            .field<&particle_emitter_t::rate>(min(0.0), units::PER_SECOND,
                                              tooltip("Born a second, or a second from each particle that starts it"))
            .field<&particle_emitter_t::burst>(
                tooltip("Born at once as it starts, or at each hit or death that starts it"))
            .field<&particle_emitter_t::interval>(min(0.0), units::SECONDS,
                                                  tooltip("From one burst to the next. 0: one burst only"))
            .field<&particle_emitter_t::hits>(
                range(1.0, 63.0),
                tooltip("Only the first so many hits of a particle start it: fewer cost less, room is "
                        "kept for all of them"))
            .field<&particle_emitter_t::lifetime>(min(0.001), units::SECONDS)
            .field<&particle_emitter_t::lifetime_random>(
                range(0.0, 1.0), tooltip("A particle lives up to this share of the lifetime less"))
            .field<&particle_emitter_t::delay>(min(0.0), units::SECONDS, tooltip("From the effect's start to its own"))
            .field<&particle_emitter_t::duration>(min(0.0), units::SECONDS,
                                                  tooltip("0: as long as the effect's source plays"))
            .field<&particle_emitter_t::local>(tooltip("They move with the source. Off: born there, then on their own"))
            .field<&particle_emitter_t::light>()
            .field<&particle_emitter_t::full_resolution>(
                tooltip("Large Round ones keep their detail, as an explosion's. Off: they draw at half resolution, "
                        "several times as fast"))
            .field<&particle_emitter_t::spawn>(tooltip("Its steps at a particle's birth, in this order"))
            .field<&particle_emitter_t::update>(tooltip("Its steps every frame, in this order"))
            .field<&particle_emitter_t::start_others>(tooltip(
                "When one of its particles starts those of other emitters: splashes, smoke behind a spark. Link a "
                "step to an emitter's Started By"))
            .field<&particle_emitter_t::look>(tooltip("Its steps for how a particle is seen, in this order"))
            .field<&particle_emitter_t::pixel>(tooltip(
                "Its steps for each pixel of a particle, in this order, after its texture. While an effect with "
                "some plays every particle costs a little more to draw"));

        structure<particle_child_t>(types, label("Effect"))
            .field<&particle_child_t::id>(hidden)
            .field<&particle_child_t::at>(hidden)
            .field<&particle_child_t::name>()
            .field<&particle_child_t::effect>()
            .field<&particle_child_t::offset>(units::METRES)
            .field<&particle_child_t::rotation>(units::DEGREES)
            .field<&particle_child_t::scale>(min(0.001), tooltip("Of sizes, distances and speeds"))
            .field<&particle_child_t::amount>(min(0.0), tooltip("Of its emitters' rates and bursts"))
            .field<&particle_child_t::delay>(min(0.0), units::SECONDS, tooltip("From this effect's start to its own"))
            .field<&particle_child_t::values>(tooltip("Its exposed values, where nothing is linked to them"));

        data_type<particle_effect_t>(types, icon("particles"), tooltip("Particle emitters that play together"))
            .field<&particle_effect_t::inputs>(
                label("Exposed Values"), tooltip("What a source, the game or an effect that plays this one may set"))
            .field<&particle_effect_t::emitters>()
            .field<&particle_effect_t::effects>(tooltip("Other effects, played along"))
            .field<&particle_effect_t::nodes>(tooltip("Nodes that give values to steps, emitters and effects"))
            .field<&particle_effect_t::links>(tooltip("From a value's output to an input"))
            .field<&particle_effect_t::groups>(tooltip("Nodes framed together in the graph window"));

        component<particle_source_t>(types, icon("particles"),
                                     tooltip("Plays a particle effect from the entity in Play, its +Y is up"))
            .field<&particle_source_t::effect>()
            .field<&particle_source_t::playing>(
                tooltip("Starts with Play. Set by the game to start and stop it: what lives plays out. An effect that "
                        "comes to its end turns it off"))
            .field<&particle_source_t::amount>(min(0.0), tooltip("Of its emitters' rates and bursts"))
            .field<&particle_source_t::values>(tooltip("The effect's exposed values set here"));
    }
} // namespace tau::reflection
