#pragma once

#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/nodes/graph.h"
#include "tau/particles/effect.h"

#include <vector>

namespace tau
{
    // plays its effect in Play from its entity, +y its up (in Edit while it is selected, on repeat). The fields may
    // change while it plays; one for a moment (a hit, a splash) is particles::burst instead
    struct TAU_ENGINE_API particle_source_t
    {
        data_ref_t<particle_effect_t> effect;
        // true: plays, from the start of Play when saved so; false: nothing new, what lives plays out. An effect that
        // comes to an end sets it false; true again starts it over
        bool playing = true;
        // of its emitters' rates and bursts
        f32 amount = 1.0f;
        // the effect's exposed values set here, by name (particles::set)
        std::vector<nodes::value_t> values;
    };
} // namespace tau
