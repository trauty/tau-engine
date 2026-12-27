#include "tau/components/flicker.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool has_curve(const flicker_t& f) { return f.pattern == flicker_pattern_e::CURVE; }
    } // namespace

    void reflect_flicker(types_t& types)
    {
        enumeration<flicker_pattern_e>(types)
            .value<flicker_pattern_e::TUBE>(tooltip("An old fluorescent tube: steady, then it fails to start again"))
            .value<flicker_pattern_e::CONTACT>(
                tooltip("A loose contact: short sharp gaps, now and then off for longer"))
            .value<flicker_pattern_e::FIRE>(tooltip("A flame: never still, never out"))
            .value<flicker_pattern_e::PULSE>(tooltip("Slowly up and down, once every two seconds"))
            .value<flicker_pattern_e::CURVE>(tooltip("Your own: how bright it is over one round"));

        component<flicker_t>(
            types, icon("flicker"),
            tooltip("The lights and glowing meshes of this entity and of everything under it dim together, by a "
                    "pattern. A light's intensity is the lamp at its brightest"))
            .field<&flicker_t::pattern>()
            .field<&flicker_t::curve>(visible_if<&has_curve>)
            .field<&flicker_t::speed>(min(0.0), tooltip("Times the pattern's own pace; Curve: rounds a second"))
            .field<&flicker_t::depth>(range(0.0, 1.0), tooltip("How much of the light goes at the darkest. 1: all"))
            .field<&flicker_t::seed>(tooltip("Lamps with the same seed flicker in step. 0: each its own"));
    }
} // namespace tau::reflection
