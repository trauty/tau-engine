#include "tau/components/force_field.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool bounded(const force_field_t& f) { return f.shape != force_shape_e::EVERYWHERE; }
    } // namespace

    void reflect_force_field(types_t& types)
    {
        enumeration<force_shape_e>(types)
            .value<force_shape_e::EVERYWHERE>(tooltip("The whole world"))
            .value<force_shape_e::ELLIPSOID>(tooltip("The ellipsoid inside the box"));
        component<force_field_t>(
            types, icon("force_field"),
            tooltip(
                "Air in motion in the entity's box (the unit cube scaled by the transform), the ellipsoid inside it "
                "or everywhere: it carries the particles whose effect has a Force Fields step. Wind, whirl, pull "
                "and its own motion add up, and so do fields that overlap"))
            .field<&force_field_t::shape>()
            .field<&force_field_t::edge>(label("Edge Fade"), range(0.0, 1.0),
                                         tooltip("The share of the shape's radius it fades in over from its surface. "
                                                 "0: a hard edge"),
                                         visible_if<&bounded>)
            .field<&force_field_t::wind>(units::METRES_PER_SECOND, tooltip("Along the entity's axes"))
            .field<&force_field_t::whirl>(units::METRES_PER_SECOND,
                                          tooltip("Around the entity's +Y, counterclockwise from above"))
            .field<&force_field_t::pull>(units::METRES_PER_SECOND, tooltip("Towards its middle; below 0 away from it"))
            .field<&force_field_t::carry>(tooltip("The share of the entity's own motion the air goes along with: 1 as "
                                                  "fast as what moves through it, a runner, a lorry"));
    }
} // namespace tau::reflection
