#include "tau/components/decal.h"

#include "tau/assets/material.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    namespace
    {
        bool emits_light(const decal_t& d) { return d.emits_light; }
    } // namespace

    void reflect_decal(types_t& types)
    {
        enumeration<decal_receive_e>(types)
            .value<decal_receive_e::STATIC>(tooltip("Surfaces that never moved while simulating"))
            .value<decal_receive_e::DYNAMIC>(tooltip("Surfaces that moved while simulating, or skinned ones"));

        component<decal_t>(
            types, icon("decal"),
            tooltip("Paints a Decal-class material into the surfaces inside the entity's box: the unit cube scaled by "
                    "the transform, projecting along its -Z (the image faces +Z). A direct child of a mesh renderer "
                    "paints only that renderer"))
            .field<&decal_t::material>()
            .field<&decal_t::opacity>(range(0.0, 1.0))
            .field<&decal_t::angle_fade>(
                range(0.0, 1.0),
                tooltip("The cosine between the surface normal and the box's +Z where the decal is gone"))
            .field<&decal_t::end_fade>(min(0.0),
                                       tooltip("Fades towards the box's ends over 1 / end fade of its half depth"))
            .field<&decal_t::receive>()
            .field<&decal_t::layer>(
                tooltip("Higher on top, ties in a fixed order (by guid: kept across edits and reloads)"))
            .field<&decal_t::emits_light>(
                tooltip("An emissive decal (not attached to a mesh renderer) is also a rect area light on its box's +Z "
                        "face"))
            .field<&decal_t::light_range>(min(0.0), units::METRES,
                                          tooltip("0: where its intensity / d^2 falls to ~82 lx, 2 to 64 m"),
                                          visible_if<&emits_light>);
    }
} // namespace tau::reflection
