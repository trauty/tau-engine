#include "tau/components/reflection_probe.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_reflection_probe(ctx_t& ctx)
    {
        component<reflection_probe_t>(ctx)
            .tooltip("The entity's box (the unit cube scaled by the transform) is where it applies and the proxy its "
                     "reflections are projected onto; captured at runtime from the capture point. Inside the box it "
                     "replaces the specular ambient, outside it fades out over the fade distance; overlapping "
                     "probes: the smaller box wins")
            .field<&reflection_probe_t::capture_offset>()
            .unit(units::METRES)
            .tooltip("From the box's centre along its axes (not scaled with it); must be in open space")
            .field<&reflection_probe_t::fade>()
            .min(0.0)
            .unit(units::METRES);
    }
} // namespace tau::reflection
