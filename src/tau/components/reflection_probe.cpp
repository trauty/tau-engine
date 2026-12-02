#include "tau/components/reflection_probe.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_reflection_probe(ctx_t& ctx)
    {
        component<reflection_probe_t>(ctx, "Reflection Probe")
            .field<&reflection_probe_t::capture_offset>("Capture Offset")
            .field<&reflection_probe_t::fade>("Fade");
    }
} // namespace tau::reflection
