#include "tau/components/view_link.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_view_link(types_t& types)
    {
        component<view_link_t>(
            types, icon("view_link"),
            tooltip("The entity's mesh shows the world as seen from the exit: what lies beyond its front (+Z, the mesh "
                    "in its z = 0 plane) continues out of the exit's front. Off, the mesh shows its own material"))
            .field<&view_link_t::exit>(tooltip("The frame the view continues from (its +Z the far side's front)"))
            .field<&view_link_t::enabled>();
    }
} // namespace tau::reflection
