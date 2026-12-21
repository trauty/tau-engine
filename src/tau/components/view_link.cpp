#include "tau/components/view_link.h"

#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau
{
    mat4 view_link_frame(const mat4& world)
    {
        mat4 r;
        const vec3 x = normalize(world[0].xyz());
        const vec3 y = normalize(world[1].xyz() - x * dot(x, world[1].xyz()));
        r[0] = vec4(x, 0.0f);
        r[1] = vec4(y, 0.0f);
        r[2] = vec4(cross(x, y), 0.0f);
        r[3] = vec4(world[3].xyz(), 1.0f);
        return r;
    }

    mat4 view_link_through(const mat4& surface, const mat4& exit)
    {
        // half a turn about +Y: the surface's front continues out of the exit's front
        mat4 turn;
        turn[0] = vec4(-1.0f, 0.0f, 0.0f, 0.0f);
        turn[2] = vec4(0.0f, 0.0f, -1.0f, 0.0f);
        return view_link_frame(exit) * turn * inverse(view_link_frame(surface));
    }
} // namespace tau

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
