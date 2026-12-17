#include "tau/components/skinning.h"

#include "tau/assets/clip.h"
#include "tau/assets/skeleton.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_skinning(types_t& types)
    {
        component<skinned_mesh_t>(types, icon("skinned_mesh"))
            .field<&skinned_mesh_t::skeleton>()
            .field<&skinned_mesh_t::skeleton_root>()
            .field<&skinned_mesh_t::morph_weights>();

        component<socket_t>(types, icon("socket"))
            .field<&socket_t::owner>()
            .field<&socket_t::joint>()
            .field<&socket_t::offset_position>(units::METRES, tooltip("Relative to the joint"))
            .field<&socket_t::offset_rotation>()
            .field<&socket_t::offset_scale>();

        component<clip_player_t>(types, icon("clip_player"))
            .field<&clip_player_t::clip>()
            .field<&clip_player_t::time>(min(0.0), units::SECONDS)
            .field<&clip_player_t::speed>()
            .field<&clip_player_t::loop>()
            .field<&clip_player_t::playing>();
    }
} // namespace tau::reflection
