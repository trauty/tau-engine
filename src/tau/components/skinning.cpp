#include "tau/components/skinning.h"

#include "tau/assets/clip.h"
#include "tau/assets/skeleton.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_skinning(ctx_t& ctx)
    {
        component<skinned_mesh_t>(ctx)
            .field<&skinned_mesh_t::skeleton>()
            .field<&skinned_mesh_t::skeleton_root>()
            .field<&skinned_mesh_t::morph_weights>();

        component<socket_t>(ctx)
            .field<&socket_t::owner>()
            .field<&socket_t::joint>()
            .field<&socket_t::offset_position>()
            .unit(units::METRES)
            .tooltip("Relative to the joint")
            .field<&socket_t::offset_rotation>()
            .field<&socket_t::offset_scale>();

        component<clip_player_t>(ctx)
            .field<&clip_player_t::clip>()
            .field<&clip_player_t::time>()
            .min(0.0)
            .unit(units::SECONDS)
            .field<&clip_player_t::speed>()
            .field<&clip_player_t::loop>()
            .field<&clip_player_t::playing>();
    }
} // namespace tau::reflection
