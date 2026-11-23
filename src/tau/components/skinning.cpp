#include "tau/components/skinning.h"

#include "tau/assets/clip.h"
#include "tau/assets/skeleton.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_skinning(ctx_t& ctx)
    {
        component<skinned_mesh_t>(ctx, "Skinned Mesh")
            .field<&skinned_mesh_t::skeleton>("Skeleton")
            .field<&skinned_mesh_t::skeleton_root>("Skeleton Root")
            .field<&skinned_mesh_t::morph_weights>("Morph Weights");

        component<socket_t>(ctx, "Socket")
            .field<&socket_t::owner>("Owner")
            .field<&socket_t::joint>("Joint")
            .field<&socket_t::offset_position>("Offset Position")
            .field<&socket_t::offset_rotation>("Offset Rotation")
            .field<&socket_t::offset_scale>("Offset Scale");

        component<clip_player_t>(ctx, "Clip Player")
            .field<&clip_player_t::clip>("Clip")
            .field<&clip_player_t::time>("Time")
            .field<&clip_player_t::speed>("Speed")
            .field<&clip_player_t::loop>("Loop")
            .field<&clip_player_t::playing>("Playing");
    }
} // namespace tau::reflection
