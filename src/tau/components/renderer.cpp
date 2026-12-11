#include "tau/components/renderer.h"

#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"
#include "tau/serialization.h"

namespace tau
{
    asset_t<material_t> slot_material(const mesh_renderer_t& renderer, const mesh_t* mesh, u32_t submesh)
    {
        if (submesh < renderer.materials.size() && renderer.materials[submesh].is_valid())
        {
            return renderer.materials[submesh];
        }
        if (mesh && submesh < mesh->submeshes.size()) { return mesh->submeshes[submesh].material; }
        return {};
    }
} // namespace tau

namespace tau::reflection
{
    void reflect_mesh_renderer(ctx_t& ctx)
    {
        component<mesh_renderer_t>(ctx)
            .field<&mesh_renderer_t::mesh>()
            .field<&mesh_renderer_t::materials>()
            .tooltip("One per submesh, an empty slot draws the material the mesh brought")
            .field<&mesh_renderer_t::casts_shadow>()
            .field<&mesh_renderer_t::contributes_gi>("Contributes GI")
            .tooltip("Off: the GI's probe rays pass through it (it neither bounces light nor blocks it there), it "
                     "still receives the GI; for small or fast movers");

        // set_enabled<mesh_renderer_t> turns one off now: dropped from old scenes
        static constexpr serialization::field_move_t GONE[] = {{"active"}};
        serialization::register_field_moves<mesh_renderer_t>(GONE);
    }
} // namespace tau::reflection
