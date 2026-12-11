#pragma once

#include "tau-cooker/model_desc.h"
#include "tau/physics/collision_mesh.h"

#include <span>
#include <string>

namespace tau::cooker::collision
{
    // what one of a mesh's outputs holds: every primitive (one output) or the i-th (one per primitive)
    std::span<const model::primitive_desc_t> parts_of(std::span<const model::primitive_desc_t> primitives,
                                                      size_t outputs, size_t i);

    // skinned primitives deform: an output holding one gets none
    bool skinned(std::span<const model::primitive_desc_t> parts);

    // the parts' triangles, or their hull, as one collision mesh
    bool write_collision(std::span<const model::primitive_desc_t> parts, collision_kind_e kind, const std::string& name,
                         const std::string& output_path);
} // namespace tau::cooker::collision
