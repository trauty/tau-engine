#include "collision_cooker.h"

#include "tau/log.h"
#include "tau/os.h"

#include <algorithm>
#include <vector>

namespace tau::cooker::collision
{
    std::span<const model::primitive_desc_t> parts_of(std::span<const model::primitive_desc_t> primitives,
                                                      size_t outputs, size_t i)
    {
        if (outputs == 1) { return primitives; }
        return i < primitives.size() ? primitives.subspan(i, 1) : std::span<const model::primitive_desc_t>{};
    }

    bool skinned(std::span<const model::primitive_desc_t> parts)
    {
        return std::any_of(parts.begin(), parts.end(),
                           [](const model::primitive_desc_t& p) { return !p.joints.empty() && !p.weights.empty(); });
    }

    bool write_collision(std::span<const model::primitive_desc_t> parts, collision_kind_e kind, const std::string& name,
                         const std::string& output_path)
    {
        std::vector<vec3> positions;
        std::vector<u32> indices;
        for (const model::primitive_desc_t& p : parts)
        {
            const u32 base = static_cast<u32>(positions.size());
            const u32 count = p.vertex_count();
            for (u32 v = 0; v < count; v++)
            {
                positions.push_back({p.positions[v * 3ull], p.positions[v * 3ull + 1], p.positions[v * 3ull + 2]});
            }
            for (const u32 index : p.indices) { indices.push_back(base + (index < count ? index : 0)); }
        }

        std::string error;
        const std::vector<u8> cooked = physics::cook_collision(positions, indices, kind, error);
        if (cooked.empty())
        {
            TAU_LOG_ERROR("COLLISION_COOKER", "{}: no collision mesh: {}", name, error);
            return false;
        }
        return os::write_file_atomic(output_path, cooked);
    }
} // namespace tau::cooker::collision
