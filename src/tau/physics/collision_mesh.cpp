#include "tau/physics/collision_mesh.h"

// clang-format off
#include <Jolt/Jolt.h>
// clang-format on
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/physics/physics_internal.h"

#include <Jolt/Core/StreamIn.h>
#include <Jolt/Core/StreamOut.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <bit>
#include <cstring>
#include <unordered_map>
#include <utility>

// header, then the shape as Jolt's SaveWithChildren writes it
namespace tau
{
    namespace
    {
        constexpr u32 TAU_COLLISION_MAGIC = 0x4c4f4354; // "TCOL"

        struct collision_header_t
        {
            u32 magic = TAU_COLLISION_MAGIC;
            u32 version = TAU_COLLISION_VERSION;
            u64 jolt = 0;
            u32 kind = 0;
            u32 pad = 0;
        };

        // Jolt's streams over the engine's byte writer / reader
        class bytes_out_t final : public JPH::StreamOut
        {
          public:
            explicit bytes_out_t(byte_writer_t& out) : m_out(out) {}

            void WriteBytes(const void* data, size_t size) override { m_out.put(data, size); }
            bool IsFailed() const override { return false; }

          private:
            byte_writer_t& m_out;
        };

        class bytes_in_t final : public JPH::StreamIn
        {
          public:
            explicit bytes_in_t(byte_reader_t& in) : m_in(in) {}

            void ReadBytes(void* out, size_t size) override { m_in.take(out, size); }
            bool IsEOF() const override { return !m_in.ok; }
            bool IsFailed() const override { return !m_in.ok; }

          private:
            byte_reader_t& m_in;
        };

        struct position_hash_t
        {
            size_t operator()(const vec3& p) const
            {
                const u64 x = std::bit_cast<u32>(p.x);
                const u64 y = std::bit_cast<u32>(p.y);
                const u64 z = std::bit_cast<u32>(p.z);
                return static_cast<size_t>((x * 0x9e3779b97f4a7c15ull) ^ (y * 0xc2b2ae3d27d4eb4full) ^
                                           (z * 0x165667b19e3779f9ull));
            }
        };

        struct position_equal_t
        {
            bool operator()(const vec3& a, const vec3& b) const { return std::memcmp(&a, &b, sizeof(vec3)) == 0; }
        };

        // the referenced positions, each once: triangles share their edges across uv / normal seams
        struct welded_t
        {
            JPH::VertexList vertices;
            JPH::IndexedTriangleList triangles;
        };

        welded_t weld(std::span<const vec3> positions, std::span<const u32> indices)
        {
            welded_t out;
            std::unordered_map<vec3, u32, position_hash_t, position_equal_t> index_of;
            std::vector<u32> remap(positions.size(), ~0u);
            u32 at[3];
            for (size_t i = 0; i + 2 < indices.size(); i += 3)
            {
                for (u32 c = 0; c < 3; c++)
                {
                    const u32 index = indices[i + c];
                    if (index >= positions.size()) { return {}; }
                    if (remap[index] == ~0u)
                    {
                        const vec3& p = positions[index];
                        const auto [it, inserted] = index_of.try_emplace(p, static_cast<u32>(out.vertices.size()));
                        if (inserted) { out.vertices.push_back({p.x, p.y, p.z}); }
                        remap[index] = it->second;
                    }
                    at[c] = remap[index];
                }
                out.triangles.push_back({at[0], at[1], at[2], 0});
            }
            return out;
        }

        JPH::Shape::ShapeResult build(welded_t& welded, collision_kind_e kind)
        {
            if (kind == collision_kind_e::TRIANGLES)
            {
                // sanitized: degenerate and duplicate triangles go
                return JPH::MeshShapeSettings(std::move(welded.vertices), std::move(welded.triangles)).Create();
            }
            JPH::Array<JPH::Vec3> points;
            points.reserve(welded.vertices.size());
            for (const JPH::Float3& v : welded.vertices) { points.push_back(JPH::Vec3(v)); }
            // past 256 points Jolt keeps the farthest
            return JPH::ConvexHullShapeSettings(points).Create();
        }

        // Jolt's allocator and factory for a scope
        struct jolt_user_t
        {
            jolt_user_t() { physics::detail::acquire_jolt(); }
            ~jolt_user_t() { physics::detail::release_jolt(); }
            jolt_user_t(const jolt_user_t&) = delete;
            jolt_user_t& operator=(const jolt_user_t&) = delete;
        };

        void release(const JPH::Shape*& shape)
        {
            if (!shape) { return; }
            shape->Release();
            shape = nullptr;
            physics::detail::release_jolt();
        }
    } // namespace

    collision_mesh_t::~collision_mesh_t()
    {
        release(shape);
        renderer::destroy_overlay_shape(edges);
    }

    collision_mesh_t::collision_mesh_t(collision_mesh_t&& other) noexcept
        : kind(other.kind), shape(std::exchange(other.shape, nullptr)), edges(std::exchange(other.edges, {}))
    {
    }

    collision_mesh_t& collision_mesh_t::operator=(collision_mesh_t&& other) noexcept
    {
        if (this == &other) { return *this; }
        release(shape);
        renderer::destroy_overlay_shape(edges);
        kind = other.kind;
        shape = std::exchange(other.shape, nullptr);
        edges = std::exchange(other.edges, {});
        return *this;
    }

    std::optional<collision_mesh_t> asset_loader_t<collision_mesh_t>::load(const std::string& path,
                                                                           std::span<const u8> bytes)
    {
        byte_reader_t in{bytes};
        const collision_header_t header = in.read<collision_header_t>();
        if (!in.ok || header.magic != TAU_COLLISION_MAGIC)
        {
            TAU_LOG_ERROR("COLLISION", "Invalid .taucollision file: {}", path);
            return std::nullopt;
        }
        if (header.version != TAU_COLLISION_VERSION || header.jolt != physics::jolt_version())
        {
            TAU_LOG_ERROR("COLLISION",
                          "Unsupported .taucollision version {} / Jolt {:08x} (engine expects {} / {:08x}), "
                          "recook: {}",
                          header.version, header.jolt, TAU_COLLISION_VERSION, physics::jolt_version(), path);
            return std::nullopt;
        }
        if (header.kind > static_cast<u32>(collision_kind_e::CONVEX))
        {
            TAU_LOG_ERROR("COLLISION", "Unknown collision kind {} in: {}", header.kind, path);
            return std::nullopt;
        }

        // the asset holds a Jolt user while it holds the shape
        physics::detail::acquire_jolt();
        collision_mesh_t asset;
        asset.kind = static_cast<collision_kind_e>(header.kind);
        {
            bytes_in_t stream(in);
            JPH::Shape::IDToShapeMap shapes;
            JPH::Shape::IDToMaterialMap materials;
            const JPH::Shape::ShapeResult result = JPH::Shape::sRestoreWithChildren(stream, shapes, materials);
            if (!stream.IsFailed() && !result.HasError() && result.Get())
            {
                asset.shape = result.Get().GetPtr();
                asset.shape->AddRef();
            }
            else
            {
                TAU_LOG_ERROR("COLLISION", "Could not read the shape in {}: {}", path,
                              result.HasError() ? result.GetError().c_str() : "truncated");
            }
        }
        if (!asset.shape)
        {
            physics::detail::release_jolt();
            return std::nullopt;
        }
        return asset;
    }
} // namespace tau

namespace tau::physics
{
    u64 jolt_version()
    {
        using JPH::uint64;
        return JPH_VERSION_ID;
    }

    std::vector<u8> cook_collision(std::span<const vec3> positions, std::span<const u32> indices, collision_kind_e kind,
                                   std::string& error)
    {
        // Jolt's arrays allocate through it
        const jolt_user_t jolt;
        welded_t welded = weld(positions, indices);
        if (welded.triangles.empty())
        {
            error = indices.size() < 3 ? "no triangles" : "an index past the positions";
            return {};
        }
        const JPH::Shape::ShapeResult result = build(welded, kind);
        if (result.HasError() || !result.Get())
        {
            error = result.HasError() ? result.GetError().c_str() : "no shape";
            return {};
        }

        byte_writer_t out;
        out.write(collision_header_t{.jolt = jolt_version(), .kind = static_cast<u32>(kind)});
        bytes_out_t stream(out);
        JPH::Shape::ShapeToIDMap shapes;
        JPH::Shape::MaterialToIDMap materials;
        result.Get()->SaveWithChildren(stream, shapes, materials);
        return std::move(out.data);
    }
} // namespace tau::physics
