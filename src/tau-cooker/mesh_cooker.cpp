#include "mesh_cooker.h"

#include "tau/assets/bytes.h"
#include "tau/assets/mesh_format.h"
#include "tau/log.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <meshoptimizer.h>
#include <vector>

namespace tau::cooker::mesh
{
    namespace
    {
        // a submesh above this is cut into spatial chunks of about the target, each with its own vertices
        constexpr u32_t SPLIT_MIN_TRIS = 100000;
        constexpr u32_t SPLIT_TARGET_TRIS = 32000;
        // a chain stops around here; each level aims at half the last; a level saving under 15 % ends it
        constexpr u32_t LOD_MIN_TRIS = 120;
        constexpr f32 LOD_RATIO = 0.5f;
        constexpr f32 LOD_MIN_GAIN = 0.85f;
        constexpr f32 LOD_TARGET_ERROR = 0.5f;

        // the core streams come first, in file order
        enum core_e : u32_t
        {
            POSITION,
            NORMAL,
            UV0,
            TANGENT,
            CORE_COUNT,
        };

        struct stream_t
        {
            mesh_stream_e kind = mesh_stream_e::UV1;
            u32_t element_size = 0;
            std::string name;
            std::vector<u8_t> data;
        };

        // vertices of a submesh or a part: every stream holds vertex_count elements
        struct geometry_t
        {
            std::vector<stream_t> streams;
            std::vector<u32_t> indices;
            u32_t vertex_count = 0;
            // meshopt_SimplifyVertex_Lock on chunk cuts
            std::vector<u8_t> lock;
        };

        const f32* floats(const stream_t& stream) { return reinterpret_cast<const f32*>(stream.data.data()); }

        template <typename T>
        bool fill(stream_t& stream, const std::vector<T>& values, u32_t count)
        {
            stream.data.assign(static_cast<std::size_t>(count) * stream.element_size, 0);
            if (values.empty() || values.size() * sizeof(T) < stream.data.size()) { return false; }
            std::memcpy(stream.data.data(), values.data(), stream.data.size());
            return true;
        }

        // a copy holding only `vertices`, in that order
        geometry_t gather(const geometry_t& from, const std::vector<u32_t>& vertices)
        {
            geometry_t to;
            to.vertex_count = static_cast<u32_t>(vertices.size());
            to.streams.resize(from.streams.size());
            for (std::size_t s = 0; s < from.streams.size(); s++)
            {
                const stream_t& in = from.streams[s];
                stream_t& out = to.streams[s];
                out.kind = in.kind;
                out.element_size = in.element_size;
                out.name = in.name;
                out.data.resize(vertices.size() * in.element_size);
                for (std::size_t v = 0; v < vertices.size(); v++)
                {
                    std::memcpy(out.data.data() + v * in.element_size,
                                in.data.data() + static_cast<std::size_t>(vertices[v]) * in.element_size,
                                in.element_size);
                }
            }
            if (!from.lock.empty())
            {
                to.lock.resize(vertices.size());
                for (std::size_t v = 0; v < vertices.size(); v++) { to.lock[v] = from.lock[vertices[v]]; }
            }
            return to;
        }

        // every stream and the lock flags through a meshopt remap of `unique` vertices
        void remap_streams(geometry_t& g, const std::vector<u32_t>& remap, std::size_t source_count, std::size_t unique)
        {
            for (stream_t& stream : g.streams)
            {
                std::vector<u8_t> out(unique * stream.element_size);
                meshopt_remapVertexBuffer(out.data(), stream.data.data(), source_count, stream.element_size,
                                          remap.data());
                stream.data = std::move(out);
            }
            if (!g.lock.empty())
            {
                std::vector<u8_t> out(unique);
                meshopt_remapVertexBuffer(out.data(), g.lock.data(), source_count, 1, remap.data());
                g.lock = std::move(out);
            }
            g.vertex_count = static_cast<u32_t>(unique);
        }

        // per-corner tangents, then the vertices split where corners disagree (uv mirror seams)
        void generate_tangents(geometry_t& g)
        {
            const std::size_t corners = g.indices.size();
            if (corners == 0) { return; }

            std::vector<f32> corner_tangents(corners * 4);
            meshopt_generateTangents(corner_tangents.data(), g.indices.data(), corners, floats(g.streams[POSITION]),
                                     g.vertex_count, 12, floats(g.streams[NORMAL]), 12, floats(g.streams[UV0]), 8, 0);

            // unindexed: one vertex per corner
            geometry_t flat;
            flat.streams = g.streams;
            for (std::size_t s = 0; s < g.streams.size(); s++)
            {
                const u32_t size = g.streams[s].element_size;
                stream_t& out = flat.streams[s];
                out.data.resize(corners * size);
                if (s == TANGENT)
                {
                    std::memcpy(out.data.data(), corner_tangents.data(), out.data.size());
                    continue;
                }
                for (std::size_t c = 0; c < corners; c++)
                {
                    std::memcpy(out.data.data() + c * size,
                                g.streams[s].data.data() + static_cast<std::size_t>(g.indices[c]) * size, size);
                }
            }

            std::vector<meshopt_Stream> streams;
            for (const stream_t& stream : flat.streams)
            {
                streams.push_back({stream.data.data(), stream.element_size, stream.element_size});
            }
            std::vector<u32_t> remap(corners);
            const std::size_t unique = meshopt_generateVertexRemapMulti(remap.data(), nullptr, corners, corners,
                                                                        streams.data(), streams.size());

            g.indices.resize(corners);
            meshopt_remapIndexBuffer(g.indices.data(), nullptr, corners, remap.data());
            g.streams = std::move(flat.streams);
            remap_streams(g, remap, corners, unique);
        }

        // median splits along the longest axis of the triangle centroids until each range holds at most `target`
        void split_range(u32_t* order, u32_t count, const vec3* centroid, u32_t target, std::vector<u32_t>& ends,
                         u32_t base)
        {
            if (count <= target)
            {
                ends.push_back(base + count);
                return;
            }
            vec3 lo = {FLT_MAX, FLT_MAX, FLT_MAX};
            vec3 hi = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (u32_t i = 0; i < count; i++)
            {
                const vec3& c = centroid[order[i]];
                lo = {std::min(lo.x, c.x), std::min(lo.y, c.y), std::min(lo.z, c.z)};
                hi = {std::max(hi.x, c.x), std::max(hi.y, c.y), std::max(hi.z, c.z)};
            }
            const vec3 e = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
            const int axis = e.x >= e.y && e.x >= e.z ? 0 : (e.y >= e.z ? 1 : 2);
            const u32_t half = count / 2;
            std::nth_element(order, order + half, order + count,
                             [&](u32_t a, u32_t b) { return centroid[a][axis] < centroid[b][axis]; });
            split_range(order, half, centroid, target, ends, base);
            split_range(order + half, count - half, centroid, target, ends, base + half);
        }

        // chunks above SPLIT_MIN_TRIS, positions on a cut locked so neighbouring chunks' LODs keep meeting
        std::vector<geometry_t> split(geometry_t g)
        {
            const u32_t tris = static_cast<u32_t>(g.indices.size() / 3);
            std::vector<geometry_t> pieces;
            if (tris < SPLIT_MIN_TRIS)
            {
                pieces.push_back(std::move(g));
                return pieces;
            }

            const f32* pos = floats(g.streams[POSITION]);
            std::vector<vec3> centroid(tris);
            std::vector<u32_t> order(tris);
            for (u32_t t = 0; t < tris; t++)
            {
                vec3 c;
                for (u32_t k = 0; k < 3; k++)
                {
                    const f32* p = pos + static_cast<std::size_t>(g.indices[t * 3 + k]) * 3;
                    c = {c.x + p[0], c.y + p[1], c.z + p[2]};
                }
                centroid[t] = {c.x / 3.0f, c.y / 3.0f, c.z / 3.0f};
                order[t] = t;
            }
            std::vector<u32_t> ends;
            split_range(order.data(), tris, centroid.data(), SPLIT_TARGET_TRIS, ends, 0);

            // a position used by more than one chunk (also through a duplicate at a uv seam) is on a cut
            std::vector<u32_t> pos_id(g.vertex_count);
            std::vector<u32_t> pos_chunk(g.vertex_count, ~0u);
            std::vector<u8_t> pos_cut(g.vertex_count, 0);
            meshopt_generatePositionRemap(pos_id.data(), pos, g.vertex_count, 12);
            u32_t begin = 0;
            for (const u32_t end : ends)
            {
                for (u32_t t = begin; t < end; t++)
                {
                    for (u32_t k = 0; k < 3; k++)
                    {
                        const u32_t id = pos_id[g.indices[order[t] * 3 + k]];
                        if (pos_chunk[id] != ~0u && pos_chunk[id] != end) { pos_cut[id] = 1; }
                        pos_chunk[id] = end;
                    }
                }
                begin = end;
            }
            g.lock.assign(g.vertex_count, 0);
            for (u32_t v = 0; v < g.vertex_count; v++)
            {
                if (pos_cut[pos_id[v]]) { g.lock[v] = meshopt_SimplifyVertex_Lock; }
            }

            std::vector<u32_t> local(g.vertex_count, ~0u);
            std::vector<u32_t> touched;
            begin = 0;
            for (const u32_t end : ends)
            {
                touched.clear();
                std::vector<u32_t> indices;
                indices.reserve(static_cast<std::size_t>(end - begin) * 3);
                for (u32_t t = begin; t < end; t++)
                {
                    for (u32_t k = 0; k < 3; k++)
                    {
                        const u32_t v = g.indices[order[t] * 3 + k];
                        if (local[v] == ~0u)
                        {
                            local[v] = static_cast<u32_t>(touched.size());
                            touched.push_back(v);
                        }
                        indices.push_back(local[v]);
                    }
                }
                geometry_t& piece = pieces.emplace_back(gather(g, touched));
                piece.indices = std::move(indices);
                for (const u32_t v : touched) { local[v] = ~0u; }
                begin = end;
            }
            return pieces;
        }

        void sphere_of(const f32* positions, u32_t count, vec3& center, f32& radius)
        {
            center = {};
            radius = 0.0f;
            if (count == 0) { return; }

            vec3 lo = {FLT_MAX, FLT_MAX, FLT_MAX};
            vec3 hi = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (u32_t v = 0; v < count; v++)
            {
                const f32* p = positions + static_cast<std::size_t>(v) * 3;
                lo = {std::min(lo.x, p[0]), std::min(lo.y, p[1]), std::min(lo.z, p[2])};
                hi = {std::max(hi.x, p[0]), std::max(hi.y, p[1]), std::max(hi.z, p[2])};
            }
            center = {(lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f, (lo.z + hi.z) * 0.5f};
            f32 max_sq = 0.0f;
            for (u32_t v = 0; v < count; v++)
            {
                const f32* p = positions + static_cast<std::size_t>(v) * 3;
                const f32 dx = p[0] - center.x;
                const f32 dy = p[1] - center.y;
                const f32 dz = p[2] - center.z;
                max_sq = std::max(max_sq, dx * dx + dy * dy + dz * dz);
            }
            radius = std::sqrt(max_sq);
        }

        // level 0 and the chain below it, appended to `out` (part-local indices)
        u32_t build_lods(const geometry_t& g, std::vector<u32_t>& out, mesh_lod_t* lods)
        {
            lods[0] = {static_cast<u32_t>(out.size()), static_cast<u32_t>(g.indices.size()), 0.0f};
            out.insert(out.end(), g.indices.begin(), g.indices.end());

            const f32* pos = floats(g.streams[POSITION]);
            const f32* nrm = floats(g.streams[NORMAL]);
            const f32* uv = floats(g.streams[UV0]);
            std::vector<f32> attr(static_cast<std::size_t>(g.vertex_count) * 5);
            for (u32_t v = 0; v < g.vertex_count; v++)
            {
                std::memcpy(&attr[v * 5ull], nrm + v * 3ull, 12);
                std::memcpy(&attr[v * 5ull + 3], uv + v * 2ull, 8);
            }
            static const f32 weights[5] = {0.5f, 0.5f, 0.5f, 0.25f, 0.25f};
            const u8_t* lock = g.lock.empty() ? nullptr : g.lock.data();

            const f32 scale = meshopt_simplifyScale(pos, g.vertex_count, 12);
            f32 error = 0.0f;
            std::vector<u32_t> cur = g.indices;
            std::vector<u32_t> dst;
            u32_t level = 1;
            while (level < MESH_MAX_LODS && cur.size() > LOD_MIN_TRIS * 3)
            {
                dst.resize(cur.size());
                f32 e = 0.0f;
                const std::size_t target = static_cast<std::size_t>(static_cast<f32>(cur.size()) * LOD_RATIO) / 3 * 3;
                const std::size_t n =
                    meshopt_simplifyWithAttributes(dst.data(), cur.data(), cur.size(), pos, g.vertex_count, 12,
                                                   attr.data(), 20, weights, 5, lock, target, LOD_TARGET_ERROR, 0, &e);
                if (n == 0 || static_cast<f32>(n) > static_cast<f32>(cur.size()) * LOD_MIN_GAIN) { break; }

                // a level simplifies the last one: errors add up, conservatively
                error += e * scale;
                dst.resize(n);
                meshopt_optimizeVertexCache(dst.data(), dst.data(), n, g.vertex_count);
                lods[level] = {static_cast<u32_t>(out.size()), static_cast<u32_t>(n), error};
                out.insert(out.end(), dst.begin(), dst.end());
                cur.swap(dst);
                level++;
            }
            return level;
        }
    } // namespace

    bool write_mesh(const model::mesh_desc_t& mesh, std::span<const submesh_source_t> submeshes,
                    bool generate_missing_tangents, const std::string& output_path)
    {
        // the streams every part carries; extras are written when some submesh has them
        std::vector<stream_t> layout = {
            {mesh_stream_e::UV1,     12, "position", {}},
            {mesh_stream_e::UV1,     12, "normal",   {}},
            {mesh_stream_e::UV1,     8,  "uv0",      {}},
            {mesh_stream_e::UV1,     16, "tangent",  {}},
            {mesh_stream_e::UV1,     8,  {},         {}},
            {mesh_stream_e::COLOR,   16, {},         {}},
            {mesh_stream_e::JOINTS,  8,  {},         {}},
            {mesh_stream_e::WEIGHTS, 16, {},         {}},
        };
        constexpr std::size_t FIRST_MORPH = 8;

        // morph targets only when every submesh has the mesh's target count
        const std::size_t target_count = mesh.target_names.size() > 0 ? mesh.target_names.size()
                                         : submeshes.empty()          ? 0
                                                                      : submeshes[0].primitive->targets.size();
        const bool morphs =
            target_count > 0 && std::all_of(submeshes.begin(), submeshes.end(), [&](const submesh_source_t& s)
                                            { return s.primitive->targets.size() == target_count; });
        if (morphs)
        {
            for (std::size_t t = 0; t < target_count; t++)
            {
                const std::string name = t < mesh.target_names.size() ? mesh.target_names[t] : std::to_string(t);
                layout.push_back({mesh_stream_e::MORPH_POSITION, 12, name, {}});
                layout.push_back({mesh_stream_e::MORPH_NORMAL, 12, name, {}});
            }
        }
        std::vector<bool> present(layout.size(), false);
        for (std::size_t s = FIRST_MORPH; s < layout.size(); s += 2) { present[s] = true; }

        std::vector<mesh_submesh_record_t> records;
        std::vector<mesh_part_record_t> parts;
        std::vector<geometry_t> part_geometry;
        std::vector<u32_t> indices;
        u32_t vertex_count = 0;

        for (const submesh_source_t& source : submeshes)
        {
            const model::primitive_desc_t& p = *source.primitive;
            const u32_t count = p.vertex_count();

            geometry_t g;
            g.vertex_count = count;
            g.streams = layout;
            fill(g.streams[POSITION], p.positions, count);
            const bool has_normals = fill(g.streams[NORMAL], p.normals, count);
            const bool has_uv = fill(g.streams[UV0], p.uv0, count);
            const bool has_tangents = fill(g.streams[TANGENT], p.tangents, count);
            present[CORE_COUNT + 0] = fill(g.streams[CORE_COUNT + 0], p.uv1, count) || present[CORE_COUNT + 0];
            present[CORE_COUNT + 1] = fill(g.streams[CORE_COUNT + 1], p.colors, count) || present[CORE_COUNT + 1];
            present[CORE_COUNT + 2] = fill(g.streams[CORE_COUNT + 2], p.joints, count) || present[CORE_COUNT + 2];
            present[CORE_COUNT + 3] = fill(g.streams[CORE_COUNT + 3], p.weights, count) || present[CORE_COUNT + 3];
            if (morphs)
            {
                for (std::size_t t = 0; t < target_count; t++)
                {
                    fill(g.streams[FIRST_MORPH + t * 2], p.targets[t].positions, count);
                    present[FIRST_MORPH + t * 2 + 1] =
                        fill(g.streams[FIRST_MORPH + t * 2 + 1], p.targets[t].normals, count) ||
                        present[FIRST_MORPH + t * 2 + 1];
                }
            }
            g.indices.reserve(p.indices.size());
            for (const u32_t index : p.indices) { g.indices.push_back(index < count ? index : 0); }

            if (!has_tangents && generate_missing_tangents && has_normals && has_uv) { generate_tangents(g); }

            mesh_submesh_record_t& record = records.emplace_back();
            record.first_part = static_cast<u32_t>(parts.size());
            for (geometry_t& piece : split(std::move(g)))
            {
                if (piece.indices.empty()) { continue; }

                // one fetch order per part, unreferenced vertices dropped
                meshopt_optimizeVertexCache(piece.indices.data(), piece.indices.data(), piece.indices.size(),
                                            piece.vertex_count);
                std::vector<u32_t> remap(piece.vertex_count);
                const std::size_t unique = meshopt_optimizeVertexFetchRemap(remap.data(), piece.indices.data(),
                                                                            piece.indices.size(), piece.vertex_count);
                meshopt_remapIndexBuffer(piece.indices.data(), piece.indices.data(), piece.indices.size(),
                                         remap.data());
                remap_streams(piece, remap, piece.vertex_count, unique);

                mesh_part_record_t& part = parts.emplace_back();
                part.submesh = static_cast<u32_t>(records.size() - 1);
                part.first_vertex = vertex_count;
                part.vertex_count = piece.vertex_count;
                part.lod_count = build_lods(piece, indices, part.lods);
                sphere_of(floats(piece.streams[POSITION]), piece.vertex_count, part.local_center, part.local_radius);
                vertex_count += piece.vertex_count;
                part_geometry.push_back(std::move(piece));
            }
            record.part_count = static_cast<u32_t>(parts.size()) - record.first_part;
            record.material_guid = source.material_guid;
            record.material_path_length = static_cast<u32_t>(source.material_path.size());
            record.material_name_length = static_cast<u32_t>(source.material_name.size());
        }

        // every stream of every part, concatenated
        std::vector<stream_t> all = layout;
        for (std::size_t s = 0; s < all.size(); s++)
        {
            all[s].data.clear();
            all[s].data.reserve(static_cast<std::size_t>(vertex_count) * all[s].element_size);
            for (const geometry_t& piece : part_geometry)
            {
                all[s].data.insert(all[s].data.end(), piece.streams[s].data.begin(), piece.streams[s].data.end());
            }
        }

        mesh_header_t header;
        header.vertex_count = vertex_count;
        header.index_count = static_cast<u32_t>(indices.size());
        header.submesh_count = static_cast<u32_t>(records.size());
        header.part_count = static_cast<u32_t>(parts.size());
        sphere_of(floats(all[POSITION]), vertex_count, header.local_center, header.local_radius);

        byte_writer_t out;
        out.write(header);
        for (std::size_t i = 0; i < records.size(); i++)
        {
            mesh_submesh_record_t& record = records[i];
            // the submesh's parts are contiguous
            const u32_t first_vertex = record.part_count > 0 ? parts[record.first_part].first_vertex : 0;
            const u32_t last_vertex = record.part_count > 0
                                          ? parts[record.first_part + record.part_count - 1].first_vertex +
                                                parts[record.first_part + record.part_count - 1].vertex_count
                                          : 0;
            sphere_of(floats(all[POSITION]) + static_cast<std::size_t>(first_vertex) * 3, last_vertex - first_vertex,
                      record.local_center, record.local_radius);
            out.write(record);
            out.string(submeshes[i].material_path);
            out.string(submeshes[i].material_name);
        }
        for (const mesh_part_record_t& part : parts) { out.write(part); }
        for (u32_t s = 0; s < CORE_COUNT; s++) { out.put(all[s].data.data(), all[s].data.size()); }
        out.array(indices);

        u32_t stream_count = 0;
        const auto write_stream = [&](mesh_stream_e kind, u32_t element_size, u32_t count, const std::string& name,
                                      const void* data, std::size_t size)
        {
            out.write(mesh_stream_record_t{kind, element_size, count, static_cast<u32_t>(name.size())});
            out.string(name);
            out.put(data, size);
            stream_count++;
        };
        for (std::size_t s = CORE_COUNT; s < all.size(); s++)
        {
            if (present[s])
            {
                write_stream(all[s].kind, all[s].element_size, vertex_count, all[s].name, all[s].data.data(),
                             all[s].data.size());
            }
        }
        if (morphs && !mesh.default_weights.empty())
        {
            write_stream(mesh_stream_e::MORPH_WEIGHTS, sizeof(f32), static_cast<u32_t>(mesh.default_weights.size()), {},
                         mesh.default_weights.data(), mesh.default_weights.size() * sizeof(f32));
        }

        header.stream_count = stream_count;
        std::memcpy(out.data.data(), &header, sizeof(header));

        std::filesystem::create_directories(std::filesystem::path(output_path).parent_path());
        std::ofstream file(output_path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(out.data.data()), static_cast<std::streamsize>(out.data.size()));
        if (!file)
        {
            TAU_LOG_ERROR("MESH_COOKER", "Could not write {}", output_path);
            return false;
        }
        return true;
    }
} // namespace tau::cooker::mesh
