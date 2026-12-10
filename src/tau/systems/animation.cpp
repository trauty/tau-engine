#include "animation.h"

#include "tau/asset.h"
#include "tau/assets/clip.h"
#include "tau/assets/mesh.h"
#include "tau/assets/skeleton.h"
#include "tau/components/renderer.h"
#include "tau/components/skinning.h"
#include "tau/components/tag.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/profiling.h"
#include "tau/systems/transform.h"

#include <cfloat>
#include <cmath>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tau::animation_system
{
    namespace
    {
        const skeleton_t* skeleton_of(const skinned_mesh_t& sm) { return assets::get(sm.skeleton); }

        // each joint relative to the skeleton's root entity, parents first
        void joint_matrices(const skeleton_t& skeleton, const std::vector<joint_pose_t>& pose, std::vector<mat4>& out)
        {
            const std::size_t n = skeleton.joints.size();
            out.assign(n, mat4{});
            std::vector<u8_t> done(n, 0);
            const auto solve = [&](auto&& self, std::size_t j) -> const mat4&
            {
                if (done[j] != 0) { return out[j]; }
                // a cycle in a broken file ends here
                done[j] = 2;
                const joint_pose_t& p = pose[j];
                const mat4 local = trs(p.translation, p.rotation, p.scale);
                const i32 parent = skeleton.joints[j].parent;
                out[j] = parent >= 0 && done[static_cast<std::size_t>(parent)] != 2
                             ? self(self, static_cast<std::size_t>(parent)) * local
                             : local;
                done[j] = 1;
                return out[j];
            };
            for (std::size_t j = 0; j < n; j++) { solve(solve, j); }
        }

        void rest_pose(const skeleton_t& skeleton, std::vector<joint_pose_t>& pose)
        {
            pose.resize(skeleton.joints.size());
            for (std::size_t j = 0; j < pose.size(); j++)
            {
                pose[j] = {skeleton.joints[j].translation, skeleton.joints[j].rotation, skeleton.joints[j].scale};
            }
        }

        // the value of a channel at t, n floats per key value (glTF: cubic keys hold in tangent, value, out tangent)
        void sample(const clip_channel_t& c, f32 t, u32_t n, f32* out)
        {
            const std::size_t keys = c.times.size();
            if (keys == 0) { return; }
            const bool cubic = c.interpolation == clip_interpolation_e::CUBIC_SPLINE;
            const std::size_t stride = cubic ? 3 * n : n;
            const std::size_t value = cubic ? n : 0;
            if (c.values.size() < keys * stride) { return; }
            const f32* times = c.times.data();
            const f32* values = c.values.data();
            if (keys == 1 || t <= times[0])
            {
                std::memcpy(out, values + value, n * sizeof(f32));
                return;
            }
            if (t >= times[keys - 1])
            {
                std::memcpy(out, values + (keys - 1) * stride + value, n * sizeof(f32));
                return;
            }
            // times[lo] <= t < times[hi]
            std::size_t lo = 0;
            std::size_t hi = keys - 1;
            while (hi - lo > 1)
            {
                const std::size_t mid = (lo + hi) / 2;
                (times[mid] <= t ? lo : hi) = mid;
            }
            const f32 dt = times[hi] - times[lo];
            const f32 u = dt > 0.0f ? (t - times[lo]) / dt : 0.0f;
            const f32* v0 = values + lo * stride;
            const f32* v1 = values + hi * stride;
            if (c.interpolation == clip_interpolation_e::STEP) { std::memcpy(out, v0, n * sizeof(f32)); }
            else if (cubic)
            {
                // Hermite
                const f32 u2 = u * u;
                const f32 u3 = u2 * u;
                const f32 h00 = 2 * u3 - 3 * u2 + 1;
                const f32 h10 = u3 - 2 * u2 + u;
                const f32 h01 = -2 * u3 + 3 * u2;
                const f32 h11 = u3 - u2;
                for (u32_t k = 0; k < n; k++)
                {
                    out[k] = h00 * v0[n + k] + h10 * dt * v0[2 * n + k] + h01 * v1[n + k] + h11 * dt * v1[k];
                }
            }
            else if (c.path == clip_path_e::ROTATION)
            {
                const quat q = slerp({v0[0], v0[1], v0[2], v0[3]}, {v1[0], v1[1], v1[2], v1[3]}, u);
                out[0] = q.x;
                out[1] = q.y;
                out[2] = q.z;
                out[3] = q.w;
            }
            else
            {
                for (u32_t k = 0; k < n; k++) { out[k] = v0[k] + (v1[k] - v0[k]) * u; }
            }
        }

        u32_t width_of(const clip_channel_t& c)
        {
            switch (c.path)
            {
            case clip_path_e::TRANSLATION:
            case clip_path_e::SCALE: return 3;
            case clip_path_e::ROTATION: return 4;
            case clip_path_e::WEIGHTS: break;
            }
            const std::size_t keys = c.times.size();
            const std::size_t per_key = keys > 0 ? c.values.size() / keys : 0;
            return static_cast<u32_t>(c.interpolation == clip_interpolation_e::CUBIC_SPLINE ? per_key / 3 : per_key);
        }

        std::string name_of(const ecs::registry_t& reg, ecs::entity_t e)
        {
            const tag_t* tag = reg.try_get<tag_t>(e);
            return tag ? tag->name : std::string{};
        }

        // the player's targets by node path (animation_format.h): entities by their names below it, a socket's
        // below its joint; joints of the skinned meshes below it by their skeleton's paths
        bool bind(ecs::registry_t& reg, ecs::entity_t root, clip_player_t& player, const clip_t& clip)
        {
            std::unordered_map<std::string, ecs::entity_t> entities;
            std::vector<ecs::entity_t> skinned;
            bool complete = true;
            const auto visit = [&](auto&& self, ecs::entity_t e, const std::string& path) -> void
            {
                entities.emplace(path, e);
                if (const skinned_mesh_t* sm = reg.try_get<skinned_mesh_t>(e))
                {
                    skinned.push_back(e);
                    if (sm->skeleton.is_valid() && !skeleton_of(*sm)) { complete = false; }
                }
                std::unordered_map<std::string, u32_t> uses;
                for (ecs::entity_t child = transform_system::first_child(reg, e); child != ecs::NULL_ENTITY;
                     child = transform_system::next_sibling(reg, child))
                {
                    std::string base = path;
                    if (const socket_t* socket = reg.try_get<socket_t>(child))
                    {
                        const skinned_mesh_t* owner =
                            reg.valid(socket->owner) ? reg.try_get<skinned_mesh_t>(socket->owner) : nullptr;
                        const skeleton_t* sk = owner ? skeleton_of(*owner) : nullptr;
                        if (sk && socket->joint < sk->joints.size()) { base = sk->joints[socket->joint].path; }
                        else if (owner) { complete = false; }
                    }
                    const std::string name = name_of(reg, child);
                    std::string child_path = base.empty() ? name : base + "/" + name;
                    if (const u32_t n = uses[child_path]++; n > 0) { child_path += "~" + std::to_string(n); }
                    self(self, child, child_path);
                }
            };
            visit(visit, root, {});

            player.bindings.clear();
            for (u32_t c = 0; c < clip.channels.size(); c++)
            {
                const clip_channel_t& channel = clip.channels[c];
                if (channel.path == clip_path_e::WEIGHTS)
                {
                    const auto it = entities.find(channel.target);
                    if (it == entities.end()) { continue; }
                    if (reg.all_of<skinned_mesh_t>(it->second))
                    {
                        player.bindings.push_back({c, clip_binding_e::WEIGHTS, it->second, 0});
                        continue;
                    }
                    // a node split into one entity per submesh
                    for (ecs::entity_t child = transform_system::first_child(reg, it->second);
                         child != ecs::NULL_ENTITY; child = transform_system::next_sibling(reg, child))
                    {
                        if (reg.all_of<skinned_mesh_t>(child))
                        {
                            player.bindings.push_back({c, clip_binding_e::WEIGHTS, child, 0});
                        }
                    }
                    continue;
                }

                bool joint = false;
                for (const ecs::entity_t e : skinned)
                {
                    const skeleton_t* sk = skeleton_of(reg.get<skinned_mesh_t>(e));
                    if (!sk) { continue; }
                    for (u32_t j = 0; j < sk->joints.size(); j++)
                    {
                        if (sk->joints[j].path != channel.target) { continue; }
                        player.bindings.push_back({c, clip_binding_e::JOINT, e, j});
                        joint = true;
                        break;
                    }
                }
                if (joint) { continue; }
                if (const auto it = entities.find(channel.target); it != entities.end())
                {
                    player.bindings.push_back({c, clip_binding_e::TRANSFORM, it->second, 0});
                }
            }
            return complete;
        }

        // the clip at t into its bound targets; false: a target lost its entity or component
        bool apply(ecs::registry_t& reg, const clip_player_t& player, const clip_t& clip, f32 t)
        {
            f32 v[64];
            bool complete = true;
            for (const clip_binding_t& b : player.bindings)
            {
                const bool present = b.kind == clip_binding_e::TRANSFORM
                                         ? reg.valid(b.entity) && reg.all_of<transform_t>(b.entity)
                                         : reg.valid(b.entity) && reg.all_of<skinned_mesh_t>(b.entity);
                if (!present)
                {
                    complete = false;
                    continue;
                }
                const clip_channel_t& channel = clip.channels[b.channel];
                const u32_t n = width_of(channel);
                if (n == 0 || n > 64) { continue; }
                sample(channel, t, n, v);

                switch (b.kind)
                {
                case clip_binding_e::JOINT:
                {
                    skinned_mesh_t& sm = reg.get<skinned_mesh_t>(b.entity);
                    if (b.joint >= sm.pose.size()) { break; }
                    joint_pose_t& p = sm.pose[b.joint];
                    switch (channel.path)
                    {
                    case clip_path_e::TRANSLATION: p.translation = {v[0], v[1], v[2]}; break;
                    case clip_path_e::ROTATION: p.rotation = normalize(quat{v[0], v[1], v[2], v[3]}); break;
                    case clip_path_e::SCALE: p.scale = {v[0], v[1], v[2]}; break;
                    case clip_path_e::WEIGHTS: break;
                    }
                    sm.pose_dirty = true;
                    break;
                }
                case clip_binding_e::TRANSFORM:
                    switch (channel.path)
                    {
                    case clip_path_e::TRANSLATION:
                        transform_system::set_local_position(reg, b.entity, {v[0], v[1], v[2]});
                        break;
                    case clip_path_e::ROTATION:
                        transform_system::set_local_rotation(reg, b.entity, normalize(quat{v[0], v[1], v[2], v[3]}));
                        break;
                    case clip_path_e::SCALE:
                        transform_system::set_local_scale(reg, b.entity, {v[0], v[1], v[2]});
                        break;
                    case clip_path_e::WEIGHTS: break;
                    }
                    break;
                case clip_binding_e::WEIGHTS:
                {
                    skinned_mesh_t& sm = reg.get<skinned_mesh_t>(b.entity);
                    sm.morph_weights.assign(v, v + n);
                    sm.pose_dirty = true;
                    break;
                }
                case clip_binding_e::NONE: break;
                }
            }
            return complete;
        }

        vec3 vmin(vec3 a, vec3 b) { return {std::fmin(a.x, b.x), std::fmin(a.y, b.y), std::fmin(a.z, b.z)}; }
        vec3 vmax(vec3 a, vec3 b) { return {std::fmax(a.x, b.x), std::fmax(a.y, b.y), std::fmax(a.z, b.z)}; }

        // a skeleton's rest pose where the pose does not fit it (new, loaded later, reloaded)
        void fit_poses(ecs::registry_t& reg)
        {
            for (auto [e, sm] : reg.view<skinned_mesh_t>().each())
            {
                const skeleton_t* sk = skeleton_of(sm);
                const std::size_t joints = sk ? sk->joints.size() : 0;
                if (sm.pose.size() == joints) { continue; }
                if (sk) { rest_pose(*sk, sm.pose); }
                else
                {
                    sm.pose.clear();
                }
                sm.pose_dirty = true;
            }
        }

        bool same(const mat4& a, const mat4& b) { return std::memcmp(&a, &b, sizeof(mat4)) == 0; }
    } // namespace

    void play(ecs::registry_t& reg, f32 dt)
    {
        ZoneScopedN("Clip players");
        // before the players write joints
        fit_poses(reg);
        std::unordered_set<u64_t> reloaded;
        for (const asset_handle_t h : assets::reloaded_this_frame()) { reloaded.insert(h.guid); }

        for (auto [e, player] : reg.view<clip_player_t>().each())
        {
            const clip_t* clip = assets::get(player.clip);
            if (!clip) { continue; }

            // again for another clip, a reload, a hierarchy change below, or what was missing the last time
            const u32_t hierarchy = transform_system::subtree_version(reg, e);
            if (!player.bound || player.bound_clip != player.clip.handle.guid || player.bound_hierarchy != hierarchy ||
                !reloaded.empty())
            {
                player.bound = bind(reg, e, player, *clip);
                player.bound_clip = player.clip.handle.guid;
                player.bound_hierarchy = hierarchy;
                player.applied_time = -1.0f;
            }

            if (player.playing) { player.time += dt * player.speed; }
            const f32 duration = clip->duration;
            f32 t = 0.0f;
            if (duration > 0.0f)
            {
                if (player.loop)
                {
                    t = std::fmod(player.time, duration);
                    if (t < 0.0f) { t += duration; }
                }
                else
                {
                    t = std::fmin(std::fmax(player.time, 0.0f), duration);
                }
            }
            if (t == player.applied_time) { continue; }
            if (!apply(reg, player, *clip, t)) { player.bound = false; }
            player.applied_time = t;
        }
    }

    void before_transforms(ecs::registry_t& reg)
    {
        ZoneScopedN("Poses");
        fit_poses(reg);

        std::vector<mat4> joints;
        for (auto [e, socket, tr] : reg.view<socket_t, transform_t>().each())
        {
            const skinned_mesh_t* owner = reg.valid(socket.owner) ? reg.try_get<skinned_mesh_t>(socket.owner) : nullptr;
            const skeleton_t* sk = owner ? skeleton_of(*owner) : nullptr;
            if (!sk || socket.joint >= sk->joints.size() || owner->pose.size() != sk->joints.size()) { continue; }
            joint_matrices(*sk, owner->pose, joints);

            const mat4 local =
                joints[socket.joint] * trs(socket.offset_position, socket.offset_rotation, socket.offset_scale);
            vec3 t;
            quat r;
            vec3 s;
            decompose(local, t, r, s);
            if (std::memcmp(&tr.local_position, &t, sizeof(t)) != 0)
            {
                transform_system::set_local_position(reg, e, t);
            }
            if (std::memcmp(&tr.local_rotation, &r, sizeof(r)) != 0)
            {
                transform_system::set_local_rotation(reg, e, r);
            }
            if (std::memcmp(&tr.local_scale, &s, sizeof(s)) != 0) { transform_system::set_local_scale(reg, e, s); }
        }
    }

    void after_transforms(ecs::registry_t& reg)
    {
        ZoneScopedN("Palettes");
        std::unordered_set<ecs::entity_t> moved;
        for (const ecs::entity_t e : transform_system::changed(reg)) { moved.insert(e); }

        std::vector<mat4> joints;
        for (auto [e, sm] : reg.view<skinned_mesh_t>().each())
        {
            // the palette is relative to the mesh: its own move matters only against the skeleton's root
            const bool moved_apart = !moved.empty() && (moved.contains(e) || moved.contains(sm.skeleton_root));
            if (!sm.pose_dirty && !moved_apart) { continue; }

            const skeleton_t* sk = skeleton_of(sm);
            const mesh_renderer_t* mr = reg.try_get<mesh_renderer_t>(e);
            const mesh_t* mesh = mr ? assets::get(mr->mesh) : nullptr;
            bool changed = sm.pose_dirty;
            sm.pose_dirty = false;

            if (sk && sm.pose.size() == sk->joints.size())
            {
                joint_matrices(*sk, sm.pose, joints);
                const mat4 to_mesh = inverse(transform_system::world_matrix(reg, e));
                const mat4 root =
                    reg.valid(sm.skeleton_root) ? transform_system::world_matrix(reg, sm.skeleton_root) : mat4{};
                const mat4 base = to_mesh * root;
                sm.palette.resize(joints.size());
                for (std::size_t j = 0; j < joints.size(); j++)
                {
                    const mat4 m = base * joints[j] * sk->joints[j].inverse_bind;
                    changed |= !same(m, sm.palette[j]);
                    sm.palette[j] = m;
                }
            }
            else if (!sm.palette.empty())
            {
                sm.palette.clear();
                changed = true;
            }

            // a joint's box through its matrix holds what it moves; without joints the mesh's own bounds
            vec3 lo = {FLT_MAX, FLT_MAX, FLT_MAX};
            vec3 hi = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
            const std::size_t boxes = mesh ? std::min(mesh->joint_boxes.size() / 6, sm.palette.size()) : 0;
            for (std::size_t j = 0; j < boxes; j++)
            {
                const f32* b = mesh->joint_boxes.data() + j * 6;
                if (b[0] > b[3]) { continue; }
                for (u32_t corner = 0; corner < 8; corner++)
                {
                    const vec3 p = {b[(corner & 1) ? 3 : 0], b[(corner & 2) ? 4 : 1], b[(corner & 4) ? 5 : 2]};
                    const vec3 q = (sm.palette[j] * vec4{p, 1.0f}).xyz();
                    lo = vmin(lo, q);
                    hi = vmax(hi, q);
                }
            }
            if (lo.x > hi.x && mesh)
            {
                lo = mesh->local_center - vec3{mesh->local_radius, mesh->local_radius, mesh->local_radius};
                hi = mesh->local_center + vec3{mesh->local_radius, mesh->local_radius, mesh->local_radius};
            }
            sm.bounds_min = lo;
            sm.bounds_max = hi;
            if (changed) { sm.pose_version++; }
        }
    }
} // namespace tau::animation_system
