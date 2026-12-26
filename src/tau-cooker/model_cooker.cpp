#include "model_cooker.h"

#include "tau-cooker/collision_cooker.h"
#include "tau-cooker/gltf_reader.h"
#include "tau-cooker/material_cooker.h"
#include "tau-cooker/mesh_cooker.h"
#include "tau-cooker/texture_cooker.h"
#include "tau/asset_sources.h"
#include "tau/assets/animation_format.h"
#include "tau/assets/clip.h"
#include "tau/assets/import_settings.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/assets/model.h"
#include "tau/assets/model_format.h"
#include "tau/assets/prefab.h"
#include "tau/assets/scene_format.h"
#include "tau/assets/skeleton.h"
#include "tau/assets/texture.h"
#include "tau/bytes.h"
#include "tau/components/physics.h"
#include "tau/guid.h"
#include "tau/guid_json.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/math.h"
#include "tau/os.h"
#include "tau/prefab_data.h"

#include <algorithm>
#include <fstream>
#include <unordered_map>
#include <unordered_set>

namespace tau::cooker::model
{
    namespace
    {
        namespace fs = std::filesystem;

        constexpr const char* SUB_ASSETS_KEY = "sub_assets";
        constexpr const char* PBR_SHADER = "engine://assets/shaders/pbr.slang";
        // brighter emission clips the HDR targets and the GI's world data in scenes metered below ~EV100 4
        constexpr f32 EMISSION_WARN_NITS = 1.0e6f;

        struct plan_t
        {
            model_import_t settings;
            // [mesh][0] whole, or [mesh][primitive] with submeshes_as_entities
            std::vector<std::vector<std::string>> meshes;
            // beside each of meshes, empty for none (setting off, skinned)
            std::vector<std::vector<std::string>> collisions;
            std::vector<std::string> materials;
            // embedded images only, external ones stay their own assets
            std::vector<std::string> images;
            std::vector<std::string> skeletons;

            std::vector<std::string> clips;
            std::string prefab;
        };

        std::string sanitized(std::string_view name)
        {
            std::string out;
            for (const char c : name)
            {
                const bool bad = static_cast<unsigned char>(c) < 32 ||
                                 std::string_view("/\\:*?\"<>|").find(c) != std::string_view::npos;
                out.push_back(bad ? '_' : c);
            }
            while (!out.empty() && (out.back() == '.' || out.back() == ' ')) { out.pop_back(); }
            return out;
        }

        struct namer_t
        {
            std::unordered_set<std::string> taken;

            std::string take(std::string_view name, std::string_view fallback, std::string_view extension)
            {
                std::string base = sanitized(name);
                if (base.empty()) { base = fallback; }

                std::string candidate = base + std::string(extension);
                for (u32 n = 1; taken.contains(candidate); n++)
                {
                    candidate = base + "_" + std::to_string(n) + std::string(extension);
                }
                taken.insert(candidate);
                return candidate;
            }
        };

        model_import_t settings_of(const std::string& source, const context_t& ctx, const nlohmann::json& meta)
        {
            static const nlohmann::json none = nlohmann::json::object();
            return import_settings::resolve_as<model_import_t>(
                get_type_id<model_t>(), ctx.project_defaults ? *ctx.project_defaults : none, meta, source);
        }

        plan_t plan_of(const model_desc_t& desc, const model_import_t& settings, const std::string& source)
        {
            plan_t plan;
            plan.settings = settings;
            namer_t namer;

            plan.prefab = namer.take(fs::path(source).stem().string(), "model", ".prefab");

            for (size_t m = 0; m < desc.meshes.size(); m++)
            {
                const mesh_desc_t& mesh = desc.meshes[m];
                const std::string fallback = "mesh_" + std::to_string(m);
                std::vector<std::string>& names = plan.meshes.emplace_back();
                if (!settings.submeshes_as_entities || mesh.primitives.size() <= 1)
                {
                    names.push_back(namer.take(mesh.name, fallback, ".mesh"));
                    continue;
                }
                for (size_t p = 0; p < mesh.primitives.size(); p++)
                {
                    const std::string suffix = "_" + std::to_string(p);
                    names.push_back(
                        namer.take(mesh.name.empty() ? "" : mesh.name + suffix, fallback + suffix, ".mesh"));
                }
            }

            for (size_t i = 0; i < desc.materials.size(); i++)
            {
                plan.materials.push_back(namer.take(desc.materials[i].name, "material_" + std::to_string(i), ".mat"));
            }

            for (size_t i = 0; i < desc.images.size(); i++)
            {
                const image_desc_t& image = desc.images[i];
                plan.images.push_back(image.path.empty() && !image.extension.empty()
                                          ? namer.take(image.name, "image_" + std::to_string(i), image.extension)
                                          : std::string{});
            }

            for (size_t i = 0; i < desc.skins.size(); i++)
            {
                plan.skeletons.push_back(namer.take(desc.skins[i].name, "skeleton_" + std::to_string(i), ".skeleton"));
            }

            // named even when skipped, so skipping one renames no other, skipped by that name
            for (size_t i = 0; i < desc.clips.size(); i++)
            {
                const std::string name = namer.take(desc.clips[i].name, "clip_" + std::to_string(i), ".clip");
                const std::string stem = fs::path(name).stem().string();
                const bool skipped = !settings.import_animations ||
                                     std::find(settings.skipped_clips.begin(), settings.skipped_clips.end(), stem) !=
                                         settings.skipped_clips.end();
                plan.clips.push_back(skipped ? std::string{} : name);
            }

            // last, so turning it on renames nothing; a mesh's own stem stays unique among them
            for (size_t m = 0; m < plan.meshes.size(); m++)
            {
                const std::vector<primitive_desc_t>& primitives = desc.meshes[m].primitives;
                std::vector<std::string>& names = plan.collisions.emplace_back();
                for (size_t i = 0; i < plan.meshes[m].size(); i++)
                {
                    const bool skinned = collision::skinned(collision::parts_of(primitives, plan.meshes[m].size(), i));
                    names.push_back(settings.collision == mesh_collision_e::NONE || skinned
                                        ? std::string{}
                                        : namer.take(fs::path(plan.meshes[m][i]).stem().string(),
                                                     "collision_" + std::to_string(m), ".collision"));
                }
            }
            return plan;
        }

        // the outputs in a fixed order: prefab, meshes, materials, images, skeletons, clips, collisions
        std::vector<output_t> outputs_of(const plan_t& plan)
        {
            std::vector<output_t> out;
            out.push_back({plan.prefab, get_type_id<prefab_t>(), 0});
            for (const std::vector<std::string>& names : plan.meshes)
            {
                for (const std::string& name : names) { out.push_back({name, get_type_id<mesh_t>(), 0}); }
            }
            for (const std::string& name : plan.materials) { out.push_back({name, get_type_id<material_t>(), 0}); }
            for (const std::string& name : plan.images)
            {
                if (!name.empty()) { out.push_back({name, get_type_id<texture_t>(), 0}); }
            }
            for (const std::string& name : plan.skeletons) { out.push_back({name, get_type_id<skeleton_t>(), 0}); }
            for (const std::string& name : plan.clips)
            {
                if (!name.empty()) { out.push_back({name, get_type_id<clip_t>(), 0}); }
            }
            for (const std::vector<std::string>& names : plan.collisions)
            {
                for (const std::string& name : names)
                {
                    if (!name.empty()) { out.push_back({name, get_type_id<collision_mesh_t>(), 0}); }
                }
            }
            return out;
        }

        std::unordered_map<std::string, asset_guid_t> guids_of(const nlohmann::json& meta)
        {
            std::unordered_map<std::string, asset_guid_t> out;
            const auto it = meta.find(SUB_ASSETS_KEY);
            if (it == meta.end() || !it->is_object()) { return out; }
            for (const auto& [name, guid] : it->items())
            {
                if (guid.is_string()) { out[name] = assets::parse_guid(guid.get<std::string>()); }
            }
            return out;
        }

        // a unit conversion, so everything that holds a length scales
        void apply_scale(model_desc_t& desc, f32 scale)
        {
            if (scale == 1.0f) { return; }

            for (mesh_desc_t& mesh : desc.meshes)
            {
                for (primitive_desc_t& p : mesh.primitives)
                {
                    for (f32& v : p.positions) { v *= scale; }
                    for (morph_target_desc_t& t : p.targets)
                    {
                        for (f32& v : t.positions) { v *= scale; }
                    }
                }
            }
            for (node_desc_t& node : desc.nodes)
            {
                for (f32& v : node.translation) { v *= scale; }
            }
            for (skin_desc_t& skin : desc.skins)
            {
                for (size_t j = 0; j + 15 < skin.inverse_binds.size(); j += 16)
                {
                    for (size_t c = 12; c < 15; c++) { skin.inverse_binds[j + c] *= scale; }
                }
            }
            for (clip_desc_t& clip : desc.clips)
            {
                for (channel_desc_t& channel : clip.channels)
                {
                    if (channel.path != channel_path_e::TRANSLATION) { continue; }
                    for (f32& v : channel.values) { v *= scale; }
                }
            }
        }

        std::string node_name(const model_desc_t& desc, i32 node)
        {
            const std::string& name = desc.nodes[static_cast<size_t>(node)].name;
            return name.empty() ? "node_" + std::to_string(node) : name;
        }

        texture_kind_e kind_for_use(const material_desc_t& m, i32 image)
        {
            if (m.normal_tex.image == image) { return texture_kind_e::NORMAL; }
            if (m.metallic_roughness_tex.image == image || m.occlusion_tex.image == image ||
                m.transmission_tex.image == image)
            {
                return texture_kind_e::DATA;
            }
            return texture_kind_e::COLOR;
        }

        // first use wins, unused images are color
        std::vector<texture_kind_e> image_kinds(const model_desc_t& desc)
        {
            std::vector<texture_kind_e> kinds(desc.images.size(), texture_kind_e::COLOR);
            std::vector<bool> seen(desc.images.size(), false);
            for (const material_desc_t& m : desc.materials)
            {
                for (const texture_ref_t* ref : {&m.base_color_tex, &m.metallic_roughness_tex, &m.normal_tex,
                                                 &m.occlusion_tex, &m.emissive_tex, &m.transmission_tex})
                {
                    if (ref->image < 0 || static_cast<size_t>(ref->image) >= kinds.size() || seen[ref->image])
                    {
                        continue;
                    }
                    kinds[ref->image] = kind_for_use(m, ref->image);
                    seen[ref->image] = true;
                }
            }
            return kinds;
        }

        material_domain_e domain_of(const material_desc_t& m)
        {
            if (m.alpha_mode == alpha_mode_e::BLEND || m.transmission > 0.0f) { return material_domain_e::TRANSPARENT; }
            return m.alpha_mode == alpha_mode_e::MASK ? material_domain_e::MASKED : material_domain_e::OPAQUE;
        }

        bool same_mapping(const texture_ref_t& a, const texture_ref_t& b)
        {
            return a.uv_set == b.uv_set && std::ranges::equal(a.offset, b.offset) &&
                   std::ranges::equal(a.scale, b.scale) && a.rotation == b.rotation;
        }

        // per image the normal map whose bumps its roughness takes up where they are too small to see, -1: none; of the
        // first material with both
        std::vector<i32> roughness_normals(const model_desc_t& desc)
        {
            const auto valid = [&](i32 image) { return image >= 0 && static_cast<size_t>(image) < desc.images.size(); };
            std::vector<i32> normals(desc.images.size(), -1);
            for (const material_desc_t& m : desc.materials)
            {
                const i32 rough = m.metallic_roughness_tex.image;
                if (!valid(rough) || !valid(m.normal_tex.image) || rough == m.normal_tex.image || normals[rough] >= 0 ||
                    !same_mapping(m.metallic_roughness_tex, m.normal_tex))
                {
                    continue;
                }
                normals[rough] = m.normal_tex.image;
            }
            return normals;
        }

        nlohmann::json tagged(scene_value_type_e type, nlohmann::json value)
        {
            return {
                {"ty", static_cast<u8>(type)},
                {"v",  std::move(value)     }
            };
        }

        nlohmann::json vec3_json(const f32* v) { return nlohmann::json::array({v[0], v[1], v[2]}); }

        struct node_paths_t
        {
            std::vector<std::string> id;
            std::vector<std::string> rel;
            std::vector<i32> top;
            std::unordered_set<i32> joints;
            // one top node that is no joint becomes the root entity, else a root wraps the file's roots
            bool single = false;
        };

        node_paths_t node_paths(const model_desc_t& desc, bool face_forward)
        {
            node_paths_t out;
            out.id.resize(desc.nodes.size());
            out.rel.resize(desc.nodes.size());
            for (const skin_desc_t& skin : desc.skins) { out.joints.insert(skin.joints.begin(), skin.joints.end()); }
            for (const i32 root : desc.roots)
            {
                if (root >= 0 && static_cast<size_t>(root) < desc.nodes.size()) { out.top.push_back(root); }
            }
            // face forward turns a wrapping root, so clips animating the file's roots keep it
            out.single = out.top.size() == 1 && !out.joints.contains(out.top.front()) && !face_forward;

            std::unordered_map<std::string, u32> uses;
            const auto walk = [&](auto&& self, i32 node, const std::string& parent_path) -> void
            {
                std::string path = parent_path + "/" + node_name(desc, node);
                if (const u32 n = uses[path]++; n > 0) { path += "~" + std::to_string(n); }
                out.id[static_cast<size_t>(node)] = path;
                for (const i32 child : desc.nodes[static_cast<size_t>(node)].children) { self(self, child, path); }
            };
            for (const i32 node : out.top) { walk(walk, node, {}); }

            const std::string prefix = out.single ? out.id[static_cast<size_t>(out.top.front())] : std::string{};
            for (size_t n = 0; n < desc.nodes.size(); n++)
            {
                const std::string& id = out.id[n];
                if (id.empty()) { continue; }
                std::string rel = id.substr(std::min(prefix.size(), id.size()));
                if (!rel.empty() && rel.front() == '/') { rel.erase(0, 1); }
                out.rel[n] = std::move(rel);
            }
            return out;
        }

        struct prefab_builder_t
        {
            const model_desc_t& desc;
            const plan_t& plan;
            const std::unordered_map<std::string, asset_guid_t>& guids;
            std::string model_vfs;
            std::string id_seed;
            std::string root_name;

            node_paths_t paths;
            nlohmann::json entities = nlohmann::json::array();
            std::unordered_map<u64, size_t> entry_of;
            // per skin the first entity drawing it: sockets follow its pose
            std::unordered_map<i32, u64> skin_owner;

            u64 id_of(const std::string& path) const
            {
                const u64 id = hash_string64(id_seed + path);
                return id != 0 ? id : 1;
            }

            nlohmann::json sub_asset_ref(const std::string& name, std::string_view type) const
            {
                const auto it = guids.find(name);
                return {
                    {"g", assets::guid_text(it != guids.end() ? it->second : 0)},
                    {"p", model_vfs + "/" + name                               },
                    {"t", type                                                 }
                };
            }

            nlohmann::json mesh_ref(const std::string& name) const { return sub_asset_ref(name, "mesh"); }

            // a named enum value
            static nlohmann::json enum_value(std::string_view name, i32 value)
            {
                return {
                    {"n",  name                                    },
                    {"ty", static_cast<u8>(scene_value_type_e::I32)},
                    {"v",  value                                   }
                };
            }

            nlohmann::json components(const std::string& name, const f32* t, const f32* r, const f32* s,
                                      const std::string* mesh, const std::string* collision = nullptr) const
            {
                nlohmann::json out = {
                    {"tag_t",       {{"name", tagged(scene_value_type_e::STRING, name)}}},
                    {"transform_t",
                     {{"local_position", tagged(scene_value_type_e::VEC3, vec3_json(t))},
                      {"local_rotation",
                       tagged(scene_value_type_e::QUAT, nlohmann::json::array({r[0], r[1], r[2], r[3]}))},
                      {"local_scale", tagged(scene_value_type_e::VEC3, vec3_json(s))}}  },
                };
                if (mesh)
                {
                    out["mesh_renderer_t"] = {
                        {"mesh",         tagged(scene_value_type_e::ASSET_REF,      mesh_ref(*mesh))},
                        {"materials",    tagged(scene_value_type_e::ASSET_REF_LIST,
                         {{"t", "material"}, {"e", nlohmann::json::array()}})                       },
                        {"active",       tagged(scene_value_type_e::BOOL,           true)           },
                        {"casts_shadow", tagged(scene_value_type_e::BOOL,           true)           },
                    };
                }
                if (collision && !collision->empty())
                {
                    // alone a static body, below a rigidbody a part of its body
                    out["collider_t"] = {
                        {"shape", enum_value("MESH", static_cast<i32>(collider_shape_e::MESH))},
                        {"mesh",
                         tagged(scene_value_type_e::ASSET_REF, sub_asset_ref(*collision, collision_mesh_t::type_key))},
                    };
                }
                return out;
            }

            size_t add(u64 id, u64 parent, nlohmann::json components_json)
            {
                entry_of[id] = entities.size();
                entities.push_back({
                    {"id",         guid::to_string(id)                                                     },
                    {"parent",     parent != 0 ? nlohmann::json(guid::to_string(parent)) : nlohmann::json()},
                    {"next",       nullptr                                                                 },
                    {"components", std::move(components_json)                                              },
                });
                return entities.size() - 1;
            }

            u64 root_id() const
            { return paths.single ? id_of(paths.id[static_cast<size_t>(paths.top.front())]) : id_of("/"); }

            // the entity a skin's root joints are relative to: the nearest ancestor that is no joint
            u64 skeleton_root(const skin_desc_t& skin) const
            {
                const std::unordered_set<i32> own(skin.joints.begin(), skin.joints.end());
                for (const i32 joint : skin.joints)
                {
                    i32 up = desc.nodes[static_cast<size_t>(joint)].parent;
                    if (own.contains(up)) { continue; }
                    while (up >= 0 && paths.joints.contains(up)) { up = desc.nodes[static_cast<size_t>(up)].parent; }
                    return up >= 0 ? id_of(paths.id[static_cast<size_t>(up)]) : root_id();
                }
                return root_id();
            }

            // skinned_mesh_t on the entities drawing a skinned or morphed mesh
            void add_skinning(i32 node, u64 id, size_t mesh_count, size_t entry)
            {
                const node_desc_t& n = desc.nodes[static_cast<size_t>(node)];
                if (mesh_count == 0 || n.mesh < 0) { return; }
                const mesh_desc_t& mesh = desc.meshes[static_cast<size_t>(n.mesh)];
                const bool morphed = !mesh.target_names.empty() ||
                                     std::any_of(mesh.primitives.begin(), mesh.primitives.end(),
                                                 [](const primitive_desc_t& p) { return !p.targets.empty(); });
                const bool skinned = n.skin >= 0 && static_cast<size_t>(n.skin) < desc.skins.size();
                if (!skinned && !morphed) { return; }

                nlohmann::json component = nlohmann::json::object();
                if (skinned)
                {
                    const skin_desc_t& skin = desc.skins[static_cast<size_t>(n.skin)];
                    component["skeleton"] =
                        tagged(scene_value_type_e::ASSET_REF,
                               sub_asset_ref(plan.skeletons[static_cast<size_t>(n.skin)], "skeleton"));
                    component["skeleton_root"] = tagged(scene_value_type_e::ENTITY, guid::to_json(skeleton_root(skin)));
                }
                const std::string& path = paths.id[static_cast<size_t>(node)];
                for (size_t p = 0; p < mesh_count; p++)
                {
                    const u64 target = mesh_count > 1 ? id_of(path + "/#" + std::to_string(p)) : id;
                    const size_t at = mesh_count > 1 ? entry_of.at(target) : entry;
                    entities[at]["components"]["skinned_mesh_t"] = component;
                    if (skinned) { skin_owner.emplace(n.skin, target); }
                }
            }

            // a node hanging below a joint: placed at the joint of the first entity drawing that skin
            void add_sockets()
            {
                for (size_t node = 0; node < desc.nodes.size(); node++)
                {
                    const node_desc_t& n = desc.nodes[node];
                    if (paths.joints.contains(static_cast<i32>(node)) || n.parent < 0 ||
                        !paths.joints.contains(n.parent) || paths.id[node].empty())
                    {
                        continue;
                    }
                    bool placed = false;
                    for (size_t s = 0; s < desc.skins.size() && !placed; s++)
                    {
                        const std::vector<i32>& joints = desc.skins[s].joints;
                        const auto joint = std::find(joints.begin(), joints.end(), n.parent);
                        const auto owner = skin_owner.find(static_cast<i32>(s));
                        if (joint == joints.end() || owner == skin_owner.end()) { continue; }
                        entities[entry_of.at(id_of(paths.id[node]))]["components"]["socket_t"] = {
                            {"owner",           tagged(scene_value_type_e::ENTITY, guid::to_json(owner->second))                                                                 },
                            {"joint",           tagged(scene_value_type_e::U32,    static_cast<u32>(joint - joints.begin()))                                                     },
                            {"offset_position", tagged(scene_value_type_e::VEC3,   vec3_json(n.translation))                                                                     },
                            {"offset_rotation",
                             tagged(scene_value_type_e::QUAT,                      nlohmann::json::array({n.rotation[0], n.rotation[1],
                                                                                     n.rotation[2], n.rotation[3]}))},
                            {"offset_scale",    tagged(scene_value_type_e::VEC3,   vec3_json(n.scale))                                                                           },
                        };
                        placed = true;
                    }
                    if (!placed)
                    {
                        TAU_LOG_WARN("MODEL_COOKER", "{}: '{}' hangs below a joint no mesh draws, left in place",
                                     root_name, node_name(desc, static_cast<i32>(node)));
                    }
                }
            }

            // the first imported clip plays on the root
            void add_clip_player()
            {
                const auto clip = std::find_if(plan.clips.begin(), plan.clips.end(),
                                               [](const std::string& name) { return !name.empty(); });
                if (clip == plan.clips.end() || entities.empty()) { return; }
                entities[0]["components"]["clip_player_t"] = {
                    {"clip", tagged(scene_value_type_e::ASSET_REF, sub_asset_ref(*clip, "clip"))},
                    {"time", tagged(scene_value_type_e::F32, 0.0f)},
                    {"speed", tagged(scene_value_type_e::F32, 1.0f)},
                    {"loop", tagged(scene_value_type_e::BOOL, true)},
                    {"playing", tagged(scene_value_type_e::BOOL, true)},
                };
            }

            void link(std::unordered_map<u64, size_t>& last_child, u64 parent, size_t entry)
            {
                const auto it = last_child.find(parent);
                if (it != last_child.end()) { entities[it->second]["next"] = entities[entry]["id"]; }
                last_child[parent] = entry;
            }

            void add_node(i32 node, u64 parent, std::unordered_map<u64, size_t>& last_child)
            {
                const node_desc_t& n = desc.nodes[static_cast<size_t>(node)];
                const std::string name = node_name(desc, node);
                const std::string& path = paths.id[static_cast<size_t>(node)];

                // joints are pose arrays: what hangs below one becomes a socket under the skeleton's root
                if (paths.joints.contains(node))
                {
                    for (const i32 child : n.children) { add_node(child, parent, last_child); }
                    return;
                }

                const std::vector<std::string>* mesh_names =
                    n.mesh >= 0 && static_cast<size_t>(n.mesh) < plan.meshes.size() ? &plan.meshes[n.mesh] : nullptr;
                const std::vector<std::string>* collision_names = mesh_names ? &plan.collisions[n.mesh] : nullptr;
                const bool split = mesh_names && mesh_names->size() > 1;

                const std::string shown = parent == 0 && n.name.empty() ? root_name : name;

                const u64 id = id_of(path);
                const size_t entry = add(id, parent,
                                         components(shown, n.translation, n.rotation, n.scale,
                                                    mesh_names && !split ? &mesh_names->front() : nullptr,
                                                    mesh_names && !split ? &collision_names->front() : nullptr));
                link(last_child, parent, entry);

                if (split)
                {
                    const f32 zero[3] = {0.0f, 0.0f, 0.0f};
                    const f32 identity[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                    const f32 one[3] = {1.0f, 1.0f, 1.0f};
                    for (size_t p = 0; p < mesh_names->size(); p++)
                    {
                        const std::string& mesh = (*mesh_names)[p];
                        const size_t part = add(id_of(path + "/#" + std::to_string(p)), id,
                                                components(fs::path(mesh).stem().string(), zero, identity, one, &mesh,
                                                           &(*collision_names)[p]));
                        link(last_child, id, part);
                    }
                }

                add_skinning(node, id, split ? mesh_names->size() : (mesh_names ? 1 : 0), entry);
                for (const i32 child : n.children) { add_node(child, id, last_child); }
            }

            nlohmann::json build(const std::string& stem, asset_guid_t prefab_guid)
            {
                const bool face_forward = plan.settings.face_forward;
                paths = node_paths(desc, face_forward);

                std::unordered_map<u64, size_t> last_child;
                if (paths.single) { add_node(paths.top.front(), 0, last_child); }
                else
                {
                    const f32 zero[3] = {0.0f, 0.0f, 0.0f};
                    // glTF faces +Z, the engine's forward is -Z: half a turn about Y
                    const f32 rotation[4] = {0.0f, face_forward ? 1.0f : 0.0f, 0.0f, face_forward ? 0.0f : 1.0f};
                    const f32 one[3] = {1.0f, 1.0f, 1.0f};
                    const u64 root = id_of("/");
                    add(root, 0, components(stem, zero, rotation, one, nullptr));
                    for (const i32 node : paths.top) { add_node(node, root, last_child); }
                }
                add_sockets();
                add_clip_player();

                return {
                    {"guid",     guid::to_string(prefab_guid)},
                    {"entities", std::move(entities)         },
                };
            }
        };

        nlohmann::json build_prefab(const model_desc_t& desc, const plan_t& plan,
                                    const std::unordered_map<std::string, asset_guid_t>& guids, const context_t& ctx,
                                    const std::string& source)
        {
            const auto it = guids.find(plan.prefab);
            const asset_guid_t prefab_guid = it != guids.end() ? it->second : 0;
            const std::string stem = fs::path(source).stem().string();
            prefab_builder_t builder{desc, plan, guids, ctx.model_vfs, assets::guid_text(prefab_guid), stem, {}, {}};
            return builder.build(stem, prefab_guid);
        }

        // a part's file beside the manifest, named by its guid like every cooked file
        fs::path cooked(const fs::path& dir, asset_guid_t guid, u64 type_id)
        { return dir / assets::cooked_name(type_id, guid); }

        bool write_skeleton(const model_desc_t& desc, const skin_desc_t& skin, const node_paths_t& paths,
                            const fs::path& path)
        {
            std::unordered_map<i32, i32> index_of;
            for (size_t j = 0; j < skin.joints.size(); j++) { index_of[skin.joints[j]] = static_cast<i32>(j); }

            byte_writer_t out;
            out.write(skeleton_header_t{.joint_count = static_cast<u32>(skin.joints.size())});
            for (size_t j = 0; j < skin.joints.size(); j++)
            {
                const i32 node = skin.joints[j];
                const node_desc_t& n = desc.nodes[static_cast<size_t>(node)];

                joint_record_t record;
                for (i32 up = n.parent; up >= 0; up = desc.nodes[static_cast<size_t>(up)].parent)
                {
                    if (const auto it = index_of.find(up); it != index_of.end())
                    {
                        record.parent = it->second;
                        break;
                    }
                }
                std::memcpy(record.translation, n.translation, sizeof(record.translation));
                std::memcpy(record.rotation, n.rotation, sizeof(record.rotation));
                std::memcpy(record.scale, n.scale, sizeof(record.scale));
                std::memcpy(record.inverse_bind, &skin.inverse_binds[j * 16], sizeof(record.inverse_bind));

                const std::string name = node_name(desc, node);
                const std::string& joint_path = paths.rel[static_cast<size_t>(node)];
                record.name_length = static_cast<u32>(name.size());
                record.path_length = static_cast<u32>(joint_path.size());
                out.write(record);
                out.string(name);
                out.string(joint_path);
            }
            return os::write_file_atomic(path, out.data);
        }

        bool write_clip(const clip_desc_t& clip, const node_paths_t& paths, const fs::path& path)
        {
            f32 duration = 0.0f;
            for (const channel_desc_t& channel : clip.channels)
            {
                if (!channel.times.empty()) { duration = std::max(duration, channel.times.back()); }
            }

            byte_writer_t out;
            out.write(clip_header_t{.duration = duration, .channel_count = static_cast<u32>(clip.channels.size())});
            for (const channel_desc_t& channel : clip.channels)
            {
                const std::string target = channel.node >= 0 && static_cast<size_t>(channel.node) < paths.rel.size()
                                               ? paths.rel[static_cast<size_t>(channel.node)]
                                               : std::string{};
                out.write(clip_channel_record_t{
                    .path = static_cast<u8>(channel.path),
                    .interpolation = static_cast<u8>(channel.interpolation),
                    .key_count = static_cast<u32>(channel.times.size()),
                    .value_count = static_cast<u32>(channel.values.size()),
                    .target_length = static_cast<u32>(target.size()),
                });
                out.string(target);
                out.array(channel.times);
                out.array(channel.values);
            }
            return os::write_file_atomic(path, out.data);
        }

        // glTF metallic-roughness into the pbr class; alpha mode and transmission give the domain
        nlohmann::json material_json(const material_desc_t& m, const std::vector<std::string>& image_paths,
                                     const std::vector<asset_guid_t>& image_guids, f32 emission_scale)
        {
            nlohmann::json out = {
                {"shader",     PBR_SHADER                                 },
                {"properties",
                 {{"base_color", {m.base_color[0], m.base_color[1], m.base_color[2], m.base_color[3]}},
                  {"roughness", m.roughness},
                  {"metallic", m.metallic},
                  {"normal_scale", m.normal_scale},
                  {"emission", {m.emissive[0], m.emissive[1], m.emissive[2]}},
                  {"emission_nits", m.emissive_strength * emission_scale}}},
            };

            if (m.transmission > 0.0f) { out["properties"]["transmission"] = m.transmission; }

            nlohmann::json textures = nlohmann::json::object();
            nlohmann::json guids = nlohmann::json::object();
            const auto bind = [&](const char* slot, const texture_ref_t& ref)
            {
                if (ref.image < 0 || static_cast<size_t>(ref.image) >= image_paths.size()) { return; }
                if (image_paths[ref.image].empty()) { return; }
                textures[slot] = image_paths[ref.image];
                if (image_guids[ref.image] != 0) { guids[slot] = assets::guid_text(image_guids[ref.image]); }
            };
            bind("base_color_tex", m.base_color_tex);
            bind("metal_rough_tex", m.metallic_roughness_tex);
            bind("normal_tex", m.normal_tex);
            bind("emission_tex", m.emissive_tex);
            bind("transmission_tex", m.transmission_tex);
            if (!textures.empty()) { out["textures"] = std::move(textures); }
            if (!guids.empty()) { out["texture_guids"] = std::move(guids); }

            const material_domain_e domain = domain_of(m);
            if (domain != material_domain_e::OPAQUE) { out["domain"] = domain_key(domain); }
            if (domain == material_domain_e::MASKED) { out["alpha_cutoff"] = m.alpha_cutoff; }
            if (m.double_sided) { out["double_sided"] = true; }
            return out;
        }
    } // namespace

    std::vector<output_t> list_outputs(const std::string& source, const context_t& ctx)
    {
        model_desc_t desc;
        if (!gltf::read(source, read_e::STRUCTURE, desc)) { return {}; }

        nlohmann::json meta = asset_sources::read_meta(source);
        const plan_t plan = plan_of(desc, settings_of(source, ctx, meta), source);
        std::vector<output_t> outputs = outputs_of(plan);

        bool changed = false;
        if (!meta.contains(SUB_ASSETS_KEY))
        {
            meta[SUB_ASSETS_KEY] = nlohmann::json::object();
            changed = true;

            const auto first_mesh = std::find_if(outputs.begin(), outputs.end(),
                                                 [](const output_t& o) { return o.type_id == get_type_id<mesh_t>(); });
            const asset_guid_t old = assets::parse_guid(meta.value("guid", std::string{}));
            if (old != 0 && first_mesh != outputs.end())
            {
                meta[SUB_ASSETS_KEY][first_mesh->name] = assets::guid_text(old);
                meta["guid"] = guid::to_string(guid::generate());
                TAU_LOG_INFO("MODEL_COOKER", "{}: the mesh guid {} moved to {}, model got a new one", source,
                             assets::guid_text(old), first_mesh->name);
            }
        }

        nlohmann::json& subs = meta[SUB_ASSETS_KEY];
        for (output_t& output : outputs)
        {
            output.guid = subs.contains(output.name) ? assets::parse_guid(subs[output.name].get<std::string>()) : 0;
            if (output.guid == 0)
            {
                output.guid = guid::generate();
                subs[output.name] = guid::to_string(output.guid);
                changed = true;
            }
        }

        if (changed) { asset_sources::write_meta(source, meta); }
        return outputs;
    }

    nlohmann::json prepare_meta(const std::string& source, const context_t& ctx)
    {
        model_desc_t desc;
        if (!gltf::read(source, read_e::STRUCTURE, desc)) { return asset_sources::read_meta(source); }

        static const nlohmann::json none = nlohmann::json::object();
        const nlohmann::json& defaults = ctx.project_defaults ? *ctx.project_defaults : none;

        const std::vector<texture_kind_e> kinds = image_kinds(desc);
        const std::vector<i32> normals =
            ctx.vfs_of ? roughness_normals(desc) : std::vector<i32>(desc.images.size(), -1);
        u32 set = 0;
        for (size_t i = 0; i < desc.images.size(); i++)
        {
            const std::string& path = desc.images[i].path;
            if (path.empty() || !fs::exists(path)) { continue; }

            nlohmann::json meta = asset_sources::read_meta(path);
            const bool fresh = !meta.contains(import_settings::META_KEY);

            const reflection::value_t base = import_settings::base(get_type_id<texture_t>(), defaults);
            reflection::value_t value =
                fresh ? base : import_settings::resolve(get_type_id<texture_t>(), defaults, meta, {});
            texture_import_t* settings = value.as<texture_import_t>();
            if (!settings) { continue; }
            if (fresh)
            {
                settings->kind = kinds[i];
                if (settings->kind != texture_kind_e::COLOR) { settings->srgb = false; }
            }
            const std::string normal_path = normals[i] >= 0 ? desc.images[normals[i]].path : std::string{};
            const asset_t<texture_t> normal_map(
                asset_handle_t{settings->kind == texture_kind_e::DATA && !normal_path.empty() && fs::exists(normal_path)
                                   ? assets::guid_of(ctx.vfs_of(normal_path))
                                   : 0});
            const bool pair = normal_map && !settings->normal_map.is_valid();
            if (pair) { settings->normal_map = normal_map; }
            if (!fresh && !pair) { continue; }

            meta[import_settings::META_KEY] = import_settings::meta_object(value.cref(), base.cref());
            asset_sources::write_meta(path, meta);
            set++;
        }
        if (set > 0)
        {
            TAU_LOG_INFO("MODEL_COOKER", "{}: set the import settings of {} image(s) from their use", source, set);
        }
        return asset_sources::read_meta(source);
    }

    bool cook(const std::string& source, const std::string& manifest_path, const context_t& ctx,
              std::vector<fs::path>& outputs, std::vector<fs::path>& deps)
    {
        TAU_LOG_INFO("MODEL_COOKER", "Cooking model: {} -> {}", source, manifest_path);

        model_desc_t desc;
        const bool read = gltf::read(source, read_e::FULL, desc);
        deps.insert(deps.end(), desc.buffers.begin(), desc.buffers.end());
        if (!read) { return false; }

        const nlohmann::json meta = asset_sources::read_meta(source);
        const plan_t plan = plan_of(desc, settings_of(source, ctx, meta), source);
        apply_scale(desc, plan.settings.scale);
        const std::unordered_map<std::string, asset_guid_t> guids = guids_of(meta);

        const auto guid_of_name = [&](const std::string& name)
        {
            const auto it = guids.find(name);
            return it != guids.end() ? it->second : asset_guid_t{0};
        };
        const auto sub_path = [&](const std::string& name) { return ctx.model_vfs + "/" + name; };

        const fs::path dir = fs::path(manifest_path).parent_path();
        bool ok = true;

        static const nlohmann::json none = nlohmann::json::object();
        const nlohmann::json& defaults = ctx.project_defaults ? *ctx.project_defaults : none;

        // images: embedded ones cook here, external ones are referenced
        const std::vector<texture_kind_e> kinds = image_kinds(desc);
        const std::vector<i32> normals = roughness_normals(desc);
        std::vector<std::string> image_paths(desc.images.size());
        std::vector<asset_guid_t> image_guids(desc.images.size(), 0);
        for (size_t i = 0; i < desc.images.size(); i++)
        {
            const image_desc_t& image = desc.images[i];
            if (!plan.images[i].empty())
            {
                image_paths[i] = sub_path(plan.images[i]);
                image_guids[i] = guid_of_name(plan.images[i]);

                texture_import_t settings =
                    import_settings::resolve_as<texture_import_t>(get_type_id<texture_t>(), defaults, none, {});
                settings.kind = kinds[i];
                if (settings.kind != texture_kind_e::COLOR) { settings.srgb = false; }

                const fs::path out = cooked(dir, guid_of_name(plan.images[i]), get_type_id<texture_t>());
                // both embedded or none: a file beside an embedded one is rare
                const std::span<const u8> normal_map =
                    normals[i] >= 0 ? std::span<const u8>(desc.images[normals[i]].bytes) : std::span<const u8>{};
                if (texture::cook_texture_bytes(image.bytes, image.extension, out.generic_string(), settings,
                                                source + "/" + plan.images[i], normal_map))
                {
                    outputs.push_back(out);
                }
                else
                {
                    ok = false;
                }
            }
            else if (!image.path.empty())
            {
                image_paths[i] = ctx.vfs_of ? ctx.vfs_of(image.path) : std::string{};
                image_guids[i] = assets::guid_of(image_paths[i]);
                if (image_paths[i].empty())
                {
                    TAU_LOG_WARN("MODEL_COOKER", "{}: image {} is outside the asset folders, not used", source,
                                 image.path);
                }
            }
        }

        // materials
        for (size_t i = 0; i < desc.materials.size(); i++)
        {
            const material_desc_t& m = desc.materials[i];
            const f32 nits = std::max({m.emissive[0], m.emissive[1], m.emissive[2]}) * m.emissive_strength *
                             plan.settings.emission_scale;
            if (nits > EMISSION_WARN_NITS)
            {
                TAU_LOG_WARN("MODEL_COOKER",
                             "{}: material '{}' emits {:.3g} nits (emissive strength {} x emission_scale {}), past "
                             "what the HDR targets and the GI hold in dim scenes",
                             source, m.name, nits, m.emissive_strength, plan.settings.emission_scale);
            }
            const fs::path out = cooked(dir, guid_of_name(plan.materials[i]), get_type_id<material_t>());
            if (material::write_material(material_json(m, image_paths, image_guids, plan.settings.emission_scale),
                                         out.generic_string(), source + "/" + plan.materials[i]))
            {
                outputs.push_back(out);
            }
            else
            {
                ok = false;
            }
        }

        // what an empty slot of a submesh draws: remap, else the imported material
        const auto submesh_of = [&](const primitive_desc_t& p)
        {
            mesh::submesh_source_t s;
            s.primitive = &p;
            if (p.material < 0 || static_cast<size_t>(p.material) >= desc.materials.size()) { return s; }

            s.transparent = domain_of(desc.materials[p.material]) == material_domain_e::TRANSPARENT;
            s.material_name = fs::path(plan.materials[p.material]).stem().string();
            for (const material_remap_t& remap : plan.settings.material_remaps)
            {
                if (remap.name != s.material_name || !remap.material.is_valid()) { continue; }
                s.material_guid = remap.material.guid();
                s.material_path = assets::path_of(remap.material);
                return s;
            }
            s.material_guid = guid_of_name(plan.materials[p.material]);
            s.material_path = sub_path(plan.materials[p.material]);
            return s;
        };

        // meshes
        for (size_t m = 0; m < desc.meshes.size(); m++)
        {
            const mesh_desc_t& mesh = desc.meshes[m];
            const std::vector<std::string>& names = plan.meshes[m];

            std::vector<std::vector<mesh::submesh_source_t>> parts;
            if (names.size() == 1)
            {
                std::vector<mesh::submesh_source_t>& all = parts.emplace_back();
                for (const primitive_desc_t& p : mesh.primitives) { all.push_back(submesh_of(p)); }
            }
            else
            {
                for (const primitive_desc_t& p : mesh.primitives) { parts.push_back({submesh_of(p)}); }
            }

            for (size_t i = 0; i < names.size() && i < parts.size(); i++)
            {
                const fs::path out = cooked(dir, guid_of_name(names[i]), get_type_id<mesh_t>());
                if (mesh::write_mesh(mesh, parts[i], plan.settings.generate_tangents, out.generic_string()))
                {
                    outputs.push_back(out);
                }
                else
                {
                    ok = false;
                }
            }
        }

        // collision meshes: the primitives of each mesh output
        const collision_kind_e collision_kind = plan.settings.collision == mesh_collision_e::CONVEX
                                                    ? collision_kind_e::CONVEX
                                                    : collision_kind_e::TRIANGLES;
        for (size_t m = 0; m < desc.meshes.size(); m++)
        {
            for (size_t i = 0; i < plan.collisions[m].size(); i++)
            {
                const std::string& name = plan.collisions[m][i];
                if (name.empty())
                {
                    if (plan.settings.collision != mesh_collision_e::NONE)
                    {
                        TAU_LOG_WARN("MODEL_COOKER", "{}: {} is skinned, it gets no collision mesh", source,
                                     plan.meshes[m][i]);
                    }
                    continue;
                }

                const auto parts = collision::parts_of(desc.meshes[m].primitives, plan.meshes[m].size(), i);
                const fs::path out = cooked(dir, guid_of_name(name), get_type_id<collision_mesh_t>());
                if (collision::write_collision(parts, collision_kind, plan.meshes[m][i], out.generic_string()))
                {
                    outputs.push_back(out);
                }
                else
                {
                    ok = false;
                }
            }
        }

        // joint paths and clip targets as the prefab's tree names them
        const node_paths_t paths = node_paths(desc, plan.settings.face_forward);
        for (size_t i = 0; i < desc.skins.size(); i++)
        {
            const fs::path out = cooked(dir, guid_of_name(plan.skeletons[i]), get_type_id<skeleton_t>());
            if (write_skeleton(desc, desc.skins[i], paths, out)) { outputs.push_back(out); }
            else
            {
                ok = false;
            }
        }

        for (size_t i = 0; i < desc.clips.size(); i++)
        {
            if (plan.clips[i].empty()) { continue; }
            const fs::path out = cooked(dir, guid_of_name(plan.clips[i]), get_type_id<clip_t>());
            if (write_clip(desc.clips[i], paths, out)) { outputs.push_back(out); }
            else
            {
                ok = false;
            }
        }

        {
            const fs::path out = cooked(dir, guid_of_name(plan.prefab), get_type_id<prefab_t>());
            const nlohmann::json data = build_prefab(desc, plan, guids, ctx, source);
            // nothing nested in a model's prefab
            const tau::prefab_data::built_t built = tau::prefab_data::build(
                data, [](asset_guid_t, const std::string&) -> const nlohmann::json* { return nullptr; });
            if (os::write_file_atomic(out,
                                      tau::serialization::encode_prefab(built.assets, built.nested, built.flat, data)))
            {
                outputs.push_back(out);
            }
            else
            {
                ok = false;
            }
        }

        // the manifest last
        byte_writer_t manifest;
        const std::vector<output_t> listed = outputs_of(plan);
        manifest.write(model_header_t{.sub_asset_count = static_cast<u32>(listed.size())});
        for (const output_t& output : listed)
        {
            manifest.write(model_sub_asset_record_t{output.type_id, guid_of_name(output.name),
                                                    static_cast<u32>(output.name.size()), 0});
            manifest.string(output.name);
        }
        if (ok && os::write_file_atomic(manifest_path, manifest.data)) { outputs.push_back(manifest_path); }
        else
        {
            ok = false;
        }
        return ok;
    }

    nlohmann::json prefab_data(const std::string& source, const std::string& name, const context_t& ctx)
    {
        model_desc_t desc;
        if (!gltf::read(source, read_e::STRUCTURE, desc)) { return nullptr; }

        const nlohmann::json meta = asset_sources::read_meta(source);
        const plan_t plan = plan_of(desc, settings_of(source, ctx, meta), source);
        if (plan.prefab != name) { return nullptr; }

        apply_scale(desc, plan.settings.scale);
        return build_prefab(desc, plan, guids_of(meta), ctx, source);
    }
} // namespace tau::cooker::model
