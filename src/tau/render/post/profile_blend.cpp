#include "profile_blend.h"

#include "tau/assets/data.h"
#include "tau/assets/lut.h"
#include "tau/profiling.h"
#include "tau/reflection.h"
#include "tau/render/history.h"
#include "tau/render/scene.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tau::renderer::profile_blend
{
    namespace
    {
        // what a blend read: equal inputs, equal result
        struct input_t
        {
            asset_handle_t asset;
            u32 version = 0;
            f32 weight = 0.0f;
            i32 priority = 0;

            bool operator==(const input_t&) const = default;
        };

        struct view_t
        {
            view_profile_t base;
            std::vector<input_t> inputs;
            view_profile_t result;
            lut_mix_t luts;
            bool valid = false;
        };

        history::view_map_t<view_t> g_views;
        std::vector<input_t> g_inputs;

        using reflection::kind_e;

        template <typename T>
        void lerp_as(void* dst, const void* to, f32 w)
        {
            T& a = *static_cast<T*>(dst);
            const T& b = *static_cast<const T*>(to);
            a = T(a + (b - a) * w);
        }

        // the leaves of src that the asset sets, into dst
        void blend_fields(const reflection::type_t& type, void* dst, const void* src, asset_handle_t asset, u32 parent,
                          f32 w)
        {
            for (const reflection::field_t& field : type.fields)
            {
                if (field.accessor()) { continue; }
                const u32 path = data::path_hash(parent, field.id);
                void* mine = static_cast<u8*>(dst) + field.offset;
                const void* theirs = static_cast<const u8*>(src) + field.offset;
                const reflection::type_t& field_type = *field.type;
                if (field_type.kind == kind_e::STRUCT)
                {
                    blend_fields(field_type, mine, theirs, asset, path, w);
                    continue;
                }
                if (!data::has_field(asset, path)) { continue; }
                switch (field_type.kind)
                {
                case kind_e::F32: lerp_as<f32>(mine, theirs, w); break;
                case kind_e::VEC2: lerp_as<vec2>(mine, theirs, w); break;
                case kind_e::VEC3: lerp_as<vec3>(mine, theirs, w); break;
                case kind_e::VEC4: lerp_as<vec4>(mine, theirs, w); break;
                default:
                    if (w >= 0.5f) { field_type.ops.assign(mine, theirs); }
                    break;
                }
            }
        }

        // the generic rule switches assets at 0.5: LUTs fade instead (lut_mix_t)
        void blend_luts(lut_mix_t& out, const view_profile_t& result, const view_profile_t& base,
                        const std::vector<input_t>& inputs, const reflection::type_t& profile_type)
        {
            struct entry_t
            {
                asset_t<lut_t> lut;
                f32 weight;
            };
            std::vector<entry_t> entries;
            entries.push_back({base.lut.asset, 1.0f});
            // the path of view_lut_t's asset under the profile
            u32 lut_path = 0;
            const reflection::type_t* lut_type = reflection::type_of<view_lut_t>();
            for (const reflection::field_t& field : profile_type.fields)
            {
                if (field.type != lut_type) { continue; }
                for (const reflection::field_t& child : field.type->fields)
                {
                    if (child.type->kind == kind_e::ASSET && child.type->asset_type == get_type_id<lut_t>())
                    {
                        lut_path = data::path_hash(field.id, child.id);
                    }
                }
            }
            for (const input_t& in : inputs)
            {
                const view_profile_t* value = data::get(data_ref_t<view_profile_t>(in.asset));
                if (!value || lut_path == 0 || !data::has_field(in.asset, lut_path)) { continue; }
                bool merged = false;
                for (entry_t& e : entries)
                {
                    e.weight *= 1.0f - in.weight;
                    if (e.lut == value->lut.asset && !merged)
                    {
                        e.weight += in.weight;
                        merged = true;
                    }
                }
                if (!merged) { entries.push_back({value->lut.asset, in.weight}); }
            }
            // no LUT: the ungraded image's share
            std::erase_if(entries, [](const entry_t& e) { return !e.lut.is_valid() || e.weight <= 0.0f; });
            std::stable_sort(entries.begin(), entries.end(),
                             [](const entry_t& a, const entry_t& b) { return a.weight > b.weight; });
            out = {};
            for (u32 i = 0; i < 2 && i < entries.size(); i++)
            {
                out.lut[i] = entries[i].lut;
                out.amount[i] = entries[i].weight * std::clamp(result.lut.contribution, 0.0f, 1.0f);
            }
        }

        void blend(view_profile_t& result, lut_mix_t& luts, const view_profile_t& base,
                   const std::vector<input_t>& inputs)
        {
            ZoneScopedN("profile_blend");
            result = base;
            luts = {};
            luts.lut[0] = base.lut.asset;
            luts.amount[0] = base.lut.asset.is_valid() ? std::clamp(base.lut.contribution, 0.0f, 1.0f) : 0.0f;
            if (inputs.empty()) { return; }

            const reflection::type_t* type = reflection::type_of<view_profile_t>();
            if (!type) { return; }
            for (const input_t& in : inputs)
            {
                const view_profile_t* value = data::get(data_ref_t<view_profile_t>(in.asset));
                if (!value) { continue; }
                blend_fields(*type, &result, value, in.asset, 0, in.weight);
            }
            blend_luts(luts, result, base, inputs, *type);
        }

    } // namespace

    f32 influence(const scene_profile_volume_t& volume, const vec3& point)
    {
        if (volume.is_global) { return 1.0f; }
        // metres outside each pair of faces
        f32 dist_sq = 0.0f;
        for (i32 k = 0; k < 3; k++)
        {
            const vec4& row = volume.world_to_box[k];
            const f32 local = row.x * point.x + row.y * point.y + row.z * point.z + row.w;
            const f32 outside = (std::abs(local) - 1.0f) * volume.half_size[k];
            if (outside > 0.0f) { dist_sq += outside * outside; }
        }
        if (dist_sq <= 0.0f) { return 1.0f; }
        if (volume.blend_distance <= 0.0f) { return 0.0f; }
        const f32 t = std::sqrt(dist_sq) / volume.blend_distance;
        return t >= 1.0f ? 0.0f : 1.0f - t;
    }

    const view_profile_t& resolve(u32 view_hash, const view_profile_t& base, const render_scene_t* scene,
                                  const vec3& position)
    {
        // the weights at this position: a move inside or outside every volume changes nothing
        g_inputs.clear();
        if (scene)
        {
            for (const scene_profile_volume_t& volume : scene->profile_volumes)
            {
                const asset_handle_t asset = volume.profile.handle;
                const data_asset_t* data = assets::get(asset_t<data_asset_t>{asset});
                const f32 w = std::min(influence(volume, position) * volume.weight, 1.0f);
                if (!data || w <= 0.0f) { continue; }
                g_inputs.push_back({asset, data->version, w, volume.priority});
            }
            std::stable_sort(g_inputs.begin(), g_inputs.end(),
                             [](const input_t& a, const input_t& b) { return a.priority < b.priority; });
        }

        view_t& v = g_views.get(view_hash);
        if (!v.valid || !(v.base == base) || v.inputs != g_inputs)
        {
            v.base = base;
            v.inputs = g_inputs;
            v.valid = true;
            blend(v.result, v.luts, base, v.inputs);
        }
        return v.result;
    }

    const lut_mix_t& lut_mix(u32 view_hash) { return g_views.get(view_hash).luts; }

    void shutdown() { g_views.clear(); }
} // namespace tau::renderer::profile_blend
