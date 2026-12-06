#include "profile_blend.h"

#include "tau/assets/data.h"
#include "tau/assets/lut.h"
#include "tau/profiling.h"
#include "tau/reflection.h"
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
            u32_t version = 0;
            f32 weight = 0.0f;
            i32_t priority = 0;

            bool operator==(const input_t&) const = default;
        };

        struct view_t
        {
            u32_t view_hash = 0;
            view_profile_t base;
            std::vector<input_t> inputs;
            view_profile_t result;
            lut_mix_t luts;
            bool valid = false;
        };

        std::vector<view_t> g_views;
        std::vector<input_t> g_inputs;
        u64_t g_recomputes = 0;

        template <typename T>
        bool is_type(const reflection::type_t& type)
        { return type.info().hash() == entt::type_hash<T>::value(); }

        bool is_struct(const reflection::type_t& type)
        {
            return !type.is_enum() && !type.is_sequence_container() && !reflection::pod_tag(type) &&
                   type.data().begin() != type.data().end();
        }

        template <typename T>
        bool lerp_as(reflection::any_t& dst, const reflection::data_t& data, const reflection::any_t& from,
                     const reflection::any_t& to, f32 w)
        {
            if (!is_type<T>(data.type())) { return false; }
            const T a = from.cast<T>();
            const T b = to.cast<T>();
            data.set(dst, T(a + (b - a) * w));
            return true;
        }

        // the leaves of src that the asset sets, into dst
        void blend_fields(reflection::any_t& dst, const reflection::any_t& src, asset_handle_t asset, u32_t parent,
                          f32 w)
        {
            const reflection::type_t type = dst.type();
            for (auto [id, data] : type.data())
            {
                const u32_t path = data::path_hash(parent, id);
                const reflection::any_t mine = data.get(dst);
                const reflection::any_t theirs = data.get(src);
                if (is_struct(data.type()))
                {
                    reflection::any_t nested = mine;
                    blend_fields(nested, theirs, asset, path, w);
                    data.set(dst, nested);
                    continue;
                }
                if (!data::has_field(asset, path)) { continue; }
                if (lerp_as<f32>(dst, data, mine, theirs, w) || lerp_as<vec2>(dst, data, mine, theirs, w) ||
                    lerp_as<vec3>(dst, data, mine, theirs, w) || lerp_as<vec4>(dst, data, mine, theirs, w))
                {
                    continue;
                }
                if (w >= 0.5f) { data.set(dst, theirs); }
            }
        }

        // the generic rule switches assets at 0.5: LUTs fade instead (lut_mix_t)
        void blend_luts(lut_mix_t& out, const view_profile_t& result, const view_profile_t& base,
                        const std::vector<input_t>& inputs, const reflection::type_t& meta)
        {
            struct entry_t
            {
                asset_t<lut_t> lut;
                f32 weight;
            };
            std::vector<entry_t> entries;
            entries.push_back({base.lut.asset, 1.0f});
            // the path of view_lut_t's asset under the profile
            u32_t lut_path = 0;
            for (auto [id, data] : meta.data())
            {
                if (!is_type<view_lut_t>(data.type())) { continue; }
                for (auto [child, child_data] : data.type().data())
                {
                    if (is_type<asset_t<lut_t>>(child_data.type())) { lut_path = data::path_hash(id, child); }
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
            for (u32_t i = 0; i < 2 && i < entries.size(); i++)
            {
                out.lut[i] = entries[i].lut;
                out.amount[i] = entries[i].weight * std::clamp(result.lut.contribution, 0.0f, 1.0f);
            }
        }

        void blend(view_profile_t& result, lut_mix_t& luts, const view_profile_t& base,
                   const std::vector<input_t>& inputs)
        {
            ZoneScopedN("profile_blend");
            g_recomputes++;
            result = base;
            luts = {};
            luts.lut[0] = base.lut.asset;
            luts.amount[0] = base.lut.asset.is_valid() ? std::clamp(base.lut.contribution, 0.0f, 1.0f) : 0.0f;
            if (inputs.empty()) { return; }

            reflection::ctx_t& ctx = reflection::get_engine_context();
            const reflection::type_t meta = reflection::resolve(ctx, data::type_hash<view_profile_t>());
            if (!meta) { return; }
            reflection::any_t dst = meta.from_void(&result);
            for (const input_t& in : inputs)
            {
                const view_profile_t* value = data::get(data_ref_t<view_profile_t>(in.asset));
                if (!value) { continue; }
                const reflection::any_t src = meta.from_void(value);
                blend_fields(dst, src, in.asset, 0, in.weight);
            }
            blend_luts(luts, result, base, inputs, meta);
        }

        view_t& view_of(u32_t view_hash)
        {
            for (view_t& v : g_views)
            {
                if (v.view_hash == view_hash) { return v; }
            }
            return g_views.emplace_back(view_t{.view_hash = view_hash});
        }
    } // namespace

    f32 influence(const scene_volume_t& volume, const vec3& point)
    {
        if (volume.is_global) { return 1.0f; }
        f32 dist_sq = 0.0f;
        for (int i = 0; i < 3; i++)
        {
            const f32 outside = std::abs(point[i] - volume.position[i]) - std::abs(volume.extents[i]);
            if (outside > 0.0f) { dist_sq += outside * outside; }
        }
        if (dist_sq <= 0.0f) { return 1.0f; }
        if (volume.blend_distance <= 0.0f) { return 0.0f; }
        const f32 t = std::sqrt(dist_sq) / volume.blend_distance;
        return t >= 1.0f ? 0.0f : 1.0f - t;
    }

    const view_profile_t& resolve(u32_t view_hash, const view_profile_t& base, const render_scene_t* scene,
                                  const vec3& position)
    {
        // the weights at this position: a move inside or outside every volume changes nothing
        g_inputs.clear();
        if (scene)
        {
            for (const scene_volume_t& volume : scene->volumes)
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

        view_t& v = view_of(view_hash);
        if (!v.valid || !(v.base == base) || v.inputs != g_inputs)
        {
            v.base = base;
            v.inputs = g_inputs;
            v.valid = true;
            blend(v.result, v.luts, base, v.inputs);
        }
        return v.result;
    }

    const lut_mix_t& lut_mix(u32_t view_hash) { return view_of(view_hash).luts; }

    void shutdown() { g_views.clear(); }

    u64_t recomputes() { return g_recomputes; }
} // namespace tau::renderer::profile_blend
