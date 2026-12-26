#include "materials.h"

#include "tau/assets/material.h"
#include "tau/assets/shader.h"
#include "tau/assets/texture.h"
#include "tau/log.h"
#include "tau/render/change_log.h"
#include "tau/render/classes.h"
#include "tau/render/table.h"
#include "tau/rhi/material_heap.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace tau::renderer::materials
{
    namespace
    {
        constexpr u32 INITIAL_ROWS = 256;

        // the CPU side of a row: the asset's last values, the block the GPU reads
        struct record_t
        {
            std::vector<u8> data;
            // the material's own; written with the placeholder's class and block while `placeholder`
            gpu::MaterialRow row = {};
            material_heap::material_block_h block;
            asset_guid_t shader = 0;
            // its class: not in the applied list, or changing
            bool placeholder = false;
            bool dirty = false;
            bool live = false;
        };

        table::table_t g_rows;
        std::mutex g_mutex;
        std::vector<record_t> g_records;
        std::vector<u32> g_dirty;
        change_log::change_log_t g_log;
        u32 g_class_mask = 0;
        u32 g_placeholder = table::NO_SLOT;
        std::mutex g_emission_mutex;
        std::vector<vec3> g_emission;

        // g_mutex held
        void mark_dirty(u32 row)
        {
            record_t& r = g_records[row];
            if (r.dirty) { return; }
            r.dirty = true;
            g_dirty.push_back(row);
        }

        // g_mutex held
        u32 class_of(asset_guid_t shader, bool& placeholder)
        {
            const u32 index = classes::index_of(shader);
            placeholder = index == TAU_MATERIAL_CLASS_NONE || classes::changing(shader);
            static std::unordered_set<asset_guid_t> warned;
            // a class of the prepared list is on its way
            if (index == TAU_MATERIAL_CLASS_NONE && !classes::is_class(shader) && warned.insert(shader).second)
            {
                TAU_LOG_WARN("MATERIALS",
                             "{} is no class of the cooked class list (recook the project): its materials "
                             "draw as the placeholder",
                             assets::path_of(asset_handle_t{shader}));
            }
            return index;
        }

        // g_mutex held: the material drawn in place of the placeholder rows, if it has a class of its own
        const record_t* placeholder_record()
        {
            if (g_placeholder >= g_records.size()) { return nullptr; }
            const record_t& p = g_records[g_placeholder];
            return p.live && !p.placeholder && p.row.material_class != TAU_MATERIAL_CLASS_NONE ? &p : nullptr;
        }

        // g_mutex held: what the GPU reads for the record
        gpu::MaterialRow written(const record_t& r)
        {
            const record_t* p = r.placeholder ? placeholder_record() : nullptr;
            if (!p) { return r.row; }
            gpu::MaterialRow out = r.row;
            out.material_class = p->row.material_class;
            out.data = p->row.data;
            out.alpha_tex = p->row.alpha_tex;
            out.alpha_sampler = p->row.alpha_sampler;
            out.alpha_scale = p->row.alpha_scale;
            return out;
        }

        // g_mutex held: a fresh block for a changed row, then the row
        void write_row(u32 row)
        {
            record_t& r = g_records[row];
            r.dirty = false;
            if (!r.live) { return; }

            material_heap::free(r.block);
            r.block = r.data.empty() ? material_heap::material_block_h{}
                                     : material_heap::allocate(r.data.data(), static_cast<u32>(r.data.size()));
            r.row.data = r.block.offset;

            const gpu::MaterialRow out = written(r);
            table::write(g_rows, 0, row, &out);
            change_log::push(g_log, row);
        }

        // g_mutex held
        void mark_placeholder_rows()
        {
            for (u32 row = 0; row < g_records.size(); row++)
            {
                if (g_records[row].live && g_records[row].placeholder) { mark_dirty(row); }
            }
        }

        // the values rays test from the class's [RayAlpha] fields; read outside g_mutex (the asset lookup)
        struct ray_alpha_t
        {
            u32 tex = TAU_BINDLESS_NONE;
            u32 sampler = TAU_SAMPLER_LINEAR_REPEAT;
            f32 scale = 1.0f;
        };

        ray_alpha_t ray_alpha_of(const material_t& material)
        {
            ray_alpha_t out;
            const shader_t* layout = assets::get(material.shader);
            if (!layout) { return out; }
            auto field = [&](u32 offset, auto& value)
            {
                if (offset == SHADER_NO_FIELD || offset + sizeof(value) > material.data.size()) { return; }
                std::memcpy(&value, material.data.data() + offset, sizeof(value));
            };
            field(layout->module.ray_alpha_texture, out.tex);
            field(layout->module.ray_alpha_sampler, out.sampler);
            field(layout->module.ray_alpha_scale, out.scale);
            return out;
        }

        vec3 emission_of(const material_t& material)
        {
            vec3 emission = {};
            f32 nits = 0.0f;
            if (!material.get("emission_nits"_h, nits)) { return {}; }
            u32 map = "emission_tex"_h;
            if (!material.get("emission"_h, emission))
            {
                // unlit.slang: its colour, where it emits
                u32 mode = 0;
                vec4 color = {};
                if (!material.get("mode"_h, mode) || mode != 1 || !material.get("color"_h, color)) { return {}; }
                emission = color.xyz();
                map = "color_tex"_h;
            }
            if (const asset_t<texture_t>* tex = material.textures.find(map))
            {
                if (const texture_t* t = assets::get(*tex)) { emission = emission * t->mean; }
            }
            return emission * nits;
        }

        void set_emission(u32 row, const vec3& value)
        {
            std::scoped_lock lock(g_emission_mutex);
            if (row >= g_emission.size()) { g_emission.resize(row + 1); }
            g_emission[row] = value;
        }

        // g_mutex held
        void take(u32 row, const material_t& material, const ray_alpha_t& alpha)
        {
            if (row >= g_records.size()) { g_records.resize(row + 1); }
            record_t& r = g_records[row];
            r.data = material.data;
            r.row.flags = (static_cast<u32>(material.domain) & TAU_MATERIAL_DOMAIN_MASK) |
                          (material.double_sided ? TAU_MATERIAL_DOUBLE_SIDED : 0u);
            r.row.alpha_cutoff = material.alpha_cutoff;
            r.row.alpha_tex = alpha.tex;
            r.row.alpha_sampler = alpha.sampler;
            r.row.alpha_scale = alpha.scale;
            r.shader = material.shader.guid();
            // decal classes are no surface classes
            r.placeholder = false;
            r.row.material_class = material.domain == material_domain_e::DECAL ? TAU_MATERIAL_CLASS_NONE
                                                                               : class_of(r.shader, r.placeholder);
            r.live = true;
            mark_dirty(row);
        }
    } // namespace

    void init()
    {
        table::create(g_rows, "Material rows",
                      {
                          {"MaterialRows", sizeof(gpu::MaterialRow)}
        },
                      INITIAL_ROWS);
    }

    void shutdown()
    {
        std::scoped_lock lock(g_mutex);
        for (record_t& r : g_records) { material_heap::free(r.block); }
        g_records.clear();
        g_dirty.clear();
        table::destroy(g_rows);
    }

    u32 add(const material_t& material)
    {
        const u32 row = table::alloc(g_rows, 1);
        const ray_alpha_t alpha = ray_alpha_of(material);
        set_emission(row, emission_of(material));
        std::scoped_lock lock(g_mutex);
        take(row, material, alpha);
        return row;
    }

    void update(u32 row, const material_t& material)
    {
        if (row == table::NO_SLOT) { return; }
        const ray_alpha_t alpha = ray_alpha_of(material);
        set_emission(row, emission_of(material));
        std::scoped_lock lock(g_mutex);
        take(row, material, alpha);
    }

    void remove(u32 row)
    {
        {
            std::scoped_lock lock(g_mutex);
            if (row < g_records.size())
            {
                record_t& r = g_records[row];
                material_heap::free(r.block);
                r = {};
            }
            change_log::push(g_log, row);
        }
        table::release(g_rows, row, 1);
    }

    void resolve_classes()
    {
        std::scoped_lock lock(g_mutex);
        for (u32 row = 0; row < g_records.size(); row++)
        {
            record_t& r = g_records[row];
            if (!r.live || (r.row.flags & TAU_MATERIAL_DOMAIN_MASK) == TAU_MATERIAL_DOMAIN_DECAL) { continue; }

            bool placeholder = false;
            const u32 index = class_of(r.shader, placeholder);
            if (index == r.row.material_class && placeholder == r.placeholder) { continue; }
            r.row.material_class = index;
            r.placeholder = placeholder;
            mark_dirty(row);
        }
    }

    void set_placeholder(u32 row)
    {
        std::scoped_lock lock(g_mutex);
        if (row == g_placeholder) { return; }
        g_placeholder = row;
        mark_placeholder_rows();
    }

    u32 class_mask()
    {
        std::scoped_lock lock(g_mutex);
        return g_class_mask;
    }

    void build(graph::graph_t& g)
    {
        {
            std::scoped_lock lock(g_mutex);
            // the placeholder's block moves with its rewrite: first, then the rows drawn as it
            if (g_placeholder < g_records.size() && g_records[g_placeholder].dirty)
            {
                write_row(g_placeholder);
                mark_placeholder_rows();
            }

            g_class_mask = 0;
            for (const record_t& r : g_records)
            {
                const u32 c = r.live ? written(r).material_class : TAU_MATERIAL_CLASS_NONE;
                if (c < TAU_MATERIAL_CLASS_MAX) { g_class_mask |= 1u << c; }
            }
            for (const u32 row : g_dirty)
            {
                // removed and added again in one frame, or written above: listed twice
                if (g_records[row].dirty) { write_row(row); }
            }
            g_dirty.clear();
        }
        table::build(g_rows, g);
    }

    void commit(const graph::graph_t& world) { table::commit(g_rows, world); }

    void import(graph::graph_t& view) { table::import(g_rows, view); }

    VkDeviceAddress rows_address() { return table::address(g_rows, 0); }

    u64 changed_since(u64 cursor, std::vector<u32>& out, bool& complete)
    {
        std::scoped_lock lock(g_mutex);
        return change_log::since(g_log, cursor, out, complete);
    }

    emission_lock_t lock_emission() { return {std::unique_lock(g_emission_mutex), &g_emission}; }

    rows_lock_t lock_rows() { return {table::lock(static_cast<const table::table_t&>(g_rows))}; }

    graph::buffer_h rows(const graph::graph_t&) { return table::buffer(g_rows, 0); }
} // namespace tau::renderer::materials
