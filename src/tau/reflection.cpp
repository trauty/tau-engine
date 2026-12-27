#include "reflection.h"

#include "tau/assets/import_settings.h"
#include "tau/components/reflect.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/modules.h"
#include "tau/os.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace tau::reflection
{
    namespace
    {
        // attribute values, kept with the types
        struct arena_t
        {
            static constexpr size_t BLOCK = 4096;

            std::vector<std::unique_ptr<std::byte[]>> blocks;
            size_t used = 0;
            size_t capacity = 0;

            void* store(const void* value, size_t size, size_t align)
            {
                size_t at = (used + align - 1) & ~(align - 1);
                if (blocks.empty() || at + size > capacity)
                {
                    capacity = std::max(BLOCK, size + align);
                    blocks.push_back(std::make_unique<std::byte[]>(capacity));
                    used = 0;
                    at = 0;
                }
                std::byte* out = blocks.back().get() + at;
                if (size > 0) { std::memcpy(out, value, size); }
                used = at + size;
                return out;
            }
        };

        struct key_alias_t
        {
            u32 from_hash = 0;
            std::string_view to;
            u32 to_hash = 0;
        };

        struct migration_t
        {
            u32 key_hash = 0;
            migrate_fn_t fn = nullptr;
        };
    } // namespace

    struct types_t
    {
        u32 generation = 0;
        // stable addresses: fields and builders point at them
        std::deque<type_t> types;
        std::unordered_map<u32, type_t*> by_hash;
        std::vector<const type_t*> order;
        // what C++ type a named key belongs to
        std::unordered_map<u32, std::string> qualified;
        // a registration whose key another type holds writes here
        std::deque<type_t> discarded;
        std::deque<std::string> strings;
        std::deque<component_ops_t> components;
        arena_t arena;
        std::vector<key_alias_t> aliases;
        std::vector<migration_t> migrations;
        std::unordered_map<u32, std::vector<stored_move_t>> moves;

        std::string_view own(std::string_view text) { return strings.emplace_back(text); }
    };

    namespace
    {
        std::vector<register_func_t>& registrations()
        {
            static std::vector<register_func_t> list;
            return list;
        }

        // the registrations a library's TAU_REFLECT blocks added
        u32 remove_registrations_of(void* module_base)
        {
            return static_cast<u32>(
                std::erase_if(registrations(), [module_base](register_func_t fn)
                              { return os::module_base_of(reinterpret_cast<const void*>(fn)) == module_base; }));
        }

        const modules::unload_hook_registrar_t g_unload({"type registration(s)", &remove_registrations_of});

        // read by loads on job threads: published whole, the one before kept until the next build
        std::atomic<const types_t*> g_current{nullptr};
        std::unique_ptr<types_t> g_owned;
        std::unique_ptr<types_t> g_retired;
        u32 g_generation = 0;

        const types_t* current() { return g_current.load(std::memory_order_acquire); }

        std::vector<attr_t> stored_attrs(types_t& types, std::span<const detail::attr_arg_t> attrs)
        {
            std::vector<attr_t> out;
            out.reserve(attrs.size());
            for (const detail::attr_arg_t& a : attrs)
            {
                out.push_back({a.key, types.arena.store(a.value, a.size, a.align)});
            }
            return out;
        }

        std::string why_unsupported(const type_t& type)
        {
            switch (type.kind)
            {
            case kind_e::STRUCT: return "'" + std::string(type.key) + "' has no structure<> registration";
            case kind_e::LIST:
            case kind_e::ASSET_LIST: return type.element ? why_unsupported(*type.element) : "no element type";
            default: return "'" + std::string(type.key) + "' is no reflected value type";
            }
        }

        void add_leaves(std::vector<leaf_t>& out, const type_t& type, u32 offset, u32 path, bool not_saved)
        {
            for (const field_t& field : type.fields)
            {
                const u32 field_path = path_hash(path, field.id);
                const bool field_not_saved = not_saved || field.not_saved;
                if (!field.accessor() && field.type->kind == kind_e::STRUCT)
                {
                    add_leaves(out, *field.type, offset + field.offset, field_path, field_not_saved);
                    continue;
                }
                out.push_back({&field, field.accessor() ? offset : offset + field.offset, field_path, field_not_saved});
            }
        }

        // a partial struct flattened into its owner's leaves, which do not carry what is set
        const field_t* flattened_partial(const type_t& type)
        {
            for (const field_t& field : type.fields)
            {
                if (field.type->kind != kind_e::STRUCT) { continue; }
                if (field.type->set_offset != type_t::NOT_PARTIAL || flattened_partial(*field.type)) { return &field; }
            }
            return nullptr;
        }

        void finish(types_t& types)
        {
            for (type_t& type : types.types)
            {
                if (type.set_offset != type_t::NOT_PARTIAL && type.fields.size() > set_fields_t::LIMIT)
                {
                    TAU_LOG_ERROR("REFLECTION", "{}: a partial struct has at most {} fields", type.key,
                                  set_fields_t::LIMIT);
                    type.set_offset = type_t::NOT_PARTIAL;
                }
                if (const field_t* field = type.component ? flattened_partial(type) : nullptr)
                {
                    TAU_LOG_ERROR("REFLECTION", "{}::{}: a component holds partial structs in lists only", type.key,
                                  field->name);
                }
                for (const field_t& field : type.fields)
                {
                    if (!walkable(*field.type))
                    {
                        TAU_LOG_ERROR("REFLECTION", "{}::{} is not saved, snapshotted or edited: {}", type.key,
                                      field.name, why_unsupported(*field.type));
                    }
                    if (const range_t* r = attr<range_t>(field); r && !(r->lo <= r->hi))
                    {
                        TAU_LOG_ERROR("REFLECTION", "{}::{}: the range ends below its start, ignored by the editor",
                                      type.key, field.name);
                    }
                }
            }
            // a struct never registered walks as nothing
            for (type_t& type : types.types)
            {
                if (type.kind == kind_e::STRUCT && !type.defined) { type.kind = kind_e::UNSUPPORTED; }
            }

            // what a value holds, through lists and nested structs: until nothing changes (structs may nest deeply)
            for (type_t& type : types.types)
            {
                type.holds_entities = type.kind == kind_e::ENTITY;
                type.holds_strings = type.kind == kind_e::STRING;
                type.holds_assets = type.kind == kind_e::ASSET || type.kind == kind_e::ASSET_LIST;
            }
            bool changed = true;
            while (changed)
            {
                changed = false;
                for (type_t& type : types.types)
                {
                    const auto take = [&](const type_t& from)
                    {
                        const bool e = type.holds_entities || from.holds_entities;
                        const bool s = type.holds_strings || from.holds_strings;
                        const bool a = type.holds_assets || from.holds_assets;
                        if (e != type.holds_entities || s != type.holds_strings || a != type.holds_assets)
                        {
                            type.holds_entities = e;
                            type.holds_strings = s;
                            type.holds_assets = a;
                            changed = true;
                        }
                    };
                    if (type.kind == kind_e::LIST && type.element) { take(*type.element); }
                    if (type.kind == kind_e::STRUCT)
                    {
                        for (const field_t& field : type.fields) { take(*field.type); }
                    }
                }
            }

            // after the kinds: a struct never registered is no struct to flatten
            for (type_t& type : types.types)
            {
                if (type.kind == kind_e::STRUCT) { add_leaves(type.leaves, type, 0, 0, false); }
            }
        }

        void add_builtins(types_t& types)
        {
            detail::declare_type<bool>(types);
            detail::declare_type<i8>(types);
            detail::declare_type<u8>(types);
            detail::declare_type<i16>(types);
            detail::declare_type<u16>(types);
            detail::declare_type<i32>(types);
            detail::declare_type<u32>(types);
            detail::declare_type<i64>(types);
            detail::declare_type<u64>(types);
            detail::declare_type<f32>(types);
            detail::declare_type<f64>(types);
            detail::declare_type<vec2>(types);
            detail::declare_type<vec3>(types);
            detail::declare_type<vec4>(types);
            detail::declare_type<quat>(types);
            detail::declare_type<std::string>(types);
            detail::declare_type<ecs::entity_t>(types);
        }

        void add_engine_types(types_t& types)
        {
            reflect_transform(types);
            reflect_view_profile(types);
            reflect_camera(types);
            reflect_light(types);
            reflect_environment(types);
            reflect_decal(types);
            reflect_view_link(types);
            reflect_clip_plane(types);
            reflect_irradiance_volume(types);
            reflect_reflection_probe(types);
            reflect_fog_volume(types);
            reflect_force_field(types);
            reflect_sway(types);
            reflect_flicker(types);
            reflect_physics(types);
            reflect_profile_volume(types);
            reflect_mesh_renderer(types);
            reflect_skinning(types);
            reflect_import_settings(types);
            reflect_graphics_settings(types);
            reflect_project(types);
            reflect_input(types);
            reflect_audio(types);
            reflect_audio_source(types);
            reflect_curves(types);
            reflect_nodes(types);
            reflect_particles(types);
            reflect_ui(types);
        }
    } // namespace

    void add_registration(register_func_t fn)
    {
        if (fn != nullptr) { registrations().push_back(fn); }
    }

    void build()
    {
        auto types = std::make_unique<types_t>();
        types->generation = ++g_generation;
        add_builtins(*types);
        add_engine_types(*types);
        for (register_func_t fn : registrations()) { fn(*types); }
        finish(*types);

        g_retired = std::move(g_owned);
        g_owned = std::move(types);
        g_current.store(g_owned.get(), std::memory_order_release);
    }

    void shutdown()
    {
        g_current.store(nullptr, std::memory_order_release);
        g_owned.reset();
        g_retired.reset();
    }

    const type_t* find(u32 hash)
    {
        const types_t* types = current();
        if (!types) { return nullptr; }
        const auto it = types->by_hash.find(hash);
        return it != types->by_hash.end() ? it->second : nullptr;
    }

    std::span<const type_t* const> all()
    {
        const types_t* types = current();
        return types ? std::span<const type_t* const>(types->order) : std::span<const type_t* const>{};
    }

    u32 generation()
    {
        const types_t* types = current();
        return types ? types->generation : 0;
    }

    u64 keys_hash()
    {
        const types_t* types = current();
        if (!types) { return 0; }

        u64 h = hash_string64("reflection keys");
        const auto add = [&](const auto& value) { h = hash_bytes64(h, &value, sizeof(value)); };
        const auto key_of = [](const type_t* type) { return type ? type->hash : 0u; };
        for (const type_t* type : types->order)
        {
            add(type->hash);
            add(type->kind);
            add(type->defined);
            add(type->data_asset);
            add(type->component != nullptr);
            add(key_of(type->element));
            add(type->asset_type);
            add(type->data_type);
            for (const field_t& field : type->fields)
            {
                add(field.id);
                add(key_of(field.type));
                add(field.not_saved);
            }
            for (const enumerator_t& e : type->enumerators)
            {
                add(e.id);
                add(e.value);
            }
            add(~0u);
        }
        for (const key_alias_t& a : types->aliases)
        {
            add(a.from_hash);
            add(a.to_hash);
        }
        for (const migration_t& m : types->migrations) { add(m.key_hash); }
        // a map: summed, its order does not count
        u64 moves = 0;
        for (const auto& [type_hash, list] : types->moves)
        {
            u64 m = hash_bytes64(hash_string64("moves"), &type_hash, sizeof(type_hash));
            for (const stored_move_t& move : list)
            {
                m = hash_bytes64(m, &move.from_hash, sizeof(move.from_hash));
                m = hash_bytes64(hash_bytes64(m, move.group.data(), move.group.size()), "|", 1);
                m = hash_bytes64(m, move.to.data(), move.to.size());
            }
            moves += m;
        }
        add(moves);
        return h;
    }

    u32 current_key_hash(u32 hash)
    {
        const types_t* types = current();
        if (!types) { return hash; }
        for (const key_alias_t& a : types->aliases)
        {
            if (a.from_hash == hash) { return a.to_hash; }
        }
        return hash;
    }

    std::optional<std::string> renamed_key(std::string_view key)
    {
        const types_t* types = current();
        if (!types || types->aliases.empty()) { return std::nullopt; }
        const u32 hash = hash_string(key);
        for (const key_alias_t& a : types->aliases)
        {
            if (a.from_hash == hash) { return std::string(a.to); }
        }
        return std::nullopt;
    }

    migrate_fn_t migration_of(std::string_view key)
    {
        const types_t* types = current();
        if (!types) { return nullptr; }
        const u32 hash = hash_string(key);
        for (const migration_t& m : types->migrations)
        {
            if (m.key_hash == hash) { return m.fn; }
        }
        return nullptr;
    }

    std::span<const stored_move_t> field_moves(u32 type_hash)
    {
        const types_t* types = current();
        if (!types) { return {}; }
        const auto it = types->moves.find(type_hash);
        return it != types->moves.end() ? std::span<const stored_move_t>(it->second) : std::span<const stored_move_t>{};
    }

    namespace detail
    {
        type_t* declare(types_t& types, const type_desc_t& desc)
        {
            const bool named = desc.kind == kind_e::STRUCT || desc.kind == kind_e::ENUM;
            if (const auto it = types.by_hash.find(desc.hash); it != types.by_hash.end())
            {
                type_t* held = it->second;
                const auto q = types.qualified.find(desc.hash);
                const bool same =
                    held->key == desc.key && (!named || q == types.qualified.end() || q->second == desc.qualified);
                if (same) { return held; }
                TAU_LOG_ERROR("REFLECTION",
                              "'{}' has the key '{}' ({:08x}) of '{}': not registered. Rename it or move it into a "
                              "namespace of its own",
                              desc.qualified, desc.key, desc.hash,
                              q != types.qualified.end() ? q->second : std::string(held->key));
                type_t& scratch = types.discarded.emplace_back();
                scratch.key = types.own(desc.key);
                scratch.kind = desc.kind;
                return &scratch;
            }

            type_t& type = types.types.emplace_back();
            type.hash = desc.hash;
            type.key = types.own(desc.key);
            type.label = desc.label ? desc.label : "";
            type.size = desc.size;
            type.align = desc.align;
            type.kind = desc.kind;
            type.trivial = desc.trivial;
            type.ops = desc.ops;
            type.enumerators.assign(desc.enumerators.begin(), desc.enumerators.end());
            for (enumerator_t& e : type.enumerators) { e.name = types.own(e.name); }
            type.underlying_size = desc.underlying_size;
            type.underlying_signed = desc.underlying_signed;
            type.element = desc.element;
            type.list = desc.list;
            type.asset_type = desc.asset_type;
            type.data_type = desc.data_type;
            // builtins and generic types need no registration
            type.defined = !named;
            if (named) { types.qualified.emplace(desc.hash, std::string(desc.qualified)); }
            types.by_hash.emplace(desc.hash, &type);
            types.order.push_back(&type);
            return &type;
        }

        bool define(types_t&, type_t* type)
        {
            if (type->kind == kind_e::ENUM)
            {
                type->defined = true;
                return true;
            }
            if (type->defined)
            {
                TAU_LOG_ERROR("REFLECTION", "'{}' is registered twice: the later registration is left out", type->key);
                return false;
            }
            type->defined = true;
            return true;
        }

        void add_type_attrs(types_t& types, type_t* type, std::span<const attr_arg_t> attrs)
        {
            for (const attr_t& a : stored_attrs(types, attrs))
            {
                type->attrs.push_back(a);
                if (a.key == attr_key<label_t>()) { type->label = static_cast<const label_t*>(a.value)->text; }
                if (a.key == attr_key<hidden_t>()) { type->hidden = true; }
            }
        }

        void add_field(types_t& types, type_t* owner, const field_desc_t& desc, std::span<const attr_arg_t> attrs)
        {
            const u32 id = hash_string(desc.name);
            for (const field_t& held : owner->fields)
            {
                if (held.id != id) { continue; }
                TAU_LOG_ERROR("REFLECTION", "{}: the field '{}' has the id {:08x} of '{}': left out", owner->key,
                              desc.name, id, held.name);
                return;
            }

            field_t& field = owner->fields.emplace_back();
            field.id = id;
            field.offset = desc.offset;
            field.type = desc.type;
            field.name = types.own(desc.name);
            field.label = desc.label ? desc.label : title_of(types, field.name);
            field.get = desc.get;
            field.set = desc.set;
            field.attrs = stored_attrs(types, attrs);
            field.hidden = attr<hidden_t>(field) != nullptr;
            field.not_saved = attr<not_saved_t>(field) != nullptr;
            field.read_only = attr<read_only_t>(field) != nullptr;
            field.color = attr<color_t>(field) != nullptr;
            field.logarithmic = attr<logarithmic_t>(field) != nullptr;
        }

        void set_component(types_t& types, type_t* type, const component_ops_t& ops)
        { type->component = &types.components.emplace_back(ops); }

        void set_on_changed(type_t* type, void (*fn)(world_t&, ecs::entity_t))
        {
            if (type->component) { const_cast<component_ops_t*>(type->component)->on_changed = fn; }
        }

        void set_data_asset(type_t* type) { type->data_asset = true; }

        void set_partial(type_t* type, u32 set_offset) { type->set_offset = set_offset; }

        void set_enumerator(types_t& types, type_t* type, u32 id, std::span<const attr_arg_t> attrs)
        {
            for (enumerator_t& e : type->enumerators)
            {
                if (e.id != id) { continue; }
                for (const attr_t& a : stored_attrs(types, attrs))
                {
                    if (a.key == attr_key<label_t>()) { e.label = static_cast<const label_t*>(a.value)->text; }
                    if (a.key == attr_key<tooltip_t>()) { e.tooltip = static_cast<const tooltip_t*>(a.value)->text; }
                }
                return;
            }
            TAU_LOG_ERROR("REFLECTION", "{}: no enumerator {:08x} (above the {} discovered?)", type->key, id,
                          ENUM_LIMIT);
        }

        void add_alias(types_t& types, std::string_view from, std::string_view to)
        {
            const u32 from_hash = hash_string(from);
            std::erase_if(types.aliases, [from_hash](const key_alias_t& a) { return a.from_hash == from_hash; });
            types.aliases.push_back({from_hash, types.own(to), hash_string(to)});
        }

        void add_migration(types_t& types, std::string_view key, migrate_fn_t fn)
        {
            const u32 key_hash = hash_string(key);
            std::erase_if(types.migrations, [key_hash](const migration_t& m) { return m.key_hash == key_hash; });
            types.migrations.push_back({key_hash, fn});
        }

        void add_field_moves(types_t& types, u32 type_hash, std::span<const field_move_t> moves)
        {
            std::vector<stored_move_t>& stored = types.moves[type_hash];
            stored.clear();
            for (const field_move_t& m : moves)
            {
                stored.push_back({hash_string(m.from), m.group ? types.own(m.group) : std::string_view{},
                                  m.group && m.to ? types.own(m.to) : std::string_view{}});
            }
        }

        const char* title_of(types_t& types, std::string_view name)
        {
            std::string text(nameof_detail::write_label(name, nullptr), '\0');
            nameof_detail::write_label(name, text.data());
            return types.strings.emplace_back(std::move(text)).c_str();
        }
    } // namespace detail

    namespace
    {
        void* allocate(const value_layout_t& layout)
        { return ::operator new(std::max<size_t>(layout.size, 1), std::align_val_t{layout.align}); }

        void deallocate(const value_layout_t& layout, void* data)
        { ::operator delete(data, std::align_val_t{layout.align}); }

        void copy_value(const value_layout_t& layout, void* to, const void* from)
        {
            if (layout.trivial) { std::memcpy(to, from, layout.size); }
            else
            {
                layout.ops.copy(to, from);
            }
        }
    } // namespace

    value_t::value_t(const type_t* type) : m_type(type), m_layout(value_layout_t::of(type))
    {
        if (!m_layout.ops.construct) { return; }
        m_data = allocate(m_layout);
        m_layout.ops.construct(m_data);
    }

    value_t::value_t(const type_t* type, const void* from) : m_type(type), m_layout(value_layout_t::of(type))
    {
        if (!m_layout.ops.copy || !from) { return; }
        m_data = allocate(m_layout);
        copy_value(m_layout, m_data, from);
    }

    value_t::value_t(const value_t& other) : m_type(other.m_type), m_layout(other.m_layout)
    {
        if (!other.m_data) { return; }
        m_data = allocate(m_layout);
        copy_value(m_layout, m_data, other.m_data);
    }

    value_t::value_t(value_t&& other) noexcept : m_type(other.m_type), m_layout(other.m_layout), m_data(other.m_data)
    {
        other.m_type = nullptr;
        other.m_data = nullptr;
    }

    value_t& value_t::operator=(const value_t& other)
    {
        if (this != &other) { *this = value_t(other); }
        return *this;
    }

    value_t& value_t::operator=(value_t&& other) noexcept
    {
        if (this != &other)
        {
            reset();
            m_type = other.m_type;
            m_layout = other.m_layout;
            m_data = other.m_data;
            other.m_type = nullptr;
            other.m_data = nullptr;
        }
        return *this;
    }

    value_t::~value_t() { reset(); }

    void value_t::reset()
    {
        if (m_data)
        {
            m_layout.ops.destroy(m_data);
            deallocate(m_layout, m_data);
        }
        m_data = nullptr;
    }

    column_t::column_t(const type_t* type) : m_type(type), m_layout(value_layout_t::of(type))
    { m_stride = (std::max<u32>(m_layout.size, 1) + m_layout.align - 1) / m_layout.align * m_layout.align; }

    column_t::column_t(column_t&& other) noexcept
        : m_type(other.m_type), m_layout(other.m_layout), m_bytes(other.m_bytes), m_count(other.m_count),
          m_capacity(other.m_capacity), m_stride(other.m_stride)
    {
        other.m_bytes = nullptr;
        other.m_count = 0;
        other.m_capacity = 0;
    }

    column_t& column_t::operator=(column_t&& other) noexcept
    {
        if (this != &other)
        {
            release();
            m_type = other.m_type;
            m_layout = other.m_layout;
            m_bytes = other.m_bytes;
            m_count = other.m_count;
            m_capacity = other.m_capacity;
            m_stride = other.m_stride;
            other.m_bytes = nullptr;
            other.m_count = 0;
            other.m_capacity = 0;
        }
        return *this;
    }

    column_t::~column_t() { release(); }

    void column_t::release()
    {
        if (!m_bytes) { return; }
        for (u32 i = 0; i < m_count; i++) { m_layout.ops.destroy(at(i)); }
        ::operator delete(m_bytes, std::align_val_t{m_layout.align});
        m_bytes = nullptr;
        m_count = 0;
        m_capacity = 0;
    }

    void column_t::reserve(u32 count)
    {
        if (count <= m_capacity || !m_layout.ops.construct) { return; }
        u8* bytes =
            static_cast<u8*>(::operator new(static_cast<size_t>(count) * m_stride, std::align_val_t{m_layout.align}));
        for (u32 i = 0; i < m_count; i++)
        {
            void* from = at(i);
            void* to = bytes + static_cast<size_t>(i) * m_stride;
            if (m_layout.trivial) { std::memcpy(to, from, m_layout.size); }
            else
            {
                m_layout.ops.move(to, from);
                m_layout.ops.destroy(from);
            }
        }
        if (m_bytes) { ::operator delete(m_bytes, std::align_val_t{m_layout.align}); }
        m_bytes = bytes;
        m_capacity = count;
    }

    void* column_t::push()
    {
        if (m_count == m_capacity) { reserve(std::max<u32>(8, m_capacity * 2)); }
        void* slot = at(m_count);
        m_layout.ops.construct(slot);
        m_count++;
        return slot;
    }

    void* column_t::push(const void* from)
    {
        if (m_count == m_capacity) { reserve(std::max<u32>(8, m_capacity * 2)); }
        void* slot = at(m_count);
        copy_value(m_layout, slot, from);
        m_count++;
        return slot;
    }

    void column_t::pop()
    {
        if (m_count == 0) { return; }
        m_count--;
        m_layout.ops.destroy(at(m_count));
    }

    namespace
    {
        // a bound as S, saturated to its range
        template <typename S>
        S bound(f64 value)
        {
            using limits = std::numeric_limits<S>;
            if constexpr (std::is_floating_point_v<S>) { return static_cast<S>(value); }
            else
            {
                if (!(value > static_cast<f64>(limits::lowest()))) { return limits::lowest(); }
                if (!(value < static_cast<f64>(limits::max()))) { return limits::max(); }
                return static_cast<S>(value);
            }
        }

        // NaN -> lo
        template <typename S>
        bool clamp_lanes(const bounds_t& b, void* data, u32 count)
        {
            using limits = std::numeric_limits<S>;
            const S lo = b.has_min ? bound<S>(b.min) : limits::lowest();
            const S hi = b.has_max ? bound<S>(b.max) : limits::max();
            bool changed = false;
            for (u32 i = 0; i < count; ++i)
            {
                S v;
                std::memcpy(&v, static_cast<char*>(data) + i * sizeof(S), sizeof(S));
                const S c = !(v >= lo) ? lo : !(v <= hi) ? hi : v;
                if (c == v) { continue; }
                std::memcpy(static_cast<char*>(data) + i * sizeof(S), &c, sizeof(S));
                changed = true;
            }
            return changed;
        }

        template <typename S>
        std::string lanes_text(const void* data, u32 count)
        {
            std::string text = count > 1 ? "(" : "";
            for (u32 i = 0; i < count; ++i)
            {
                S v;
                std::memcpy(&v, static_cast<const char*>(data) + i * sizeof(S), sizeof(S));
                text += (i ? ", " : "") + fmt::format("{}", v);
            }
            return count > 1 ? text + ")" : text;
        }

        std::string value_text(kind_e kind, const void* data)
        {
            const pod_layout_t layout = layout_of(kind);
            switch (layout.scalar)
            {
            case scalar_e::NONE:
            case scalar_e::BOOL: return {};
            case scalar_e::I8: return lanes_text<i8>(data, layout.count);
            case scalar_e::U8: return lanes_text<u8>(data, layout.count);
            case scalar_e::I16: return lanes_text<i16>(data, layout.count);
            case scalar_e::U16: return lanes_text<u16>(data, layout.count);
            case scalar_e::I32: return lanes_text<i32>(data, layout.count);
            case scalar_e::U32: return lanes_text<u32>(data, layout.count);
            case scalar_e::I64: return lanes_text<i64>(data, layout.count);
            case scalar_e::U64: return lanes_text<u64>(data, layout.count);
            case scalar_e::F32: return lanes_text<f32>(data, layout.count);
            case scalar_e::F64: return lanes_text<f64>(data, layout.count);
            }
            return {};
        }

        bool clamp_struct(const type_t& type, void* object, std::string& path, std::vector<clamped_field_t>& out)
        {
            bool changed = false;
            for (const field_t& field : type.fields)
            {
                const kind_e kind = field.type->kind;
                const bounds_t b = bounds_of(field);
                const bool ranged = (b.has_min || b.has_max) && is_pod(kind);
                const bool nested = kind == kind_e::STRUCT;
                if (!ranged && !nested) { continue; }

                const size_t at = path.size();
                path += (at ? "." : "") + std::string(field.name);
                // an accessor's value goes through a copy
                value_t copy;
                void* data = static_cast<u8*>(object) + field.offset;
                if (field.accessor())
                {
                    copy = value_t(field.type);
                    field.get(object, copy.data());
                    data = copy.data();
                }
                bool field_changed = false;
                if (ranged)
                {
                    clamped_field_t& row = out.emplace_back();
                    row.path = path;
                    row.before = value_text(kind, data);
                    row.changed = clamp_value(field, kind, data);
                    row.after = row.changed ? value_text(kind, data) : row.before;
                    field_changed = row.changed;
                }
                else
                {
                    field_changed = clamp_struct(*field.type, data, path, out);
                }
                if (field_changed && field.accessor()) { field.set(object, copy.data()); }
                changed = changed || field_changed;
                path.resize(at);
            }
            return changed;
        }
    } // namespace

    bool clamp_value(const field_t& field, kind_e kind, void* data)
    {
        const bounds_t b = bounds_of(field);
        if (!b.has_min && !b.has_max) { return false; }
        const pod_layout_t layout = layout_of(kind);
        switch (layout.scalar)
        {
        case scalar_e::NONE:
        case scalar_e::BOOL: return false;
        case scalar_e::I8: return clamp_lanes<i8>(b, data, layout.count);
        case scalar_e::U8: return clamp_lanes<u8>(b, data, layout.count);
        case scalar_e::I16: return clamp_lanes<i16>(b, data, layout.count);
        case scalar_e::U16: return clamp_lanes<u16>(b, data, layout.count);
        case scalar_e::I32: return clamp_lanes<i32>(b, data, layout.count);
        case scalar_e::U32: return clamp_lanes<u32>(b, data, layout.count);
        case scalar_e::I64: return clamp_lanes<i64>(b, data, layout.count);
        case scalar_e::U64: return clamp_lanes<u64>(b, data, layout.count);
        case scalar_e::F32: return clamp_lanes<f32>(b, data, layout.count);
        case scalar_e::F64: return clamp_lanes<f64>(b, data, layout.count);
        }
        return false;
    }

    void clamp_fields(ref_t value, std::vector<clamped_field_t>& out)
    {
        if (!value || value.type->kind != kind_e::STRUCT) { return; }
        std::string path;
        clamp_struct(*value.type, value.data, path, out);
    }
} // namespace tau::reflection
