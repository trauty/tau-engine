#include "tau/nodes/library.h"

#include "tau/assets/class_list_format.h"
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/nodes/maths.h"
#include "tau/vfs.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <utility>

namespace tau::nodes
{
    namespace
    {
        constexpr u32 MAGIC = 0x444f4e54; // "TNOD"
        constexpr u32 VERSION = 2;

        library_t g_library;

        void write_pins(byte_writer_t& out, const std::vector<pin_t>& pins)
        {
            out.write(static_cast<u32>(pins.size()));
            for (const pin_t& p : pins)
            {
                out.write(p.type);
                out.str(p.member.name);
                out.write(p.member.type);
                out.write(p.member.edit);
                out.write(p.member.range_min);
                out.write(p.member.range_max);
                out.str(p.member.enum_names);
                out.str(p.member.tooltip);
                out.write(p.initial);
            }
        }

        bool read_pins(byte_reader_t& in, std::vector<pin_t>& pins)
        {
            u32 count = 0;
            if (!in.read(count) || !in.fits(count, 45)) { return false; }
            pins.resize(count);
            for (pin_t& p : pins)
            {
                in.read(p.type);
                in.str(p.member.name);
                in.read(p.member.type);
                in.read(p.member.edit);
                in.read(p.member.range_min);
                in.read(p.member.range_max);
                in.str(p.member.enum_names);
                in.str(p.member.tooltip);
                in.read(p.initial);
            }
            return in.ok;
        }
    } // namespace

    type_e type_of(const shader_member_t& member)
    {
        if (member.edit == shader_member_edit_e::TEXTURE) { return type_e::TEXTURE; }
        switch (member.type)
        {
        case shader_member_type_e::FLOAT: return type_e::FLOAT;
        case shader_member_type_e::FLOAT2: return type_e::FLOAT2;
        case shader_member_type_e::FLOAT3: return type_e::FLOAT3;
        case shader_member_type_e::FLOAT4: return type_e::FLOAT4;
        case shader_member_type_e::INT: return type_e::INT;
        case shader_member_type_e::UINT: return type_e::UINT;
        case shader_member_type_e::BOOL: return type_e::BOOL;
        default: return type_e::ANY;
        }
    }

    const def_t* library_t::find(std::string_view type) const
    {
        const auto it = std::ranges::lower_bound(defs, type, {}, &def_t::type);
        return it != defs.end() && it->type == type ? &*it : nullptr;
    }

    std::vector<u8> write_functions(std::span<const def_t> functions)
    {
        byte_writer_t out;
        out.write(MAGIC);
        out.write(VERSION);
        out.write(static_cast<u32>(functions.size()));
        for (const def_t& d : functions)
        {
            for (const std::string* text : {&d.type, &d.group, &d.label, &d.tooltip, &d.module, &d.call})
            {
                out.str(*text);
            }
            write_pins(out, d.inputs);
            write_pins(out, d.outputs);
            out.write(static_cast<u32>(d.args.size()));
            for (const arg_t& a : d.args)
            {
                out.write(a.kind);
                out.write(a.pin);
                out.str(a.type);
                out.write(static_cast<u8>(a.written));
            }
            out.write(static_cast<u8>(d.returns));
        }
        return std::move(out.data);
    }

    bool read_functions(std::span<const u8> bytes, std::vector<def_t>& out)
    {
        out.clear();
        byte_reader_t in{bytes};
        u32 magic = 0;
        u32 version = 0;
        u32 count = 0;
        if (!in.read(magic) || magic != MAGIC || !in.read(version) || version != VERSION || !in.read(count) ||
            !in.fits(count, 37))
        {
            return false;
        }
        out.resize(count);
        for (def_t& d : out)
        {
            for (std::string* text : {&d.type, &d.group, &d.label, &d.tooltip, &d.module, &d.call}) { in.str(*text); }
            u32 args = 0;
            if (!read_pins(in, d.inputs) || !read_pins(in, d.outputs) || !in.read(args) || !in.fits(args, 10))
            {
                out.clear();
                return false;
            }
            d.args.resize(args);
            for (arg_t& a : d.args)
            {
                in.read(a.kind);
                in.read(a.pin);
                in.str(a.type);
                a.written = in.read<u8>() != 0;
                const size_t pins = a.kind == arg_e::OUTPUT ? d.outputs.size() : d.inputs.size();
                if ((a.kind == arg_e::INPUT || a.kind == arg_e::OUTPUT) && a.pin >= pins) { in.fail(); }
            }
            d.returns = in.read<u8>() != 0;
        }
        if (!in.ok) { out.clear(); }
        return in.ok;
    }

    library_t make_library(std::vector<def_t> functions)
    {
        static u32 version = 0;
        library_t out;
        out.defs = std::move(functions);
        std::ranges::move(detail::maths(), std::back_inserter(out.defs));
        std::ranges::move(detail::frame_nodes(), std::back_inserter(out.defs));
        std::ranges::sort(out.defs, {}, &def_t::type);
        out.version = ++version;
        return out;
    }

    void load()
    {
        std::vector<def_t> functions;
        for (const std::string_view ns : {vfs::GAME_NS, vfs::ENGINE_NS})
        {
            const std::string file = vfs::asset_path(ns, std::string(CLASS_LIST_DIR) + "/" + std::string(LIBRARY_FILE));
            if (!vfs::exists(file)) { continue; }
            if (!read_functions(vfs::read_bytes(file).value_or(std::vector<u8>{}), functions))
            {
                TAU_LOG_ERROR("NODES", "{} is no node library of this engine version, recook", file);
            }
            break;
        }
        g_library = make_library(std::move(functions));
    }

    const library_t& library() { return g_library; }
} // namespace tau::nodes
