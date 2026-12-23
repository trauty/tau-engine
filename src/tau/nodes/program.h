#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/nodes/graph.h"
#include "tau/nodes/library.h"
#include "tau/nodes/types.h"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// the part of a graph that is the same for everything it is asked for in a frame: worked out on the CPU
namespace tau::nodes
{
    struct issue_t
    {
        // the node at fault
        u32 node = 0;
        std::string text;
    };
    void add_issue(std::vector<issue_t>& issues, u32 node, std::string text);

    // what an input gets, one of them by its type
    struct passed_t
    {
        vec4 number;
        asset_t<texture_t> texture;
        // null: without keys
        const curve_t* curve = nullptr;
        const gradient_t* gradient = nullptr;
    };
    passed_t passed(const value_t& value);
    passed_t passed(const input_t& input);

    // what the graph's owner knows of the moment
    struct moment_t
    {
        // since it started
        f64 seconds = 0.0;
        vec3 velocity;
        // another one each time it starts
        u32 seed = 0;
    };

    // a node's work
    struct call_t
    {
        static constexpr u32 MAX_INPUTS = 8;
        static constexpr u32 MAX_OUTPUTS = 4;

        const passed_t* in = nullptr;
        // of its ANY ones
        u32 width = 1;
        // its node's own
        u32 salt = 0;
        const moment_t* moment = nullptr;
        vec4* out = nullptr;
    };

    struct program_t
    {
        struct read_t
        {
            u32 from = 0;
            type_e is = type_e::FLOAT;
            type_e as = type_e::FLOAT;
        };
        struct op_t
        {
            evaluate_fn_t evaluate = nullptr;
            u32 width = 1;
            u32 salt = 0;
            u32 inputs = 0;
            std::array<read_t, call_t::MAX_INPUTS> in;
            // the first of its outputs
            u32 out = 0;
            u32 outputs = 0;
        };

        // the graph's inputs, then its nodes' own values and results
        std::vector<passed_t> registers;
        std::vector<op_t> ops;
        // bit per input of the graph it reads; whether it reads the moment
        u64 uses = 0;
        bool moment = false;

        // what registers point at
        std::vector<std::unique_ptr<const value_t>> held;
    };

    // out: the registers after it ran, inputs as many as the graph has
    void run(const program_t& program, std::span<const passed_t> inputs, const moment_t& moment,
             std::vector<passed_t>& out);

    // makes a program of the outputs asked for, of a graph with at most 64 inputs
    struct program_builder_t
    {
        const library_t& library;
        std::span<const input_t> inputs;
        std::span<const node_t> nodes;
        std::span<const link_t> links;
        program_t& program;
        std::vector<issue_t>& issues;

        struct made_t
        {
            u32 from = 0;
            type_e type = type_e::FLOAT;
        };

        program_builder_t(const library_t& library, std::span<const input_t> inputs, std::span<const node_t> nodes,
                          std::span<const link_t> links, program_t& program, std::vector<issue_t>& issues);

        const link_t* link_to(u32 node, std::string_view input) const;
        const input_t* input_of(u32 id) const;
        const node_t* node_of(u32 id) const;

        // false: something in it is another for each particle, or it is in a circle
        bool per_frame(u32 from);
        // of one that is per_frame; nullopt after an issue, reported at the node it is linked to
        std::optional<made_t> output(const link_t& link);
        // a register of an unlinked input's value
        u32 constant(const node_t& node, const pin_t& pin);

      private:
        std::unordered_map<u32, bool> m_per_frame;
        std::unordered_map<u32, std::vector<made_t>> m_made;

        const std::vector<made_t>* make(const node_t& node);
    };
} // namespace tau::nodes
