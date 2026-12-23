#pragma once

#include "tau/assets/shader.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/nodes/types.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

// the kinds of nodes: Slang functions the cooker found ([ParticleNode], tau_particle.slang), the maths, which the CPU
// knows too, and those only the CPU knows
namespace tau::nodes
{
    struct call_t;
    // a node on the CPU (program.h)
    using evaluate_fn_t = void (*)(const call_t&);

    // beside the class list (assets/class_list_format.h)
    inline constexpr std::string_view LIBRARY_FILE = "nodes.taunodes";
    // the maths' types: "math.add"
    inline constexpr std::string_view MATH_MODULE = "math";
    // what is the same for a whole frame: "frame.time"
    inline constexpr std::string_view FRAME_MODULE = "frame";
    // the output a function returns
    inline constexpr std::string_view RESULT = "result";

    // of a shader's parameter
    TAU_ENGINE_API type_e type_of(const shader_member_t& member);

    struct pin_t
    {
        type_e type = type_e::ANY;
        // its name, how it is edited
        shader_member_t member;
        // an input's while it has no value
        vec4 initial;
    };

    enum class arg_e : u8
    {
        INPUT,
        OUTPUT,
        // what the graph's owner hands over, by its type: a Particle
        CONTEXT,
        // another number for each node
        SALT,
    };

    struct arg_t
    {
        arg_e kind = arg_e::INPUT;
        // of the inputs or outputs
        u32 pin = 0;
        // CONTEXT: its type, whether the function changes it
        std::string type;
        bool written = false;
    };

    struct def_t
    {
        // its module and function, what a node_t names
        std::string type;
        // in the menus
        std::string group;
        std::string label;
        std::string tooltip;
        std::vector<pin_t> inputs;
        std::vector<pin_t> outputs;

        // a function: the module to import, how to call it, its parameters in order
        std::string module;
        std::string call;
        std::vector<arg_t> args;
        // outputs[0] is what it returns
        bool returns = false;

        // the maths: an expression per output, {0} its first input
        std::vector<std::string> code;
        // the maths and those only the CPU knows; whether it reads the moment
        evaluate_fn_t evaluate = nullptr;
        bool moment = false;

        bool is_math() const { return !code.empty(); }
        bool in_shaders() const { return is_math() || !module.empty(); }
        // changes what it is handed: it stands in a list of steps, the others are values
        bool is_step() const { return outputs.empty(); }
    };

    struct library_t
    {
        // by type
        std::vector<def_t> defs;
        // another one for each load
        u32 version = 0;

        TAU_ENGINE_API const def_t* find(std::string_view type) const;
    };

    // the functions of a cooked library
    TAU_ENGINE_API std::vector<u8> write_functions(std::span<const def_t> functions);
    TAU_ENGINE_API bool read_functions(std::span<const u8> bytes, std::vector<def_t>& out);
    // with the engine's own
    TAU_ENGINE_API library_t make_library(std::vector<def_t> functions);

    // the project's, else the engine's: after the cooked trees are mounted (render/classes.h), and when a cook changed
    // it
    TAU_ENGINE_API void load();
    // main thread
    TAU_ENGINE_API const library_t& library();
} // namespace tau::nodes
