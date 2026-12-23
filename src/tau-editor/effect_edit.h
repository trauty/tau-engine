#pragma once

#include "tau-editor/node_canvas.h"
#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/nodes/graph.h"
#include "tau/nodes/library.h"
#include "tau/nodes/types.h"
#include "tau/particles/effect.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// the open particle effect as a graph: what is in it by id, what may be linked, what changes it (an undo step each).
// Its emitters, effects, exposed values and value nodes are the canvas's nodes, the steps an emitter's parts, its
// groups the canvas's, their ids too. The window is panels/particle_graph.cpp
namespace tau::editor::effect_edit
{
    using node_canvas::canvas_t;

    void init();
    void open(editor_context_t& ctx, const std::string& vfs);
    void close();
    // loaded or on its way
    bool is_open();
    // an invalid one until it has loaded
    asset_handle_t effect();
    // each frame, before the rest; false: nothing to show yet
    bool sync();
    // to read, or to edit in place between watch (each frame, before) and edited
    particle_effect_t& value();
    void watch(world_t& world);
    void edited(world_t& world, std::string_view label);

    enum class kind_e : u8
    {
        NONE,
        EMITTER,
        STEP,
        // a value node
        NODE,
        // an effect played along
        CHILD,
        // an exposed value
        INPUT,
        // a frame around some of the others
        GROUP,
    };
    struct found_t
    {
        kind_e kind = kind_e::NONE;
        // in the effect's list of the kind; STEP: its emitter
        u32 index = 0;
        // STEP: which of particles::detail::lists(), where in it
        u32 list = 0;
        u32 step = 0;
    };
    found_t find(u32 id);
    // of a step or a value node, null: of something else
    nodes::node_t* node_of(u32 id);
    std::string label_of(u32 id);
    // an emitter's, an effect's, an exposed value's or a group's
    std::string* name_of(u32 id);
    // what is wrong with it, a line each
    std::string wrong_of(u32 id);

    // where it is on the canvas
    vec2 place_of(u32 id);
    // an effect whose nodes were never placed is shown arranged, by the sizes the canvas found; it changes with the
    // first edit only
    bool needs_places();
    void show_arranged(canvas_t& canvas);
    void arrange(world_t& world, canvas_t& canvas);

    node_canvas::pin_t input_pin(u32 id, std::string_view name);
    node_canvas::pin_t output_pin(u32 id, std::string_view name);
    const nodes::link_t* link_to(u32 id, std::string_view input);
    node_canvas::link_t shown_link(const nodes::link_t& link);
    // of an output, ANY as wide as what is linked to its node; and what an ANY input of the node takes
    nodes::type_e type_of(u32 id, std::string_view output);
    nodes::type_e any_of(u32 id);

    // as the canvas asks
    bool fits(const node_canvas::link_t& link);
    std::string refuses(const node_canvas::link_t& link);
    bool takes(u32 step, const node_canvas::place_t& place);

    // off: taken off its input in the same step
    void link(world_t& world, const std::optional<node_canvas::link_t>& link,
              const std::optional<node_canvas::link_t>& off = {});
    // back to its default or the effect's own
    void reset_value(world_t& world, const node_canvas::pin_t& input);

    // those return the new one's id, 0: nothing happened. end: linked to it where one of its pins fits
    // by: a step of Start Others
    u32 add_emitter(world_t& world, vec2 at, const std::optional<node_canvas::pin_t>& by = {});
    u32 add_child(world_t& world, vec2 at);
    u32 add_input(world_t& world, nodes::input_e type, vec2 at);
    // an exposed value in place of an input's own, like it
    u32 expose(world_t& world, const node_canvas::pin_t& input, vec2 at);
    u32 add_node(world_t& world, const std::string& type, vec2 at, const std::optional<node_canvas::pin_t>& end = {});
    bool would_link(const nodes::def_t& def, const node_canvas::pin_t& end);
    // at the list's end
    u32 add_step(world_t& world, u32 emitter, u32 list, const std::string& type);

    // into: a group they join, 0: they stay in theirs
    void move(world_t& world, std::span<const u32> ids, vec2 by, u32 into = 0);
    void move_step(world_t& world, u32 step, const node_canvas::place_t& to);
    // an exposed value is still found by the names it had
    void rename(world_t& world, u32 id, const std::string& name);
    void fold(world_t& world, u32 id, bool folded);
    // links by their inputs
    void remove(world_t& world, std::span<const u32> ids, std::span<const node_canvas::pin_t> links);

    // those that may be in a group, out of the ones they are in; returns the new one, 0: none may
    u32 group(world_t& world, std::span<const u32> ids);
    // groups among them go, the others leave theirs
    void ungroup(world_t& world, std::span<const u32> ids);
    bool is_grouped(u32 id);

    void copy(std::span<const u32> ids);
    bool can_paste();
    // its left top corner there; steps go after the one of these, or to its emitter. Returns the new ones
    std::vector<u32> paste(world_t& world, vec2 at, std::span<const u32> selected);
    std::vector<u32> duplicate(world_t& world, std::span<const u32> ids);
} // namespace tau::editor::effect_edit
