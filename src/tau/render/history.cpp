#include "history.h"

#include "tau/hash.h"

#include <algorithm>
#include <string>

namespace tau::renderer::history
{
    namespace
    {
        // a jump no camera motion makes in one frame
        constexpr f32 CUT_DISTANCE = 2.0f;
        // cos 30 deg
        constexpr f32 CUT_COS = 0.866f;
        constexpr u64_t FORGET_FRAMES = 600;

        struct state_t
        {
            u32_t view_hash = 0;
            VkExtent2D extent{};
            vec3 position;
            vec3 forward;
            u64_t camera_key = 0;
            u64_t scene = 0;
            u64_t last_frame = 0;
            u32_t parity = 0;
            bool cut_requested = false;
        };

        std::vector<state_t> g_states;

        // a declared pair: when
        struct pair_state_t
        {
            u32_t base = 0;
            // a copy: a game library's literal goes with it
            std::string name;
            u64_t last_frame = 0;
            bool valid = false;
            // this frame's image until commit; its writers ran (else the next frame has no previous)
            graph::image_h current;
            bool written = true;
        };

        std::vector<pair_state_t> g_pairs;

        struct view_map_ref_t
        {
            void* map = nullptr;
            detail::prune_fn_t prune = nullptr;
        };

        // made by the first view map's construction: outlives every map
        std::vector<view_map_ref_t>& view_maps()
        {
            static std::vector<view_map_ref_t> maps;
            return maps;
        }

        u32_t mix(u32_t a, u32_t b) { return a ^ (b + 0x9E3779B9u + (a << 6) + (a >> 2)); }

        // one key per (view, target, parity): the base name names the target, bit 0 is the parity, bit 1 keeps the
        // key from 0 (0: the name's hash)
        u32_t pair_base(u32_t view_hash, const char* name) { return (mix(view_hash, hash_string(name)) & ~3u) | 2u; }

        state_t* find(u32_t view_hash)
        {
            for (state_t& s : g_states)
            {
                if (s.view_hash == view_hash) { return &s; }
            }
            return nullptr;
        }
    } // namespace

    history_t begin(const view_input_t& in, u64_t frame_number)
    {
        state_t* s = find(in.view_hash);
        const bool first = s == nullptr;
        if (first)
        {
            s = &g_states.emplace_back();
            s->view_hash = in.view_hash;
        }

        history_t h;
        h.view_hash = in.view_hash;
        h.frame = frame_number;
        // a jump, a turn or another camera
        const bool jumped =
            !first && (length(in.position - s->position) > CUT_DISTANCE || in.camera_key != s->camera_key);
        const bool moved = jumped || (!first && dot(in.forward, s->forward) < CUT_COS);
        const bool other_scene = !first && s->scene != in.scene;
        h.cut = !first && (s->cut_requested || moved);
        h.valid = !first && !h.cut && s->last_frame + 1 == frame_number && s->extent.width == in.extent.width &&
                  s->extent.height == in.extent.height && !other_scene;
        h.restart = first || s->cut_requested || jumped || other_scene;
        // the same frame twice (a second view pass) keeps its parity
        if (first || s->last_frame != frame_number) { s->parity ^= 1u; }
        h.parity = s->parity;

        s->extent = in.extent;
        s->position = in.position;
        s->forward = in.forward;
        s->camera_key = in.camera_key;
        s->scene = in.scene;
        s->last_frame = frame_number;
        s->cut_requested = false;
        return h;
    }

    void cut(u32_t view_hash)
    {
        if (state_t* s = find(view_hash)) { s->cut_requested = true; }
    }

    void cut_all()
    {
        for (state_t& s : g_states) { s.cut_requested = true; }
    }

    pair_t persistent_pair(graph::graph_t& g, const history_t& h, const char* name, const graph::image_desc_t& desc)
    {
        const u32_t base = pair_base(h.view_hash, name);
        pair_t out;
        out.current = graph::persistent_image(g, name, desc, base | h.parity);
        out.previous = graph::persistent_image(g, name, desc, base | (h.parity ^ 1u));
        auto it = std::find_if(g_pairs.begin(), g_pairs.end(), [&](const pair_state_t& p) { return p.base == base; });
        if (it == g_pairs.end())
        {
            g_pairs.push_back({.base = base, .name = name, .last_frame = h.frame, .valid = false});
            it = g_pairs.end() - 1;
        }
        else if (it->last_frame != h.frame)
        {
            it->valid = h.valid && it->last_frame + 1 == h.frame && it->written;
            it->last_frame = h.frame;
        }
        it->current = out.current;
        // last frame's image kept (not a changed desc, not freed)
        out.valid = it->valid && !graph::restarted(g, out.previous);
        return out;
    }

    void end_frame(graph::graph_t& g, u64_t frame_number)
    {
        std::erase_if(g_pairs,
                      [&](const pair_state_t& p)
                      {
                          if (p.last_frame == frame_number) { return false; }
                          for (u32_t parity = 0; parity < 2; parity++)
                          {
                              if (graph::persistent_alive(g, p.name.c_str(), p.base | parity))
                              {
                                  graph::release_persistent(g, p.name.c_str(), p.base | parity);
                              }
                          }
                          return true;
                      });
    }

    void commit(const graph::graph_t& g)
    {
        for (pair_state_t& p : g_pairs)
        {
            if (!p.current.valid()) { continue; }
            p.written = !graph::failed(g, p.current);
            p.current = {};
        }
    }

    void collect(u64_t frame_number)
    {
        std::erase_if(g_states, [&](const state_t& s) { return s.last_frame + FORGET_FRAMES < frame_number; });
        for (const view_map_ref_t& m : view_maps()) { m.prune(m.map); }
    }

    bool known(u32_t view_hash) { return find(view_hash) != nullptr; }

    namespace detail
    {
        void add_view_map(void* map, prune_fn_t prune) { view_maps().push_back({map, prune}); }

        void remove_view_map(void* map)
        {
            std::erase_if(view_maps(), [map](const view_map_ref_t& m) { return m.map == map; });
        }
    } // namespace detail
} // namespace tau::renderer::history
