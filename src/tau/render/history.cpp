#include "history.h"

#include "tau/hash.h"

#include <algorithm>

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
            const void* scene = nullptr;
            u32_t loads = 0;
            u64_t last_frame = 0;
            u32_t parity = 0;
            bool cut_requested = false;
        };

        std::vector<state_t> g_states;

        // a declared pair: when, and as what (a changed description starts it over)
        struct pair_state_t
        {
            u32_t base = 0;
            u32_t view_hash = 0;
            const char* name = nullptr;
            u64_t last_frame = 0;
            graph::image_desc_t desc;
            bool valid = false;
        };

        std::vector<pair_state_t> g_pairs;

        bool same_desc(const graph::image_desc_t& a, const graph::image_desc_t& b)
        {
            return a.format == b.format && a.width == b.width && a.height == b.height &&
                   a.extent_hash == b.extent_hash && a.scale == b.scale && a.depth == b.depth && a.mips == b.mips &&
                   a.layers == b.layers && a.cube == b.cube && a.sampled_alias == b.sampled_alias;
        }

        u32_t mix(u32_t a, u32_t b) { return a ^ (b + 0x9E3779B9u + (a << 6) + (a >> 2)); }

        // one key per (view, target, parity): the base name names the target, bit 0 is the parity, bit 1 keeps the
        // key from 0 (0: the name's hash)
        u32_t pair_base(u32_t view_hash, const char* current_name)
        { return (mix(view_hash, hash_string(current_name)) & ~3u) | 2u; }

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
        const bool other_scene = !first && (s->scene != in.scene || s->loads != in.loads);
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
        s->loads = in.loads;
        s->last_frame = frame_number;
        s->cut_requested = false;
        return h;
    }

    void cut(u32_t view_hash)
    {
        if (state_t* s = find(view_hash)) { s->cut_requested = true; }
    }

    pair_t persistent_pair(graph::graph_t& g, const history_t& h, const char* current_name, const char* previous_name,
                           const graph::image_desc_t& desc)
    {
        const u32_t base = pair_base(h.view_hash, current_name);
        pair_t out;
        out.current = graph::persistent_image(g, current_name, desc, base | h.parity);
        out.previous = graph::persistent_image(g, previous_name, desc, base | (h.parity ^ 1u));
        auto it = std::find_if(g_pairs.begin(), g_pairs.end(), [&](const pair_state_t& p) { return p.base == base; });
        if (it == g_pairs.end())
        {
            g_pairs.push_back({.base = base,
                               .view_hash = h.view_hash,
                               .name = current_name,
                               .last_frame = h.frame,
                               .desc = desc,
                               .valid = false});
            it = g_pairs.end() - 1;
        }
        else if (it->last_frame != h.frame)
        {
            it->valid = h.valid && it->last_frame + 1 == h.frame && same_desc(it->desc, desc);
            it->last_frame = h.frame;
            it->desc = desc;
        }
        out.valid = it->valid;
        return out;
    }

    void release_pair(graph::graph_t& g, const char* current_name)
    {
        const u32_t name_hash = hash_string(current_name);
        std::erase_if(g_pairs,
                      [&](const pair_state_t& p)
                      {
                          if (hash_string(p.name) != name_hash) { return false; }
                          for (u32_t parity = 0; parity < 2; parity++)
                          {
                              if (graph::persistent_alive(g, current_name, p.base | parity))
                              {
                                  graph::release_persistent(g, current_name, p.base | parity);
                              }
                          }
                          return true;
                      });
    }

    void collect(u64_t frame_number)
    {
        std::erase_if(g_states, [&](const state_t& s) { return s.last_frame + FORGET_FRAMES < frame_number; });
        std::erase_if(g_pairs, [&](const pair_state_t& p) { return p.last_frame + FORGET_FRAMES < frame_number; });
    }
} // namespace tau::renderer::history
