#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/rhi/graph.h"

#include <deque>
#include <vector>

// what a view's last frame left: whether its persistent targets still describe the same view, and the parity of the
// pair a target is written to this frame (the other holds last frame's)
namespace tau::renderer::history
{
    struct history_t
    {
        u32 view_hash = 0;
        // the frame this history was begun for
        u64 frame = 0;
        // last frame's targets may be read
        bool valid = false;
        // a camera cut this frame (explicit or detected); valid is false then
        bool cut = false;
        u32 parity = 0;
        // the view starts over: its first frame, another scene or a load, an explicit cut, another camera, a jump (not
        // a turn or a resize); for state that outlives screen histories (exposure)
        bool restart = false;
        // last frame's camera was carried into this frame's world by carry (a teleport through a view link,
        // frame::rebase_view): screen histories continue through it, last frame's images carried along (regions.h,
        // rebase.h)
        bool rebased = false;
        mat4 carry;
        // rebased past the cut distance: state anchored at the camera's world position (the GI cascades, the
        // directional light's fit, the cull's LOD history) starts over as at a cut
        bool relocated = false;
    };

    struct view_input_t
    {
        u32 view_hash = 0;
        VkExtent2D extent{};
        vec3 position;
        // the view's forward direction
        vec3 forward;
        // what the view looks through: a scene camera entity + 1, 0 for a submitted view
        u64 camera_key = 0;
        // the scene the view shows (render_scene_t::generation), 0 for none
        u64 scene = 0;
        // last frame's camera carried by it into this frame's world (rigid), null: not rebased
        const mat4* carry = nullptr;
    };

    // once per view and frame, before any pass reads its history
    history_t begin(const view_input_t& in, u64 frame_number);

    // the view's next frame starts over
    TAU_ENGINE_API void cut(u32 view_hash);
    // every known view's (measure::start)
    void cut_all();

    // a target pair: this frame's (parity) and last frame's, persistent per view
    struct pair_t
    {
        graph::image_h current;
        graph::image_h previous;
        // previous holds last frame's: the view's history is valid, the pair was declared and written last frame and
        // its image kept
        bool valid = false;
    };
    // the name labels both images and must outlive the graph's frame (a string literal); declared again in the same
    // frame: the same pair. A frame that does not declare it frees it (end_frame). Game render features too
    TAU_ENGINE_API pair_t persistent_pair(graph::graph_t& g, const history_t& h, const char* name,
                                          const graph::image_desc_t& desc);
    // once per frame, after every pass is declared: the pairs not declared this frame are freed (a feature turned
    // off, another mode, a view not rendered); a later declaration starts empty
    void end_frame(graph::graph_t& g, u64 frame_number);
    // after execute (also when the view graph did not run): a pair whose writer failed has no previous next frame
    void commit(const graph::graph_t& g);

    // views that were never rendered lately are forgotten after this many frames; view_map_t entries of views it does
    // not know are dropped
    void collect(u64 frame_number);
    // a view begun and not forgotten
    TAU_ENGINE_API bool known(u32 view_hash);

    namespace detail
    {
        using prune_fn_t = void (*)(void* map);
        TAU_ENGINE_API void add_view_map(void* map, prune_fn_t prune);
        TAU_ENGINE_API void remove_view_map(void* map);
    } // namespace detail

    // a module's per-view state (a game library's too): an entry per view hash, made on first use, dropped at the
    // frame's end once history does not know the view (collect). References stay valid until then (other views' entries
    // added meanwhile)
    template <typename T>
    struct view_map_t
    {
        view_map_t() { detail::add_view_map(this, &prune); }
        ~view_map_t() { detail::remove_view_map(this); }
        view_map_t(const view_map_t&) = delete;
        view_map_t& operator=(const view_map_t&) = delete;

        T& get(u32 view_hash)
        {
            if (T* t = find(view_hash)) { return *t; }
            keys.push_back(view_hash);
            return values.emplace_back();
        }

        T* find(u32 view_hash)
        {
            for (size_t i = 0; i < keys.size(); i++)
            {
                if (keys[i] == view_hash) { return &values[i]; }
            }
            return nullptr;
        }

        template <typename F>
        void for_each(F&& f)
        {
            for (T& t : values) { f(t); }
        }

        void clear()
        {
            keys.clear();
            values.clear();
        }

      private:
        static void prune(void* map)
        {
            view_map_t& m = *static_cast<view_map_t*>(map);
            for (size_t i = m.keys.size(); i-- > 0;)
            {
                if (known(m.keys[i])) { continue; }
                m.keys.erase(m.keys.begin() + static_cast<std::ptrdiff_t>(i));
                m.values.erase(m.values.begin() + static_cast<std::ptrdiff_t>(i));
            }
        }

        // scanned by view hash, values at the same index (a deque keeps them in place as views are added)
        std::vector<u32> keys;
        std::deque<T> values;
    };
} // namespace tau::renderer::history
