#include "tau/ui/layout.h"

#include <algorithm>

namespace tau::ui::detail
{
    namespace
    {
        // widths first, down to the last element, then heights: a text's height comes from its width
        struct axis_t
        {
            std::span<layout_item_t> items;
            i32 a = 0;

            bool along(const layout_item_t& it) const { return it.stack == (a == 0 ? stack_e::ROW : stack_e::COLUMN); }

            f32 clamped(const layout_item_t& it, f32 size) const
            {
                if (it.most[a] > 0.0f) { size = std::min(size, it.most[a]); }
                return std::max(size, it.least[a]);
            }

            template <typename F>
            void each_child(u32 index, F&& fn) const
            {
                for (u32 c = index + 1; c < items[index].end; c = items[c].end)
                {
                    if (!items[c].hidden) { fn(items[c]); }
                }
            }

            void fit(u32 index, height_fn height, void* user) const
            {
                layout_item_t& it = items[index];
                if (it.size[a].unit == unit_e::PIXELS)
                {
                    it.fit[a] = clamped(it, it.size[a].value);
                    return;
                }
                const f32 pad = it.pad_low[a] + it.pad_high[a];
                f32 content = it.content[a];
                if (a == 1 && it.wraps) { content = height(user, index, it.extent.x - it.pad_low.x - it.pad_high.x); }

                f32 sum = 0.0f;
                f32 largest = 0.0f;
                each_child(index,
                           [&](const layout_item_t& child)
                           {
                               sum += child.fit[a] + it.gap;
                               largest = std::max(largest, child.fit[a]);
                           });
                const f32 inside = along(it) ? std::max(sum - it.gap, 0.0f) : largest;
                it.fit[a] = clamped(it, std::max(content, inside) + pad);
            }

            // across the stack, in an overlay, the root
            f32 size_in(const layout_item_t& it, f32 room, bool stretch) const
            {
                const length_t& size = it.size[a];
                switch (size.unit)
                {
                case unit_e::PERCENT: return clamped(it, room * size.value * 0.01f);
                case unit_e::GROW: return clamped(it, room);
                case unit_e::AUTO:
                    if (stretch) { return clamped(it, room); }
                    // too wide a text wraps, too much height sticks out
                    return a == 0 ? clamped(it, std::min(it.fit[a], room)) : it.fit[a];
                default: return it.fit[a];
                }
            }

            // room: inside, less the gaps
            void share(u32 index, f32 inside, f32 room) const
            {
                f32 taken = 0.0f;
                f32 shares = 0.0f;
                f32 yielding = 0.0f;
                each_child(index,
                           [&](layout_item_t& child)
                           {
                               const length_t& size = child.size[a];
                               if (size.unit == unit_e::GROW)
                               {
                                   child.extent[a] = -1.0f;
                                   shares += std::max(size.value, 0.0f);
                                   return;
                               }
                               child.extent[a] = size.unit == unit_e::PERCENT
                                                     ? clamped(child, inside * size.value * 0.01f)
                                                     : child.fit[a];
                               taken += child.extent[a];
                               if (size.unit == unit_e::AUTO) { yielding += child.extent[a]; }
                           });

                // too narrow a row: its AUTO widths give way, their texts wrap
                if (a == 0 && taken > room && yielding > 0.0f && !items[index].scrolls)
                {
                    const f32 keep = std::max(1.0f - (taken - room) / yielding, 0.0f);
                    each_child(index,
                               [&](layout_item_t& child)
                               {
                                   if (child.size[a].unit != unit_e::AUTO) { return; }
                                   const f32 before = child.extent[a];
                                   child.extent[a] = std::max(before * keep, child.least[a]);
                                   taken += child.extent[a] - before;
                               });
                }

                // one held at a limit leaves more or less to the others: again without it
                bool again = shares > 0.0f;
                while (again)
                {
                    again = false;
                    const f32 each = std::max(room - taken, 0.0f) / shares;
                    each_child(index,
                               [&](layout_item_t& child)
                               {
                                   if (child.extent[a] >= 0.0f || again) { return; }
                                   const f32 share = std::max(child.size[a].value, 0.0f);
                                   const f32 size = clamped(child, each * share);
                                   if (size == each * share) { return; }
                                   child.extent[a] = size;
                                   taken += size;
                                   shares -= share;
                                   again = shares > 0.0f;
                               });
                    if (again) { continue; }
                    each_child(index,
                               [&](layout_item_t& child)
                               {
                                   if (child.extent[a] >= 0.0f) { return; }
                                   child.extent[a] = std::max(each * std::max(child.size[a].value, 0.0f), 0.0f);
                               });
                }
                // shares of 0 only
                each_child(index, [&](layout_item_t& child)
                           { child.extent[a] = std::max(child.extent[a], clamped(child, 0.0f)); });
            }

            void place(u32 index) const
            {
                const layout_item_t& it = items[index];
                if (it.end == index + 1) { return; }
                const f32 start = it.at[a] + it.pad_low[a];
                const f32 room = std::max(it.extent[a] - it.pad_low[a] - it.pad_high[a], 0.0f);

                if (it.stack == stack_e::OVERLAY)
                {
                    each_child(index,
                               [&](layout_item_t& child)
                               {
                                   child.extent[a] = size_in(child, room, false);
                                   child.at[a] = start + (room - child.extent[a]) * child.anchor[a] + child.offset[a];
                               });
                    return;
                }
                if (!along(it))
                {
                    const f32 part = it.align == align_e::CENTER ? 0.5f : it.align == align_e::END ? 1.0f : 0.0f;
                    each_child(index,
                               [&](layout_item_t& child)
                               {
                                   child.extent[a] = size_in(child, room, it.align == align_e::STRETCH);
                                   child.at[a] = start + (room - child.extent[a]) * part;
                               });
                    return;
                }

                u32 count = 0;
                each_child(index, [&](layout_item_t&) { count++; });
                if (count == 0) { return; }
                const f32 gaps = it.gap * static_cast<f32>(count - 1);
                share(index, room, std::max(room - gaps, 0.0f));
                f32 used = gaps;
                each_child(index, [&](const layout_item_t& child) { used += child.extent[a]; });

                items[index].length = used;
                const f32 left = it.scrolls ? std::max(room - used, 0.0f) : room - used;
                f32 pen = start;
                f32 gap = it.gap;
                switch (it.justify)
                {
                case justify_e::CENTER: pen += left * 0.5f; break;
                case justify_e::END: pen += left; break;
                case justify_e::SPREAD:
                    if (count > 1 && left > 0.0f) { gap += left / static_cast<f32>(count - 1); }
                    break;
                default: break;
                }
                each_child(index,
                           [&](layout_item_t& child)
                           {
                               child.at[a] = pen;
                               pen += child.extent[a] + gap;
                           });
            }
        };
    } // namespace

    void layout(std::span<layout_item_t> items, u32 first, vec2 extent, height_fn height, void* user)
    {
        if (first >= items.size()) { return; }
        const u32 end = items[first].end;
        for (u32 i = first; i < end; i++)
        {
            if (!items[i].hidden) { continue; }
            // skipped as a whole: nothing below it is looked at
            for (u32 below = i + 1; below < items[i].end; below++) { items[below].hidden = true; }
            i = items[i].end - 1;
        }
        for (i32 a = 0; a < 2; a++)
        {
            const axis_t axis{items, a};
            for (u32 i = end; i-- > first;)
            {
                if (!items[i].hidden) { axis.fit(i, height, user); }
            }
            layout_item_t& root = items[first];
            root.extent[a] = axis.size_in(root, extent[a], false);
            root.at[a] = (extent[a] - root.extent[a]) * root.anchor[a] + root.offset[a];
            for (u32 i = first; i < end; i++)
            {
                if (!items[i].hidden) { axis.place(i); }
            }
        }
    }
} // namespace tau::ui::detail
