#include "tau/particles/particles.h"

#include "tau/assets/data.h"
#include "tau/components/particles.h"
#include "tau/hash.h"
#include "tau/log.h"
#include "tau/nodes/program.h"
#include "tau/particles/particles_internal.h"
#include "tau/particles/pixels.h"
#include "tau/particles/programs.h"
#include "tau/profiling.h"
#include "tau/render/particles.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/transform.h"
#include "tau/world.h"
#include "tau/world_internal.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace tau::particles
{
    using namespace detail;

    namespace
    {
        constexpr u32 BLOCK = TAU_PARTICLE_BLOCK;
        constexpr u32 FIRST_PAGE_BLOCKS = 4096 / BLOCK;
        // what one view can sort
        constexpr u32 MAX_BLOCKS = TAU_SORT_MAX / BLOCK;
        constexpr u32 PAGE_UNUSED_UPDATES = 600;
        // the GPU adds up its own ages
        constexpr f64 DEATH_SLACK = 0.05;
        constexpr f32 MIN_LIFETIME = 1e-3f;
        // of a world's room for one emitter that others start: how many that takes is a guess
        constexpr u32 MAX_STARTED_BLOCKS = MAX_BLOCKS / 4;

        // which play an entity's particle_source_t is, beside the component
        struct play_ref_t
        { u32 index = 0; };

        u32 blocks_for(f64 particles)
        {
            const f64 most = static_cast<f64>(MAX_BLOCKS) * BLOCK;
            return (static_cast<u32>(std::clamp(particles, 1.0, most)) + BLOCK - 1) / BLOCK;
        }

        u32 total_blocks(const state_t& s)
        {
            u32 total = 0;
            for (const page_t& p : s.pages) { total += p.blocks; }
            return total;
        }

        bool take(page_t& page, u32 blocks, u32& first)
        {
            for (size_t i = 0; i < page.free.size(); i++)
            {
                range_t& r = page.free[i];
                if (r.count < blocks) { continue; }
                first = r.first;
                r.first += blocks;
                r.count -= blocks;
                if (r.count == 0) { page.free.erase(page.free.begin() + static_cast<std::ptrdiff_t>(i)); }
                return true;
            }
            return false;
        }

        void give_back(page_t& page, range_t range)
        {
            const auto next = std::ranges::lower_bound(page.free, range.first, {}, &range_t::first);
            const auto at = page.free.insert(next, range);
            if (at + 1 != page.free.end() && at->first + at->count == (at + 1)->first)
            {
                at->count += (at + 1)->count;
                page.free.erase(at + 1);
            }
            if (at != page.free.begin() && (at - 1)->first + (at - 1)->count == at->first)
            {
                (at - 1)->count += at->count;
                page.free.erase(at);
            }
        }

        // a page with room for that many blocks, a new one when none has; false: at the limit, or out of memory
        bool allocate(state_t& s, u32 blocks, u32& page, u32& first)
        {
            for (u32 i = 0; i < s.pages.size(); i++)
            {
                if (s.pages[i].blocks != 0 && take(s.pages[i], blocks, first))
                {
                    page = i;
                    return true;
                }
            }
            const u32 total = total_blocks(s);
            const u32 left = MAX_BLOCKS - std::min(total, MAX_BLOCKS);
            page_t added;
            added.blocks = std::min(std::max({blocks, total, FIRST_PAGE_BLOCKS}), left);
            if (added.blocks < blocks || !renderer::particles::create_page(added)) { return false; }
            added.free.push_back({0, added.blocks});
            take(added, blocks, first);
            // a dropped page's place
            const auto hole = std::ranges::find(s.pages, 0u, &page_t::blocks);
            page = static_cast<u32>(hole - s.pages.begin());
            if (hole != s.pages.end()) { *hole = std::move(added); }
            else
            {
                s.pages.push_back(std::move(added));
            }
            return true;
        }

        u32 open_ring(state_t& s, const particle_emitter_t& e, u32 program, bool local, u32 blocks)
        {
            u32 page = 0;
            u32 first = 0;
            if (!allocate(s, blocks, page, first))
            {
                if (!s.full_reported)
                {
                    TAU_LOG_WARN("PARTICLES", "No room for {} more particles (at most {} in a world): none are born",
                                 blocks * BLOCK, MAX_BLOCKS * BLOCK);
                }
                s.full_reported = true;
                return NONE;
            }
            const auto hole = std::ranges::find(s.rings, false, &ring_t::used);
            const u32 index = static_cast<u32>(hole - s.rings.begin());
            ring_t& r = hole != s.rings.end() ? *hole : s.rings.emplace_back();
            r = {};
            r.used = true;
            r.program = program;
            r.local = local;
            r.light = e.light;
            r.full_resolution = e.full_resolution;
            r.page = page;
            r.first = first * BLOCK;
            r.capacity = blocks * BLOCK;
            r.seed = s.next_seed++;
            return index;
        }

        u32 open_block(state_t& s)
        {
            const auto hole = std::ranges::find(s.blocks, false, &own_block_t::used);
            const u32 index = static_cast<u32>(hole - s.blocks.begin());
            own_block_t& b = hole != s.blocks.end() ? *hole : s.blocks.emplace_back();
            b.used = true;
            b.written = true;
            b.rings = 0;
            return index;
        }

        // gone once no ring reads it either
        void leave_block(state_t& s, u32& block)
        {
            if (block == NONE) { return; }
            own_block_t& b = s.blocks[block];
            b.written = false;
            b.used = b.rings != 0;
            block = NONE;
        }

        void read_block(state_t& s, ring_t& r, u32 block)
        {
            if (r.block == block) { return; }
            if (r.block != NONE)
            {
                own_block_t& before = s.blocks[r.block];
                before.rings--;
                before.used = before.written || before.rings != 0;
            }
            r.block = block;
            if (block != NONE) { s.blocks[block].rings++; }
        }

        void close(state_t& s, u32& ring)
        {
            if (ring != NONE) { s.rings[ring].closed = true; }
            ring = NONE;
        }

        void add_expiry(ring_t& r, f64 at, f32 lifetime)
        {
            const u32 size = static_cast<u32>(r.expiries.size());
            if (r.expiry_count > 0)
            {
                expiry_t& last = r.expiries[(r.expiry_first + r.expiry_count - 1) % size];
                at = std::max(at, last.at);
                // close enough to the last one's, or no room: one entry
                if (at - last.at < static_cast<f64>(lifetime) / (size - 2) && r.expiry_count > 1)
                {
                    const expiry_t& before = r.expiries[(r.expiry_first + r.expiry_count - 2) % size];
                    if (at - before.at < static_cast<f64>(lifetime) / (size - 2) || r.expiry_count == size)
                    {
                        last = {at, r.head};
                        return;
                    }
                }
                if (r.expiry_count == size)
                {
                    last = {at, r.head};
                    return;
                }
            }
            r.expiries[(r.expiry_first + r.expiry_count) % size] = {at, r.head};
            r.expiry_count++;
        }

        // count particles from `at` on, step apart; blocks: the ring's size when it has to be made. A ring that is too
        // small plays out beside a larger one
        void bear(state_t& s, u32& ring, const particle_emitter_t& e, const settings_t& settings, u32 program,
                  bool local, u32 blocks, const placed_t& from, u32 count, f64 at, f64 step)
        {
            if (count == 0) { return; }
            const f32 lifetime = std::max(settings.lifetime, MIN_LIFETIME);
            if (ring != NONE)
            {
                const ring_t& r = s.rings[ring];
                if (r.program != program || r.local != local || r.started) { close(s, ring); }
            }
            if (ring != NONE)
            {
                const ring_t& r = s.rings[ring];
                if (count > r.capacity - (r.head - r.tail))
                {
                    u32 larger =
                        open_ring(s, e, program, local, std::max(blocks, blocks_for(std::max(2 * r.capacity, count))));
                    if (larger != NONE)
                    {
                        close(s, ring);
                        ring = larger;
                    }
                }
            }
            else
            {
                ring = open_ring(s, e, program, local, std::max(blocks, blocks_for(count)));
            }
            if (ring == NONE) { return; }

            ring_t& r = s.rings[ring];
            r.light = e.light;
            r.full_resolution = e.full_resolution;
            if (local) { r.to_world = from.to_world; }
            count = std::min<u32>(count, r.capacity - static_cast<u32>(r.head - r.tail));
            if (count == 0) { return; }
            s.births.push_back({
                .ring = ring,
                .first = r.head,
                .count = count,
                .at = at,
                .step = step,
                .to_space = local ? mat4{} : from.to_world,
                .velocity = local ? vec3{} : from.velocity,
                .start = local && from.start != vec3{} ? transform_dir(inverse(from.to_world), from.start) : from.start,
                .scale = from.scale,
                .lifetime = lifetime,
                .lifetime_random = std::clamp(settings.lifetime_random, 0.0f, 1.0f),
            });
            r.head += count;
            add_expiry(r, at + step * (count - 1) + lifetime + DEATH_SLACK, lifetime);
        }

        u32 scaled(u32 burst, f32 amount)
        { return static_cast<u32>(std::lround(static_cast<f64>(burst) * std::clamp(amount, 0.0f, 1e6f))); }

        // a burst's count as a graph gives it
        u32 whole(f32 count) { return static_cast<u32>(std::lround(std::clamp(count, 0.0f, 1e7f))); }

        // the most alive at once
        u32 blocks_of(const settings_t& e, f32 amount)
        {
            const f64 lifetime = std::max(e.lifetime, MIN_LIFETIME) + DEATH_SLACK;
            f64 alive = std::max(e.rate * amount, 0.0f) * (lifetime * 1.1 + world_t::MAX_FRAME_DT);
            const f64 bursts = e.interval > 0.0f ? std::floor(lifetime / e.interval) + 2.0 : 1.0;
            alive += scaled(whole(e.burst), amount) * bursts;
            return blocks_for(alive + 1.0);
        }

        // the emitter's births over the next dt of its time; false: it has no more to come
        bool run_emitter(state_t& s, const play_t& play, play_t::emitter_t& own, const particle_emitter_t& emitter,
                         const settings_t& e, u32& ring, bool local, const placed_t& from, f64 dt)
        {
            const bool placed = play.entity != ecs::NULL_ENTITY;
            const bool forever = e.duration <= 0.0f;
            const f64 start = from.delay + std::max(e.delay, 0.0f);
            const f64 end = start + std::max(e.duration, 0.0f);
            const f64 before = own.time;
            const f64 now = before + dt;
            own.time = now;
            if (now < start) { return true; }
            own.begun = true;
            const f64 until = forever ? now : std::min(now, end);

            const u32 blocks = blocks_of(e, from.amount);
            const u32 burst = whole(e.burst);
            if (burst > 0)
            {
                u32 due = 1;
                if (e.interval > 0.0f && (placed || !forever))
                {
                    due += static_cast<u32>(std::min((until - start) / static_cast<f64>(e.interval), 1e9));
                }
                // after a long frame the last few
                own.bursts = std::max(own.bursts, due - std::min(due, 16u));
                for (; own.bursts < due; own.bursts++)
                {
                    const f64 at = start + own.bursts * static_cast<f64>(std::max(e.interval, 0.0f));
                    bear(s, ring, emitter, e, own.program, local, blocks, from, scaled(burst, from.amount),
                         s.time - std::max(now - at, 0.0), 0.0);
                }
            }
            // without a source to stop it: for a duration only
            const bool rated = e.rate > 0.0f && (placed || !forever);
            const f64 rate = static_cast<f64>(e.rate) * std::max(from.amount, 0.0f);
            if (rated && rate > 0.0)
            {
                const f64 active = until - std::max(before, start);
                if (active >= 0.0 && (forever || before < end))
                {
                    const f64 owed = own.owed + rate * active;
                    const u32 count = static_cast<u32>(std::min(std::floor(owed), 1e7));
                    own.owed = static_cast<f32>(owed - std::floor(owed));
                    const f64 step = 1.0 / rate;
                    const f64 last = s.time - (now - until) - own.owed * step;
                    bear(s, ring, emitter, e, own.program, local, blocks, from, count, last - (count - 1.0) * step,
                         step);
                }
            }
            if (!forever) { return now < end; }
            return placed && (rated || (burst > 0 && e.interval > 0.0f));
        }

        u32& shared_ring(state_t& s, asset_handle_t effect, u32 emitter)
        {
            for (shared_ring_t& r : s.shared)
            {
                if (r.effect == effect && r.emitter == emitter) { return r.ring; }
            }
            return s.shared.emplace_back(shared_ring_t{effect, emitter, NONE}).ring;
        }

        f64 most_alive(const state_t& s, const fed_t& e, f32 amount);

        // the most of an emitter's particles born within so many seconds
        f64 most_born(const state_t& s, const fed_t& e, f32 amount, f64 seconds)
        {
            const settings_t& c = e.settings;
            // bursts add up in the ring they share
            const f64 shared =
                e.own || e.ring == NONE ? 0.0 : static_cast<f64>(s.rings[e.ring].head - s.rings[e.ring].tail);
            if (e.on == 0)
            {
                const f64 bursts = c.interval > 0.0f ? std::floor(seconds / c.interval) + 2.0 : 1.0;
                return std::max(std::max(c.rate * amount, 0.0f) * seconds + scaled(whole(c.burst), amount) * bursts,
                                shared);
            }
            const fed_t& parent = s.fed[e.parent];
            if (e.on == TAU_PARTICLE_ALIVE)
            {
                const f64 parents = most_alive(s, parent, amount);
                return std::max(parents * std::max(c.rate, 0.0f) * seconds + std::min(parents, 64.0), shared);
            }
            const f64 burst = whole(c.burst);
            const f64 each = e.on == TAU_PARTICLE_ON_HIT ? std::clamp(c.hits, 1.0f, f32(TAU_PARTICLE_HITS_MAX)) : 1.0;
            // those of different ages may end at once
            const f64 spread =
                e.on == TAU_PARTICLE_ON_END ? parent.settings.lifetime * parent.settings.lifetime_random : 0.0;
            const f64 most = most_born(s, parent, amount, seconds + spread) * each * burst;
            // they come unevenly
            return std::max(most * 1.1 + burst, shared);
        }

        f64 most_alive(const state_t& s, const fed_t& e, f32 amount)
        {
            constexpr f64 LATE = 0.1;
            return most_born(s, e, amount, std::max(e.settings.lifetime, MIN_LIFETIME) + LATE);
        }

        // the ring that others' particles start this emitter's in
        void run_started(state_t& s, u32& ring, const particle_emitter_t& e, const fed_t& f, u32 program, bool local,
                         const placed_t& at)
        {
            const f64 most = most_alive(s, f, at.amount);
            const u32 blocks = std::min(blocks_for(most + 1.0), MAX_STARTED_BLOCKS);
            if (most > static_cast<f64>(MAX_STARTED_BLOCKS) * BLOCK && !s.many_reported)
            {
                TAU_LOG_WARN("PARTICLES", "{}: others may start {:.0f} at once, room is for {}: not all are born",
                             e.name, most, MAX_STARTED_BLOCKS * BLOCK);
                s.many_reported = true;
            }
            if (ring != NONE)
            {
                const ring_t& r = s.rings[ring];
                if (r.program != program || r.local != local || !r.started) { close(s, ring); }
            }
            const u32 before = ring != NONE ? s.rings[ring].capacity / BLOCK : 0;
            if (blocks > before)
            {
                const u32 larger =
                    open_ring(s, e, program, local, std::max(blocks, std::min(2 * before, MAX_STARTED_BLOCKS)));
                if (larger != NONE)
                {
                    close(s, ring);
                    ring = larger;
                    ring_t& r = s.rings[ring];
                    r.started = true;
                    r.head = r.tail = r.drawn = r.capacity;
                }
            }
            if (ring == NONE) { return; }
            ring_t& r = s.rings[ring];
            r.light = e.light;
            r.full_resolution = e.full_resolution;
            r.level = f.level;
            r.lifetime = std::max(f.settings.lifetime, MIN_LIFETIME);
            r.lifetime_random = std::clamp(f.settings.lifetime_random, 0.0f, 1.0f);
            s.rings[s.fed[f.parent].ring].starts.push_back({
                .ring = ring,
                .step = f.step,
                .on = f.on,
                .hits = static_cast<u32>(std::clamp(f.settings.hits, 0.0f, f32(TAU_PARTICLE_HITS_MAX))),
                .burst = static_cast<f32>(whole(f.settings.burst)),
                .rate = std::max(f.settings.rate, 0.0f),
            });
        }

        u32 version_of(asset_handle_t effect)
        {
            const data_asset_t* asset = assets::get(asset_t<data_asset_t>{effect});
            return asset ? asset->version : 0;
        }

        const particle_effect_t* effect_of(asset_handle_t effect)
        { return data::get(data_ref_t<particle_effect_t>{effect}); }

        void add_parts(std::vector<play_t::part_t>& parts, play_t::part_t part)
        {
            constexpr size_t MOST = 64;
            const u32 index = static_cast<u32>(parts.size());
            part.version = version_of(part.effect);
            const play_t::part_t& added = parts.emplace_back(std::move(part));
            const asset_handle_t self = added.effect;
            const u32 version = added.version;
            const u64 path = added.path;
            const particle_effect_t* effect = effect_of(self);
            if (!effect) { return; }
            for (u32 i = 0; i < effect->effects.size(); i++)
            {
                const particle_child_t& c = effect->effects[i];
                if (!c.effect.is_valid()) { continue; }
                const u32 child = update_child(self, version, *effect, i, NONE);
                bool circle = false;
                for (u32 p = index; p != NONE; p = parts[p].parent)
                {
                    circle = circle || parts[p].effect == c.effect.handle;
                }
                if (circle || parts.size() >= MOST)
                {
                    report_child(child, *effect, i,
                                 circle ? "It plays the effect around it" : "Too many effects inside each other");
                    continue;
                }
                add_parts(parts, {.effect = c.effect.handle,
                                  .path = hash_bytes64(path, &c.id, sizeof(c.id)),
                                  .parent = index,
                                  .entry = i,
                                  .child = child});
            }
        }

        void leave(state_t& s, play_t::emitter_t& e)
        {
            close(s, e.ring);
            leave_block(s, e.block);
        }

        // again when one of its effects changed, those still there go on
        void find_parts(state_t& s, play_t& play)
        {
            const auto same = [](const play_t::part_t& p) { return p.version == version_of(p.effect); };
            if (!play.parts.empty() && std::ranges::all_of(play.parts, same)) { return; }
            std::vector<play_t::part_t> before = std::exchange(play.parts, {});
            add_parts(play.parts, {.effect = play.effect});
            for (play_t::part_t& p : before)
            {
                const auto now = std::ranges::find_if(play.parts, [&](const play_t::part_t& n)
                                                      { return n.path == p.path && n.effect == p.effect; });
                if (now != play.parts.end()) { now->emitters = std::move(p.emitters); }
                else
                {
                    for (play_t::emitter_t& e : p.emitters) { leave(s, e); }
                }
            }
        }

        // the effect's exposed values: those of the list, by name, else its own
        void add_inputs(state_t& s, placed_t& at, const std::vector<nodes::value_t>& values)
        {
            at.inputs = static_cast<u32>(s.inputs.size());
            for (size_t i = 0; i < at.effect->inputs.size(); i++)
            {
                const nodes::input_t& input = at.effect->inputs[i];
                const nodes::value_t* v = values.empty() || i >= 64 ? nullptr : nodes::find(values, input);
                if (v && v->set.has(nodes::field_of(input.type)))
                {
                    s.inputs.push_back(nodes::passed(*v));
                    at.set |= u64(1) << i;
                }
                else
                {
                    s.inputs.push_back(nodes::passed(input));
                }
            }
        }

        // where a part is, what its exposed values are; those around it are placed
        void place(state_t& s, const play_t& play, const play_t::part_t& part,
                   const std::vector<nodes::value_t>& values)
        {
            placed_t at;
            at.effect = effect_of(part.effect);
            if (part.parent == NONE)
            {
                at.to_world = play.to_world;
                at.velocity = play.velocity;
                at.start = play.start;
                at.scale = play.scale;
                at.amount = play.amount;
                at.moment = {.seconds = play.time, .velocity = play.velocity + play.start, .seed = play.seed};
                if (at.effect) { add_inputs(s, at, values); }
                s.placed.push_back(at);
                return;
            }

            const placed_t& around = s.placed[part.parent];
            const particle_child_t& c = around.effect->effects[part.entry];
            const quat turn = quat_from_euler_xyz(c.rotation * radians(1.0f));
            at.to_world = around.to_world * trs(c.offset, turn, vec3{c.scale, c.scale, c.scale});
            at.velocity = around.velocity;
            at.start = around.start;
            at.scale = around.scale * c.scale;
            at.amount = around.amount * c.amount;
            at.delay = around.delay + std::max(c.delay, 0.0f);
            at.moment = {.seconds = std::max(play.time - at.delay, 0.0),
                         .velocity = play.velocity + play.start,
                         .seed = static_cast<u32>(hash_bytes64(part.path, &play.seed, sizeof(play.seed)))};
            if (at.effect)
            {
                add_inputs(s, at, c.values);
                const child_plan_t& plan = child(part.child);
                if (!plan.feeds.empty())
                {
                    const std::span<const nodes::passed_t> given =
                        std::span(s.inputs).subspan(around.inputs, around.effect->inputs.size());
                    nodes::run(plan.frame, given, around.moment, s.registers);
                }
                for (const child_plan_t::feed_t& f : plan.feeds)
                {
                    const nodes::input_t* input = nodes::input_of(at.effect->inputs, f.input);
                    const size_t i = input ? static_cast<size_t>(input - at.effect->inputs.data()) : 64;
                    if (i >= 64) { continue; }
                    const nodes::type_e type = nodes::type_of(input->type);
                    if (!nodes::fits(f.is, type)) { continue; }
                    nodes::passed_t value = s.registers[f.from];
                    value.number = nodes::converted(value.number, f.is, type);
                    s.inputs[at.inputs + i] = value;
                    at.set |= u64(1) << i;
                }
            }
            s.placed.push_back(at);
        }

        // an emitter's own block and what its settings are linked to
        void feed_emitter(state_t& s, const placed_t& at, play_t::emitter_t& own, settings_t& settings)
        {
            const program_t& p = program(own.program);
            if (!p.plan.differs(at.set))
            {
                leave_block(s, own.block);
                for (const plan_t::setting_feed_t& f : p.plan.setting_feeds) { settings.*f.to = p.plan.settings.*f.to; }
            }
            else
            {
                nodes::run(p.plan.frame, std::span(s.inputs).subspan(at.inputs, at.effect->inputs.size()), at.moment,
                           s.registers);
                feed(p.plan, s.registers, settings);
                if (p.plan.feeds.empty()) { leave_block(s, own.block); }
                else
                {
                    if (own.block == NONE) { own.block = open_block(s); }
                    own_block_t& b = s.blocks[own.block];
                    const auto begin = [&]
                    {
                        b.made = p.made;
                        b.hash = p.plan.hash;
                        b.pixel = p.plan.pixel;
                        b.block = p.plan.block;
                    };
                    const bool there = b.made == p.made;
                    if (!there) { begin(); }
                    if (feed(p.plan, s.registers, b.block) && there)
                    {
                        begin();
                        feed(p.plan, s.registers, b.block);
                    }
                }
            }
            // when it is on holds from its start
            for (const plan_t::setting_feed_t& f : p.plan.setting_feeds)
            {
                const bool holds =
                    f.to == &settings_t::delay || f.to == &settings_t::duration || f.to == &settings_t::interval;
                if (own.begun && holds) { settings.*f.to = own.began.*f.to; }
            }
            if (!own.begun) { own.began = settings; }
        }

        // what starts which, among the emitters of the part being run
        void find_starters(state_t& s, const play_t::part_t& part, const std::vector<particle_emitter_t>& emitters)
        {
            for (u32 i = 0; i < s.fed.size(); i++)
            {
                fed_t& f = s.fed[i];
                if (!f.plays || f.level == 0) { continue; }
                const plan_t& plan = program(part.emitters[i].program).plan;
                const auto parent = std::ranges::find(emitters, plan.started_by, &particle_emitter_t::id);
                const u32 p = static_cast<u32>(parent - emitters.begin());
                if (parent == emitters.end() || !s.fed[p].plays) { continue; }
                // as its kernels have it: an edit may be ahead of them
                const std::vector<plan_t::start_t>& starts = program(part.emitters[p].program).plan.starts;
                const auto step = std::ranges::find(starts, plan.started_step, &plan_t::start_t::node);
                if (step == starts.end()) { continue; }
                f.parent = p;
                f.step = static_cast<u32>(step - starts.begin());
                f.on = step->on;
            }
            // those that start each other share their rings, or none does
            for (u32 changed = 1; changed != 0;)
            {
                changed = 0;
                for (fed_t& f : s.fed)
                {
                    if (f.parent == NONE || f.own == s.fed[f.parent].own) { continue; }
                    f.own = s.fed[f.parent].own = true;
                    changed++;
                }
            }
        }

        // false: every emitter came to its end. values: set over the effect's exposed ones
        bool run(state_t& s, play_t& play, const std::vector<nodes::value_t>& values, f64 dt)
        {
            const bool placed = play.entity != ecs::NULL_ENTITY;
            find_parts(s, play);
            play.time += dt;
            s.placed.clear();
            s.inputs.clear();
            bool more = false;
            for (play_t::part_t& part : play.parts)
            {
                place(s, play, part, values);
                const placed_t& at = s.placed.back();
                if (!at.effect)
                {
                    more = more || placed;
                    continue;
                }
                const std::vector<particle_emitter_t>& emitters = at.effect->emitters;
                // edited while it plays
                for (size_t i = emitters.size(); i < part.emitters.size(); i++) { leave(s, part.emitters[i]); }
                part.emitters.resize(emitters.size());
                s.fed.assign(emitters.size(), {});
                u32 levels = 0;
                for (u32 i = 0; i < emitters.size(); i++)
                {
                    play_t::emitter_t& own = part.emitters[i];
                    own.program = update_program(part.effect, part.version, *at.effect, i, own.program);
                    if (!program(own.program).playable())
                    {
                        // its kernels are being built: a source waits, a burst's is over
                        more = more || placed;
                        continue;
                    }
                    if (play.ending && own.block == NONE) { continue; }
                    fed_t& f = s.fed[i];
                    f.settings = settings_of(emitters[i]);
                    feed_emitter(s, at, own, f.settings);
                    if (play.ending) { continue; }
                    const plan_t& plan = program(own.program).plan;
                    play.by_moment = play.by_moment || plan.frame.moment;
                    f.plays = true;
                    f.level = plan.level;
                    f.longest = f.settings.lifetime;
                    // a burst's with values of its own can't share
                    f.own = placed || own.block != NONE;
                    levels = std::max(levels, f.level);
                }
                if (play.ending) { continue; }
                if (levels != 0) { find_starters(s, part, emitters); }

                for (u32 level = 0; level <= levels; level++)
                {
                    for (u32 i = 0; i < emitters.size(); i++)
                    {
                        fed_t& f = s.fed[i];
                        if (!f.plays || f.level != level) { continue; }
                        const particle_emitter_t& e = emitters[i];
                        play_t::emitter_t& own = part.emitters[i];
                        u32& ring = f.own ? own.ring : shared_ring(s, part.effect, i);
                        const bool local = placed && e.local;
                        if (level == 0)
                        {
                            more = run_emitter(s, play, own, e, f.settings, ring, local, at, dt) || more;
                        }
                        else if (f.parent != NONE && s.fed[f.parent].ring != NONE)
                        {
                            f.longest += s.fed[f.parent].longest;
                            run_started(s, ring, e, f, own.program, local, at);
                        }
                        f.ring = ring;
                        play.longest = std::max(play.longest, f.longest);
                        if (ring == NONE) { continue; }
                        s.rings[ring].starts.clear();
                        read_block(s, s.rings[ring], own.block);
                        if (local) { s.rings[ring].to_world = at.to_world; }
                    }
                }
            }
            return more;
        }

        void stop(state_t& s, play_t& play)
        {
            for (play_t::part_t& p : play.parts)
            {
                for (play_t::emitter_t& e : p.emitters) { leave(s, e); }
            }
        }

        // it bears no more; true: it stays, for those alive whose values go by the moment
        bool end(state_t& s, play_t& play)
        {
            bool stays = false;
            for (play_t::part_t& p : play.parts)
            {
                for (play_t::emitter_t& e : p.emitters)
                {
                    close(s, e.ring);
                    if (e.block != NONE && s.blocks[e.block].rings != 0 && program(e.program).plan.frame.moment)
                    {
                        stays = true;
                        continue;
                    }
                    leave_block(s, e.block);
                }
            }
            play.entity = ecs::NULL_ENTITY;
            play.ending = stays;
            return stays;
        }

        // a source's play over the next dt; null: its effect is not there
        play_t* play_source(world_t& world, state_t& s, ecs::entity_t entity, const particle_source_t& source, f64 dt,
                            bool& more)
        {
            ecs::registry_t& reg = world.registry;
            if (!data::get(source.effect)) { return nullptr; }
            play_ref_t* ref = reg.try_get<play_ref_t>(entity);
            const auto started = [&]
            { return play_t{.entity = entity, .effect = source.effect.handle, .seed = s.next_play_seed++}; };
            if (ref && s.plays[ref->index].effect != source.effect.handle)
            {
                // the old one plays out
                play_t before = std::exchange(s.plays[ref->index], started());
                before.seen = true;
                if (end(s, before)) { s.plays.push_back(std::move(before)); }
            }
            if (!ref)
            {
                ref = &reg.emplace<play_ref_t>(entity, static_cast<u32>(s.plays.size()));
                s.plays.push_back(started());
            }
            play_t& play = s.plays[ref->index];
            const mat4 now = transform_system::shown_world_matrix(reg, entity);
            play.velocity = play.moved && dt > 0.0
                                ? (translation_of(now) - translation_of(play.to_world)) * static_cast<f32>(1.0 / dt)
                                : vec3{};
            play.to_world = now;
            const vec3 scale = scale_of(now);
            play.scale = std::cbrt(scale.x * scale.y * scale.z);
            play.moved = true;
            play.amount = source.amount;
            play.seen = true;
            // its first frame bears what comes at once
            const f64 step = play.started ? dt : 0.0;
            play.started = true;
            more = run(s, play, source.values, step);
            if (play.by_moment) { play.values = source.values; }
            return &play;
        }

        void update_sources(world_t& world, state_t& s, f64 dt)
        {
            for (auto [entity, source] : world.registry.view<particle_source_t>().each())
            {
                if (!source.playing) { continue; }
                bool more = true;
                play_t* play = play_source(world, s, entity, source, dt, more);
                if (play && !more)
                {
                    source.playing = false;
                    play->seen = false;
                }
            }
        }

        void update_previewed(world_t& world, state_t& s, f64 dt)
        {
            constexpr f64 REST = 0.5;
            const ecs::registry_t& reg = world.registry;
            for (const ecs::entity_t entity : s.previewed)
            {
                const particle_source_t* source = reg.valid(entity) ? reg.try_get<particle_source_t>(entity) : nullptr;
                if (!source) { continue; }
                bool more = true;
                play_t* play = play_source(world, s, entity, *source, dt, more);
                if (!play || more) { continue; }
                if (play->again_at == 0.0)
                {
                    play->again_at = s.time + std::clamp(static_cast<f64>(play->longest), 0.0, 60.0) + REST;
                }
                else if (s.time >= play->again_at)
                {
                    stop(s, *play);
                    play->parts.clear();
                    play->started = false;
                    play->time = 0.0;
                    play->longest = 0.0f;
                    play->seed = s.next_play_seed++;
                    play->again_at = 0.0;
                }
            }
        }

        mat4 frame_of(const burst_desc_t& d)
        {
            const f32 len = length(d.up);
            const vec3 up = len > 1e-6f ? d.up * (1.0f / len) : vec3{0.0f, 1.0f, 0.0f};
            const vec3 side = std::abs(up.x) < 0.9f ? vec3{1.0f, 0.0f, 0.0f} : vec3{0.0f, 0.0f, 1.0f};
            const vec3 z = normalize(cross(side, up));
            mat4 m;
            m[0] = {cross(up, z) * d.scale, 0.0f};
            m[1] = {up * d.scale, 0.0f};
            m[2] = {z * d.scale, 0.0f};
            m[3] = {d.at, 1.0f};
            return m;
        }

        void start_bursts(state_t& s)
        {
            for (burst_t& b : s.bursts)
            {
                if (!data::get(b.effect)) { continue; }
                play_t play = {
                    .effect = b.effect.handle,
                    .to_world = frame_of(b.desc),
                    .start = b.desc.velocity,
                    .scale = b.desc.scale,
                    .amount = b.desc.amount,
                    .seen = true,
                    .started = true,
                    .seed = s.next_play_seed++,
                    .values = std::move(b.desc.values),
                };
                if (run(s, play, play.values, 0.0) || end(s, play)) { s.plays.push_back(std::move(play)); }
            }
            s.bursts.clear();
        }

        // and those at their end whose values go on
        void update_bursts(state_t& s, f64 dt)
        {
            for (play_t& play : s.plays)
            {
                if (play.entity != ecs::NULL_ENTITY) { continue; }
                const bool more =
                    data::get(data_ref_t<particle_effect_t>{play.effect}) && run(s, play, play.values, dt);
                play.seen = more || end(s, play);
            }
        }

        // sources that stopped, are off or gone; bursts at their end
        void drop_plays(world_t& world, state_t& s)
        {
            ecs::registry_t& reg = world.registry;
            for (u32 i = 0; i < s.plays.size();)
            {
                play_t& play = s.plays[i];
                if (std::exchange(play.seen, false))
                {
                    i++;
                    continue;
                }
                const ecs::entity_t entity = play.entity;
                if (reg.valid(entity)) { reg.remove<play_ref_t>(entity); }
                if (entity != ecs::NULL_ENTITY && end(s, play))
                {
                    i++;
                    continue;
                }
                stop(s, play);
                if (i + 1 != s.plays.size())
                {
                    play = std::move(s.plays.back());
                    if (reg.valid(play.entity)) { reg.get<play_ref_t>(play.entity).index = i; }
                }
                s.plays.pop_back();
            }
        }

        // rings that others start may hold living ones as long as those do and their own lifetime on
        void keep_started(state_t& s, f64 seen)
        {
            u32 levels = 0;
            for (const ring_t& r : s.rings) { levels = std::max(levels, r.level); }
            // a graph changed while they play: still behind all that start them
            constexpr u32 MOST = 64;
            bool raised = true;
            for (u32 n = 0; n < MOST && raised; n++)
            {
                raised = false;
                for (const ring_t& r : s.rings)
                {
                    for (const ring_t::start_t& start : r.starts)
                    {
                        ring_t& to = s.rings[start.ring];
                        if (to.level > r.level) { continue; }
                        to.level = r.level + 1;
                        levels = std::max(levels, to.level);
                        raised = true;
                    }
                }
            }
            for (u32 level = 0; level <= levels; level++)
            {
                for (ring_t& r : s.rings)
                {
                    if (!r.used || r.level != level) { continue; }
                    if (r.started)
                    {
                        const bool lives = r.until > seen;
                        if (lives && r.tail == r.head) { r.cleared = false; }
                        r.tail = lives ? 0 : r.head;
                    }
                    if (r.tail == r.head) { continue; }
                    for (const ring_t::start_t& start : r.starts)
                    {
                        ring_t& to = s.rings[start.ring];
                        to.until = std::max(to.until, s.time + to.lifetime + DEATH_SLACK);
                    }
                }
            }
        }

        void retire_dead(state_t& s)
        {
            // one that starts others does so at its end too: it stays until the GPU was there
            const f64 seen = s.time - std::min(s.owed_dt, MAX_STEP);
            for (ring_t& r : s.rings)
            {
                if (!r.used || r.started) { continue; }
                const f64 now = r.starts.empty() ? s.time : seen;
                while (r.expiry_count > 0 && r.expiries[r.expiry_first].at <= now)
                {
                    r.tail = r.expiries[r.expiry_first].end;
                    r.expiry_first = (r.expiry_first + 1) % static_cast<u32>(r.expiries.size());
                    r.expiry_count--;
                }
            }
            keep_started(s, seen);
            // dead before a frame drew them
            std::erase_if(s.births, [&](const birth_t& b) { return b.first + b.count <= s.rings[b.ring].tail; });
            for (u32 i = 0; i < s.rings.size(); i++)
            {
                ring_t& r = s.rings[i];
                if (!r.used || r.tail != r.head) { continue; }
                // the bursts' rings go when nothing uses them
                const auto shared = std::ranges::find(s.shared, i, &shared_ring_t::ring);
                if (shared != s.shared.end()) { s.shared.erase(shared); }
                else if (!r.closed) { continue; }
                for (ring_t& from : s.rings)
                {
                    std::erase_if(from.starts, [i](const ring_t::start_t& start) { return start.ring == i; });
                }
                give_back(s.pages[r.page], {r.first / BLOCK, r.capacity / BLOCK});
                read_block(s, r, NONE);
                r = {};
            }
            for (page_t& p : s.pages)
            {
                if (p.blocks == 0) { continue; }
                const bool unused = p.free.size() == 1 && p.free[0].count == p.blocks;
                p.unused_updates = unused ? p.unused_updates + 1 : 0;
                if (p.unused_updates <= PAGE_UNUSED_UPDATES) { continue; }
                renderer::particles::destroy_page(p);
                p = {};
                s.full_reported = false;
            }
        }
    } // namespace

    void burst(world_t& world, data_ref_t<particle_effect_t> effect, const burst_desc_t& desc)
    {
        if (!world.simulating() || !effect.is_valid()) { return; }
        state_t*& s = world_access_t::particles(world);
        if (!s) { s = new state_t; }
        s->bursts.push_back({effect, desc});
    }

    void set(particle_source_t& source, nodes::value_t value)
    {
        // by an earlier name: over what is set by the one it has now
        const particle_effect_t* effect = data::get(source.effect);
        const nodes::input_t* input = effect ? nodes::input_of(effect->inputs, value.input) : nullptr;
        if (input && input->name != value.input) { value.input = input->name; }
        nodes::set(source.values, std::move(value));
    }

    stats_t stats(const world_t& world)
    {
        stats_t out;
        const state_t* s = world_access_t::particles(world);
        if (!s) { return out; }
        for (const ring_t& r : s->rings)
        {
            if (!r.used) { continue; }
            out.rings++;
            (r.started ? out.started : out.alive) += static_cast<u32>(r.head - r.tail);
        }
        out.slots = total_blocks(*s) * BLOCK;
        out.playing = static_cast<u32>(std::ranges::count(s->plays, false, &play_t::ending));
        return out;
    }

    namespace detail
    {
        const own_block_t* block_of(const state_t& s, const ring_t& ring)
        {
            if (ring.block == NONE) { return nullptr; }
            const own_block_t& b = s.blocks[ring.block];
            const plan_t& plan = program(ring.program).plan;
            // laid out for another graph: that one's play is over
            return b.hash == plan.hash && b.pixel == plan.pixel ? &b : nullptr;
        }

        void update(world_t& world)
        {
            update_pixels();
            state_t*& s = world_access_t::particles(world);
            if (!world.simulating())
            {
                if (s && s->previewed.empty()) { clear(world); }
                if (!s) { return; }
                ZoneScopedN("Particles");
                s->time += s->preview_dt;
                s->owed_dt += s->preview_dt;
                update_bursts(*s, s->preview_dt);
                update_previewed(world, *s, s->preview_dt);
                drop_plays(world, *s);
                retire_dead(*s);
                s->previewed.clear();
                return;
            }
            if (!s)
            {
                if (world.registry.view<particle_source_t>().empty()) { return; }
                s = new state_t;
            }
            ZoneScopedN("Particles");
            const f64 dt = world.tick().dt;
            s->time += dt;
            s->owed_dt += dt;
            update_bursts(*s, dt);
            start_bursts(*s);
            update_sources(world, *s, dt);
            drop_plays(world, *s);
            retire_dead(*s);
        }

        void preview(world_t& world, std::span<const ecs::entity_t> sources, f64 dt)
        {
            if (world.simulating() || sources.empty()) { return; }
            state_t*& s = world_access_t::particles(world);
            if (!s) { s = new state_t; }
            s->previewed.assign(sources.begin(), sources.end());
            s->preview_dt = std::min(dt, static_cast<f64>(world_t::MAX_FRAME_DT));
        }

        void teleport(world_t& world, ecs::entity_t entity)
        {
            state_t* s = world_access_t::particles(world);
            if (!s) { return; }
            const ecs::registry_t& reg = world.registry;
            for (play_t& play : s->plays)
            {
                ecs::entity_t e = reg.valid(play.entity) ? play.entity : ecs::NULL_ENTITY;
                while (e != ecs::NULL_ENTITY && e != entity) { e = transform_system::parent(reg, e); }
                if (e == ecs::NULL_ENTITY) { continue; }
                play.moved = false;
                for (const play_t::part_t& part : play.parts)
                {
                    for (const play_t::emitter_t& own : part.emitters)
                    {
                        if (own.ring != NONE) { s->rings[own.ring].carried = false; }
                    }
                }
            }
        }

        void clear(world_t& world)
        {
            state_t*& s = world_access_t::particles(world);
            if (!s) { return; }
            for (page_t& p : s->pages)
            {
                if (p.blocks != 0) { renderer::particles::destroy_page(p); }
            }
            world.registry.clear<play_ref_t>();
            delete s;
            s = nullptr;
        }
    } // namespace detail
} // namespace tau::particles
