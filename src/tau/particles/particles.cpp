#include "tau/particles/particles.h"

#include "tau/assets/data.h"
#include "tau/components/particles.h"
#include "tau/log.h"
#include "tau/particles/particles_internal.h"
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
            r.material = e.material;
            r.local = local;
            r.light = e.light;
            r.full_resolution = e.full_resolution;
            r.page = page;
            r.first = first * BLOCK;
            r.capacity = blocks * BLOCK;
            r.seed = s.next_seed++;
            return index;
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

        // where and how an emitter's particles are born
        struct origin_t
        {
            mat4 to_world;
            vec3 velocity;
            f32 scale = 1.0f;
        };

        // count particles from `at` on, step apart; blocks: the ring's size when it has to be made. A ring that is too
        // small plays out beside a larger one
        void bear(state_t& s, u32& ring, const particle_emitter_t& e, u32 program, bool local, u32 blocks,
                  const origin_t& from, u32 count, f64 at, f64 step)
        {
            if (count == 0) { return; }
            const f32 lifetime = std::max(e.lifetime, MIN_LIFETIME);
            if (ring != NONE)
            {
                const ring_t& r = s.rings[ring];
                const bool same = r.program == program && (program != NONE || r.material == e.material);
                if (!same || r.local != local) { close(s, ring); }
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
                .scale = from.scale,
                .lifetime = lifetime,
                .lifetime_random = std::clamp(e.lifetime_random, 0.0f, 1.0f),
            });
            r.head += count;
            add_expiry(r, at + step * (count - 1) + lifetime + DEATH_SLACK, lifetime);
        }

        u32 scaled(u32 burst, f32 amount)
        { return static_cast<u32>(std::lround(static_cast<f64>(burst) * std::clamp(amount, 0.0f, 1e6f))); }

        // the most alive at once
        u32 blocks_of(const particle_emitter_t& e, f32 amount)
        {
            const f64 lifetime = std::max(e.lifetime, MIN_LIFETIME) + DEATH_SLACK;
            f64 alive = std::max(e.rate * amount, 0.0f) * (lifetime * 1.1 + world_t::MAX_FRAME_DT);
            const f64 bursts = e.interval > 0.0f ? std::floor(lifetime / e.interval) + 2.0 : 1.0;
            alive += scaled(e.burst, amount) * bursts;
            return blocks_for(alive + 1.0);
        }

        // the emitter's births over the next dt of its time; false: it has no more to come
        bool run_emitter(state_t& s, const play_t& play, play_t::emitter_t& own, const particle_emitter_t& e, u32& ring,
                         bool local, const origin_t& from, f64 dt)
        {
            const bool placed = play.entity != ecs::NULL_ENTITY;
            const bool forever = e.duration <= 0.0f;
            const f64 start = std::max(e.delay, 0.0f);
            const f64 end = start + std::max(e.duration, 0.0f);
            const f64 before = own.time;
            const f64 now = before + dt;
            own.time = now;
            if (now < start) { return true; }
            const f64 until = forever ? now : std::min(now, end);

            const u32 blocks = blocks_of(e, play.amount);
            if (e.burst > 0)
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
                    bear(s, ring, e, own.program, local, blocks, from, scaled(e.burst, play.amount),
                         s.time - std::max(now - at, 0.0), 0.0);
                }
            }
            // without a source to stop it: for a duration only
            const bool rated = e.rate > 0.0f && (placed || !forever);
            const f64 rate = static_cast<f64>(e.rate) * std::max(play.amount, 0.0f);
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
                    bear(s, ring, e, own.program, local, blocks, from, count, last - (count - 1.0) * step, step);
                }
            }
            if (!forever) { return now < end; }
            return placed && (rated || (e.burst > 0 && e.interval > 0.0f));
        }

        u32& shared_ring(state_t& s, asset_handle_t effect, u32 emitter)
        {
            for (shared_ring_t& r : s.shared)
            {
                if (r.effect == effect && r.emitter == emitter) { return r.ring; }
            }
            return s.shared.emplace_back(shared_ring_t{effect, emitter, NONE}).ring;
        }

        // false: every emitter came to its end
        bool run(state_t& s, play_t& play, const particle_effect_t& effect, f64 dt)
        {
            const bool placed = play.entity != ecs::NULL_ENTITY;
            // edited while it plays
            for (size_t i = effect.emitters.size(); i < play.emitters.size(); i++)
            {
                if (placed) { close(s, play.emitters[i].ring); }
            }
            play.emitters.resize(effect.emitters.size());

            const origin_t from = {play.to_world, play.velocity, play.scale};
            const data_asset_t* asset = assets::get(asset_t<data_asset_t>{play.effect});
            const u32 version = asset ? asset->version : 0;
            bool more = false;
            for (u32 i = 0; i < effect.emitters.size(); i++)
            {
                const particle_emitter_t& e = effect.emitters[i];
                play_t::emitter_t& own = play.emitters[i];
                const bool steps = e.has_steps();
                own.program = steps ? update_program(play.effect, version, effect, i, own.program) : NONE;
                if (steps ? !program(own.program).playable() : !renderer::particles::usable(e.material))
                {
                    // still loading, or its kernels are being built: a source waits, a burst's is over
                    more = more || (placed && (steps || e.material.is_valid()));
                    continue;
                }
                u32& ring = placed ? own.ring : shared_ring(s, play.effect, i);
                more = run_emitter(s, play, own, e, ring, placed && e.local, from, dt) || more;
            }
            return more;
        }

        void stop(state_t& s, play_t& play)
        {
            if (play.entity == ecs::NULL_ENTITY) { return; }
            for (play_t::emitter_t& e : play.emitters) { close(s, e.ring); }
        }

        // a source's play over the next dt; null: its effect is not there
        play_t* play_source(world_t& world, state_t& s, ecs::entity_t entity, const particle_source_t& source, f64 dt,
                            bool& more)
        {
            ecs::registry_t& reg = world.registry;
            const particle_effect_t* effect = data::get(source.effect);
            if (!effect) { return nullptr; }
            play_ref_t* ref = reg.try_get<play_ref_t>(entity);
            if (ref && s.plays[ref->index].effect != source.effect.handle)
            {
                // the old one plays out
                stop(s, s.plays[ref->index]);
                s.plays[ref->index] = {.entity = entity, .effect = source.effect.handle};
            }
            if (!ref)
            {
                ref = &reg.emplace<play_ref_t>(entity, static_cast<u32>(s.plays.size()));
                s.plays.push_back({.entity = entity, .effect = source.effect.handle});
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
            more = run(s, play, *effect, step);
            for (const play_t::emitter_t& e : play.emitters)
            {
                if (e.ring != NONE && s.rings[e.ring].local) { s.rings[e.ring].to_world = now; }
            }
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

        // the longest of the effect's particles
        f64 longest_life(const particle_effect_t& effect)
        {
            f64 out = 0.0;
            for (const particle_emitter_t& e : effect.emitters)
            {
                out = std::max(out, static_cast<f64>(std::max(e.lifetime, MIN_LIFETIME)));
            }
            return out;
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
                    play->again_at = s.time + std::min(longest_life(*data::get(source->effect)), 60.0) + REST;
                }
                else if (s.time >= play->again_at)
                {
                    stop(s, *play);
                    play->emitters.clear();
                    play->started = false;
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
            for (const burst_t& b : s.bursts)
            {
                const particle_effect_t* effect = data::get(b.effect);
                if (!effect) { continue; }
                play_t play = {
                    .effect = b.effect.handle,
                    .to_world = frame_of(b.desc),
                    .velocity = b.desc.velocity,
                    .scale = b.desc.scale,
                    .amount = b.desc.amount,
                    .seen = true,
                    .started = true,
                };
                if (run(s, play, *effect, 0.0)) { s.plays.push_back(std::move(play)); }
            }
            s.bursts.clear();
        }

        void update_bursts(state_t& s, f64 dt)
        {
            for (play_t& play : s.plays)
            {
                if (play.entity != ecs::NULL_ENTITY) { continue; }
                const particle_effect_t* effect = data::get(data_ref_t<particle_effect_t>{play.effect});
                play.seen = effect && run(s, play, *effect, dt);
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
                stop(s, play);
                if (reg.valid(play.entity)) { reg.remove<play_ref_t>(play.entity); }
                if (i + 1 != s.plays.size())
                {
                    play = std::move(s.plays.back());
                    if (reg.valid(play.entity)) { reg.get<play_ref_t>(play.entity).index = i; }
                }
                s.plays.pop_back();
            }
        }

        void retire_dead(state_t& s)
        {
            for (ring_t& r : s.rings)
            {
                if (!r.used) { continue; }
                while (r.expiry_count > 0 && r.expiries[r.expiry_first].at <= s.time)
                {
                    r.tail = r.expiries[r.expiry_first].end;
                    r.expiry_first = (r.expiry_first + 1) % static_cast<u32>(r.expiries.size());
                    r.expiry_count--;
                }
            }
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
                give_back(s.pages[r.page], {r.first / BLOCK, r.capacity / BLOCK});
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

    stats_t stats(const world_t& world)
    {
        stats_t out;
        const state_t* s = world_access_t::particles(world);
        if (!s) { return out; }
        for (const ring_t& r : s->rings)
        {
            if (!r.used) { continue; }
            out.rings++;
            out.alive += static_cast<u32>(r.head - r.tail);
        }
        out.slots = total_blocks(*s) * BLOCK;
        out.playing = static_cast<u32>(s->plays.size());
        return out;
    }

    namespace detail
    {
        void update(world_t& world)
        {
            state_t*& s = world_access_t::particles(world);
            if (!world.simulating())
            {
                if (s && s->previewed.empty()) { clear(world); }
                if (!s) { return; }
                ZoneScopedN("Particles");
                s->time += s->preview_dt;
                s->owed_dt += s->preview_dt;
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
                if (e != ecs::NULL_ENTITY) { play.moved = false; }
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
