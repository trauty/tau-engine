#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"
#include "tau/nodes/program.h"
#include "tau/particles/compile.h"
#include "tau/particles/effect.h"
#include "tau/particles/particles.h"

#include <array>
#include <span>
#include <vector>

namespace tau { struct world_t; }

// the CPU's side of a world's particles: who bears how many when, and which slots may still hold a living one. The GPU
// moves them (render/particles.h). Particles of one emitter live in a ring of slots, in the order they were born
namespace tau::particles::detail
{
    constexpr u32 NONE = ~0u;
    // a frame that comes late moves them at most this far
    constexpr f64 MAX_STEP = 0.5;

    // a range of a page's slots, in blocks of TAU_PARTICLE_BLOCK
    struct range_t
    {
        u32 first = 0;
        u32 count = 0;
    };

    // a GPU buffer of slots (renderer::particles creates and drops it)
    struct page_t
    {
        u64 buffer = 0;
        void* allocation = nullptr;
        u64 address = 0;
        u32 blocks = 0;
        // sorted, neighbours merged
        std::vector<range_t> free;
        u32 unused_updates = 0;
    };

    // by `at` every particle before `end` is dead
    struct expiry_t
    {
        f64 at = 0.0;
        u64 end = 0;
    };

    // an emitter's parameters where they are not its program's: set by its source or its burst, or by the moment
    struct own_block_t
    {
        bool used = false;
        // a play writes it every frame; how many rings read it
        bool written = false;
        u32 rings = 0;
        // program_t::made it is laid out for, that plan's hashes
        u32 made = 0;
        u64 hash = 0;
        u64 pixel = 0;
        block_t block;
    };

    struct ring_t
    {
        bool used = false;
        // bears no more: goes once the last one is dead
        bool closed = false;
        // the emitter's (programs.h)
        u32 program = NONE;
        // into state_t::blocks, NONE: the program's
        u32 block = NONE;
        bool local = false;
        particle_light_e light = particle_light_e::ROUND;
        bool full_resolution = false;
        u32 page = 0;
        // in slots, whole blocks
        u32 first = 0;
        u32 capacity = 0;
        // particles born and surely dead since its start: they live in [tail, head), number n in slot n % capacity
        u64 head = 0;
        u64 tail = 0;
        // born but not on the GPU yet: from here on
        u64 drawn = 0;
        std::array<expiry_t, 32> expiries;
        u32 expiry_first = 0;
        u32 expiry_count = 0;
        // local: the source's as last seen, and as the GPU last moved them; carried: it came from there, without a jump
        mat4 to_world;
        mat4 drawn_to_world;
        bool carried = false;
        u32 seed = 0;

        // started by other rings' particles, on the GPU alone: they live in any slot (tail: 0, or head once all are
        // dead); emitters from here to one the CPU bears
        bool started = false;
        u32 level = 0;
        // no slot holds what was there before
        bool cleared = false;
        // some may live until then
        f64 until = 0.0;
        f32 lifetime = 0.0f;
        f32 lifetime_random = 0.0f;

        // what its own particles start
        struct start_t
        {
            u32 ring = 0;
            // its emitter's, by their places in the kernel; TAU_PARTICLE_ON_HIT ..
            u32 step = 0;
            u32 on = 0;
            u32 hits = 0;
            f32 burst = 0.0f;
            f32 rate = 0.0f;
        };
        std::vector<start_t> starts;
    };

    // consecutive particles of a ring, waiting for the frame that puts them on the GPU
    struct birth_t
    {
        u32 ring = 0;
        u64 first = 0;
        u32 count = 0;
        // when the first one was born, each later one step after it
        f64 at = 0.0;
        f64 step = 0.0;
        mat4 to_space;
        vec3 velocity;
        // on top of their steps' speed
        vec3 start;
        f32 scale = 1.0f;
        f32 lifetime = 0.0f;
        f32 lifetime_random = 0.0f;
    };

    // an effect being played
    struct play_t
    {
        struct emitter_t
        {
            u32 ring = NONE;
            u32 program = NONE;
            // into state_t::blocks, NONE: the program's
            u32 block = NONE;
            // whether it started, what it started with
            bool begun = false;
            settings_t began;
            // seconds since the effect's start; stands while its kernels are not there yet
            f64 time = 0.0;
            // of the next one by the rate; the first comes at once
            f32 owed = 1.0f;
            u32 bursts = 0;
        };

        // the effect, or one it plays
        struct part_t
        {
            asset_handle_t effect;
            // data_asset_t::version, 0: not there
            u32 version = 0;
            // the ids of the entries down to it, 0: the effect itself
            u64 path = 0;
            // the part around it and its entry there, programs.h's plan of that
            u32 parent = NONE;
            u32 entry = 0;
            u32 child = NONE;
            std::vector<emitter_t> emitters;
        };

        // none: a burst's emitters that go on for a while, or an ending one
        ecs::entity_t entity = ecs::NULL_ENTITY;
        asset_handle_t effect;
        // the source's place as last seen; a burst's
        mat4 to_world;
        vec3 velocity;
        // a burst's: what its particles start with
        vec3 start;
        f32 scale = 1.0f;
        f32 amount = 1.0f;
        // to_world is last frame's: its way since gives the velocity
        bool moved = false;
        bool seen = false;
        bool started = false;
        // some of its values go by the moment
        bool by_moment = false;
        // bears no more: here for those values of the ones alive
        bool ending = false;
        // seconds since its start
        f64 time = 0.0;
        u32 seed = 0;
        // the longest of its particles
        f32 longest = 0.0f;
        // a preview at its end: when it starts over
        f64 again_at = 0.0;
        // a burst's; by_moment: the source's as last seen
        std::vector<nodes::value_t> values;
        // each after the one around it
        std::vector<part_t> parts;
    };

    // a play's part in this frame
    struct placed_t
    {
        const particle_effect_t* effect = nullptr;
        mat4 to_world;
        vec3 velocity;
        vec3 start;
        f32 scale = 1.0f;
        f32 amount = 1.0f;
        f64 delay = 0.0;
        nodes::moment_t moment;
        // its exposed values: from here on in state_t::inputs, those not the effect's own a bit each
        u32 inputs = 0;
        u64 set = 0;
    };

    // an emitter of the part being run
    struct fed_t
    {
        settings_t settings;
        // its kernels are there, and it has not ended
        bool plays = false;
        // with rings of its own, not the ones all bursts share
        bool own = false;
        // what starts it (another one of the part, its step's place), on 0: the CPU bears it
        u32 on = 0;
        u32 parent = NONE;
        u32 step = 0;
        u32 level = 0;
        u32 ring = NONE;
        // of its particles and those down to it, one after the other
        f32 longest = 0.0f;
    };

    // the ring every burst of an effect's emitter goes into
    struct shared_ring_t
    {
        asset_handle_t effect;
        u32 emitter = 0;
        u32 ring = NONE;
    };

    struct burst_t
    {
        data_ref_t<particle_effect_t> effect;
        burst_desc_t desc;
    };

    struct state_t
    {
        // seconds of play, and of them those the GPU has not seen
        f64 time = 0.0;
        f64 owed_dt = 0.0;
        std::vector<page_t> pages;
        std::vector<ring_t> rings;
        std::vector<birth_t> births;
        std::vector<play_t> plays;
        std::vector<shared_ring_t> shared;
        std::vector<burst_t> bursts;
        std::vector<own_block_t> blocks;
        u32 next_seed = 0;
        u32 next_play_seed = 0;
        bool full_reported = false;
        bool many_reported = false;
        // the main view's, as last drawn
        vec3 camera;
        // Edit: preview's, for the next update
        std::vector<ecs::entity_t> previewed;
        f64 preview_dt = 0.0;

        // of the play being run
        std::vector<placed_t> placed;
        std::vector<fed_t> fed;
        std::vector<nodes::passed_t> inputs;
        std::vector<nodes::passed_t> registers;
    };

    // null: the ring reads its program's
    const own_block_t* block_of(const state_t& s, const ring_t& ring);

    // after the world's transforms: what this frame bears, what is dead
    void update(world_t& world);
    // in Edit: the next update plays these sources, by this clock and whatever their `playing`; an effect that comes to
    // an end starts over. The scene is not written to; without a call before an update everything goes
    TAU_ENGINE_API void preview(world_t& world, std::span<const ecs::entity_t> sources, f64 dt);
    // entity::teleport: sources at it or below it jumped, nothing is born along the way
    void teleport(world_t& world, ecs::entity_t entity);
    // everything goes, the pages too
    TAU_ENGINE_API void clear(world_t& world);
} // namespace tau::particles::detail
