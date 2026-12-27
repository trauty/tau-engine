#include "tau/systems/flicker.h"

#include "tau/components/flicker.h"
#include "tau/render/settings.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/time.h"
#include "tau/world.h"

#include <algorithm>
#include <cmath>

namespace tau::flicker_system
{
    namespace
    {
        // [0, 1) by a cell of time
        f32 random(u64 seed, i64 cell, u32 what)
        {
            u64 h = seed + static_cast<u64>(cell) * 0x9E3779B97F4A7C15ull + what * 0xD6E8FEB86659FD93ull;
            h = (h ^ (h >> 32)) * 0xD6E8FEB86659FD93ull;
            h = (h ^ (h >> 32)) * 0xD6E8FEB86659FD93ull;
            h ^= h >> 32;
            return static_cast<f32>(h >> 40) * (1.0f / 16777216.0f);
        }

        f32 smooth(f32 x)
        {
            x = std::clamp(x, 0.0f, 1.0f);
            return x * x * (3.0f - 2.0f * x);
        }

        struct cell_t
        {
            i64 index = 0;
            f32 at = 0.0f;
        };
        cell_t cell(f64 x)
        {
            const f64 i = std::floor(x);
            return {static_cast<i64>(i), static_cast<f32>(x - i)};
        }

        f32 noise(u64 seed, f64 x, u32 what)
        {
            const cell_t c = cell(x);
            const f32 a = random(seed, c.index, what);
            return a + (random(seed, c.index + 1, what) - a) * smooth(c.at);
        }

        // steady with a faint tremble; in some stretches it goes out and strikes again, its ends still glowing
        f32 tube(u64 seed, f64 t)
        {
            constexpr f64 STRETCH = 1.7;
            constexpr f64 STRIKES = 15.0;
            const cell_t s = cell(t / STRETCH);
            const f32 lit = 0.96f + 0.04f * noise(seed, t * 9.0, 0);
            if (random(seed, s.index, 1) > 0.45f) { return lit; }
            const f32 from = 0.6f * random(seed, s.index, 2);
            const f32 to = from + 0.15f + 0.25f * random(seed, s.index, 3);
            if (s.at < from || s.at > to) { return lit; }
            const cell_t k = cell(t * STRIKES);
            const auto strike = [&](i64 i)
            {
                const f32 r = random(seed, i, 4);
                return r < 0.55f ? 0.05f + 0.2f * r : 0.35f + 0.65f * random(seed, i, 5);
            };
            const f32 before = strike(k.index - 1);
            return before + (strike(k.index) - before) * smooth(k.at * 4.0f);
        }

        // full on; bursts of short gaps, some with a longer one behind them
        f32 contact(u64 seed, f64 t)
        {
            constexpr f64 STRETCH = 2.6;
            const cell_t s = cell(t / STRETCH);
            if (random(seed, s.index, 1) > 0.6f) { return 1.0f; }
            const f32 at = s.at * static_cast<f32>(STRETCH);
            const f32 from = 0.8f * random(seed, s.index, 2);
            const f32 to = from + 0.2f + 0.7f * random(seed, s.index, 3);
            if (at < from) { return 1.0f; }
            if (at < to)
            {
                // two noises: the gaps come in different lengths
                return noise(seed, t * 22.0, 4) + 0.5f * noise(seed, t * 9.0, 5) > 0.72f ? 1.0f : 0.0f;
            }
            const bool out = random(seed, s.index, 6) < 0.35f;
            return out && at < to + 0.25f + 0.8f * random(seed, s.index, 7) ? 0.0f : 1.0f;
        }

        // three sizes of flame; now and then it ducks
        f32 fire(u64 seed, f64 t)
        {
            const f32 n =
                0.5f * noise(seed, t * 1.7, 0) + 0.3f * noise(seed, t * 4.3, 1) + 0.2f * noise(seed, t * 11.0, 2);
            const f32 duck = smooth((noise(seed, t * 0.9, 3) - 0.75f) * 5.0f);
            return (0.45f + 0.55f * smooth(0.5f + 1.3f * (n - 0.5f))) * (1.0f - 0.45f * duck);
        }

        f32 clamped(const curve_t& c, f32 x) { return std::clamp(c.at(x), 0.0f, 1.0f); }

        // Simpson per stretch between keys: exact, they are cubics at most
        f32 curve_average(const curve_t& c)
        {
            if (c.keys.empty()) { return 1.0f; }
            const auto stretch = [&](f32 a, f32 b, bool step)
            {
                a = std::clamp(a, 0.0f, 1.0f);
                b = std::clamp(b, 0.0f, 1.0f);
                if (b <= a) { return 0.0f; }
                const f32 mid = clamped(c, 0.5f * (a + b));
                return step ? mid * (b - a) : (clamped(c, a) + 4.0f * mid + clamped(c, b)) * (b - a) / 6.0f;
            };
            f32 sum = stretch(0.0f, c.keys.front().at, true) + stretch(c.keys.back().at, 1.0f, true);
            for (size_t i = 0; i + 1 < c.keys.size(); i++)
            {
                sum += stretch(c.keys[i].at, c.keys[i + 1].at, c.keys[i].shape == curve_key_e::STEP);
            }
            return std::clamp(sum, 0.0f, 1.0f);
        }

        // the patterns' over hours, any seed
        constexpr f32 TUBE_AVERAGE = 0.904f;
        constexpr f32 CONTACT_AVERAGE = 0.889f;
        constexpr f32 FIRE_AVERAGE = 0.694f;

        f32 deepened(const flicker_t& f, f32 shape) { return 1.0f - std::clamp(f.depth, 0.0f, 1.0f) * (1.0f - shape); }
    } // namespace

    f32 level(const flicker_t& f, f64 seconds, u64 seed)
    {
        // each its own stretch of the pattern
        const f64 t = seconds * std::max(f.speed, 0.0f) + 1000.0 * random(seed, 0, 9);
        switch (f.pattern)
        {
        case flicker_pattern_e::TUBE: return deepened(f, tube(seed, t));
        case flicker_pattern_e::CONTACT: return deepened(f, contact(seed, t));
        case flicker_pattern_e::FIRE: return deepened(f, fire(seed, t));
        case flicker_pattern_e::PULSE: return deepened(f, 0.5f + 0.5f * std::cos(6.28318531f * cell(0.5 * t).at));
        case flicker_pattern_e::CURVE: return deepened(f, clamped(f.curve, cell(t).at));
        }
        return 1.0f;
    }

    f32 shown(const flicker_t& f, f64 seconds, u64 seed)
    {
        const f32 steady = average(f);
        const f32 strength = std::clamp(renderer::settings::get().lighting.flicker, 0.0f, 1.0f);
        return steady + (level(f, seconds, seed) - steady) * strength;
    }

    f32 average(const flicker_t& f)
    {
        switch (f.pattern)
        {
        case flicker_pattern_e::TUBE: return deepened(f, TUBE_AVERAGE);
        case flicker_pattern_e::CONTACT: return deepened(f, CONTACT_AVERAGE);
        case flicker_pattern_e::FIRE: return deepened(f, FIRE_AVERAGE);
        case flicker_pattern_e::PULSE: return deepened(f, 0.5f);
        case flicker_pattern_e::CURVE: return deepened(f, curve_average(f.curve));
        }
        return 1.0f;
    }

    f32 slowness(const flicker_t& f)
    {
        // how long it stays bright or dark, at its own pace (s)
        const auto pace = [](flicker_pattern_e p)
        {
            switch (p)
            {
            case flicker_pattern_e::TUBE:
            case flicker_pattern_e::CONTACT:
            case flicker_pattern_e::FIRE: return 0.5f;
            case flicker_pattern_e::PULSE: return 2.0f;
            case flicker_pattern_e::CURVE: return 1.0f;
            }
            return 1.0f;
        };
        // the GI takes about two seconds after a lamp changed
        constexpr f32 QUICK = 3.0f;
        constexpr f32 SLOW = 6.0f;
        return smooth((pace(f.pattern) / std::max(f.speed, 1e-6f) - QUICK) / (SLOW - QUICK));
    }

    u64 seed_of(const ecs::registry_t& reg, ecs::entity_t e, const flicker_t& f)
    {
        if (f.seed != 0) { return f.seed; }
        const u64 guid = guid_system::of(reg, e);
        return guid != 0 ? guid : static_cast<u64>(entt::to_integral(e)) + 1;
    }

    f64 seconds(const world_t& world) { return world.simulating() ? world.tick().time : time::get_time(); }

    f32 level(const world_t& world, ecs::entity_t e)
    {
        const ecs::registry_t& reg = world.registry;
        while (reg.valid(e))
        {
            if (const flicker_t* f = reg.try_get<flicker_t>(e))
            {
                return shown(*f, seconds(world), seed_of(reg, e, *f));
            }
            e = transform_system::parent(reg, e);
        }
        return 1.0f;
    }
} // namespace tau::flicker_system
