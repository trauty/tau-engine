#include "tau/guid.h"

#include "tau/os.h"

#include <array>
#include <charconv>
#include <chrono>
#include <mutex>
#include <random>

namespace tau::guid
{
    namespace
    {
        // random_device() is 32 bits: several draws + clocks, pid, stack address
        // keep processes apart even if it repeats
        std::mt19937_64 seeded_rng()
        {
            std::random_device device;
            std::array<u32, 16> words{};
            for (size_t i = 0; i < 8; i++) { words[i] = device(); }

            const u64 steady = static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count());
            const u64 system = static_cast<u64>(std::chrono::system_clock::now().time_since_epoch().count());
            const u64 pid = static_cast<u64>(os::process_id());
            const u64 stack = static_cast<u64>(reinterpret_cast<uintptr_t>(&device));
            const u64 mixed[] = {steady, system, pid, stack};
            for (size_t i = 0; i < 4; i++)
            {
                words[8 + i * 2] = static_cast<u32>(mixed[i]);
                words[8 + i * 2 + 1] = static_cast<u32>(mixed[i] >> 32);
            }

            std::seed_seq seq(words.begin(), words.end());
            return std::mt19937_64(seq);
        }
    } // namespace

    u64 generate()
    {
        static std::mutex mutex;
        static std::mt19937_64 rng = seeded_rng();

        std::scoped_lock lock(mutex);
        u64 guid = 0;
        while (guid == 0) { guid = rng(); }
        return guid;
    }

    std::string to_string(u64 guid)
    {
        char buffer[17] = {};
        const auto [end, ec] = std::to_chars(buffer, buffer + 16, guid, 16);
        const std::string digits(buffer, end);
        return std::string(16 - digits.size(), '0') + digits;
    }

    u64 from_string(std::string_view text)
    {
        if (text.size() != 16) { return 0; }

        u64 guid = 0;
        const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), guid, 16);
        return (ec == std::errc{} && end == text.data() + text.size()) ? guid : 0;
    }
} // namespace tau::guid
