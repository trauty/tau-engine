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
        // random_device() gives 32 bits: one draw left every process on one of 2^32 sequences
        // several draws plus clocks, pid and a stack address keep two processes apart even if it repeats itself
        std::mt19937_64 seeded_rng()
        {
            std::random_device device;
            std::array<u32_t, 16> words{};
            for (size_t i = 0; i < 8; i++) { words[i] = device(); }

            const u64_t steady = static_cast<u64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
            const u64_t system = static_cast<u64_t>(std::chrono::system_clock::now().time_since_epoch().count());
            const u64_t pid = static_cast<u64_t>(os::process_id());
            const u64_t stack = static_cast<u64_t>(reinterpret_cast<uintptr_t>(&device));
            const u64_t mixed[] = {steady, system, pid, stack};
            for (size_t i = 0; i < 4; i++)
            {
                words[8 + i * 2] = static_cast<u32_t>(mixed[i]);
                words[8 + i * 2 + 1] = static_cast<u32_t>(mixed[i] >> 32);
            }

            std::seed_seq seq(words.begin(), words.end());
            return std::mt19937_64(seq);
        }
    } // namespace

    u64_t generate()
    {
        static std::mutex mutex;
        static std::mt19937_64 rng = seeded_rng();

        std::scoped_lock lock(mutex);
        u64_t guid = 0;
        while (guid == 0) { guid = rng(); }
        return guid;
    }

    std::string to_string(u64_t guid)
    {
        char buffer[17] = {};
        const auto [end, ec] = std::to_chars(buffer, buffer + 16, guid, 16);
        const std::string digits(buffer, end);
        return std::string(16 - digits.size(), '0') + digits;
    }

    u64_t from_string(std::string_view text)
    {
        if (text.size() != 16) { return 0; }

        u64_t guid = 0;
        const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), guid, 16);
        return (ec == std::errc{} && end == text.data() + text.size()) ? guid : 0;
    }
} // namespace tau::guid
