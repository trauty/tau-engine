#include "tau/audio/buses.h"

#include "tau/audio/mixer.h"

#include <format>

namespace tau::audio
{
    u32 bus_layout_t::find(std::string_view name) const
    {
        for (u32 i = 0; i < buses.size(); i++)
        {
            if (buses[i].name == name) { return i; }
        }
        return NONE;
    }

    bus_layout_t make_layout(const audio_mixer_t& mixer, std::vector<std::string>& problems)
    {
        constexpr u32 NONE = bus_layout_t::NONE;
        const std::vector<bus_desc_t>& buses = mixer.buses;
        const u32 count = static_cast<u32>(buses.size());

        // its place in the list, the first of a name
        const auto named = [&](std::string_view name)
        {
            for (u32 i = 0; i < count; i++)
            {
                if (buses[i].name == name) { return i; }
            }
            return NONE;
        };

        std::vector<bool> open(count, false);
        u32 usable = 0;
        for (u32 i = 0; i < count; i++)
        {
            const std::string& name = buses[i].name;
            if (name.empty()) { problems.push_back(std::format("Bus {} has no name", i + 1)); }
            else if (name == MASTER) { problems.push_back(std::format("'{}' is the bus over all others", MASTER)); }
            else if (named(name) != i) { problems.push_back(std::format("More than one bus is named '{}'", name)); }
            else if (usable == MAX_BUSES - 1)
            {
                problems.push_back(std::format("'{}' is one too many, {} fit", name, MAX_BUSES - 1));
            }
            else
            {
                open[i] = true;
                usable++;
            }
        }

        bus_layout_t out;
        out.buses.reserve(usable + 1);
        out.buses.push_back({.name = std::string(MASTER), .volume = mixer.volume, .gives_way = true});

        const auto add = [&](u32 from, u32 into)
        {
            const bus_desc_t& bus = buses[from];
            open[from] = false;
            out.buses.push_back({
                .name = bus.name,
                .into = into,
                .volume = bus.volume,
                .pitch = bus.pitch,
                .follows_game_time = bus.follows_game_time,
                .gives_way = bus.gives_way,
                .from = from,
            });
        };
        const auto add_below = [&](auto&& self, u32 into) -> void
        {
            for (u32 i = 0; i < count; i++)
            {
                const std::string& parent = buses[i].parent;
                if (!open[i] || (into == 0 ? !parent.empty() && parent != MASTER : parent != out.buses[into].name))
                {
                    continue;
                }
                add(i, into);
                self(self, static_cast<u32>(out.buses.size()) - 1);
            }
        };
        add_below(add_below, 0);

        // into one that is not there, then the rings
        for (const bool rings : {false, true})
        {
            for (u32 i = 0; i < count; i++)
            {
                if (!open[i]) { continue; }
                const u32 parent = named(buses[i].parent);
                if (!rings && parent != NONE && open[parent]) { continue; }
                problems.push_back(
                    rings ? std::format("'{}' goes into itself", buses[i].name)
                          : std::format("'{}' goes into '{}', which is no bus", buses[i].name, buses[i].parent));
                add(i, 0);
                add_below(add_below, static_cast<u32>(out.buses.size()) - 1);
            }
        }

        const auto chosen = [&](const std::string& name, std::string_view what)
        {
            const u32 bus = name.empty() ? 0 : out.find(name);
            if (bus != NONE) { return bus; }
            problems.push_back(std::format("The {} '{}' is no bus", what, name));
            return 0u;
        };
        out.default_bus = chosen(mixer.default_bus, "default bus");
        out.ui_bus = chosen(mixer.ui_bus, "bus of the UI");
        return out;
    }
} // namespace tau::audio
