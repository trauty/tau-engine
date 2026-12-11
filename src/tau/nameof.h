#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace tau
{
    namespace nameof_detail
    {
        constexpr std::string_view bracketed(std::string_view sig)
        {
            const std::size_t begin = sig.find(" = ");
            const std::size_t end = sig.rfind(']');

            if (begin == std::string_view::npos || end == std::string_view::npos || end <= begin + 3) { return {}; }

            return sig.substr(begin + 3, end - begin - 3);
        }

        constexpr std::string_view unqualified(std::string_view qualified)
        {
            const std::size_t sep = qualified.rfind("::");
            return sep == std::string_view::npos ? qualified : qualified.substr(sep + 2);
        }

        template <auto V>
        constexpr std::string_view value_sig()
        { return __PRETTY_FUNCTION__; }

        template <typename T>
        constexpr std::string_view type_sig()
        { return __PRETTY_FUNCTION__; }

        constexpr std::string_view ANONYMOUS = "(anonymous namespace)";

        // a qualified type name as its key, written to out (null: counted): the engine's scopes (tau and those inside)
        // and anonymous namespaces dropped, other namespaces kept; template arguments as they are
        constexpr std::size_t write_key(std::string_view qualified, char* out)
        {
            std::size_t n = 0;
            const auto put = [&](std::string_view text)
            {
                for (const char c : text)
                {
                    if (out) { out[n] = c; }
                    n++;
                }
            };

            // the scope ends at the last "::" ahead of the name's template arguments
            const std::size_t sep = qualified.substr(0, qualified.find('<')).rfind("::");
            if (sep == std::string_view::npos)
            {
                put(qualified);
                return n;
            }

            std::string_view scope = qualified.substr(0, sep);
            bool first = true;
            while (!scope.empty())
            {
                const std::size_t end = scope.find("::");
                const std::string_view part = scope.substr(0, end);
                scope = end == std::string_view::npos ? std::string_view{} : scope.substr(end + 2);
                if (part == ANONYMOUS) { continue; }
                if (first && part == "tau") { break; }
                if (!first) { put("::"); }
                put(part);
                first = false;
            }
            if (!first) { put("::"); }
            put(qualified.substr(sep + 2));
            return n;
        }

        template <typename T>
        constexpr std::string_view qualified_name()
        { return bracketed(type_sig<T>()); }
    } // namespace nameof_detail

    template <auto MemberPtr>
    constexpr std::string_view member_name()
    { return nameof_detail::unqualified(nameof_detail::bracketed(nameof_detail::value_sig<MemberPtr>())); }

    template <auto EnumValue>
    constexpr std::string_view enum_name()
    {
        const std::string_view qualified = nameof_detail::bracketed(nameof_detail::value_sig<EnumValue>());

        if (qualified.empty() || qualified.front() == '(') { return {}; }

        return nameof_detail::unqualified(qualified);
    }

    template <std::size_t N>
    struct fixed_name_t
    {
        std::array<char, N + 1> buffer{};

        constexpr fixed_name_t() = default;
        constexpr explicit fixed_name_t(std::string_view text)
        {
            for (std::size_t i = 0; i < N; ++i) { buffer[i] = text[i]; }
            buffer[N] = '\0';
        }

        constexpr const char* c_str() const { return buffer.data(); }
        constexpr std::string_view view() const { return std::string_view(buffer.data(), N); }
    };

    template <auto MemberPtr>
    inline constexpr auto member_label = fixed_name_t<member_name<MemberPtr>().size()>{member_name<MemberPtr>()};

    // what saved data names a reflected type by: its name in the engine's scopes, else qualified (game::state_t)
    template <typename T>
    inline constexpr auto type_key_text = []
    {
        constexpr std::string_view qualified = nameof_detail::qualified_name<T>();
        fixed_name_t<nameof_detail::write_key(qualified, nullptr)> out;
        nameof_detail::write_key(qualified, out.buffer.data());
        return out;
    }();

    template <typename T>
    constexpr std::string_view type_key()
    { return type_key_text<T>.view(); }

    template <auto EnumValue>
    inline constexpr auto enum_label = fixed_name_t<enum_name<EnumValue>().size()>{enum_name<EnumValue>()};

    namespace nameof_detail
    {
        namespace probe
        {
            struct outer_t
            {
                int alpha;
                bool beta;
            };

            enum class kind_e : unsigned char
            {
                FIRST,
                SECOND
            };

            template <typename T>
            struct box_t
            {
                struct inner_t
                {
                };
            };

            static_assert(member_name<&outer_t::alpha>() == "alpha");
            static_assert(member_name<&outer_t::beta>() == "beta");
            static_assert(type_key<outer_t>() == "outer_t");
            static_assert(type_key<kind_e>() == "kind_e");
            static_assert(type_key<box_t<outer_t>>() == "box_t<tau::nameof_detail::probe::outer_t>");
            static_assert(type_key<box_t<int>::inner_t>() == "box_t<int>::inner_t");
            static_assert(enum_name<kind_e::FIRST>() == "FIRST");
            static_assert(enum_name<kind_e::SECOND>() == "SECOND");
            static_assert(enum_name<static_cast<kind_e>(7)>().empty());

            static_assert(member_label<&outer_t::alpha>.view() == "alpha");
            static_assert(type_key_text<outer_t>.view() == "outer_t");
            static_assert(write_key("game::(anonymous namespace)::state_t", nullptr) == 13);
            static_assert(write_key("ai::state_t", nullptr) == 11);
            static_assert(write_key("(anonymous namespace)::state_t", nullptr) == 7);
            static_assert(write_key("tau::renderer::gi_settings_t", nullptr) == 13);
            static_assert(write_key("state_t", nullptr) == 7);
            static_assert(enum_label<kind_e::SECOND>.view() == "SECOND");
        } // namespace probe
    } // namespace nameof_detail
} // namespace tau
