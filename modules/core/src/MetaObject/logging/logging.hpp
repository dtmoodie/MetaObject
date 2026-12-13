#ifndef MO_CORE_LOGGING_HPP
#define MO_CORE_LOGGING_HPP

#include <MetaObject/detail/Export.hpp>
#if !(defined(__GNUC__) && __GNUC__ == 4 && defined(__NVCC__))
#include <spdlog/fmt/fmt.h>
#include <spdlog/fmt/ostr.h>
#include <spdlog/spdlog.h>
// fmt 10+ moved range (vector/map/...) and std::pair/tuple formatting out of
// the default headers; MO_LOG call sites pass containers, so pull them in.
#include <spdlog/fmt/bundled/ranges.h>
#include <spdlog/fmt/bundled/std.h>

#include <type_traits>

namespace mo
{
    struct BufferFlags;
    struct ParamFlags;
    struct UpdateFlags;
    class Time;
    class TypeInfo;
    struct Header;
}

namespace fmt
{
    // fmt 12 (bundled with spdlog 1.17) no longer formats C++ enum types
    // implicitly; restore the previous behavior (format through the
    // underlying type) for the enums passed to log statements.
    template <typename E, typename Char>
    struct formatter<
        E, Char, std::enable_if_t<std::is_enum<E>::value>>
        : formatter<std::underlying_type_t<E>, Char>
    {
    };

    // spdlog 1.x bundles fmt 9+, which no longer formats types with an
    // ostream operator<< implicitly; opt in per type. (ParamFlags gets its
    // operator<< from ct::EnumBitset; the others from MetaObject/core/Enums
    // and MetaObject/detail/TypeInfo.)
    template <>
    struct formatter<mo::BufferFlags> : ostream_formatter
    {
    };

    template <>
    struct formatter<mo::ParamFlags> : ostream_formatter
    {
    };

    template <>
    struct formatter<mo::UpdateFlags> : ostream_formatter
    {
    };

    template <>
    struct formatter<mo::TypeInfo> : ostream_formatter
    {
    };

    template <>
    struct formatter<mo::Time> : ostream_formatter
    {
    };

    template <>
    struct formatter<mo::Header> : ostream_formatter
    {
    };
} // namespace fmt
#endif
#include "logging_macros.hpp"
#include <sstream>

struct SystemTable;
namespace mo
{
    MO_EXPORTS void initLogging();

    MO_EXPORTS spdlog::details::registry& getLoggerRegistry();
    MO_EXPORTS spdlog::details::registry& getLoggerRegistry(SystemTable& table);
    MO_EXPORTS spdlog::logger& getDefaultLogger();
    MO_EXPORTS std::shared_ptr<spdlog::logger> getLogger();

} // namespace mo
#endif // MO_CORE_LOGGING_HPP
