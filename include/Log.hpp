// AI-generated (Claude): std::format based logging functions.

#pragma once

#include "LogCore.hpp"

#include <format>
#include <string_view>
#include <utility>

namespace logging
{
    namespace detail
    {
        void vwrite(Level level, std::string_view format, std::format_args args);
    }

    template<typename... Args>
    void log(Level level, std::format_string<Args...> format, Args &&...args)
    {
        if (enabled(level)) detail::vwrite(level, format.get(), std::make_format_args(args...));
    }

    template<typename... Args>
    void trace(std::format_string<Args...> format, Args &&...args)
    {
        log(Level::Trace, format, std::forward<Args>(args)...);
    }

    template<typename... Args>
    void debug(std::format_string<Args...> format, Args &&...args)
    {
        log(Level::Debug, format, std::forward<Args>(args)...);
    }

    template<typename... Args>
    void info(std::format_string<Args...> format, Args &&...args)
    {
        log(Level::Info, format, std::forward<Args>(args)...);
    }

    template<typename... Args>
    void warn(std::format_string<Args...> format, Args &&...args)
    {
        log(Level::Warn, format, std::forward<Args>(args)...);
    }

    template<typename... Args>
    void error(std::format_string<Args...> format, Args &&...args)
    {
        log(Level::Error, format, std::forward<Args>(args)...);
    }
}
