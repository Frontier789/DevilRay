// AI-generated (Claude): logging core without <format>, so CUDA translation units can use it.

#pragma once

#include <optional>
#include <string_view>

namespace logging
{
    enum class Level
    {
        Trace,
        Debug,
        Info,
        Warn,
        Error,
        Off,
    };

    std::optional<Level> parseLevel(std::string_view name);
    std::string_view levelName(Level level);

    void setLevel(Level level);
    Level level();
    bool enabled(Level level);

    void setThreadName(std::string_view name);

    void write(Level level, std::string_view message);
}
