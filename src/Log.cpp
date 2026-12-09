// AI-generated (Claude): std::format based logging functions.

#include "Log.hpp"

#include "LogCore.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <format>
#include <iterator>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace logging
{
    namespace
    {
        constexpr std::string_view level_environment_variable = "DEVILRAY_LOG_LEVEL";
        constexpr Level default_level = Level::Info;

        using SteadyClock = std::chrono::steady_clock;
        using SystemClock = std::chrono::system_clock;

        SteadyClock::time_point processStart()
        {
            static const auto start = SteadyClock::now();
            return start;
        }

        [[maybe_unused]] const auto process_start_anchor = processStart();

        std::string &threadName()
        {
            static std::atomic<int> unnamed_thread_count{0};
            thread_local std::string name = std::format("thread-{}", ++unnamed_thread_count);
            return name;
        }

        std::string timeOfDay(SystemClock::time_point now)
        {
            const auto seconds = std::chrono::floor<std::chrono::seconds>(now);
            const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(now - seconds).count();
            const std::time_t calendar_time = SystemClock::to_time_t(seconds);

            std::tm local{};
            localtime_r(&calendar_time, &local);

            return std::format("{:02}:{:02}:{:02}.{:03}", local.tm_hour, local.tm_min, local.tm_sec, milliseconds);
        }

        std::string_view withoutTrailingNewlines(std::string_view message)
        {
            while (message.ends_with('\n') || message.ends_with('\r')) message.remove_suffix(1);
            return message;
        }

        std::string formatLine(Level level, std::string_view message)
        {
            const auto uptime = std::chrono::duration<double>(SteadyClock::now() - processStart()).count();

            return std::format("{} +{:.3f}s {:<5} [{}] {}\n",
                timeOfDay(SystemClock::now()),
                uptime,
                levelName(level),
                threadName(),
                withoutTrailingNewlines(message));
        }

        void output(std::string_view line)
        {
            static std::mutex output_mutex;

            std::scoped_lock lock(output_mutex);
            std::fwrite(line.data(), 1, line.size(), stderr);
            std::fflush(stderr);
        }

        Level levelFromEnvironment()
        {
            const char *value = std::getenv(level_environment_variable.data());
            if (!value) return default_level;

            if (const auto parsed = parseLevel(value)) return *parsed;

            output(formatLine(Level::Warn, std::format(
                "Unknown {} '{}', expected trace, debug, info, warn, error or off. Using {}.",
                level_environment_variable, value, levelName(default_level))));
            return default_level;
        }

        std::atomic<Level> &currentLevel()
        {
            static std::atomic<Level> level{levelFromEnvironment()};
            return level;
        }

        std::string lowercase(std::string_view text)
        {
            std::string result;
            result.reserve(text.size());
            std::ranges::transform(text, std::back_inserter(result), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return result;
        }
    }

    std::optional<Level> parseLevel(std::string_view name)
    {
        const auto lower = lowercase(name);

        if (lower == "trace") return Level::Trace;
        if (lower == "debug") return Level::Debug;
        if (lower == "info") return Level::Info;
        if (lower == "warn" || lower == "warning") return Level::Warn;
        if (lower == "error") return Level::Error;
        if (lower == "off") return Level::Off;

        return std::nullopt;
    }

    std::string_view levelName(Level level)
    {
        switch (level)
        {
            case Level::Trace: return "TRACE";
            case Level::Debug: return "DEBUG";
            case Level::Info: return "INFO";
            case Level::Warn: return "WARN";
            case Level::Error: return "ERROR";
            case Level::Off: return "OFF";
        }

        return "?";
    }

    void setLevel(Level level)
    {
        currentLevel().store(level, std::memory_order::relaxed);
    }

    Level level()
    {
        return currentLevel().load(std::memory_order::relaxed);
    }

    bool enabled(Level level)
    {
        return level != Level::Off && level >= logging::level();
    }

    void setThreadName(std::string_view name)
    {
        threadName() = name;
    }

    void write(Level level, std::string_view message)
    {
        if (!enabled(level)) return;

        try
        {
            output(formatLine(level, message));
        }
        catch (...)
        {
        }
    }

    namespace detail
    {
        void vwrite(Level level, std::string_view format, std::format_args args)
        {
            try
            {
                write(level, std::vformat(format, args));
            }
            catch (...)
            {
            }
        }
    }
}
