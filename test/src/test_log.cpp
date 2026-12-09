// AI-generated tests (Claude), reviewed by hand before committing.

#include "Log.hpp"
#include "LogCore.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <format>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace
{
    std::vector<std::string> linesOf(const std::string &text)
    {
        std::vector<std::string> lines;
        std::istringstream stream(text);
        for (std::string line; std::getline(stream, line);) lines.push_back(line);
        return lines;
    }

    struct FormatCounter
    {
        int *format_calls;
    };

    class LoggingTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            logging::setLevel(logging::Level::Trace);
            logging::setThreadName("test");
        }

        void TearDown() override
        {
            logging::setLevel(logging::Level::Info);
        }
    };
}

template<>
struct std::formatter<FormatCounter> : std::formatter<std::string_view>
{
    auto format(const FormatCounter &counter, std::format_context &context) const
    {
        ++*counter.format_calls;
        return std::formatter<std::string_view>::format("counted", context);
    }
};

TEST(LogLevelTest, ParsesEveryLevelNameIgnoringCase)
{
    EXPECT_EQ(logging::parseLevel("trace"), logging::Level::Trace);
    EXPECT_EQ(logging::parseLevel("DEBUG"), logging::Level::Debug);
    EXPECT_EQ(logging::parseLevel("Info"), logging::Level::Info);
    EXPECT_EQ(logging::parseLevel("warn"), logging::Level::Warn);
    EXPECT_EQ(logging::parseLevel("warning"), logging::Level::Warn);
    EXPECT_EQ(logging::parseLevel("error"), logging::Level::Error);
    EXPECT_EQ(logging::parseLevel("off"), logging::Level::Off);
}

TEST(LogLevelTest, RejectsUnknownNames)
{
    EXPECT_EQ(logging::parseLevel(""), std::nullopt);
    EXPECT_EQ(logging::parseLevel("verbose"), std::nullopt);
    EXPECT_EQ(logging::parseLevel("info "), std::nullopt);
}

TEST_F(LoggingTest, LineCarriesTimestampUptimeLevelThreadAndMessage)
{
    ::testing::internal::CaptureStderr();
    logging::info("hello {}", 42);
    const auto output = ::testing::internal::GetCapturedStderr();

    const std::regex line_format(R"(\d{2}:\d{2}:\d{2}\.\d{3} \+\d+\.\d{3}s INFO  \[test\] hello 42\n)");
    EXPECT_TRUE(std::regex_match(output, line_format)) << output;
}

TEST_F(LoggingTest, EveryLevelIsNamedInTheLine)
{
    ::testing::internal::CaptureStderr();
    logging::trace("t");
    logging::debug("d");
    logging::info("i");
    logging::warn("w");
    logging::error("e");
    const auto lines = linesOf(::testing::internal::GetCapturedStderr());

    ASSERT_EQ(lines.size(), 5u);
    EXPECT_NE(lines[0].find(" TRACE [test] t"), std::string::npos) << lines[0];
    EXPECT_NE(lines[1].find(" DEBUG [test] d"), std::string::npos) << lines[1];
    EXPECT_NE(lines[2].find(" INFO  [test] i"), std::string::npos) << lines[2];
    EXPECT_NE(lines[3].find(" WARN  [test] w"), std::string::npos) << lines[3];
    EXPECT_NE(lines[4].find(" ERROR [test] e"), std::string::npos) << lines[4];
}

TEST_F(LoggingTest, MessagesBelowTheLevelAreDropped)
{
    logging::setLevel(logging::Level::Warn);

    ::testing::internal::CaptureStderr();
    logging::debug("hidden");
    logging::info("hidden");
    logging::warn("shown");
    const auto lines = linesOf(::testing::internal::GetCapturedStderr());

    ASSERT_EQ(lines.size(), 1u);
    EXPECT_NE(lines[0].find("shown"), std::string::npos);
}

TEST_F(LoggingTest, OffSilencesEvenErrors)
{
    logging::setLevel(logging::Level::Off);

    ::testing::internal::CaptureStderr();
    logging::error("hidden");
    logging::write(logging::Level::Error, "hidden");
    EXPECT_EQ(::testing::internal::GetCapturedStderr(), "");
}

TEST_F(LoggingTest, DisabledMessagesAreNotFormatted)
{
    int format_calls = 0;
    logging::setLevel(logging::Level::Info);

    ::testing::internal::CaptureStderr();
    logging::debug("{}", FormatCounter{&format_calls});
    EXPECT_EQ(format_calls, 0);

    logging::info("{}", FormatCounter{&format_calls});
    (void)::testing::internal::GetCapturedStderr();
    EXPECT_EQ(format_calls, 1);
}

TEST_F(LoggingTest, TrailingNewlinesAreNotDoubled)
{
    ::testing::internal::CaptureStderr();
    logging::write(logging::Level::Info, "shader log\n\r\n");
    const auto output = ::testing::internal::GetCapturedStderr();

    EXPECT_TRUE(output.ends_with("shader log\n")) << output;
}

TEST_F(LoggingTest, UnnamedThreadsGetDistinctNames)
{
    ::testing::internal::CaptureStderr();
    std::thread([]{ logging::info("from first"); }).join();
    std::thread([]{ logging::info("from second"); }).join();
    const auto lines = linesOf(::testing::internal::GetCapturedStderr());

    ASSERT_EQ(lines.size(), 2u);
    const std::regex thread_name(R"(\[(thread-\d+)\])");
    std::smatch first_match;
    std::smatch second_match;
    ASSERT_TRUE(std::regex_search(lines[0], first_match, thread_name)) << lines[0];
    ASSERT_TRUE(std::regex_search(lines[1], second_match, thread_name)) << lines[1];
    EXPECT_NE(first_match[1].str(), second_match[1].str());
}

TEST_F(LoggingTest, ConcurrentMessagesStayOnTheirOwnLines)
{
    constexpr int thread_count = 8;
    constexpr int messages_per_thread = 200;

    ::testing::internal::CaptureStderr();
    {
        std::vector<std::jthread> threads;
        for (int t = 0; t < thread_count; ++t)
        {
            threads.emplace_back([t]{
                logging::setThreadName(std::format("worker-{}", t));
                for (int i = 0; i < messages_per_thread; ++i) logging::info("message {} of worker {}", i, t);
            });
        }
    }
    const auto lines = linesOf(::testing::internal::GetCapturedStderr());

    ASSERT_EQ(lines.size(), static_cast<size_t>(thread_count * messages_per_thread));

    const std::regex whole_line(R"(\S+ \+\S+s INFO  \[worker-(\d)\] message \d+ of worker (\d))");
    for (const auto &line : lines)
    {
        std::smatch match;
        ASSERT_TRUE(std::regex_match(line, match, whole_line)) << line;
        EXPECT_EQ(match[1].str(), match[2].str()) << line;
    }
}
