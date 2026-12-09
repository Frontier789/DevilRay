// AI-generated command line parsing (Claude), reviewed by hand before committing.

#pragma once

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

struct CommandLineOptions
{
    std::string image_path;
    std::string output_path = "voronoi.png";
    int point_count = 1300;
    bool plot_points = false;
    bool help_requested = false;
    bool sample_details = false;
};

class CommandLineError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

void printHelp(std::string_view program_name, std::ostream &out = std::cout);

CommandLineOptions parseCommandLine(int argc, char *argv[]);
CommandLineOptions parseCommandLineOrExit(int argc, char *argv[]);
