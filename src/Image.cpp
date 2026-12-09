#include "Image.hpp"

#include "Log.hpp"
#include "Utils.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_FAILURE_USERMSG

#include <stb_image.h>
#include <stb_image_write.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

void savePNG(
    const std::string &file_name,
    const std::vector<uint32_t> &pixel_data,
    Size2i resolution
){
    const auto result = stbi_write_png(file_name.c_str(), resolution.width, resolution.height, 4, pixel_data.data(), resolution.width * sizeof(pixel_data[0]));

    if (result == 0)
    {
        logging::warn("Failed to save {}: {}", file_name, stbi_failure_reason());
    }
}

Image4f loadHDR(const std::string &file_name)
{
    Size2i size;
    int components = 0;

    Timer timer;
    const auto data = stbi_loadf(file_name.c_str(), &size.width, &size.height, &components, STBI_rgb_alpha);

    if (!data)
    {
        const auto reason = std::string(stbi_failure_reason());
        throw std::runtime_error("Failed to load " + file_name + ". Reason: " + reason);
    }

    auto img = Image4f::create_uninitialized(size);
    const auto row_pixels = static_cast<size_t>(size.width);
    const auto source = reinterpret_cast<const Vec4 *>(data);
    Vec4 *destination = img.pixels.hostPtr();

    parallel_for(size.height, [&](int row)
    {
        const auto offset = static_cast<size_t>(row) * row_pixels;
        std::memcpy(destination + offset, source + offset, row_pixels * sizeof(Vec4));
    });

    logging::debug("Loaded {} ({}x{}, {} channels) in {:.1f} ms",
        file_name, size.width, size.height, components, timer.elapsedSeconds() * 1000);
    stbi_image_free(data);

    return img;
}

Image1f intensity(const Image4f &image)
{
    auto intens = Image1f::create_uninitialized(image.size);
    const auto data = image.pixels.hostPtr();
    const auto pixel_count = image.size.area();

    std::transform(data, data + pixel_count, intens.pixels.hostPtr(), luminance);

    return intens;
}
