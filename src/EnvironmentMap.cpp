#include "tracing/EnvironmentMap.hpp"

#include "Utils.hpp"

#include <cstddef>
#include <numeric>
#include <vector>

EnvironmentMapView EnvironmentMap::view()
{
    return EnvironmentMapView{
        .intensity_multiplier = intensity_multiplier,
        .total_intensity = total_intensity,
        .panorama_image = panorama_image.view()
    };
}

EnvironmentMapView EnvironmentMap::hostView()
{
    return EnvironmentMapView{
        .intensity_multiplier = intensity_multiplier,
        .total_intensity = total_intensity,
        .panorama_image = panorama_image.hostView()
    };
}

EnvironmentMap EnvironmentMap::from_image(Image4f image, float intensity_multiplier)
{
    const auto s = image.size;
    const auto pixels = image.pixels.hostSpan();

    std::vector<double> row_sums(s.height, 0.0);
    parallel_for(s.height, [&](int i)
    {
        const auto row = pixels.subspan(static_cast<size_t>(s.width) * i, s.width);
        const auto row_luminance = std::accumulate(row.begin(), row.end(), 0.0,
            [](double sum, const Vec4 &pixel) { return sum + luminance(pixel); });
        row_sums[i] = row_luminance * envMapRowWeight(i, s.height);
    });
    const auto total_intensity = static_cast<float>(std::accumulate(row_sums.begin(), row_sums.end(), 0.0));

    return EnvironmentMap{
        .intensity_multiplier = intensity_multiplier,
        .total_intensity = total_intensity,
        .panorama_image = std::move(image),
    };
}
