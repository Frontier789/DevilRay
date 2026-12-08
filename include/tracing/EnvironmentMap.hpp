#pragma once

#include "Image.hpp"
#include "Utils.hpp"

#include <cmath>

inline HD float envMapRowWeight(int row, int height)
{
    return std::sin((row + 0.5f) / height * pi);
}

struct EnvironmentMapView;

struct EnvironmentMap
{
    float intensity_multiplier = 1.0f;
    float total_intensity = 0.0f;

    Image4f panorama_image;
    
    EnvironmentMapView view();
    EnvironmentMapView hostView();

    static EnvironmentMap from_image(Image4f image, float intensity_multiplier = 1.0f);
};

struct EnvironmentMapView
{
    float intensity_multiplier = 1.0f;
    float total_intensity = 0.0f;

    ImageView4f panorama_image;
};


