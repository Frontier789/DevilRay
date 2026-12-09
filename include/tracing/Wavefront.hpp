#pragma once

#include "Utils.hpp"
#include "device/Buffer.hpp"

struct WavefrontDataView
{
    Ray *rays;
    int *current_mat;
    int *sort_index;
};

struct WavefrontData
{
    DeviceBuffer<Ray> rays;
    DeviceBuffer<int> current_mat;
    DeviceBuffer<int> sort_index;

    WavefrontDataView view();
};
