// AI-generated (Claude): moved out of the header, logic unchanged.

#include "tracing/Wavefront.hpp"

WavefrontDataView WavefrontData::view()
{
    return WavefrontDataView{
        .rays = rays.devicePtr(),
        .current_mat = current_mat.devicePtr(),
        .sort_index = sort_index.devicePtr(),
    };
}
