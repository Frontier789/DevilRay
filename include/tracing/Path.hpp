#pragma once

#include "Utils.hpp"
#include "device/Buffer.hpp"

struct TriangleIdentifier
{
    int meshID;
    int triangleID;
};

struct PathVertexDataView
{
    float *t;
    float *bsdfPdfPrev;
    Vec4 *throughput;
    int *prevSpecular;
    TriangleIdentifier *ids;
    int *alive;
};

struct PathVertexData
{
    DeviceBuffer<float> t;
    DeviceBuffer<float> bsdfPdfPrev;
    DeviceBuffer<Vec4> throughput;
    DeviceBuffer<int> prevSpecular;
    DeviceBuffer<TriangleIdentifier> ids;
    DeviceBuffer<int> alive;

    PathVertexDataView view();
};
