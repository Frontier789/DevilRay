#pragma once

#include "device/Array.hpp"
#include "device/Vector.hpp"
#include "tracing/EnvironmentMap.hpp"
#include "tracing/Material.hpp"
#include "tracing/TriangleMesh.hpp"

#include <list>
#include <optional>

struct RenderInfoView
{
    float emitter_objects_total_radiant_power;
    float p_nee_choose_env_map;
    float p_nee_choose_uniform;
    int emitter_object_count;
    const int *emitter_objects;
};

struct RenderInfo
{
    float emitter_objects_total_radiant_power = 0.0f;
    float p_nee_choose_env_map = 0.0f;
    float p_nee_choose_uniform = 0.0f;

    DeviceArray<int> emitter_objects;

    RenderInfoView view() const;
    RenderInfoView hostView() const;
};

struct Scene
{
    void deleteDeviceMemory();
    void ensureDeviceAllocation();

    RenderInfo info;

    DeviceVector<TriangleMeshView> objects{{}};
    DeviceVector<Material> materials{{}};

    std::list<TriangleMesh> mesh_storage;

    std::optional<EnvironmentMap> environment_map{};
};

