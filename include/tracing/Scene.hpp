#pragma once

#include "device/Vector.hpp"
#include "tracing/EnvironmentMap.hpp"
#include "tracing/Material.hpp"
#include "tracing/TriangleMesh.hpp"

#include <list>
#include <optional>

struct RenderInfo
{
    float emitter_objects_total_radiant_power;
    float p_nee_choose_env_map;
    float p_nee_choose_uniform;
    int emitter_object_count;
    const int *emitter_objects;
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

