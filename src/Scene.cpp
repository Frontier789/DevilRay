
#include "tracing/Scene.hpp"

void Scene::deleteDeviceMemory()
{
    materials.deleteDeviceMemory();
    objects.deleteDeviceMemory();
    info.emitter_objects.deleteDeviceMemory();
}

void Scene::ensureDeviceAllocation()
{
    materials.ensureDeviceAllocation();
    objects.ensureDeviceAllocation();
    info.emitter_objects.ensureDeviceAllocation();
}

RenderInfoView RenderInfo::view() const
{
    return RenderInfoView{
        .emitter_objects_total_radiant_power = emitter_objects_total_radiant_power,
        .p_nee_choose_env_map = p_nee_choose_env_map,
        .p_nee_choose_uniform = p_nee_choose_uniform,
        .emitter_object_count = static_cast<int>(emitter_objects.size()),
        .emitter_objects = emitter_objects.devicePtr(),
    };
}

RenderInfoView RenderInfo::hostView() const
{
    return RenderInfoView{
        .emitter_objects_total_radiant_power = emitter_objects_total_radiant_power,
        .p_nee_choose_env_map = p_nee_choose_env_map,
        .p_nee_choose_uniform = p_nee_choose_uniform,
        .emitter_object_count = static_cast<int>(emitter_objects.size()),
        .emitter_objects = emitter_objects.hostPtr(),
    };
}