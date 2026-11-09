#pragma once

#include "Utils.hpp"
#include "tracing/DistributionSamplers.hpp"
#include "tracing/Intersection.hpp"
#include "tracing/LightSampling.hpp"
#include "tracing/Material.hpp"
#include "tracing/Scene.hpp"
#include "tracing/TriangleMesh.hpp"

#include <cmath>
#include <span>

struct MisPdfs {
    float bsdf_pdf;
    float nee_pdf;
};

inline HD float computeNeePdf(
    const Vec3 &prevPos,
    const Vec3 &pos,
    const Vec3 &normal,
    const Material &material,
    const RenderInfo &info,
    const float object_emissive_area)
{
    const auto next_radiant_exitance = luminance(radiantExitance(material));
    const auto pdf_power_based = next_radiant_exitance * invOr0(info.emitter_objects_total_radiant_power);

    const auto pdf_uniform = invOr0(object_emissive_area * info.emitter_object_count);

    const auto p_power_based = 1 - info.p_nee_choose_env_map - info.p_nee_choose_uniform;
    const float p_uniform = info.p_nee_choose_uniform;

    return (pdf_power_based * p_power_based + pdf_uniform * p_uniform) * areaToSolidAngle(prevPos, pos, normal);
}

inline HD Vec4 misWeightedEmission(
    const Vec4 &emission,
    const Vec4 &throughput,
    bool prev_bounce_specular,
    MisPdfs path_pdfs)
{
    if (prev_bounce_specular) {
        return emission * throughput;
    } else if (path_pdfs.bsdf_pdf + path_pdfs.nee_pdf > 0) {
        return emission * throughput * powerHeuristic(path_pdfs.bsdf_pdf, path_pdfs.nee_pdf);
    }
    return Vec4{0,0,0,0};
}

struct LightSample
{
    Vec3 p;
    Vec3 n;
    int mat;
    float pdf;
};

#pragma nv_exec_check_disable
template<typename Rng>
HD LightSample samplePointOnLights(
    std::span<const TriangleMeshView> objects,
    std::span<const Material> materials,
    AliasTableView light_table,
    const RenderInfo &info,
    Rng &rng)
{
    const auto choose_uniform = info.emitter_object_count > 0 && info.p_nee_choose_uniform > 0 && rng.rnd() < info.p_nee_choose_uniform;

    int object_index;
    if (choose_uniform)
    {
        const auto idx = uniformIndexSample(info.emitter_object_count, rng);
        object_index = info.emitter_objects[idx];
    }
    else
    {
        const auto obj = sample(light_table, rng);
        object_index = obj.index;
    }

    const auto &object = objects[object_index];
    const auto mat = object.material;
    const auto &material = materials[mat];

    const auto p_power_choose_this = object.surface_area * luminance(radiantExitance(material)) * invOr0(info.emitter_objects_total_radiant_power);
    const auto p_uniform_choose_this = invOr0(info.emitter_object_count);

    const auto object_pdf = 
        p_uniform_choose_this * info.p_nee_choose_uniform + 
        p_power_choose_this * (1 - info.p_nee_choose_uniform - info.p_nee_choose_env_map);

    // printf("Chose light %d\n", index);

    const auto [i, triangle_pdf] = sample(object.triangle_sampler, rng);

    const auto triangle = object.triangles[i];
    const auto A = object.points[triangle.a.pi];
    const auto B = object.points[triangle.b.pi];
    const auto C = object.points[triangle.c.pi];

    const auto p = uniformTriangleSample(A, B, C, rng);

    const auto Aw = A * object.model_to_world.s;
    const auto Bw = B * object.model_to_world.s;
    const auto Cw = C * object.model_to_world.s;

    const auto perp = (Aw - Bw).cross(Aw - Cw);
    const auto perp_length = perp.length();
    const auto n = perp / perp_length;
    const auto world_triangle_area = perp_length / 2.0f;

    return LightSample{
        .p = object.model_to_world.applyToPoint(p),
        .n = n,
        .mat = mat,
        .pdf = object_pdf * triangle_pdf / world_triangle_area,
    };
}

inline HD Vec4 evaluateDirectLighting(
    const Vec3 &surface_pos,
    const Vec3 &surface_normal,
    const Vec4 &diffuse_reflectance,
    const LightSample &light_sample,
    const Vec4 &light_emission,
    std::span<const TriangleMeshView> objects
)
{
    if (occludedScene(surface_pos, light_sample.p, objects))
        return Vec4{0,0,0,0};

    const auto distance = (light_sample.p - surface_pos).length();
    const auto w_light = (light_sample.p - surface_pos) / distance;

    const auto brdf = diffuse_reflectance / pi;

    const auto cos_at_surface = w_light.dot(surface_normal);
    const auto cos_at_light   = w_light.dot(light_sample.n);

    if (cos_at_surface <= 0)
        return Vec4{0,0,0,0};

    const auto geometric_term = cos_at_surface * std::abs(cos_at_light) / (distance * distance);
    return light_emission * brdf * geometric_term / light_sample.pdf;
}
