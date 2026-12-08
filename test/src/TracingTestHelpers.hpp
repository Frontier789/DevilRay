// AI-generated test helpers (Claude), reviewed by hand before committing.

#pragma once

#include "Transform.hpp"
#include "Utils.hpp"
#include "VectorAssertions.hpp"
#include "models/BBH.hpp"
#include "models/Mesh.hpp"
#include "tracing/DistributionSamplers.hpp"
#include "tracing/TriangleMesh.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace test
{
    // Reproducible RNG exposing the `.rnd()` interface every sampler expects.
    struct DeterministicRng
    {
        std::mt19937 generator;
        std::uniform_real_distribution<float> distribution{0.0f, 1.0f};

        explicit DeterministicRng(uint32_t seed = 0xC0FFEEu) : generator(seed) {}

        float rnd() { return distribution(generator); }
    };

    // RNG that replays preset values, then keeps returning the final one.
    struct ScriptedRng
    {
        std::vector<float> values;
        size_t cursor = 0;

        float rnd()
        {
            const float value = values[std::min(cursor, values.size() - 1)];
            ++cursor;
            return value;
        }
    };

    inline std::vector<float> triangleAreasOf(const Mesh &mesh)
    {
        std::vector<float> areas;
        for (const auto &tri : mesh.triangles)
        {
            areas.push_back(triangleArea(
                mesh.points[tri.a.pi], mesh.points[tri.b.pi], mesh.points[tri.c.pi]));
        }
        return areas;
    }

    inline float totalTriangleArea(const Mesh &mesh)
    {
        float total = 0.0f;
        for (const float area : triangleAreasOf(mesh)) total += area;
        return total;
    }

    // Owns a mesh and its acceleration structure, and exposes a TriangleMeshView whose
    // pointers reference host memory so the intersection code runs on the CPU.
    struct HostObject
    {
        Mesh mesh;
        BBH bbh;
        AliasTable triangle_sampler;
        Transform transform{};
        int material = 0;

        TriangleMeshView hostView()
        {
            TriangleMeshView object{};
            object.points = mesh.points.data();
            object.normals = mesh.normals.data();
            object.triangles = mesh.triangles.data();
            object.triangle_count = static_cast<int>(mesh.triangles.size());
            object.model_to_world = transform;
            object.material = material;
            object.triangle_sampler = triangle_sampler.hostView();
            // Same world-area rule as TriangleMeshView::setScale; the light-sampling pdfs read it.
            const auto &s = transform.s;
            const float volume = s.x * s.y * s.z;
            object.base_surface_area = totalTriangleArea(mesh);
            object.surface_area = object.base_surface_area * std::cbrt(volume * volume);
            object.bbh = bbh.hostView();
            return object;
        }
    };

    // generateSimpleBBH reorders mesh.triangles, so the area-weighted sampler is
    // built afterwards to stay consistent with the post-sort triangle layout.
    inline HostObject makeHostObject(Mesh mesh, bool withTriangleSampler = false)
    {
        BBH bbh = generateSimpleBBH(mesh);

        AliasTable sampler{};
        if (withTriangleSampler)
            sampler = generateAliasTable(triangleAreasOf(mesh));

        return HostObject{
            .mesh = std::move(mesh),
            .bbh = std::move(bbh),
            .triangle_sampler = std::move(sampler),
        };
    }

    // Single triangle on the XY plane: A(0,0,0) B(1,0,0) C(0,1,0).
    // Single-element members below use push_back rather than `= {...}`: at -O3
    // (nvcc's host pass for .cu tests) GCC misreads vector::operator=(initializer_list)
    // for a 1-element list as an out-of-bounds memcpy (-Wstringop-overread false positive).
    inline Mesh unitTriangleMesh()
    {
        Mesh mesh;
        mesh.name = "unit-triangle";
        mesh.points = {Vec3{0, 0, 0}, Vec3{1, 0, 0}, Vec3{0, 1, 0}};
        mesh.normals.push_back(Vec3{0, 0, 1});
        mesh.triangles.push_back(Triangle{.a = {0, 0}, .b = {1, 0}, .c = {2, 0}});
        return mesh;
    }

    // A flat triangle parallel to the XY plane at the given z, large enough to
    // cover the origin column. Useful as an occluder or stacked hit target.
    inline Mesh flatTriangleAtZ(float z)
    {
        Mesh mesh;
        mesh.name = "flat-triangle";
        mesh.points = {Vec3{-1, -1, z}, Vec3{3, -1, z}, Vec3{-1, 3, z}};
        mesh.normals.push_back(Vec3{0, 0, 1});
        mesh.triangles.push_back(Triangle{.a = {0, 0}, .b = {1, 0}, .c = {2, 0}});
        return mesh;
    }

    // A square in the z=0 plane spanning [-half, half]^2, split into two triangles.
    inline Mesh squareMeshXY(float half)
    {
        Mesh mesh;
        mesh.name = "square";
        mesh.points = {
            Vec3{-half, -half, 0},
            Vec3{half, -half, 0},
            Vec3{half, half, 0},
            Vec3{-half, half, 0},
        };
        mesh.normals.push_back(Vec3{0, 0, 1});
        mesh.triangles = {
            Triangle{.a = {0, 0}, .b = {1, 0}, .c = {2, 0}},
            Triangle{.a = {0, 0}, .b = {2, 0}, .c = {3, 0}},
        };
        return mesh;
    }
}
