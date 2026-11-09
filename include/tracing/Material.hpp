#pragma once

#include "Utils.hpp"

#include "tracing/Medium.hpp"

#include <variant>

struct BaseMaterial
{
    Vec4 debug_color;
};

struct TransparentMaterial : BaseMaterial
{
    Medium inside_medium;
};

struct DiffuseMaterial : BaseMaterial
{
    Vec4 emission;
    Vec4 diffuse_reflectance;

    constexpr bool isEmissive() const 
    {
        return emission.x != 0 ||
               emission.y != 0 ||
               emission.z != 0;
    }
};

using Material = std::variant<TransparentMaterial, DiffuseMaterial>;

inline constexpr Vec4 getDebugColor(const Material &mat)
{
    return std::visit(Overloaded{
        [](const auto &m){ return m.debug_color; },
    }, mat);
}
