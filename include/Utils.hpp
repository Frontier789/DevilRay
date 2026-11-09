#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iosfwd>
#include <limits>
#include <numbers>
#include <thread>
#include <vector>

#ifndef __CUDACC__
    #define __global__
    #define __device__
    #define __host__
    #define HD
#else
    #define HD __host__ __device__
#endif

struct Timer
{
    Timer();

    float elapsedSeconds() const;

private:
    std::chrono::steady_clock::time_point start_time;
};

constexpr float pi = std::numbers::pi_v<float>;

template <typename F>
void parallel_for(int range, const F &func) {
    auto num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 1;

    int chunk_size = (range + num_threads - 1) / num_threads;

    std::vector<std::jthread> threads;

    for (int t = 0; t < num_threads; ++t) {
        int start = t * chunk_size;
        int end = std::min(start + chunk_size, range);

        threads.emplace_back([start, end, &func]{
            for (int i = start; i < end; ++i) {
                func(i);
            }
        });
    }
}


struct ColorRGBA8
{
    uint8_t r;
    uint8_t g;
    uint8_t b;
    uint8_t a;
};

static_assert(sizeof(ColorRGBA8) == sizeof(uint8_t)*4);


struct Vec3
{
    float x;
    float y;
    float z;

    constexpr Vec3 operator-(const Vec3 &v) const {return Vec3{x-v.x, y-v.y, z-v.z};}
    constexpr Vec3 operator+(const Vec3 &v) const {return Vec3{x+v.x, y+v.y, z+v.z};}
    constexpr Vec3 operator*(const Vec3 &v) const {return Vec3{x*v.x, y*v.y, z*v.z};}
    constexpr Vec3 operator*(const float f) const {return Vec3{x*f, y*f, z*f};}
    constexpr Vec3 operator/(const float f) const {return *this*(1.0f/f);}
    constexpr Vec3 operator-() const {return *this*-1.0f;}

    constexpr float length() const {
        return std::sqrt(x*x + y*y + z*z);
    }

    constexpr Vec3 &operator+=(const Vec3 &v) { return *this = *this + v; }

    constexpr Vec3 normalized() const {
        const auto l = length();
        return Vec3{x/l, y/l, z/l};
    }

    constexpr Vec3 cross(const Vec3 &v) const {
        return Vec3{
            y * v.z - z * v.y,
            z * v.x - x * v.z,
            x * v.y - y * v.x,
        };
    }

    constexpr float dot(const Vec3 &v) const {
        return x * v.x + y * v.y + z * v.z;
    }

    constexpr bool anyNan() const {
        return std::isnan(x) || std::isnan(y) || std::isnan(z);
    }

    constexpr Vec3 inv() const {
        return Vec3{1/x, 1/y, 1/z};
    }
};

struct Vec4
{
    float x;
    float y;
    float z;
    float w;

    constexpr Vec4 operator+(const Vec4 &v) const {return Vec4{x+v.x, y+v.y, z+v.z, w+v.w};}
    constexpr Vec4 operator*(const Vec4 &v) const {return Vec4{x*v.x, y*v.y, z*v.z, w*v.w};}
    constexpr Vec4 operator*(const float f) const {return Vec4{x*f, y*f, z*f, w*f};}
    constexpr Vec4 operator/(const float f) const {return *this * (1.0f / f);}

    constexpr Vec4 &operator*=(const Vec4 &v) {return *this = *this * v;}
    constexpr Vec4 &operator+=(const Vec4 &v) {return *this = *this + v;}

    constexpr float max() const {return std::max(std::max(x,y),z);}

    constexpr static Vec4 from(const Vec3 &v, const float f) {
        return Vec4{v.x, v.y, v.z, f};
    }

    constexpr Vec3 xyz() const {
        return Vec3{x, y, z};
    }

    constexpr Vec4 with_alpha(const float a) const {
        return Vec4{x, y, z, a};
    }

    constexpr Vec4 abs() const {
        return Vec4{std::abs(x), std::abs(y), std::abs(z), std::abs(w)};
    }

    constexpr uint32_t to8bitColor() const
    {
        const uint32_t red   = static_cast<uint32_t>(std::clamp<float>(x, 0, 1) * 255) << 0;
        const uint32_t green = static_cast<uint32_t>(std::clamp<float>(y, 0, 1) * 255) << 8;
        const uint32_t blue  = static_cast<uint32_t>(std::clamp<float>(z, 0, 1) * 255) << 16;
        const uint32_t alpha = static_cast<uint32_t>(std::clamp<float>(w, 0, 1) * 255) << 24;

        return red | green | blue | alpha;
    }
};

template<typename T>
struct Vec2
{
    T x;
    T y;

    using type=T;

    constexpr Vec2 operator+(const Vec2 &v) const {return Vec2{x+v.x, y+v.y};}
    constexpr Vec2 operator-(const Vec2 &v) const {return Vec2{x-v.x, y-v.y};}
    constexpr Vec2 operator/(const Vec2 &v) const {return Vec2{x/v.x, y/v.y};}
    constexpr Vec2 operator*(const Vec2 &v) const {return Vec2{x*v.x, y*v.y};}
    constexpr Vec2 operator*(const T &f) const {return Vec2{x*f, y*f};}
    constexpr Vec2 operator/(const T &f) const {return Vec2{x/f, y/f};}

    constexpr float length() const {
        return std::sqrt(x*x + y*y);
    }

    constexpr float length_squared() const {
        return x*x + y*y;
    }

    template<typename F>
    constexpr auto map(F f) -> Vec2<decltype(f(x))>
    {
        return Vec2<decltype(f(x))>{
            .x = f(x),
            .y = f(y),
        };
    }

    template<typename U>
    constexpr U as() const
    {
        return U(static_cast<U::type>(x), static_cast<U::type>(y));
    }

    template<typename U>
    constexpr operator Vec2<U>() const
    {
        return as<Vec2<U>>();
    }

    constexpr Vec2 min(const Vec2 &limits)
    {
        return Vec2{
            .x = std::min(x, limits.x),
            .y = std::min(y, limits.y),
        };
    }
};

using Vec2i = Vec2<int>;
using Vec2f = Vec2<float>;

template<typename T>
struct Size2
{
    T width;
    T height;

    constexpr Size2 operator/(const T &v) const {return Size2{width / v, height / v};}
    constexpr Size2 operator*(const T &v) const {return Size2{width * v, height * v};}
    constexpr T area() const {return width * height;}
    constexpr Vec2<T> toVec() const { return Vec2<T>{.x = width, .y = height}; }

    constexpr bool valid_index(const Vec2<T> &p) const
    {
        return p.x >= T{0} && p.y >= T{0} && p.x < width && p.y < height;
    }

    constexpr int linear_index(const Vec2<T> &p) const
    {
        return p.y * width + p.x;
    }
};

using Size2i = Size2<int>;
using Size2f = Size2<float>;

#ifdef min
#undef min
#endif

#ifdef max
#undef max
#endif
struct AABB
{
    Vec3 min;
    Vec3 max;

    static constexpr AABB empty() {
        const auto float_max = std::numeric_limits<float>::max();
        return AABB{.min=Vec3{float_max, float_max, float_max}, .max=Vec3{-float_max, -float_max, -float_max}};
    }

    constexpr AABB extend(const Vec3 &p) const {
        AABB box = *this;

        box.min.x = std::min(box.min.x, p.x);
        box.min.y = std::min(box.min.y, p.y);
        box.min.z = std::min(box.min.z, p.z);

        box.max.x = std::max(box.max.x, p.x);
        box.max.y = std::max(box.max.y, p.y);
        box.max.z = std::max(box.max.z, p.z);

        return box;
    }
};

struct Ray
{
    Vec3 p;
    Vec3 v;
};

std::ostream &operator<<(std::ostream &os, const ColorRGBA8 &color);
std::ostream &operator<<(std::ostream &os, const Vec4 &vec);
std::ostream &operator<<(std::ostream &os, const Vec3 &vec);
std::ostream &operator<<(std::ostream &os, const Ray &ray);

template<typename T>
std::ostream &operator<<(std::ostream &os, const Size2<T> &size) {
    os << "(" << size.width << ", " << size.height << ")";
    return os;
}

template<typename T>
std::ostream &operator<<(std::ostream &os, const Vec2<T> &vec) {
    os << "(" << vec.x << ", " << vec.y << ")";
    return os;
}

template<class... Ts> struct Overloaded : Ts... { using Ts::operator()...; };
template<class... Ts> Overloaded(Ts...) -> Overloaded<Ts...>;


inline constexpr float triangleArea(const Vec3 &A, const Vec3 &B, const Vec3 &C)
{
    const auto u = A - B;
    const auto v = A - C;

    return u.cross(v).length() / 2;
}

inline constexpr float luminance(const Vec4 &linear_rgb)
{
    return 0.2126f * linear_rgb.x + 0.7152f * linear_rgb.y + 0.0722f * linear_rgb.z;
}

inline constexpr float powerHeuristic(const float pdf_0, const float pdf_1)
{
    return pdf_0*pdf_0 / (pdf_0*pdf_0 + pdf_1*pdf_1);
}

inline constexpr float areaToSolidAngle(Vec3 from, Vec3 to, Vec3 to_n)
{
    const auto diff = to - from;
    const auto distance_squared = diff.dot(diff);

    const auto dir = diff.normalized();

    const auto cos_theta = std::abs(dir.dot(to_n));
    if (cos_theta < 1e-6f) return 0.0f;

    return distance_squared / cos_theta;
}

inline constexpr float cosineWeightedHemisphereDirPdf(Vec3 direction, Vec3 normal)
{
    const auto cos_phi = direction.dot(normal);
    return cos_phi > 0 ? cos_phi / pi : 0.0f;
}

inline constexpr float cosineWeightedHemispherePdf(Vec3 current_vertex_position, Vec3 next_vertex_position, Vec3 normal)
{
    const auto dir = (next_vertex_position - current_vertex_position).normalized();

    return cosineWeightedHemisphereDirPdf(dir, normal);
}

struct SphericalAngles
{
    float azimuth;
    float elevation;

    constexpr Vec2f toVec() const {
        return Vec2f{
            .x = azimuth,
            .y = elevation,
        };
    }
};

inline constexpr SphericalAngles directionToSphericalAngles(const Vec3 &direction)
{
    const auto &d = direction;

    const float elevation = std::atan2(d.y, std::sqrt(d.x*d.x + d.z*d.z));

    float azimuth = std::atan2(d.x, d.z);
    if (azimuth < 0.0f) azimuth += 2*pi;
    if (azimuth >= 2*pi) azimuth = 0.0f;

    return SphericalAngles{.azimuth = azimuth, .elevation = elevation};
}

inline constexpr float invOr0(const float value)
{
    return value ? 1.f / value : 0.f;
}
