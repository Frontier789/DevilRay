#include "Renderer.hpp"

#include "Buffers.hpp"
#include "DebugOptions.hpp"
#include "Image.hpp"
#include "ImageMetadata.hpp"
#include "Log.hpp"
#include "Utils.hpp"
#include "device/Array.hpp"
#include "device/Binning.hpp"
#include "device/Buffer.hpp"
#include "device/DevUtils.hpp"
#include "tracing/Camera.hpp"
#include "tracing/DistributionSamplers.hpp"
#include "tracing/LightSampling.hpp"
#include "tracing/Material.hpp"
#include "tracing/OutputOptions.hpp"
#include "tracing/Path.hpp"
#include "tracing/PixelSampling.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>


namespace
{
    constexpr float NEE_CHOOSE_ENV_MAP_PROBABILITY = 0.0f;
    constexpr float NEE_CHOOSE_UNIFORM_PROBABILITY = 0.25f;
    static_assert(NEE_CHOOSE_ENV_MAP_PROBABILITY + NEE_CHOOSE_UNIFORM_PROBABILITY <= 1.0f);
}

Buffers::Buffers(Size2i resolution)
    : color(resolution.area(), Vec4{0,0,0,0})
    , casts(resolution.area(), 0)
{

}

void Buffers::reset()
{
    color.reset();
    casts.reset();
}

void Buffers::ensureDeviceAllocation()
{
    color.ensureDeviceAllocation();
    casts.ensureDeviceAllocation();
}

uint64_t Buffers::totalCasts() const
{
    const auto ptr = casts.hostPtr();
    const auto total = std::accumulate(ptr, ptr + casts.size(), uint64_t{0});

    return total;
}

Renderer::Renderer(Size2i resolution)
    : m_buffers(resolution)
    , m_wavefront{
        .rays = DeviceBuffer<Ray>::allocate(resolution.area()),
        .current_mat = DeviceBuffer<int>::allocate(resolution.area()),
        .sort_index = DeviceBuffer<int>::allocate(resolution.area()),
      }
    , m_pathVertices{
        .t = DeviceBuffer<float>::allocate(resolution.area()),
        .bsdfPdfPrev = DeviceBuffer<float>::allocate(resolution.area()),
        .throughput = DeviceBuffer<Vec4>::allocate(resolution.area()),
        .prevSpecular = DeviceBuffer<int>::allocate(resolution.area()),
        .ids = DeviceBuffer<TriangleIdentifier>::allocate(resolution.area()),
        .alive = DeviceBuffer<int>::allocate(resolution.area()),
      }
    , m_binning{DeviceBinning::create(resolution.area())}
    , m_totalCasts(0)
    , m_output_options(OutputOptions{.linearity = OutputLinearity::GammaCorrected})
    , m_pixel_sampling(PixelSampling::UniformRandom)
    , m_resolution(resolution)
    , m_pixels(resolution.area())
    , m_device_pixels(DeviceBuffer<uint32_t>::allocate(resolution.area()))
    , m_displayPixels(resolution.area(), 0)
    , m_cuda_randoms(resolution.area())
    , m_renderTimes(20)
{
    logging::debug("Renderer created for {}x{} pixels, max path length {}", resolution.width, resolution.height, Buffers::maxPathLength);
}

void Renderer::createPixels()
{
    OutputLinearity linearity;
    {
        std::scoped_lock guard{m_renderMutex};
        linearity = m_output_options.linearity;
    }

    packPixels(linearity);
    m_device_pixels.copyToHost(m_pixels.data(), m_pixels.size());
}

void Renderer::saveImage(const std::filesystem::path &path)
{
    std::scoped_lock guard{m_displayMutex};

    savePNG(path.string(), m_displayPixels, m_resolution);

    const double pixelCount = static_cast<double>(m_resolution.area());

    ImageMetadata meta;
    meta.totalRayCasts = m_totalCasts;
    meta.raysPerPixel = pixelCount > 0 ? static_cast<double>(m_totalCasts) / pixelCount : 0.0;
    meta.maxPathDepth = Buffers::maxPathLength;
    meta.pixelSampling = m_pixel_sampling == PixelSampling::Center ? "Center" : "UniformRandom";
    meta.outputLinearity =
        m_output_options.linearity == OutputLinearity::Linear ? "Linear" : "GammaCorrected";

    writeImageMetadata(path.string(), meta);
}

const uint32_t *Renderer::getPixels()
{
    std::scoped_lock guard{m_displayMutex};

    return m_displayPixels.data();
}

const Vec4 *Renderer::getRawPixels()
{
    m_buffers.color.updateHostData();

    return m_buffers.color.hostPtr();
}

void Renderer::calculateLightWeights()
{
    const auto materials = m_scene.materials.hostPtr();
    const auto objects = m_scene.objects.hostPtr();
    const auto N = m_scene.objects.size();

    std::vector<float> weights(N, 0);

    float total_radiant_power = 0.0f;
    std::vector<int> emitter_indices;

    for (size_t i=0;i<N;++i)
    {
        const auto matIndex = objects[i].material;

        const auto A = objects[i].surface_area;
        const auto M = radiantExitance(materials[matIndex]);

        weights[i] = A*luminance(M);
        total_radiant_power += weights[i];

        const auto *diffuse = std::get_if<DiffuseMaterial>(&materials[matIndex]);
        if (diffuse && diffuse->isEmissive())
            emitter_indices.push_back(static_cast<int>(i));
    }

    m_emitter_sampler = generateAliasTable(weights);
    m_emitter_sampler.ensureDeviceAllocation();

    m_env_map_sampler = m_scene.environment_map.has_value()
        ? generateAliasTable(m_scene.environment_map->hostView())
        : AliasImageTable::make_empty();
    m_env_map_sampler.ensureDeviceAllocation();

    const auto emitter_count = static_cast<int>(emitter_indices.size());

    const bool has_emitters = emitter_count > 0;
    const bool has_environment_light = m_scene.environment_map.has_value() && !m_env_map_sampler.empty();

    auto &info = m_scene.info;
    info.emitter_objects_total_radiant_power = total_radiant_power;
    info.p_nee_choose_env_map = !has_environment_light ? 0.0f
                              : !has_emitters          ? 1.0f
                              :                          NEE_CHOOSE_ENV_MAP_PROBABILITY;
    info.p_nee_choose_uniform = has_emitters ? NEE_CHOOSE_UNIFORM_PROBABILITY : 0.0f;
    info.emitter_objects = DeviceArray<int>::fromHost(emitter_indices);
    info.emitter_objects.ensureDeviceAllocation();

    logging::info("Scene: {} objects, {} of them emissive (total radiant power {:.3g}), environment map: {}",
        N, emitter_count, total_radiant_power, has_environment_light ? "yes" : "no");
    logging::debug("NEE strategy probabilities: environment map {:.2f}, uniform {:.2f}, by power {:.2f}",
        info.p_nee_choose_env_map, info.p_nee_choose_uniform,
        1.0f - info.p_nee_choose_env_map - info.p_nee_choose_uniform);

    if (!has_emitters && !has_environment_light)
    {
        logging::warn("Scene has no light sources, every render will be black");
    }

    // for (const auto e : m_emitter_sampler.entries.hostSpan())
    // {
    //     logging::debug("  A={}, B={} p_A={} pdf_A={} pdf_B={}", e.A, e.B, e.p_A, e.pdf_A, e.pdf_B);
    // }
}


void Renderer::setDebug(DebugOptions dbg)
{
    std::scoped_lock guard{m_renderMutex};

    m_debug = std::move(dbg);
    m_needsToBeCleared = true;
}

void Renderer::setCamera(Camera cam)
{
    std::scoped_lock guard{m_renderMutex};

    m_camera = std::move(cam);
    m_needsToBeCleared = true;
}

void Renderer::clear()
{
    std::scoped_lock guard{m_renderMutex};

    m_needsToBeCleared = true;
}

void Renderer::setPixelSampling(PixelSampling sampling)
{
    std::scoped_lock guard{m_renderMutex};

    m_pixel_sampling = sampling;
    m_needsToBeCleared = true;
}

void Renderer::setEnvironmentMapIntensityScale(float scale)
{
    std::scoped_lock guard{m_renderMutex};

    m_environment_map_intensity_scale = scale;
    m_needsToBeCleared = true;
}

void Renderer::setOutputOptions(OutputOptions options)
{
    std::scoped_lock guard{m_renderMutex};

    m_output_options = std::move(options);
}

void Renderer::scheduleCpuRender()
{
    throw std::runtime_error("unimplemented");
}

void Renderer::render()
{
    {
        std::scoped_lock guard{m_renderMutex};

        if (m_needsToBeCleared)
        {
            logging::trace("Resetting accumulation");
            m_renderTimes.reset();
            m_buffers.reset();
            m_needsToBeCleared = false;
        }
    }

    m_buffers.ensureDeviceAllocation();
    CUDA_ERROR_CHECK();

    m_scene.ensureDeviceAllocation();
    CUDA_ERROR_CHECK();


    Timer t;
    scheduleDeviceRender();

    createPixels();

    {
        std::scoped_lock guard{m_displayMutex};
        std::memcpy(m_displayPixels.data(), m_pixels.data(), m_pixels.size() * sizeof(uint32_t));
    }
    const auto elapsed_ms = t.elapsedSeconds() * 1000;
    m_renderTimes.add(elapsed_ms);


    m_buffers.casts.updateHostData();
    m_totalCasts = m_buffers.totalCasts();
}
