#include "Renderer.hpp"
#include "device/DevUtils.hpp"
#include "tracing/OutputOptions.hpp"
#include "tracing/PathGeneration.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include <mutex>
#include <optional>


// Bumps the sample counter (the .w channel of the progressive accumulation
// buffer) once per frame. Radiance is summed into .xyz by the shade kernel
// across every bounce; the sample count must advance exactly once per frame.
__global__ void accumulateSampleCount(Vec4 *colors, int path_count)
{
    int idx = KERNEL_IDX(path_count);
    colors[idx].w += 1;
}

// void checkAliveRatio(int depth, int it, Size2i resolution, const DeviceBuffer<TriangleIdentifier> &gpuIds)
// {
//     const auto ids = gpuIds.toHost();
//     const auto invalids = std::ranges::count_if(ids, [](TriangleIdentifier id){return id.valid();});
//     const auto aliveRatio = static_cast<float>(invalids) / ids.size();

//     std::vector<uint32_t> pixels(ids.size());

//     for (int i=0;i<resolution.area();++i) {
//         Vec4 color = ids[i].valid() ? Vec4{0,0,0,1} : Vec4{1,0,0,1};
//         pixels[i] = color.to8bitColor();
//     }

//     savePNG("dead_paths/dead_at_depth_" + std::to_string(it) + "_" + std::to_string(depth) + ".png", pixels, resolution);

//     std::cout << "At " << depth << " alive: " << static_cast<int>(aliveRatio*1000)/10.0f << "%" << std::endl;
// }

inline HD uint32_t encodeOutputChannel(float linear, OutputLinearity linearity)
{
    const float c = std::clamp(linear, 0.0f, 1.0f);

    float encoded = c;
    if (linearity == OutputLinearity::GammaCorrected)
    {
        encoded = c < 0.0031308f ? c * 12.92f : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
    }

    return static_cast<uint32_t>(roundf(encoded * 255.0f));
}

__global__ void packDisplayPixels(const Vec4 *colors, uint32_t *pixels, Size2i resolution, OutputLinearity linearity)
{
    const int idx = KERNEL_IDX(resolution.area());

    const int x = idx % resolution.width;
    const int y = idx / resolution.width;
    const int flipped_y = resolution.height - y - 1;

    const auto pix = colors[idx];
    const auto mean = pix.w == 0 ? Vec4{0, 0, 0, 0} : Vec4{pix.x / pix.w, pix.y / pix.w, pix.z / pix.w, 0};

    pixels[x + flipped_y * resolution.width] =
        (encodeOutputChannel(mean.x, linearity) <<  0) |
        (encodeOutputChannel(mean.y, linearity) <<  8) |
        (encodeOutputChannel(mean.z, linearity) << 16) |
        (255u << 24);
}

void Renderer::packPixels(OutputLinearity linearity)
{
    constexpr int blockSize = 256;
    const int pixel_count = m_resolution.area();
    const int gridSize = (pixel_count + blockSize - 1) / blockSize;

    packDisplayPixels<<<gridSize, blockSize>>>(
        m_buffers.color.devicePtr(), m_device_pixels.devicePtr(), m_resolution, linearity);

    CUDA_ERROR_CHECK();
}

void Renderer::scheduleDeviceRender()
{
    const int path_count = m_resolution.area();

    Camera localCamera;
    PixelSampling localPixelSampling;
    DebugOptions localDebug;
    float localEnvironmentMapIntensityScale;

    {
        std::scoped_lock guard{m_renderMutex};
        localCamera = m_camera;
        localPixelSampling = m_pixel_sampling;
        localDebug = m_debug;
        localEnvironmentMapIntensityScale = m_environment_map_intensity_scale;
    }

    const auto objects = m_scene.objects.deviceSpan();
    const auto materials = m_scene.materials.deviceSpan();
    const auto light_table = m_emitter_sampler.view();
    const auto render_info = m_scene.info.view();
    const auto env_map_sampler = m_env_map_sampler.view();
    auto environment_map = m_scene.environment_map ? m_scene.environment_map->view() : EnvironmentMapView{};

    environment_map.intensity_multiplier *= localEnvironmentMapIntensityScale;

    const auto wavefront = m_wavefront.view();
    const auto vertex = m_pathVertices.view();
    RenderBuffersView output{
        .colors = m_buffers.color.devicePtr(),
        .resolution = m_resolution,
    };

    constexpr int blockSize = 256;
    const int gridSize = (path_count + blockSize - 1) / blockSize;

    curandState *rand = m_cuda_randoms.devicePtr();
    uint32_t *casts = m_buffers.casts.devicePtr();
    int *num_selected = m_binning.num_selected.devicePtr();
    m_binning.num_selected.copyFromHost(std::vector{path_count});

    if (localDebug != DebugOptions::Off)
    {
        initPaths<<<gridSize, blockSize>>>(vertex, path_count);
        initCameraRays<<<gridSize, blockSize>>>(wavefront, localPixelSampling, localCamera, rand);
        extendPaths<<<gridSize, blockSize>>>(wavefront, vertex, objects, num_selected, casts, 0);
        shadeDebug<<<gridSize, blockSize>>>(vertex, wavefront, objects, materials, localDebug, num_selected, output);
    }
    else
    {
        initPaths<<<gridSize, blockSize>>>(vertex, path_count);
        initCameraRays<<<gridSize, blockSize>>>(wavefront, localPixelSampling, localCamera, rand);

        for (int depth = 0; depth < Buffers::maxPathLength; ++depth)
        {
            extendPaths<<<gridSize, blockSize>>>(wavefront, vertex, objects, num_selected, casts, depth);
            shade<<<gridSize, blockSize>>>(vertex, wavefront, rand, objects, materials, light_table,
                                           environment_map, env_map_sampler, num_selected, render_info, output);
            
            if (environment_map.total_intensity > 0.0f) {
                shadeEnvironment<<<gridSize, blockSize>>>(vertex, wavefront, rand, environment_map, num_selected, render_info, output);
            }
            
            sampleBsdfDirection<<<gridSize, blockSize>>>(vertex, wavefront, rand, objects, materials, num_selected);

            m_binning.execute(vertex.alive, wavefront.sort_index);
        }
    }

    accumulateSampleCount<<<gridSize, blockSize>>>(m_buffers.color.devicePtr(), path_count);

    CUDA_ERROR_CHECK();

    cudaDeviceSynchronize();

    CUDA_ERROR_CHECK();
}
