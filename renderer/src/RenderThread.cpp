#include "Application.hpp"
#include "Log.hpp"
#include "device/DevUtils.hpp"

#include <atomic>

namespace
{
    void logFirstFrame()
    {
        constexpr double b_per_mb = 1024.0 * 1024.0;
        const auto memory = queryCudaMemoryUsage();
        const auto used_bytes = memory.total_bytes - memory.free_bytes;

        logging::info("First frame rendered, GPU memory in use: {:.0f} of {:.0f} MiB",
            used_bytes / b_per_mb, memory.total_bytes / b_per_mb);
    }
}

void Application::renderWorker()
{
    logging::setThreadName("render");

    bool first_frame = true;

    while (!asyncData.renderingShouldStop.load(std::memory_order::relaxed))
    {
        renderer->render();

        if (first_frame)
        {
            logFirstFrame();
            first_frame = false;
        }

        asyncData.averageRenderTime.store(renderer->getMeanRenderTimes());
        asyncData.totalRayCasts.store(renderer->getTotalCasts());
    }
}