#include "Application.hpp"
#include "Log.hpp"

#include <atomic>

void Application::renderWorker()
{
    logging::setThreadName("render");

    while (!asyncData.renderingShouldStop.load(std::memory_order::relaxed))
    {
        renderer->render();

        asyncData.averageRenderTime.store(renderer->getMeanRenderTimes());
        asyncData.totalRayCasts.store(renderer->getTotalCasts());
    }
}