// AI-generated (Claude): moved out of the header, logic unchanged.

#include "tracing/RenderBuffers.hpp"

RenderBuffersView RenderBuffers::view()
{
    return RenderBuffersView{
        .colors = colors.devicePtr(),
        .resolution = resolution,
    };
}
