// AI-generated (Claude): moved out of the header, logic unchanged.

#include "tracing/Path.hpp"

PathVertexDataView PathVertexData::view()
{
    return PathVertexDataView{
        .t = t.devicePtr(),
        .bsdfPdfPrev = bsdfPdfPrev.devicePtr(),
        .throughput = throughput.devicePtr(),
        .prevSpecular = prevSpecular.devicePtr(),
        .ids = ids.devicePtr(),
        .alive = alive.devicePtr(),
    };
}
