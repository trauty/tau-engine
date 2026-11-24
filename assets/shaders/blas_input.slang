// a part's level-0 triangles as a BLAS's index input, in meshlet order (primitive_meshlets maps a primitive back)
import tau_meshlet;

#include "tau/rhi/shader_shared.h"

// one thread per triangle
[shader("compute")]
[numthreads(128, 1, 1)]
void expand_meshlets(uint3 tid: SV_DispatchThreadID)
{
    const BlasInputParams p = getBufferAs<BlasInputParams>(pc.object_buffer)[0];
    const MeshPart part = getBufferAs<MeshPart>(p.part)[0];
    if (tid.x >= part.lods[0].triangle_count) { return; }

    const uint3 v = primitive_triangle(part, tid.x);
    uint* out = (uint*)p.indices + tid.x * 3u;
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
}
