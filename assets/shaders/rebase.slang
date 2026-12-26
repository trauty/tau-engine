// a rebased view's last-frame images carried into this frame's world (rebase.h): before their readers, in place
//   cs_rebase_normals: the G-buffer's normal pair (oct n, oct ng) turned
//   cs_rebase_guides: the directional occlusion's guide words (f16 depth | oct 8:8 normal) turned, sky (0) kept
//   cs_rebase_gather: the denoised gather's texels (GatherTexel): the slope and the guide's normal turned
//   cs_rebase_ids: a region id image renumbered (lut)
import tau_globals;
import tau_gbuffer;
import tau_gi_screen;

#include "tau/rhi/shader_shared.h"

RebaseParams* params() { return (RebaseParams*)pc.object_buffer; }

float3 turn(RebaseParams* p, float3 d) { return float3(dot(p.turn[0].xyz, d), dot(p.turn[1].xyz, d), dot(p.turn[2].xyz, d)); }

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_rebase_normals(uint3 tid: SV_DispatchThreadID)
{
    RebaseParams* p = params();
    if (tid.x >= p.width || tid.y >= p.height) { return; }
    RWTexture2D<float4> im = getStorageImage(p.image);
    const float4 v = im[tid.xy];
    im[tid.xy] = float4(oct_encode(turn(p, oct_decode(v.xy))), oct_encode(turn(p, oct_decode(v.zw))));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_rebase_guides(uint3 tid: SV_DispatchThreadID)
{
    RebaseParams* p = params();
    if (tid.x >= p.width || tid.y >= p.height) { return; }
    RWTexture2D<uint> im = getStorageImageUint(p.image);
    const uint g = im[tid.xy];
    if (g == 0u) { return; }
    im[tid.xy] = guide_pack(guide_depth(g), turn(p, guide_normal(g)));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_rebase_gather(uint3 tid: SV_DispatchThreadID)
{
    RebaseParams* p = params();
    if (tid.x >= p.width || tid.y >= p.height) { return; }
    RWTexture2D<uint4> im = getStorageImageUint4(p.image);
    const uint4 v = im[tid.xy];
    if (guide_depth(v.w) <= 0.0f) { return; }
    const float4 e = gather_e(v);
    const float3 d = turn(p, float3(e.w, gather_g(v)));
    const GatherTexel t = { float4(e.xyz, d.x), d.yz, guide_pack(guide_depth(v.w), turn(p, guide_normal(v.w))) };
    im[tid.xy] = gather_pack(t);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_rebase_ids(uint3 tid: SV_DispatchThreadID)
{
    RebaseParams* p = params();
    if (tid.x >= p.width || tid.y >= p.height) { return; }
    RWTexture2D<uint> im = getStorageImageUint(p.image);
    const uint id = min(im[tid.xy], 31u);
    im[tid.xy] = (p.lut[id >> 2u] >> ((id & 3u) * 8u)) & 0xFFu;
}
