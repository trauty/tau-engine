// FSR 3.1's callbacks (the SDK's ffx_fsr3upscaler_callbacks_hlsl.h, which binds registers) onto tau's bindless ids:
// every constant and resource from one Fsr3Params (render/post/fsr3.h). The includer imports tau_globals and tau_view,
// defines the pass's FSR3UPSCALER_BIND_* names (the headers test some of them) and calls fsr3_begin first.
// 32-bit only (FFX_HALF 0: engine kernels stay 16-bit-free)

#define FFX_GPU 1
#define FFX_HLSL 1
#define FFX_HALF 0
#define FFX_PREFER_WAVE64
// what the headers test for (Slang defines neither): shader model 6.0 types and the ternary FFX_SELECT
#define FFX_HLSL_SM 60
#define __HLSL_VERSION 2018
// tau's inputs: HDR, motion at render resolution, jitter-free, reverse Z
#define FFX_FSR3UPSCALER_OPTION_HDR_COLOR_INPUT 1
#define FFX_FSR3UPSCALER_OPTION_LOW_RESOLUTION_MOTION_VECTORS 1
#define FFX_FSR3UPSCALER_OPTION_JITTERED_MOTION_VECTORS 0
#define FFX_FSR3UPSCALER_OPTION_INVERTED_DEPTH 1
#ifndef FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING
#define FFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING 0
#endif

// every pass may read the frame info (SceneAverageLuma)
#define FSR3UPSCALER_BIND_SRV_FRAME_INFO 1

#include "core/ffx_core.h"
#include "fsr3upscaler/ffx_fsr3upscaler_resources.h"

static Fsr3Params g_fsr3;

void fsr3_begin() { g_fsr3 = getBufferAs<Fsr3Params>(pc.object_buffer)[0]; }

// the pyramids' last level and their counter: read by the group that finishes after every other wrote them
[[vk::binding(2, 0)]]
globallycoherent RWTexture2D<float4> fsr3_coherent_images[];
[[vk::binding(2, 0)]]
globallycoherent RWTexture2D<uint> fsr3_coherent_images_uint[];

FfxFloat32 fsr3_load(uint id, FfxUInt32x2 px) { return getTexture(id).Load(int3(px, 0)).x; }
FfxFloat32 fsr3_sample(uint id, FfxFloat32x2 uv)
{ return getTexture(id).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), uv, 0.0f).x; }
FfxInt32x2 fsr3_size(uint id)
{
    uint w, h;
    getTexture(id).GetDimensions(w, h);
    return FfxInt32x2(int(w), int(h));
}

// constants
FfxInt32x2 RenderSize() { return FfxInt32x2(g_fsr3.render_size); }
FfxInt32x2 PreviousFrameRenderSize() { return FfxInt32x2(g_fsr3.prev_render_size); }
FfxInt32x2 MaxRenderSize() { return FfxInt32x2(g_fsr3.max_render_size); }
FfxInt32x2 UpscaleSize() { return FfxInt32x2(g_fsr3.upscale_size); }
FfxInt32x2 PreviousFrameUpscaleSize() { return FfxInt32x2(g_fsr3.prev_upscale_size); }
FfxInt32x2 MaxUpscaleSize() { return FfxInt32x2(g_fsr3.max_upscale_size); }
FfxFloat32x2 Jitter() { return g_fsr3.jitter; }
FfxFloat32x2 PreviousFrameJitter() { return g_fsr3.prev_jitter; }
FfxFloat32x4 DeviceToViewSpaceTransformFactors() { return g_fsr3.device_to_view_depth; }
FfxFloat32x2 MotionVectorScale() { return g_fsr3.motion_vector_scale; }
FfxFloat32x2 DownscaleFactor() { return g_fsr3.downscale_factor; }
FfxFloat32x2 MotionVectorJitterCancellation() { return g_fsr3.motion_vector_jitter_cancellation; }
FfxFloat32 TanHalfFoV() { return g_fsr3.tan_half_fov; }
FfxFloat32 JitterSequenceLength() { return g_fsr3.jitter_sequence_length; }
FfxFloat32 DeltaTime() { return g_fsr3.delta_time; }
// last frame's targets hold its exposure (tau_view's history rescale)
FfxFloat32 DeltaPreExposure() { return history_scale(); }
FfxFloat32 ViewSpaceToMetersFactor() { return g_fsr3.view_space_to_meters; }
FfxFloat32 FrameIndex() { return g_fsr3.frame_index; }
FfxFloat32 VelocityFactor() { return g_fsr3.velocity_factor; }
FfxFloat32 AccumulationAddedPerFrame() { return g_fsr3.accumulation_added_per_frame; }
FfxFloat32 MinDisocclusionAccumulation() { return g_fsr3.min_disocclusion_accumulation; }
FfxUInt32 MipCount() { return g_fsr3.spd_mips; }
FfxUInt32 NumWorkGroups() { return g_fsr3.spd_work_groups; }
FfxUInt32x2 WorkGroupOffset() { return g_fsr3.spd_work_group_offset; }
FfxUInt32x2 SPD_RenderSize() { return g_fsr3.render_size; }
// the HDR is pre-exposed already
FfxFloat32 Exposure() { return 1.0f; }
// no Lanczos table: the accumulation computes its weights
FfxFloat32 SampleLanczos2Weight(FfxFloat32 x) { return 0.0f; }

// tau's inputs
FfxFloat32 LoadInputDepth(FfxUInt32x2 iPxPos) { return fsr3_load(g_fsr3.s_depth, iPxPos); }
FfxFloat32 SampleInputDepth(FfxFloat32x2 fUV) { return fsr3_sample(g_fsr3.s_depth, fUV); }
FfxFloat32x3 LoadInputColor(FfxUInt32x2 iPxPos) { return getTexture(g_fsr3.s_color).Load(int3(iPxPos, 0)).rgb; }
FfxFloat32x3 SampleInputColor(FfxFloat32x2 fUV)
{ return getTexture(g_fsr3.s_color).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), fUV, 0.0f).rgb; }
FfxFloat32x2 LoadInputMotionVector(FfxUInt32x2 iPxDilatedMotionVectorPos)
{
    const FfxFloat32x2 v = getTexture(g_fsr3.s_motion).Load(int3(iPxDilatedMotionVectorPos, 0)).xy;
    return v * MotionVectorScale();
}
FfxFloat32 LoadReactiveMask(FfxUInt32x2 iPxPos)
{
    return g_fsr3.s_reactive == TAU_BINDLESS_NONE ? 0.0f
                                                   : fsr3_load(g_fsr3.s_reactive, iPxPos) * g_fsr3.reactiveness_scale;
}
FfxInt32x2 GetReactiveMaskResourceDimensions()
{ return g_fsr3.s_reactive == TAU_BINDLESS_NONE ? FfxInt32x2(1, 1) : fsr3_size(g_fsr3.s_reactive); }
FfxFloat32 SampleReactiveMask(FfxFloat32x2 fUV)
{
    return g_fsr3.s_reactive == TAU_BINDLESS_NONE ? 0.0f
                                                   : fsr3_sample(g_fsr3.s_reactive, fUV) * g_fsr3.reactiveness_scale;
}
FfxFloat32 LoadTransparencyAndCompositionMask(FfxUInt32x2 iPxPos)
{ return g_fsr3.s_transparency == TAU_BINDLESS_NONE ? 0.0f : fsr3_load(g_fsr3.s_transparency, iPxPos); }
FfxInt32x2 GetTransparencyAndCompositionMaskResourceDimensions()
{ return g_fsr3.s_transparency == TAU_BINDLESS_NONE ? FfxInt32x2(1, 1) : fsr3_size(g_fsr3.s_transparency); }
FfxFloat32 SampleTransparencyAndCompositionMask(FfxFloat32x2 fUV)
{ return g_fsr3.s_transparency == TAU_BINDLESS_NONE ? 0.0f : fsr3_sample(g_fsr3.s_transparency, fUV); }

// history and output
FfxFloat32x4 LoadHistory(FfxUInt32x2 iPxHistory) { return getTexture(g_fsr3.s_history).Load(int3(iPxHistory, 0)); }
FfxFloat32x4 SampleHistory(FfxFloat32x2 fUV)
{ return getTexture(g_fsr3.s_history).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), fUV, 0.0f); }
void StoreReprojectedHistory(FfxUInt32x2 iPxHistory, FfxFloat32x4 fHistory)
{ getStorageImage(g_fsr3.u_history)[iPxHistory] = fHistory; }
void StoreInternalColorAndWeight(FfxUInt32x2 iPxPos, FfxFloat32x4 fColorAndWeight)
{ getStorageImage(g_fsr3.u_history)[iPxPos] = fColorAndWeight; }
void StoreUpscaledOutput(FfxUInt32x2 iPxPos, FfxFloat32x3 fColor)
{ getStorageImage(g_fsr3.u_output)[iPxPos] = FfxFloat32x4(fColor, 1.0f); }
void StoreLumaHistory(FfxUInt32x2 iPxPos, FfxFloat32x4 fLumaHistory)
{ getStorageImage(g_fsr3.u_luma_history)[iPxPos] = fLumaHistory; }
FfxFloat32x4 LoadLumaHistory(FfxInt32x2 iPxPos) { return getTexture(g_fsr3.s_luma_history).Load(int3(iPxPos, 0)); }
FfxFloat32x4 SampleLumaHistory(FfxFloat32x2 fUV)
{ return getTexture(g_fsr3.s_luma_history).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), fUV, 0.0f); }
FfxFloat32 SampleAccumulation(FfxFloat32x2 fUV) { return fsr3_sample(g_fsr3.s_accumulation, fUV); }
void StoreAccumulation(FfxUInt32x2 iPxPos, FfxFloat32 fAccumulation)
{ getStorageImage(g_fsr3.u_accumulation)[iPxPos] = FfxFloat32x4(fAccumulation, 0.0f, 0.0f, 0.0f); }

// the frame's intermediates
FfxFloat32 LoadShadingChange(FfxUInt32x2 iPxPos)
{ return fsr3_load(g_fsr3.s_shading_change, iPxPos) * g_fsr3.shading_change_scale; }
FfxFloat32 SampleShadingChange(FfxFloat32x2 fUV)
{ return fsr3_sample(g_fsr3.s_shading_change, fUV) * g_fsr3.shading_change_scale; }
void StoreShadingChange(FfxUInt32x2 iPxPos, FfxFloat32 fShadingChange)
{ getStorageImage(g_fsr3.u_shading_change)[iPxPos] = FfxFloat32x4(fShadingChange, 0.0f, 0.0f, 0.0f); }
FfxInt32x2 GetFarthestDepthResourceDimensions() { return fsr3_size(g_fsr3.s_farthest_depth); }
FfxFloat32 LoadFarthestDepth(FfxUInt32x2 iPxPos) { return fsr3_load(g_fsr3.s_farthest_depth, iPxPos); }
FfxFloat32 SampleFarthestDepth(FfxFloat32x2 fUV) { return fsr3_sample(g_fsr3.s_farthest_depth, fUV); }
void StoreFarthestDepth(FfxUInt32x2 iPxPos, FfxFloat32 fDepth)
{ getStorageImage(g_fsr3.u_farthest_depth)[iPxPos] = FfxFloat32x4(fDepth, 0.0f, 0.0f, 0.0f); }
FfxInt32x2 GetFarthestDepthMip1ResourceDimensions() { return fsr3_size(g_fsr3.s_farthest_depth_mip1); }
FfxFloat32 LoadFarthestDepthMip1(FfxUInt32x2 iPxPos) { return fsr3_load(g_fsr3.s_farthest_depth_mip1, iPxPos); }
FfxFloat32 SampleFarthestDepthMip1(FfxFloat32x2 fUV) { return fsr3_sample(g_fsr3.s_farthest_depth_mip1, fUV); }
void StoreFarthestDepthMip1(FfxUInt32x2 iPxPos, FfxFloat32 fDepth)
{ getStorageImage(g_fsr3.u_farthest_depth_mip1)[iPxPos] = FfxFloat32x4(fDepth, 0.0f, 0.0f, 0.0f); }
FfxFloat32 LoadCurrentLuma(FfxUInt32x2 iPxPos) { return fsr3_load(g_fsr3.s_current_luma, iPxPos); }
FfxFloat32 SampleCurrentLuma(FfxFloat32x2 uv) { return fsr3_sample(g_fsr3.s_current_luma, uv); }
void StoreCurrentLuma(FfxUInt32x2 iPxPos, FfxFloat32 fLuma)
{ getStorageImage(g_fsr3.u_current_luma)[iPxPos] = FfxFloat32x4(fLuma, 0.0f, 0.0f, 0.0f); }
FfxFloat32 SampleLumaInstability(FfxFloat32x2 uv) { return fsr3_sample(g_fsr3.s_luma_instability, uv); }
void StoreLumaInstability(FfxUInt32x2 iPxPos, FfxFloat32 fLumaInstability)
{ getStorageImage(g_fsr3.u_luma_instability)[iPxPos] = FfxFloat32x4(fLumaInstability, 0.0f, 0.0f, 0.0f); }
FfxFloat32 LoadPreviousLuma(FfxUInt32x2 iPxPos) { return fsr3_load(g_fsr3.s_previous_luma, iPxPos); }
FfxFloat32 SamplePreviousLuma(FfxFloat32x2 uv) { return fsr3_sample(g_fsr3.s_previous_luma, uv); }
FfxFloat32 LoadRwNewLocks(FfxUInt32x2 iPxPos) { return getStorageImage(g_fsr3.u_new_locks)[iPxPos].x; }
void StoreNewLocks(FfxUInt32x2 iPxPos, FfxFloat32 newLock)
{ getStorageImage(g_fsr3.u_new_locks)[iPxPos] = FfxFloat32x4(newLock, 0.0f, 0.0f, 0.0f); }
FfxFloat32 LoadReconstructedPrevDepth(FfxUInt32x2 iPxPos)
{ return asfloat(getStorageImageUint(g_fsr3.u_prev_nearest_depth)[iPxPos]); }
void StoreReconstructedDepth(FfxUInt32x2 iPxSample, FfxFloat32 fDepth)
{
    // reverse Z: the nearest is the largest
    InterlockedMax(global_storage_images_uint[NonUniformResourceIndex(g_fsr3.u_prev_nearest_depth)][iPxSample],
                   asuint(fDepth));
}
void SetReconstructedDepth(FfxUInt32x2 iPxSample, const FfxUInt32 uValue)
{ getStorageImageUint(g_fsr3.u_prev_nearest_depth)[iPxSample] = uValue; }
void StoreDilatedDepth(FfxUInt32x2 iPxPos, FfxFloat32 fDepth)
{ getStorageImage(g_fsr3.u_dilated_depth)[iPxPos] = FfxFloat32x4(fDepth, 0.0f, 0.0f, 0.0f); }
void StoreDilatedMotionVector(FfxUInt32x2 iPxPos, FfxFloat32x2 fMotionVector)
{ getStorageImage(g_fsr3.u_dilated_motion)[iPxPos] = FfxFloat32x4(fMotionVector, 0.0f, 0.0f); }
FfxFloat32x2 LoadDilatedMotionVector(FfxUInt32x2 iPxInput)
{ return getTexture(g_fsr3.s_dilated_motion).Load(int3(iPxInput, 0)).xy; }
FfxFloat32x2 SampleDilatedMotionVector(FfxFloat32x2 fUV)
{ return getTexture(g_fsr3.s_dilated_motion).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), fUV, 0.0f).xy; }
FfxFloat32 LoadDilatedDepth(FfxUInt32x2 iPxInput) { return fsr3_load(g_fsr3.s_dilated_depth, iPxInput); }
FfxFloat32 SampleDilatedDepth(FfxFloat32x2 fUV) { return fsr3_sample(g_fsr3.s_dilated_depth, fUV); }
FfxFloat32x4 SampleDilatedReactiveMasks(FfxFloat32x2 fUV)
{ return getTexture(g_fsr3.s_dilated_reactive).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), fUV, 0.0f); }
void StoreDilatedReactiveMasks(FfxUInt32x2 iPxPos, FfxFloat32x4 fDilatedReactiveMasks)
{ getStorageImage(g_fsr3.u_dilated_reactive)[iPxPos] = fDilatedReactiveMasks; }
FfxFloat32x4 LoadFrameInfo() { return fsr3_coherent_images[NonUniformResourceIndex(g_fsr3.u_frame_info)][int2(0, 0)]; }
void StoreFrameInfo(FfxFloat32x4 fInfo)
{ fsr3_coherent_images[NonUniformResourceIndex(g_fsr3.u_frame_info)][int2(0, 0)] = fInfo; }
FfxFloat32x4 FrameInfo() { return getTexture(g_fsr3.s_frame_info).Load(int3(0, 0, 0)); }

// the single pass downsampler's levels (levels 0-5 of one image; 5 read back by the last group)
FfxInt32x2 GetSPDMipDimensions(FfxUInt32 uMipLevel)
{
    uint w, h, levels;
    getTexture(g_fsr3.s_spd_mips).GetDimensions(uMipLevel, w, h, levels);
    return FfxInt32x2(int(w), int(h));
}
FfxFloat32x2 SampleSPDMipLevel(FfxFloat32x2 fUV, FfxUInt32 mipLevel)
{
    return getTexture(g_fsr3.s_spd_mips).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), fUV, float(mipLevel)).xy;
}
uint fsr3_spd_mip(FfxUInt32 index)
{
    switch (index)
    {
    case 0: return g_fsr3.u_spd_mip0;
    case 1: return g_fsr3.u_spd_mip1;
    case 2: return g_fsr3.u_spd_mip2;
    case 3: return g_fsr3.u_spd_mip3;
    case 4: return g_fsr3.u_spd_mip4;
    default: return g_fsr3.u_spd_mip5;
    }
}
FfxFloat32x2 RWLoadPyramid(FfxInt32x2 iPxPos, FfxUInt32 index)
{
    if (index > 5u) { return FfxFloat32x2(0.0f, 0.0f); }
    return fsr3_coherent_images[NonUniformResourceIndex(fsr3_spd_mip(index))][iPxPos].xy;
}
void StorePyramid(FfxInt32x2 iPxPos, FfxFloat32x2 outValue, FfxUInt32 index)
{
    if (index > 5u) { return; }
    fsr3_coherent_images[NonUniformResourceIndex(fsr3_spd_mip(index))][iPxPos] = FfxFloat32x4(outValue, 0.0f, 0.0f);
}
void SPD_IncreaseAtomicCounter(inout FfxUInt32 spdCounter)
{
    InterlockedAdd(fsr3_coherent_images_uint[NonUniformResourceIndex(g_fsr3.u_spd_atomic)][int2(0, 0)], 1u,
                   spdCounter);
}
void SPD_ResetAtomicCounter()
{ fsr3_coherent_images_uint[NonUniformResourceIndex(g_fsr3.u_spd_atomic)][int2(0, 0)] = 0u; }
