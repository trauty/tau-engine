import tau_color;
import tau_globals;

// the editor's parameters, mirrored by imgui_backend.cpp
struct ImGuiShader
{
    float2 scale;
    float2 translate;
    uint64_t vertex_buffer;
    // the target is the swapchain's UNORM view
    uint gamma_target;
};

struct ImGuiVertexOut
{
    float4 pos : SV_Position;
    float4 col : COLOR0;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
ImGuiVertexOut vs_imgui(uint vertex_id: SV_VertexID)
{
    ImGuiShader mat = getMaterial<ImGuiShader>(pc.custom_data);

    uint byte_offset = vertex_id * 20;
    float2 pos = float2(asfloat(getBufferAs<uint>(mat.vertex_buffer).load_at(byte_offset)),
                        asfloat(getBufferAs<uint>(mat.vertex_buffer).load_at(byte_offset + 4)));

    float2 uv = float2(asfloat(getBufferAs<uint>(mat.vertex_buffer).load_at(byte_offset + 8)),
                       asfloat(getBufferAs<uint>(mat.vertex_buffer).load_at(byte_offset + 12)));
    uint col = getBufferAs<uint>(mat.vertex_buffer).load_at(byte_offset + 16);

    float4 color = float4(float(col & 0xff) / 255.0f, float((col >> 8) & 0xff) / 255.0f,
                          float((col >> 16) & 0xff) / 255.0f, float((col >> 24) & 0xff) / 255.0f);

    ImGuiVertexOut out;
    out.pos = float4(pos * mat.scale + mat.translate, 0.0f, 1.0f);
    out.col = color;
    out.uv = uv;

    return out;
}

[RenderTargetsConfig]
struct FragmentOut
{
    [RenderTarget("SwapchainGamma")]
    float4 color : SV_Target0;
};

[shader("fragment")]
[Raster("vs_imgui", "TransparentAlpha", 0, 0, "None")]
FragmentOut fs_imgui(ImGuiVertexOut input)
{
    // the highest bit: its colours are premultiplied (imgui::premultiplied)
    uint texture_id = pc.texture_id & 0x7fffffffu;
    uint sampler_id = 0;

    FragmentOut out;
    float4 tex_color = getTexture(texture_id).Sample(getSampler(sampler_id), input.uv);
    if (pc.texture_id != texture_id)
    {
        // as they were blended: encoded
        const float3 straight = linear_to_srgb(tex_color.rgb) / max(tex_color.a, 1e-4f);
        tex_color.rgb = srgb_to_linear(min(straight, 1.0f));
    }
    // ImGui's colours are sRGB and blend as such on the UNORM view: textures (sampled linear) are encoded; on the
    // sRGB view (no UNORM one) the colours are decoded and blend in linear space instead
    if (getMaterial<ImGuiShader>(pc.custom_data).gamma_target != 0)
    {
        out.color = input.col * float4(linear_to_srgb(tex_color.rgb), tex_color.a);
    }
    else
    {
        out.color = float4(srgb_to_linear(input.col.rgb), input.col.a) * tex_color;
    }

    return out;
}
