import tau_post;

[HdrEffect]
struct ChromaticAberrationShader
{
    [Range(0.0, 32.0)]
    [Tooltip("Pixels of separation at the edge of the frame")]
    float strength;
};

[shader("fragment")]
float4 fs_chromatic_aberration(PostVertex v) : SV_Target0
{
    const ChromaticAberrationShader p = post_params<ChromaticAberrationShader>();
    const float2 offset = (v.uv - 0.5f) * p.strength / float2(post_size());
    return float4(post_sample(v.uv + offset).r, post_sample(v.uv).g, post_sample(v.uv - offset).b, 1.0f);
}
