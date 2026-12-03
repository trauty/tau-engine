// glTF metallic-roughness
import tau_material;

[MaterialClass]
public struct Pbr : IMaterialClass
{
    [Color]
    float4 base_color = float4(1.0f, 1.0f, 1.0f, 1.0f);
    [Texture]
    uint base_color_tex = 0xffffffffu;
    // g roughness, b metallic
    [Texture]
    uint metal_rough_tex = 0xffffffffu;
    [Texture]
    uint normal_tex = 0xffffffffu;
    [Texture]
    uint emission_tex = 0xffffffffu;
    // r: transmission
    [Texture]
    uint transmission_tex = 0xffffffffu;
    [Sampler]
    uint tex_sampler;

    [Range(0.0, 1.0)]
    float roughness = 0.5f;
    [Range(0.0, 1.0)]
    float metallic = 0.0f;
    [Range(0.0, 1.0)]
    [Tooltip("Transparent domain: the share of the light passing through, tinted by the base colour")]
    float transmission = 0.0f;
    float normal_scale = 1.0f;

    [Color]
    float3 emission;
    [Tooltip("Luminance of a white emission texel, nits")]
    float emission_nits = 1.0f;

    public MaterialSample surface<L : ITexLookup>(SurfaceInput s, L tex)
    {
        MaterialSample o = material_sample(s);
        const float4 bc = sample_or(tex, base_color_tex, tex_sampler, s.uv, 1.0f) * base_color;
        o.albedo = bc.rgb;
        o.alpha = bc.a;

        if (s.normal_map && normal_tex != NULL_HANDLE)
        {
            float3 tn = tex.sample(normal_tex, tex_sampler, s.uv).xyz * 2.0f - 1.0f;
            o.normal_len = length(tn);
            tn.xy *= normal_scale;
            o.normal = apply_normal_map(s, tn);
        }

        const float4 mr = sample_or(tex, metal_rough_tex, tex_sampler, s.uv, 1.0f);
        o.roughness = clamp(mr.g * roughness, 0.02f, 1.0f);
        o.metallic = saturate(mr.b * metallic);
        o.emission = sample_or(tex, emission_tex, tex_sampler, s.uv, 1.0f).rgb * emission * emission_nits;
        o.transmission =
            transmission > 0.0f ? sample_or(tex, transmission_tex, tex_sampler, s.uv, 1.0f).r * transmission : 0.0f;
        return o;
    }

    public float alpha<L : ITexLookup>(float2 uv, L tex)
    { return sample_or(tex, base_color_tex, tex_sampler, uv, 1.0f).a * base_color.a; }
};
