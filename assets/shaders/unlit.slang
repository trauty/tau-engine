// a flat colour: a surface that only reflects it, or one that emits it and lights its surroundings
import tau_material;

[MaterialClass]
public struct Unlit : IMaterialClass
{
    [Color]
    float4 color = float4(1.0f, 1.0f, 1.0f, 1.0f);
    [Texture]
    uint color_tex = 0xffffffffu;
    [Sampler]
    uint tex_sampler;

    [Enum("Flat, Emits")]
    [Tooltip("Flat: the colour is albedo. Emits: the colour is emission at the given nits, albedo 0")]
    uint mode;
    float emission_nits = 1.0f;

    public MaterialSample surface<L : ITexLookup>(SurfaceInput s, L tex)
    {
        MaterialSample o = material_sample(s);
        const float4 c = sample_or(tex, color_tex, tex_sampler, s.uv, 1.0f) * color;
        o.alpha = c.a;
        o.roughness = 1.0f;
        if (mode == 1)
        {
            o.albedo = 0.0f;
            o.emission = c.rgb * emission_nits;
        }
        else
        {
            o.albedo = c.rgb;
        }
        return o;
    }

    public float alpha<L : ITexLookup>(float2 uv, L tex) { return sample_or(tex, color_tex, tex_sampler, uv, 1.0f).a * color.a; }
};
