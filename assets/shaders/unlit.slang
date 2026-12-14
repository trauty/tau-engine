// a flat colour: shown as it is at any exposure (on screen, in mirrors and probes, in its bounce light), or emitted at
// given nits (it lights its surroundings)
import tau_material;

[MaterialClass]
public struct Unlit : IShadedClass
{
    [Color]
    [RayAlpha]
    float4 color = float4(1.0f, 1.0f, 1.0f, 1.0f);
    [Texture]
    [RayAlpha]
    uint color_tex;
    [Sampler]
    [RayAlpha]
    uint tex_sampler;

    [Enum("Flat, Emits")]
    [Tooltip("Flat: shows the colour at any exposure, in mirrors and its bounce light too. Emits: the colour is "
             "emission at the given nits, albedo 0")]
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

    public float alpha<L : ITexLookup>(float2 uv, L tex)
    {
        return sample_or(tex, color_tex, tex_sampler, uv, 1.0f).a * color.a;
    }

    // Flat: the albedo at display value; Emits: albedo 0, only the engine's emission
    public float3 shade<L : ITexLookup, C : ILightContext>(SurfaceInput s, MaterialSample m, L tex, C light)
    { return m.albedo / max(light.exposure(), 1e-30f); }
};
