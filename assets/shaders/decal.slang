// the decal material: what a decal paints into the surfaces its box holds (tau_decals.slang); a decal entity places
// it (decal_t: box, opacity, fades, receive groups, layer)
import tau_material;

[DecalClass]
public struct Decal
{
    // albedo and opacity
    [Color]
    public float4 color = float4(1.0f, 1.0f, 1.0f, 1.0f);
    // rgb x colour, a x opacity
    [Texture]
    public uint albedo_tex = 0xffffffffu;
    // tangent space along the box's x / -y axes
    [Texture]
    public uint normal_tex = 0xffffffffu;
    // g roughness, b metallic
    [Texture]
    public uint orm_tex = 0xffffffffu;
    [Texture]
    public uint emission_tex = 0xffffffffu;
    [Sampler]
    public uint tex_sampler;

    [Range(0.0, 1.0)]
    public float roughness = 0.6f;
    [Range(0.0, 1.0)]
    public float metallic = 0.0f;
    // none: the surface keeps its own emission
    [Color]
    public float3 emission;
    [Tooltip("Luminance of a white emission texel, nits")]
    public float emission_nits = 1.0f;

    [Tooltip("How much of each channel the opacity blends: albedo, normal, roughness + metallic, emission")]
    public float4 weights = float4(1.0f, 1.0f, 1.0f, 1.0f);
    [Tooltip("Fade out towards the box's inscribed circle")]
    public bool round = false;

    [Tooltip("r: 1 the surface, 0 the parallax depth below it")]
    [Texture]
    public uint height_tex = 0xffffffffu;
    [Tooltip("Depth of the height map, metres; marched in screen contexts only")]
    public float parallax_depth = 0.0f;

    [Tooltip("A tiling normal map added to the decal's normal")]
    [Texture]
    public uint detail_tex = 0xffffffffu;
    [Tooltip("Detail tiles per metre")]
    public float detail_scale = 1.0f;
    public float detail_strength = 1.0f;
};
