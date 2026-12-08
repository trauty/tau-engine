// random numbers and direction sampling for traced estimators (the path tracer, the GI's rays): PCG white noise, one
// stream per pixel and sample
module tau_sampling;

static const float PI = 3.14159265358979f;

public uint pcg_hash(uint v)
{
    const uint state = v * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

public uint rng_seed(uint2 pixel, uint frame) { return pcg_hash(pixel.x + pcg_hash(pixel.y + pcg_hash(frame))); }

// uniform in [0, 1)
public float rng_next(inout uint state)
{
    state = pcg_hash(state);
    return float(state >> 8) * (1.0f / 16777216.0f);
}

public float luminance(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

// orthonormal basis around n (Duff et al. 2017)
public void make_basis(float3 n, out float3 t, out float3 b)
{
    const float s = n.z >= 0.0f ? 1.0f : -1.0f;
    const float a = -1.0f / (s + n.z);
    const float bb = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * bb, -s * n.x);
    b = float3(bb, s + n.y * n.y * a, -n.y);
}

// cosine-weighted hemisphere around n; pdf = cos / pi
public float3 sample_cosine(float3 n, float2 u)
{
    const float r = sqrt(u.x);
    const float phi = 2.0f * PI * u.y;
    float3 t, b;
    make_basis(n, t, b);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0f, 1.0f - u.x)));
}

// uniform inside the cone around dir with cos(half-angle) = cos_max
public float3 sample_cone(float3 dir, float cos_max, float2 u)
{
    const float c = lerp(1.0f, cos_max, u.x);
    const float s = sqrt(max(0.0f, 1.0f - c * c));
    const float phi = 2.0f * PI * u.y;
    float3 t, b;
    make_basis(dir, t, b);
    return normalize(t * (s * cos(phi)) + b * (s * sin(phi)) + dir * c);
}

// a sphere light (radius r at c) seen from o: a direction uniform in the cone it subtends and the distance to its
// surface along it. The light's energy taken as a point at c, the share of such rays reaching it is its visibility.
// Inside the sphere (or r = 0): the ray to the centre
public void sample_sphere_light(float3 o, float3 c, float r, float2 u, out float3 dir, out float dist)
{
    const float3 to = c - o;
    const float d = length(to);
    dir = to / max(d, 1e-6f);
    dist = d;
    if (r <= 0.0f || d <= r * 1.0001f) { return; }
    const float sin_max = r / d;
    const float cos_max = sqrt(max(1.0f - sin_max * sin_max, 0.0f));
    dir = sample_cone(dir, cos_max, u);
    // o + t dir meets the sphere at t = b - sqrt(b^2 - (d^2 - r^2))
    const float b = dot(dir, to);
    dist = b - sqrt(max(b * b - (d * d - r * r), 0.0f));
}

// GGX visible normals (Heitz 2018) in the frame (t, b, n), a = roughness^2; the half vector
public float3 sample_ggx_vndf(float3 v_l, float a, float2 u)
{
    const float3 vh = normalize(float3(a * v_l.x, a * v_l.y, v_l.z));
    const float lensq = vh.x * vh.x + vh.y * vh.y;
    const float3 t1 = lensq > 0.0f ? float3(-vh.y, vh.x, 0.0f) * rsqrt(lensq) : float3(1.0f, 0.0f, 0.0f);
    const float3 t2 = cross(vh, t1);
    const float r = sqrt(u.x);
    const float phi = 2.0f * PI * u.y;
    const float p1 = r * cos(phi);
    float p2 = r * sin(phi);
    const float sv = 0.5f * (1.0f + vh.z);
    p2 = (1.0f - sv) * sqrt(max(0.0f, 1.0f - p1 * p1)) + sv * p2;
    const float3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0f, 1.0f - p1 * p1 - p2 * p2)) * vh;
    return normalize(float3(a * nh.x, a * nh.y, max(0.0f, nh.z)));
}

// pdf of l = reflect(-v, h) under sample_ggx_vndf: D(h) G1(v) / (4 n.v)
public float pdf_ggx_vndf(float3 n, float3 v, float3 l, float a)
{
    const float3 h = normalize(v + l);
    const float nh = saturate(dot(n, h));
    const float nv = max(dot(n, v), 1e-4f);
    const float a2 = a * a;
    const float dd = nh * nh * (a2 - 1.0f) + 1.0f;
    const float d = a2 / (PI * dd * dd);
    const float g1 = 2.0f * nv / (nv + sqrt(a2 + (1.0f - a2) * nv * nv));
    return d * g1 / (4.0f * nv);
}
