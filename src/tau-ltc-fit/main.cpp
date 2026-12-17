// tau-ltc-fit: the LTC table (src/tau/render/ltc_data.h) fitted to tau_brdf.slang's specular BRDF (GGX,
// height-correlated Smith, F = 1), by linearly transformed cosines (Heitz, Dupuy, Hill, Neubelt 2016) and the paper's
// fitter: an isotropic first guess at normal incidence, the previous fit elsewhere, Nelder-Mead on m00 / m11 / m02
// against an MIS-weighted L3 error. Only after a change to that BRDF (refits move the matrices' last digits: the fit
// follows rounding):
//   xmake build tau-ltc-fit && xmake run tau-ltc-fit [OUT]
#include "tau/defines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace
{
    constexpr i32 N = TAU_LTC_SIZE;
    constexpr f64 PI = 3.14159265358979323846;
    constexpr f64 MIN_ALPHA = 1e-4;
    constexpr i32 NSAMPLE = 32;

    struct dvec3
    { f64 x, y, z; };
    dvec3 operator+(dvec3 a, dvec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
    dvec3 operator-(dvec3 a, dvec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
    dvec3 operator*(dvec3 a, f64 s) { return {a.x * s, a.y * s, a.z * s}; }
    f64 dot(dvec3 a, dvec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    f64 length(dvec3 a) { return std::sqrt(dot(a, a)); }
    dvec3 normalize(dvec3 a) { return a * (1.0 / length(a)); }

    // row-major: m[row][col]
    struct dmat3
    { f64 m[3][3]; };
    dvec3 mul(const dmat3& a, dvec3 v)
    {
        return {a.m[0][0] * v.x + a.m[0][1] * v.y + a.m[0][2] * v.z,
                a.m[1][0] * v.x + a.m[1][1] * v.y + a.m[1][2] * v.z,
                a.m[2][0] * v.x + a.m[2][1] * v.y + a.m[2][2] * v.z};
    }
    dmat3 mul(const dmat3& a, const dmat3& b)
    {
        dmat3 r = {};
        for (i32 i = 0; i < 3; ++i)
        {
            for (i32 j = 0; j < 3; ++j)
            {
                for (i32 k = 0; k < 3; ++k) { r.m[i][j] += a.m[i][k] * b.m[k][j]; }
            }
        }
        return r;
    }
    f64 det(const dmat3& a)
    {
        return a.m[0][0] * (a.m[1][1] * a.m[2][2] - a.m[1][2] * a.m[2][1]) -
               a.m[0][1] * (a.m[1][0] * a.m[2][2] - a.m[1][2] * a.m[2][0]) +
               a.m[0][2] * (a.m[1][0] * a.m[2][1] - a.m[1][1] * a.m[2][0]);
    }
    dmat3 inverse(const dmat3& a)
    {
        const f64 d = det(a);
        dmat3 r;
        r.m[0][0] = (a.m[1][1] * a.m[2][2] - a.m[1][2] * a.m[2][1]) / d;
        r.m[0][1] = (a.m[0][2] * a.m[2][1] - a.m[0][1] * a.m[2][2]) / d;
        r.m[0][2] = (a.m[0][1] * a.m[1][2] - a.m[0][2] * a.m[1][1]) / d;
        r.m[1][0] = (a.m[1][2] * a.m[2][0] - a.m[1][0] * a.m[2][2]) / d;
        r.m[1][1] = (a.m[0][0] * a.m[2][2] - a.m[0][2] * a.m[2][0]) / d;
        r.m[1][2] = (a.m[0][2] * a.m[1][0] - a.m[0][0] * a.m[1][2]) / d;
        r.m[2][0] = (a.m[1][0] * a.m[2][1] - a.m[1][1] * a.m[2][0]) / d;
        r.m[2][1] = (a.m[0][1] * a.m[2][0] - a.m[0][0] * a.m[2][1]) / d;
        r.m[2][2] = (a.m[0][0] * a.m[1][1] - a.m[0][1] * a.m[1][0]) / d;
        return r;
    }

    // BRDF x cos(theta_l) with F = 1 (tau_brdf.slang's specular term), and the pdf of brdf_sample
    f64 brdf_eval(dvec3 v, dvec3 l, f64 alpha, f64& pdf)
    {
        pdf = 0.0;
        if (v.z <= 0.0 || l.z <= 0.0) { return 0.0; }
        const dvec3 h = normalize(v + l);
        const f64 nh = h.z, vh = dot(v, h);
        const f64 a2 = alpha * alpha;
        const f64 dd = nh * nh * (a2 - 1.0) + 1.0;
        const f64 d = a2 / (PI * dd * dd);
        const f64 gv = l.z * std::sqrt(v.z * v.z * (1.0 - a2) + a2);
        const f64 gl = v.z * std::sqrt(l.z * l.z * (1.0 - a2) + a2);
        const f64 vis = 0.5 / (gv + gl);
        pdf = d * nh / (4.0 * vh);
        return d * vis * l.z;
    }

    // GGX normal-distribution sampling, l = reflect(-v, h)
    dvec3 brdf_sample(dvec3 v, f64 alpha, f64 u1, f64 u2)
    {
        const f64 phi = 2.0 * PI * u1;
        const f64 ct = std::sqrt((1.0 - u2) / (1.0 + (alpha * alpha - 1.0) * u2));
        const f64 st = std::sqrt(std::max(1.0 - ct * ct, 0.0));
        const dvec3 h = {st * std::cos(phi), st * std::sin(phi), ct};
        return h * (2.0 * dot(v, h)) - v;
    }

    struct ltc_t
    {
        f64 magnitude = 1.0, fresnel = 1.0;
        f64 m00 = 1.0, m11 = 1.0, m02 = 0.0;
        dvec3 x = {1, 0, 0}, y = {0, 1, 0}, z = {0, 0, 1};
        dmat3 m = {}, inv_m = {};
        f64 det_m = 0.0;

        void update()
        {
            // columns x, y, z
            const dmat3 basis = {
                {{x.x, y.x, z.x}, {x.y, y.y, z.y}, {x.z, y.z, z.z}}
            };
            const dmat3 shape = {
                {{m00, 0, m02}, {0, m11, 0}, {0, 0, 1}}
            };
            m = mul(basis, shape);
            inv_m = inverse(m);
            det_m = std::fabs(det(m));
        }
        f64 eval(dvec3 l) const
        {
            const dvec3 lo = normalize(mul(inv_m, l));
            const dvec3 lp = mul(m, lo);
            const f64 len = length(lp);
            const f64 jac = det_m / (len * len * len);
            return magnitude * std::max(lo.z, 0.0) / PI / jac;
        }
        dvec3 sample(f64 u1, f64 u2) const
        {
            const f64 t = std::acos(std::sqrt(u1)), p = 2.0 * PI * u2;
            return normalize(mul(m, dvec3{std::sin(t) * std::cos(p), std::sin(t) * std::sin(p), std::cos(t)}));
        }
    };

    // directional albedo (F = 1), its Schlick part (1 - v.h)^5 and the lobe's average direction
    void average_terms(dvec3 v, f64 alpha, f64& norm, f64& fresnel, dvec3& avg)
    {
        norm = fresnel = 0.0;
        avg = {0, 0, 0};
        for (i32 j = 0; j < NSAMPLE; ++j)
        {
            for (i32 i = 0; i < NSAMPLE; ++i)
            {
                const f64 u1 = (i + 0.5) / NSAMPLE, u2 = (j + 0.5) / NSAMPLE;
                const dvec3 l = brdf_sample(v, alpha, u1, u2);
                f64 pdf;
                const f64 e = brdf_eval(v, l, alpha, pdf);
                if (pdf <= 0.0) { continue; }
                const f64 w = e / pdf;
                const dvec3 h = normalize(v + l);
                norm += w;
                fresnel += w * std::pow(1.0 - std::max(dot(v, h), 0.0), 5.0);
                avg = avg + l * w;
            }
        }
        norm /= NSAMPLE * NSAMPLE;
        fresnel /= NSAMPLE * NSAMPLE;
        avg.y = 0.0;
        avg = normalize(avg);
    }

    f64 fit_error(const ltc_t& ltc, dvec3 v, f64 alpha)
    {
        f64 err = 0.0;
        for (i32 j = 0; j < NSAMPLE; ++j)
        {
            for (i32 i = 0; i < NSAMPLE; ++i)
            {
                const f64 u1 = (i + 0.5) / NSAMPLE, u2 = (j + 0.5) / NSAMPLE;
                for (i32 s = 0; s < 2; ++s)
                {
                    const dvec3 l = s == 0 ? ltc.sample(u1, u2) : brdf_sample(v, alpha, u1, u2);
                    f64 pdf_brdf;
                    const f64 e_brdf = brdf_eval(v, l, alpha, pdf_brdf);
                    const f64 e_ltc = ltc.eval(l);
                    const f64 pdf_ltc = e_ltc / ltc.magnitude;
                    const f64 d = std::fabs(e_brdf - e_ltc);
                    if (pdf_ltc + pdf_brdf > 0.0) { err += d * d * d / (pdf_ltc + pdf_brdf); }
                }
            }
        }
        return err / (NSAMPLE * NSAMPLE);
    }

    void set_params(ltc_t& ltc, const f64* p, bool iso)
    {
        ltc.m00 = std::max(p[0], 1e-7);
        ltc.m11 = std::max(p[1], 1e-7);
        ltc.m02 = p[2];
        if (iso)
        {
            ltc.m11 = ltc.m00;
            ltc.m02 = 0.0;
        }
        ltc.update();
    }

    // Nelder-Mead over the paper's 3 coefficients
    template <typename F>
    f64 nelder_mead(f64* best, const f64* start, f64 delta, f64 tol, i32 iters, F fn)
    {
        constexpr i32 D = 3, P = D + 1;
        f64 s[P][D], f[P];
        for (i32 i = 0; i < P; ++i)
        {
            for (i32 k = 0; k < D; ++k) { s[i][k] = start[k]; }
            if (i > 0) { s[i][i - 1] += delta; }
            f[i] = fn(s[i]);
        }
        i32 lo = 0;
        for (i32 it = 0; it < iters; ++it)
        {
            i32 hi = 0, nh = 0;
            lo = 0;
            for (i32 i = 1; i < P; ++i)
            {
                if (f[i] < f[lo]) { lo = i; }
                if (f[i] > f[hi])
                {
                    nh = hi;
                    hi = i;
                }
                else if (f[i] > f[nh]) { nh = i; }
            }
            const f64 a = std::fabs(f[lo]), b = std::fabs(f[hi]);
            if (2.0 * std::fabs(a - b) < (a + b) * tol) { break; }
            f64 o[D] = {};
            for (i32 i = 0; i < P; ++i)
            {
                if (i == hi) { continue; }
                for (i32 k = 0; k < D; ++k) { o[k] += s[i][k] / D; }
            }
            f64 r[D], e[D], c[D];
            for (i32 k = 0; k < D; ++k) { r[k] = o[k] + (o[k] - s[hi][k]); }
            const f64 fr = fn(r);
            if (fr < f[nh])
            {
                if (fr < f[lo])
                {
                    for (i32 k = 0; k < D; ++k) { e[k] = o[k] + 2.0 * (o[k] - s[hi][k]); }
                    const f64 fe = fn(e);
                    if (fe < fr)
                    {
                        std::copy(e, e + D, s[hi]);
                        f[hi] = fe;
                        continue;
                    }
                }
                std::copy(r, r + D, s[hi]);
                f[hi] = fr;
                continue;
            }
            for (i32 k = 0; k < D; ++k) { c[k] = o[k] - 0.5 * (o[k] - s[hi][k]); }
            const f64 fc = fn(c);
            if (fc < f[hi])
            {
                std::copy(c, c + D, s[hi]);
                f[hi] = fc;
                continue;
            }
            for (i32 i = 0; i < P; ++i)
            {
                if (i == lo) { continue; }
                for (i32 k = 0; k < D; ++k) { s[i][k] = s[lo][k] + 0.5 * (s[i][k] - s[lo][k]); }
                f[i] = fn(s[i]);
            }
        }
        std::copy(s[lo], s[lo] + D, best);
        return f[lo];
    }

    dvec3 view_dir(i32 t)
    {
        const f64 x = static_cast<f64>(t) / (N - 1);
        const f64 theta = std::min(1.57, std::acos(1.0 - x * x));
        return {std::sin(theta), 0.0, std::cos(theta)};
    }

    f64 alpha_of(i32 a)
    {
        const f64 r = static_cast<f64>(a) / (N - 1);
        return std::max(r * r, MIN_ALPHA);
    }

    // the energy the fitted lobe puts into cones (half-angle 5 / 15 / 40 degrees, around the lobe's average direction
    // and 20 / 40 degrees off it) against the BRDF's, 2^20 samples each, relative to the BRDF's whole albedo
    void report(const std::vector<dmat3>& tab, const std::vector<f64>& mag)
    {
        f64 worst = 0.0, sum = 0.0;
        i32 count = 0;
        for (i32 a = 2; a < N; a += 10)
        {
            for (i32 t = 0; t < N; t += 9)
            {
                ltc_t l2 = {};
                const dvec3 v = view_dir(t);
                const f64 alpha = alpha_of(a);
                l2.m = tab[static_cast<size_t>(a + t * N)];
                l2.inv_m = inverse(l2.m);
                l2.det_m = std::fabs(det(l2.m));
                dvec3 avg;
                f64 nrm, fr;
                average_terms(v, alpha, nrm, fr, avg);
                for (const f64 off : {0.0, 20.0, 40.0})
                {
                    for (const f64 half : {5.0, 15.0, 40.0})
                    {
                        const f64 ang = std::atan2(avg.x, avg.z) - off * PI / 180.0;
                        const dvec3 c = {std::sin(ang), 0.0, std::cos(ang)};
                        const f64 cc = std::cos(half * PI / 180.0);
                        constexpr i32 S = 1024;
                        f64 e_b = 0.0, e_l = 0.0;
                        for (i32 j = 0; j < S; ++j)
                        {
                            for (i32 i = 0; i < S; ++i)
                            {
                                const f64 u1 = (i + 0.5) / S, u2 = (j + 0.5) / S;
                                f64 pdf;
                                const dvec3 lb = brdf_sample(v, alpha, u1, u2);
                                const f64 e = brdf_eval(v, lb, alpha, pdf);
                                if (pdf > 0.0 && dot(lb, c) > cc) { e_b += e / pdf; }
                                const dvec3 ll = l2.sample(u1, u2);
                                if (ll.z > 0.0 && dot(ll, c) > cc) { e_l += 1.0; }
                            }
                        }
                        e_b /= static_cast<f64>(S) * S;
                        e_l = e_l / (static_cast<f64>(S) * S) * mag[static_cast<size_t>(a + t * N) * 2];
                        const f64 rel = std::fabs(e_l - e_b) / std::max(nrm, 1e-6);
                        worst = std::max(worst, rel);
                        sum += rel;
                        ++count;
                    }
                }
            }
        }
        std::printf("tau-ltc-fit: %d x %d fits; cone energy error (of the albedo): mean %.4f, worst %.4f\n", N, N,
                    sum / count, worst);
    }
} // namespace

int main(int argc, char** argv)
{
    const std::string out_path = argc > 1 ? argv[1] : "src/tau/render/ltc_data.h";
    std::vector<dmat3> tab(static_cast<size_t>(N * N));
    std::vector<f64> mag(static_cast<size_t>(N * N) * 2);
    ltc_t ltc;
    for (i32 a = N - 1; a >= 0; --a)
    {
        for (i32 t = 0; t < N; ++t)
        {
            const dvec3 v = view_dir(t);
            const f64 alpha = alpha_of(a);
            dvec3 avg;
            average_terms(v, alpha, ltc.magnitude, ltc.fresnel, avg);
            const bool iso = t == 0;
            if (iso)
            {
                // normal incidence: a lobe symmetric around z, from the previous (rougher) row's fit
                ltc.x = {1, 0, 0};
                ltc.y = {0, 1, 0};
                ltc.z = {0, 0, 1};
                if (a == N - 1) { ltc.m00 = ltc.m11 = 1.0; }
                else
                {
                    ltc.m00 = tab[static_cast<size_t>(a + 1)].m[0][0];
                    ltc.m11 = tab[static_cast<size_t>(a + 1)].m[1][1];
                }
                ltc.m02 = 0.0;
            }
            else
            {
                // the previous fit's parameters in a frame around the average direction
                ltc.x = {avg.z, 0.0, -avg.x};
                ltc.y = {0, 1, 0};
                ltc.z = avg;
            }
            ltc.update();
            const f64 start[3] = {ltc.m00, ltc.m11, ltc.m02};
            f64 best[3];
            nelder_mead(best, start, 0.05, 1e-5, 100,
                        [&](const f64* p)
                        {
                            set_params(ltc, p, iso);
                            return fit_error(ltc, v, alpha);
                        });
            set_params(ltc, best, iso);
            dmat3 m = ltc.m;
            // couplings with y vanish for an isotropic BRDF
            m.m[0][1] = m.m[1][0] = m.m[1][2] = m.m[2][1] = 0.0;
            const size_t i = static_cast<size_t>(a + t * N);
            tab[i] = m;
            // near grazing part of the lobe lies below the horizon, which the shader clips: scaling the amplitude by
            // the share above it measured worse (mean cone error 1.3 -> 1.65 %)
            mag[i * 2] = ltc.magnitude;
            mag[i * 2 + 1] = ltc.fresnel;
        }
    }
    report(tab, mag);

    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f)
    {
        std::fprintf(stderr, "tau-ltc-fit: cannot write %s\n", out_path.c_str());
        return 1;
    }
    std::fprintf(
        f,
        "// generated by tau-ltc-fit, do not edit: linearly transformed cosines fitted to tau_brdf.slang's GGX "
        "(height-\n// correlated Smith, F = 1), row t = sqrt(1 - n.v) * %d, column a = perceptual roughness * "
        "%d\n#pragma once\n\n#include \"tau/defines.h\"\n#include \"tau/rhi/shader_shared.h\"\n\n"
        "namespace tau::renderer::ltc_data\n{\n",
        N - 1, N - 1);
    std::fprintf(f,
                 "    // inverse matrix (m00, m02, m20, m22), row-major, scaled so m11 = 1\n    // clang-format off\n"
                 "    inline constexpr f32 INV_MATRIX[TAU_LTC_SIZE * TAU_LTC_SIZE * 4] = {\n");
    for (i32 i = 0; i < N * N; ++i)
    {
        const dmat3 inv = inverse(tab[static_cast<size_t>(i)]);
        const f64 s = inv.m[1][1];
        std::fprintf(f, "%.7g,%.7g,%.7g,%.7g,%s", inv.m[0][0] / s, inv.m[0][2] / s, inv.m[2][0] / s, inv.m[2][2] / s,
                     (i % 4 == 3) ? "\n" : "");
    }
    std::fprintf(
        f, "    };\n    // directional albedo with F = 1 and its Schlick part: integral of BRDF x cos x F = F0 x + "
           "(1 - F0) y\n    inline constexpr f32 AMPLITUDE[TAU_LTC_SIZE * TAU_LTC_SIZE * 2] = {\n");
    for (i32 i = 0; i < N * N; ++i)
    {
        std::fprintf(f, "%.7g,%.7g,%s", mag[static_cast<size_t>(i) * 2], mag[static_cast<size_t>(i) * 2 + 1],
                     (i % 8 == 7) ? "\n" : "");
    }
    std::fprintf(f, "    };\n    // clang-format on\n} // namespace tau::renderer::ltc_data\n");
    std::fclose(f);
    std::printf("tau-ltc-fit: wrote %s\n", out_path.c_str());
    return 0;
}
