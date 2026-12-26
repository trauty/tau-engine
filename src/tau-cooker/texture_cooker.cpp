#include "texture_cooker.h"

#include "tau/asset_sources.h"
#include "tau/assets/texture.h"
#include "tau/defines.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/rhi/vulkan.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <ktx.h>
#include <stb/stb_image.h>
#include <stb/stb_image_resize2.h>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// libktx's Basis encoder initialises its tables on first use without a lock; called once before parallel cooks
namespace basisu { void basisu_encoder_init(bool use_opencl, bool opencl_force_serialization); }

namespace tau::cooker::texture
{
    namespace
    {
        // round to nearest even, like a _Float16 cast (Windows runtime doens't have this one)
        u16 to_half(f32 value)
        {
            const u32 bits = std::bit_cast<u32>(value);
            const u32 sign = (bits >> 16) & 0x8000u;
            const u32 abs = bits & 0x7fffffffu;
            // nan, inf, or rounds to inf (>= 65520)
            if (abs >= 0x7f800000u) { return static_cast<u16>(sign | (abs > 0x7f800000u ? 0x7e00u : 0x7c00u)); }
            if (abs >= 0x477ff000u) { return static_cast<u16>(sign | 0x7c00u); }

            const auto round = [](u32 kept, u32 rest, u32 halfway)
            { return kept + ((rest > halfway || (rest == halfway && (kept & 1u))) ? 1u : 0u); };

            // below 2^-14: a subnormal half, 2^-25 and less round to zero
            if (abs < 0x38800000u)
            {
                if (abs <= 0x33000000u) { return static_cast<u16>(sign); }
                const u32 shift = 126u - (abs >> 23);
                const u32 mantissa = (abs & 0x7fffffu) | 0x800000u;
                return static_cast<u16>(sign |
                                        round(mantissa >> shift, mantissa & ((1u << shift) - 1u), 1u << (shift - 1u)));
            }
            return static_cast<u16>(sign | round((abs - 0x38000000u) >> 13, abs & 0x1fffu, 0x1000u));
        }

        std::string to_lower(std::string s)
        {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
            return s;
        }

        texture_kind_e kind_from_name(const std::string& path)
        {
            const std::string lower = to_lower(std::filesystem::path(path).filename().string());
            if (lower.find("_normal") != std::string::npos || lower.find("_n.") != std::string::npos)
            {
                return texture_kind_e::NORMAL;
            }
            if (lower.ends_with(".hdr")) { return texture_kind_e::HDRI; }
            if (lower.find("_orm") != std::string::npos || lower.find("_mask") != std::string::npos ||
                lower.find("_roughness") != std::string::npos || lower.find("_metallic") != std::string::npos)
            {
                return texture_kind_e::DATA;
            }
            return texture_kind_e::COLOR;
        }

        const char* kind_key(texture_kind_e kind)
        {
            switch (kind)
            {
            case texture_kind_e::COLOR: return "color";
            case texture_kind_e::NORMAL: return "normal";
            case texture_kind_e::DATA: return "data";
            case texture_kind_e::HDRI: return "hdri";
            }
            return "color";
        }

        struct image_t
        {
            u32 width = 0;
            u32 height = 0;
            std::vector<u8> rgba;
        };

        // box filter from the previous level, sRGB in linear light, alpha unweighted
        image_t half_size(const image_t& from, bool srgb)
        {
            image_t to{std::max(1u, from.width / 2), std::max(1u, from.height / 2), {}};
            to.rgba.resize(static_cast<size_t>(to.width) * to.height * 4);
            stbir_resize(from.rgba.data(), static_cast<i32>(from.width), static_cast<i32>(from.height), 0,
                         to.rgba.data(), static_cast<i32>(to.width), static_cast<i32>(to.height), 0, STBIR_RGBA_NO_AW,
                         srgb ? STBIR_TYPE_UINT8_SRGB : STBIR_TYPE_UINT8, STBIR_EDGE_CLAMP, STBIR_FILTER_BOX);
            return to;
        }

        // linear values, rgba
        struct image_f_t
        {
            u32 width = 0;
            u32 height = 0;
            std::vector<f32> rgba;
        };

        image_f_t half_size(const image_f_t& from)
        {
            image_f_t to{std::max(1u, from.width / 2), std::max(1u, from.height / 2), {}};
            to.rgba.resize(static_cast<size_t>(to.width) * to.height * 4);
            stbir_resize(from.rgba.data(), static_cast<i32>(from.width), static_cast<i32>(from.height), 0,
                         to.rgba.data(), static_cast<i32>(to.width), static_cast<i32>(to.height), 0, STBIR_RGBA_NO_AW,
                         STBIR_TYPE_FLOAT, STBIR_EDGE_CLAMP, STBIR_FILTER_BOX);
            return to;
        }

        void fit(image_f_t& image, u32 width, u32 height)
        {
            while (image.width > width || image.height > height) { image = half_size(image); }
        }

        vec3 unit_normal(const vec3& n)
        {
            const f32 len = length(n);
            return len > 1e-3f ? n / len : vec3(0.0f, 0.0f, 1.0f);
        }

        // a normal map's texels at unit length: 8 bits and JPEG leave a file's shorter, which reads as bumps that are
        // not there. No blue: the file holds x and y
        image_f_t unit_normals(const image_t& from)
        {
            image_f_t to{from.width, from.height, {}};
            to.rgba.resize(from.rgba.size());
            for (size_t i = 0; i < from.rgba.size(); i += 4)
            {
                const u8* p = &from.rgba[i];
                vec3 n(static_cast<f32>(p[0]) / 127.5f - 1.0f, static_cast<f32>(p[1]) / 127.5f - 1.0f,
                       static_cast<f32>(p[2]) / 127.5f - 1.0f);
                if (p[2] == 0) { n.z = std::sqrt(std::max(1.0f - n.x * n.x - n.y * n.y, 0.0f)); }
                n = unit_normal(n);
                to.rgba[i] = n.x;
                to.rgba[i + 1] = n.y;
                to.rgba[i + 2] = n.z;
                to.rgba[i + 3] = static_cast<f32>(p[3]) / 255.0f;
            }
            return to;
        }

        // unit: x and y are all that is kept, z is rebuilt from them. Else the filtered vectors: their length tells how
        // far the texels below disagree
        image_t normal_texels(const image_f_t& from, bool unit)
        {
            const auto byte = [](f32 v) { return static_cast<u8>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f)); };
            image_t to{from.width, from.height, {}};
            to.rgba.resize(from.rgba.size());
            for (size_t i = 0; i < from.rgba.size(); i += 4)
            {
                vec3 n(from.rgba[i], from.rgba[i + 1], from.rgba[i + 2]);
                if (const f32 len = length(n); unit && len > 1e-3f) { n = n / len; }
                to.rgba[i] = byte(n.x * 0.5f + 0.5f);
                to.rgba[i + 1] = byte(n.y * 0.5f + 0.5f);
                // 0 says there is no z
                to.rgba[i + 2] = std::max<u8>(byte(n.z * 0.5f + 0.5f), 1);
                to.rgba[i + 3] = byte(from.rgba[i + 3]);
            }
            return to;
        }

        // the normals a roughness map takes up, at its top level's size, at unit length again: the bumps finer than it
        // are drawn up close and must not count there
        image_f_t roughness_bumps(std::span<const u8> bytes, const std::string& owner, u32 width, u32 height)
        {
            i32 file_width = 0;
            i32 file_height = 0;
            i32 channels = 0;
            stbi_uc* pixels = stbi_load_from_memory(bytes.data(), static_cast<i32>(bytes.size()), &file_width,
                                                    &file_height, &channels, STBI_rgb_alpha);
            if (!pixels)
            {
                TAU_LOG_WARN("TEXTURE_COOKER", "{}: its normal map does not decode, its roughness stays as it is",
                             owner);
                return {};
            }
            image_t top{static_cast<u32>(file_width), static_cast<u32>(file_height), {}};
            top.rgba.assign(pixels, pixels + static_cast<size_t>(file_width) * file_height * 4);
            stbi_image_free(pixels);

            image_f_t bumps = unit_normals(top);
            if (bumps.width <= width && bumps.height <= height) { return bumps; }

            fit(bumps, width, height);
            for (size_t i = 0; i < bumps.rgba.size(); i += 4)
            {
                f32* n = &bumps.rgba[i];
                const vec3 unit = unit_normal({n[0], n[1], n[2]});
                std::copy_n(&unit.x, 3, n);
            }
            return bumps;
        }

        // the spread of the normals a texel at x, y of a level of this size stands for: 1 / kappa of the von
        // Mises-Fisher lobe whose mean is as long as theirs
        f32 normal_variance(const image_f_t& bumps, u32 width, u32 height, u32 x, u32 y)
        {
            const u32 bx = std::min(x * bumps.width / width, bumps.width - 1);
            const u32 by = std::min(y * bumps.height / height, bumps.height - 1);
            const f32* n = &bumps.rgba[(static_cast<size_t>(by) * bumps.width + bx) * 4];
            const f32 r2 = std::min(n[0] * n[0] + n[1] * n[1] + n[2] * n[2], 1.0f);
            const f32 r = std::max(std::sqrt(r2), 1e-3f);
            return (1.0f - r2) / (r * (3.0f - r2));
        }

        // alpha^2 = roughness^4 is what adds up: a level's is the mean of its texels' plus twice the spread of the
        // normals that the normal map's same level no longer shows
        image_f_t alpha2_of(const image_t& from)
        {
            image_f_t to{from.width, from.height, {}};
            to.rgba.resize(from.rgba.size());
            for (size_t i = 0; i < from.rgba.size(); i += 4)
            {
                const f32 r = static_cast<f32>(from.rgba[i + 1]) / 255.0f;
                to.rgba[i] = r * r * r * r;
            }
            return to;
        }

        void bake_roughness(image_t& level, const image_f_t& alpha2, const image_f_t& bumps)
        {
            for (u32 y = 0; y < level.height; y++)
            {
                for (u32 x = 0; x < level.width; x++)
                {
                    const size_t i = (static_cast<size_t>(y) * level.width + x) * 4;
                    const f32 a2 = alpha2.rgba[i] + 2.0f * normal_variance(bumps, level.width, level.height, x, y);
                    level.rgba[i + 1] =
                        static_cast<u8>(std::sqrt(std::sqrt(std::clamp(a2, 0.0f, 1.0f))) * 255.0f + 0.5f);
                }
            }
        }

        void add_kv(ktxTexture2* tex, const char* key, const std::string& value)
        { ktxHashList_AddKVPair(&tex->kvDataHead, key, static_cast<u32>(value.length()) + 1, value.c_str()); }

        // the linear mean colour of the source pixels, before any resize (an emissive decal's light takes its strength
        // from it); "r g b"
        std::string mean_rgb(const stbi_uc* pixels, size_t count, bool srgb)
        {
            double acc[3] = {0.0, 0.0, 0.0};
            for (size_t k = 0; k < count; ++k)
            {
                for (i32 c = 0; c < 3; ++c)
                {
                    const double v = pixels[4 * k + c] / 255.0;
                    acc[c] += srgb ? (v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4)) : v;
                }
            }
            if (count == 0) { return "1 1 1"; }
            // shortest round trip
            return std::format("{} {} {}", static_cast<f32>(acc[0] / count), static_cast<f32>(acc[1] / count),
                               static_cast<f32>(acc[2] / count));
        }

        constexpr u32 ZSTD_LEVEL = 18;

        bool deflate(ktxTexture2* tex, const std::string& owner)
        {
            if (tex->supercompressionScheme != KTX_SS_NONE) { return true; }
            if (const ktx_error_code_e res = ktxTexture2_DeflateZstd(tex, ZSTD_LEVEL); res != KTX_SUCCESS)
            {
                TAU_LOG_ERROR("TEXTURE_COOKER", "Failed to zstd '{}': {}", owner, ktxErrorString(res));
                return false;
            }
            return true;
        }

        bool encode(ktxTexture2* tex, const texture_import_t& settings, const std::string& owner, u32 threads)
        {
            if (settings.compression == texture_compression_e::NONE) { return deflate(tex, owner); }

            ktxBasisParams params = {};
            params.structSize = sizeof(params);
            params.threadCount = threads > 0 ? threads : std::max(1u, std::thread::hardware_concurrency());
            params.normalMap = settings.kind == texture_kind_e::NORMAL ? KTX_TRUE : KTX_FALSE;

            switch (settings.compression)
            {
            case texture_compression_e::ETC1S:
                params.uastc = KTX_FALSE;
                params.compressionLevel = KTX_ETC1S_DEFAULT_COMPRESSION_LEVEL;
                break;
            case texture_compression_e::UASTC:
            case texture_compression_e::NONE:
                params.uastc = KTX_TRUE;
                params.uastcFlags = KTX_PACK_UASTC_LEVEL_DEFAULT;
                break;
            }

            if (const ktx_error_code_e res = ktxTexture2_CompressBasisEx(tex, &params); res != KTX_SUCCESS)
            {
                TAU_LOG_ERROR("TEXTURE_COOKER", "Failed to compress '{}': {}", owner, ktxErrorString(res));
                return false;
            }
            return settings.compression == texture_compression_e::ETC1S || deflate(tex, owner);
        }

        bool save(ktxTexture2* tex, const std::string& output_path, const std::string& owner)
        {
            ktx_uint8_t* bytes = nullptr;
            ktx_size_t size = 0;
            if (ktxTexture_WriteToMemory(ktxTexture(tex), &bytes, &size) != KTX_SUCCESS)
            {
                TAU_LOG_ERROR("TEXTURE_COOKER", "Failed to encode '{}' for '{}'", owner, output_path);
                return false;
            }
            const bool ok = os::write_file_atomic(output_path, std::span<const u8>(bytes, size));
            std::free(bytes);
            return ok;
        }

        // already Basis (KHR_texture_basisu) or GPU-ready
        bool pass_through(std::span<const u8> bytes, const std::string& output_path, const texture_import_t& settings,
                          const std::string& owner)
        {
            ktxTexture2* tex = nullptr;
            if (ktxTexture2_CreateFromMemory(bytes.data(), bytes.size(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT,
                                             &tex) != KTX_SUCCESS)
            {
                TAU_LOG_ERROR("TEXTURE_COOKER", "Not a KTX2 texture: {}", owner);
                return false;
            }

            ktxHashList_DeleteKVPair(&tex->kvDataHead, "tau_tex_type");
            add_kv(tex, "tau_tex_type", kind_key(settings.kind));

            const bool ok = deflate(tex, owner) && save(tex, output_path, owner);
            ktxTexture_Destroy(ktxTexture(tex));
            return ok;
        }

        // a cube texel's direction, (u, v) in [-1, 1] across the face; Vulkan's face order and orientation
        vec3 face_dir(u32 face, f32 u, f32 v)
        {
            switch (face)
            {
            case 0: return {1.0f, -v, -u};
            case 1: return {-1.0f, -v, u};
            case 2: return {u, 1.0f, v};
            case 3: return {u, -1.0f, -v};
            case 4: return {u, -v, 1.0f};
            default: return {-u, -v, -1.0f};
            }
        }

        struct equirect_t
        {
            i32 width = 0;
            i32 height = 0;
            std::vector<f32> rgb;

            const f32* at(i32 x, i32 y) const { return &rgb[(static_cast<size_t>(y) * width + x) * 3]; }

            // Blender's mapping on the engine's axes: the image centre faces +X, -Z a quarter to the left, row 0 is up
            vec3 sample(const vec3& d) const
            {
                const f32 u = std::atan2(d.z, d.x) / (2.0f * PI) + 0.5f;
                const f32 v = std::acos(std::clamp(d.y, -1.0f, 1.0f)) / PI;
                const f32 fx = u * static_cast<f32>(width) - 0.5f;
                const f32 fy = std::clamp(v * static_cast<f32>(height) - 0.5f, 0.0f, static_cast<f32>(height - 1));
                const i32 x0 = static_cast<i32>(std::floor(fx));
                const i32 y0 = static_cast<i32>(fy);
                const f32 tx = fx - static_cast<f32>(x0);
                const f32 ty = fy - static_cast<f32>(y0);
                const i32 xa = ((x0 % width) + width) % width;
                const i32 xb = (xa + 1) % width;
                const i32 y1 = std::min(y0 + 1, height - 1);
                vec3 c;
                for (i32 k = 0; k < 3; k++)
                {
                    const f32 top = at(xa, y0)[k] + (at(xb, y0)[k] - at(xa, y0)[k]) * tx;
                    const f32 bottom = at(xa, y1)[k] + (at(xb, y1)[k] - at(xa, y1)[k]) * tx;
                    c[k] = top + (bottom - top) * ty;
                }
                return c;
            }
        };

        f32 luminance(const f32* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }

        // the cosine-weighted mean luminance over the upper hemisphere (pi x it: the light on an upward surface),
        // each luminance capped at `cap`
        f64 upward_mean(const equirect_t& img, f32 cap)
        {
            f64 sum = 0.0;
            f64 weight = 0.0;
            for (i32 y = 0; y < img.height / 2; y++)
            {
                const f64 theta = (y + 0.5) / img.height * PI;
                const f64 w = std::cos(theta) * std::sin(theta);
                f64 row = 0.0;
                for (i32 x = 0; x < img.width; x++) { row += std::min(luminance(img.at(x, y)), cap); }
                sum += row * w;
                weight += w * img.width;
            }
            return weight > 0.0 ? sum / weight : 0.0;
        }

        // the share of the upward light from texels brighter than `over`
        f64 upward_share(const equirect_t& img, f32 over)
        {
            f64 above = 0.0;
            f64 all = 0.0;
            for (i32 y = 0; y < img.height / 2; y++)
            {
                const f64 theta = (y + 0.5) / img.height * PI;
                const f64 w = std::cos(theta) * std::sin(theta);
                for (i32 x = 0; x < img.width; x++)
                {
                    const f32 l = luminance(img.at(x, y));
                    all += l * w;
                    if (l > over) { above += l * w; }
                }
            }
            return all > 0.0 ? above / all : 0.0;
        }

        using cube_level_t = std::array<std::vector<f32>, 6>; // RGBA per face

        constexpr u32 HDRI_SUBSAMPLES = 4;
        constexpr f32 HALF_MAX = 65504.0f;

        bool cook_hdri(std::span<const u8> bytes, const std::string& output_path, const texture_import_t& settings,
                       const std::string& owner)
        {
            equirect_t img;
            i32 channels = 0;
            f32* pixels = stbi_loadf_from_memory(bytes.data(), static_cast<i32>(bytes.size()), &img.width, &img.height,
                                                 &channels, STBI_rgb);
            if (!pixels)
            {
                TAU_LOG_ERROR("TEXTURE_COOKER", "Failed to decode HDR image: {}", owner);
                return false;
            }
            img.rgb.assign(pixels, pixels + static_cast<size_t>(img.width) * img.height * 3);
            stbi_image_free(pixels);
            for (f32& c : img.rgb) { c = std::isfinite(c) ? std::max(c, 0.0f) : 0.0f; }

            // the clip is relative to the mean after it: iterated, the mean only falls
            const f64 raw_mean = upward_mean(img, INFINITY);
            f64 mean = raw_mean;
            f32 cap = INFINITY;
            if (settings.clip > 0.0f && mean > 0.0)
            {
                for (i32 i = 0; i < 32; i++)
                {
                    cap = static_cast<f32>(settings.clip * mean);
                    const f64 next = upward_mean(img, cap);
                    const bool done = std::abs(next - mean) <= 1e-5 * mean;
                    mean = next;
                    if (done) { break; }
                }
                cap = static_cast<f32>(settings.clip * mean);
            }
            const f64 clipped_share = std::isfinite(cap) ? upward_share(img, cap) : 0.0;
            if (mean <= 0.0)
            {
                TAU_LOG_WARN("TEXTURE_COOKER", "{} is black above the horizon: not normalised", owner);
                mean = 1.0;
            }
            const f32 scale = static_cast<f32>(1.0 / mean);
            u64 overflow = 0;
            f32 peak = 0.0f;
            for (size_t k = 0; k < img.rgb.size(); k += 3)
            {
                f32* c = &img.rgb[k];
                const f32 l = luminance(c);
                const f32 s = (l > cap ? cap / l : 1.0f) * scale;
                for (i32 j = 0; j < 3; j++)
                {
                    c[j] *= s;
                    if (c[j] > HALF_MAX)
                    {
                        c[j] = HALF_MAX;
                        overflow++;
                    }
                }
                peak = std::max(peak, luminance(c));
            }

            const u32 natural = std::bit_floor(std::max(1u, static_cast<u32>(img.width) / 4));
            const u32 cap_size = settings.max_size > 0 ? std::bit_floor(settings.max_size) : natural;
            const u32 size = std::min(natural, cap_size);

            // sampled at the source's density, box filtered down to the face size
            cube_level_t level;
            {
                std::vector<std::thread> workers;
                for (u32 face = 0; face < 6; face++)
                {
                    workers.emplace_back(
                        [&, face]
                        {
                            std::vector<f32>& out = level[face];
                            out.assign(static_cast<size_t>(natural) * natural * 4, 1.0f);
                            const f32 inv = 1.0f / static_cast<f32>(natural * HDRI_SUBSAMPLES);
                            for (u32 y = 0; y < natural; y++)
                            {
                                for (u32 x = 0; x < natural; x++)
                                {
                                    vec3 acc = {0.0f, 0.0f, 0.0f};
                                    for (u32 b = 0; b < HDRI_SUBSAMPLES; b++)
                                    {
                                        for (u32 a = 0; a < HDRI_SUBSAMPLES; a++)
                                        {
                                            const f32 u = (static_cast<f32>(x * HDRI_SUBSAMPLES + a) + 0.5f) * inv;
                                            const f32 v = (static_cast<f32>(y * HDRI_SUBSAMPLES + b) + 0.5f) * inv;
                                            acc +=
                                                img.sample(normalize(face_dir(face, u * 2.0f - 1.0f, v * 2.0f - 1.0f)));
                                        }
                                    }
                                    acc = acc * (1.0f / static_cast<f32>(HDRI_SUBSAMPLES * HDRI_SUBSAMPLES));
                                    f32* o = &out[(static_cast<size_t>(y) * natural + x) * 4];
                                    o[0] = acc.x;
                                    o[1] = acc.y;
                                    o[2] = acc.z;
                                }
                            }
                        });
                }
                for (std::thread& w : workers) { w.join(); }
            }

            const auto half_level = [](const cube_level_t& from, u32 from_size)
            {
                const u32 to_size = std::max(1u, from_size / 2);
                cube_level_t to;
                for (u32 face = 0; face < 6; face++)
                {
                    to[face].resize(static_cast<size_t>(to_size) * to_size * 4);
                    for (u32 y = 0; y < to_size; y++)
                    {
                        for (u32 x = 0; x < to_size; x++)
                        {
                            for (u32 c = 0; c < 4; c++)
                            {
                                const auto src = [&](u32 sx, u32 sy)
                                { return from[face][(static_cast<size_t>(sy) * from_size + sx) * 4 + c]; };
                                to[face][(static_cast<size_t>(y) * to_size + x) * 4 + c] =
                                    0.25f * (src(2 * x, 2 * y) + src(2 * x + 1, 2 * y) + src(2 * x, 2 * y + 1) +
                                             src(2 * x + 1, 2 * y + 1));
                            }
                        }
                    }
                }
                return to;
            };

            u32 level_size = natural;
            while (level_size > size)
            {
                level = half_level(level, level_size);
                level_size /= 2;
            }

            const u32 mip_count = static_cast<u32>(std::countr_zero(size)) + 1;
            const ktxTextureCreateInfo create_info = {
                .vkFormat = static_cast<u32>(VK_FORMAT_R16G16B16A16_SFLOAT),
                .baseWidth = size,
                .baseHeight = size,
                .baseDepth = 1,
                .numDimensions = 2,
                .numLevels = mip_count,
                .numLayers = 1,
                .numFaces = 6,
                .isArray = KTX_FALSE,
                .generateMipmaps = KTX_FALSE,
            };
            ktxTexture2* tex = nullptr;
            if (ktxTexture2_Create(&create_info, KTX_TEXTURE_CREATE_ALLOC_STORAGE, &tex) != KTX_SUCCESS)
            {
                TAU_LOG_ERROR("TEXTURE_COOKER", "Failed to create ktx2 cube: {}", owner);
                return false;
            }

            std::vector<u16> halfs;
            for (u32 mip = 0; mip < mip_count; mip++)
            {
                if (mip > 0) { level = half_level(level, size >> (mip - 1)); }
                for (u32 face = 0; face < 6; face++)
                {
                    halfs.resize(level[face].size());
                    for (size_t k = 0; k < halfs.size(); k++) { halfs[k] = to_half(level[face][k]); }
                    ktxTexture_SetImageFromMemory(ktxTexture(tex), mip, 0, face,
                                                  reinterpret_cast<const ktx_uint8_t*>(halfs.data()),
                                                  halfs.size() * sizeof(u16));
                }
            }

            add_kv(tex, "tau_tex_type", kind_key(texture_kind_e::HDRI));
            add_kv(tex, "tau_hdri_scale", std::format("{}", scale));

            TAU_LOG_INFO(
                "TEXTURE_COOKER",
                "HDRI {}: {}x{} -> 6 x {}^2, upward mean {:.4g} ({:.4g} after the clip) scaled to 1, peak {:.4g} "
                "x the mean, {:.1f} % of the upward light over 100 x the mean{}",
                owner, img.width, img.height, size, raw_mean, 1.0 / scale, peak, 100.0 * upward_share(img, 100.0f),
                std::isfinite(cap)
                    ? std::format(", the clip at {} removed {:.1f} %", settings.clip, 100.0 * clipped_share)
                    : std::string{});
            if (overflow > 0)
            {
                TAU_LOG_WARN("TEXTURE_COOKER", "{}: {} values over the fp16 maximum clamped (clip the sun?)", owner,
                             overflow);
            }

            const bool ok = deflate(tex, owner) && save(tex, output_path, owner);
            ktxTexture_Destroy(ktxTexture(tex));
            return ok;
        }

        // a 1D file resampled onto this many points per axis
        constexpr u32 LUT_FROM_1D = 33;

        struct cube_t
        {
            u32 size = 0;
            bool is_3d = true;
            f32 domain_min[3] = {0.0f, 0.0f, 0.0f};
            f32 domain_max[3] = {1.0f, 1.0f, 1.0f};
            // rgb triples, red fastest (3D)
            std::vector<f32> rgb;
        };

        // the Adobe / Resolve .cube text: TITLE, LUT_3D_SIZE or LUT_1D_SIZE, DOMAIN_MIN / MAX, *_INPUT_RANGE, '#'
        // comments, then the rows
        bool parse_cube(std::span<const u8> bytes, const std::string& owner, cube_t& out)
        {
            const std::string text(bytes.begin(), bytes.end());
            u32 size_3d = 0, size_1d = 0, line_no = 0;
            const auto fail = [&](const std::string& why)
            {
                if (line_no == 0) { TAU_LOG_ERROR("TEXTURE_COOKER", "{}: {}", owner, why); }
                else
                {
                    TAU_LOG_ERROR("TEXTURE_COOKER", "{}:{}: {}", owner, line_no, why);
                }
                return false;
            };
            size_t at = 0;
            while (at < text.size())
            {
                size_t end = text.find('\n', at);
                if (end == std::string::npos) { end = text.size(); }
                std::string line = text.substr(at, end - at);
                at = end + 1;
                line_no++;
                if (const size_t hash = line.find('#'); hash != std::string::npos) { line.resize(hash); }

                std::vector<std::string> words;
                size_t w = 0;
                while (w < line.size())
                {
                    while (w < line.size() && std::isspace(static_cast<unsigned char>(line[w]))) { w++; }
                    const size_t start = w;
                    while (w < line.size() && !std::isspace(static_cast<unsigned char>(line[w]))) { w++; }
                    if (w > start) { words.push_back(line.substr(start, w - start)); }
                }
                if (words.empty() || words[0] == "TITLE") { continue; }

                const auto number = [&](const std::string& s, f32& v)
                {
                    char* stop = nullptr;
                    v = std::strtof(s.c_str(), &stop);
                    return stop && *stop == '\0' && std::isfinite(v);
                };
                const auto count = [&](u32& v, u32 lo, u32 hi)
                {
                    char* stop = nullptr;
                    const unsigned long n = words.size() == 2 ? std::strtoul(words[1].c_str(), &stop, 10) : 0;
                    if (!stop || *stop != '\0' || n < lo || n > hi) { return false; }
                    v = static_cast<u32>(n);
                    return true;
                };
                const std::string& key = words[0];
                if (key == "LUT_3D_SIZE")
                {
                    if (!count(size_3d, 2, 256)) { return fail("LUT_3D_SIZE takes 2-256"); }
                }
                else if (key == "LUT_1D_SIZE")
                {
                    if (!count(size_1d, 2, 65536)) { return fail("LUT_1D_SIZE takes 2-65536"); }
                }
                else if (key == "DOMAIN_MIN" || key == "DOMAIN_MAX")
                {
                    f32* d = key == "DOMAIN_MIN" ? out.domain_min : out.domain_max;
                    if (words.size() != 4 || !number(words[1], d[0]) || !number(words[2], d[1]) ||
                        !number(words[3], d[2]))
                    {
                        return fail(key + " takes three numbers");
                    }
                }
                else if (key == "LUT_3D_INPUT_RANGE" || key == "LUT_1D_INPUT_RANGE")
                {
                    f32 lo = 0.0f, hi = 1.0f;
                    if (words.size() != 3 || !number(words[1], lo) || !number(words[2], hi))
                    {
                        return fail(key + " takes two numbers");
                    }
                    for (i32 c = 0; c < 3; c++)
                    {
                        out.domain_min[c] = lo;
                        out.domain_max[c] = hi;
                    }
                }
                else
                {
                    f32 v[3];
                    if (words.size() != 3 || !number(words[0], v[0]) || !number(words[1], v[1]) ||
                        !number(words[2], v[2]))
                    {
                        if (std::isalpha(static_cast<unsigned char>(key[0])) && out.rgb.empty())
                        {
                            TAU_LOG_WARN("TEXTURE_COOKER", "{}:{}: '{}' skipped", owner, line_no, key);
                            continue;
                        }
                        return fail("a row is three numbers");
                    }
                    out.rgb.insert(out.rgb.end(), v, v + 3);
                }
            }

            line_no = 0;
            if ((size_3d == 0) == (size_1d == 0)) { return fail("needs exactly one of LUT_3D_SIZE and LUT_1D_SIZE"); }
            out.is_3d = size_3d != 0;
            out.size = out.is_3d ? size_3d : size_1d;
            const size_t rows = out.is_3d ? size_t(out.size) * out.size * out.size : out.size;
            if (out.rgb.size() != rows * 3)
            {
                return fail(std::format("{} rows, the size needs {}", out.rgb.size() / 3, rows));
            }
            for (i32 c = 0; c < 3; c++)
            {
                if (!(out.domain_max[c] > out.domain_min[c])) { return fail("DOMAIN_MAX must exceed DOMAIN_MIN"); }
            }
            return true;
        }

        // the file's output at an input in [0, 1]^3: through its domain, interpolated (trilinear / per channel)
        std::array<f32, 3> cube_at(const cube_t& c, const f32 in[3])
        {
            f32 u[3];
            u32 i0[3], i1[3];
            f32 f[3];
            for (i32 k = 0; k < 3; k++)
            {
                u[k] = std::clamp((in[k] - c.domain_min[k]) / (c.domain_max[k] - c.domain_min[k]), 0.0f, 1.0f);
                const f32 x = u[k] * static_cast<f32>(c.size - 1);
                i0[k] = std::min(static_cast<u32>(x), c.size - 2);
                i1[k] = i0[k] + 1;
                f[k] = x - static_cast<f32>(i0[k]);
            }
            std::array<f32, 3> out = {};
            if (!c.is_3d)
            {
                for (i32 k = 0; k < 3; k++)
                {
                    out[k] = c.rgb[i0[k] * 3 + k] * (1.0f - f[k]) + c.rgb[i1[k] * 3 + k] * f[k];
                }
                return out;
            }
            const auto at = [&](u32 r, u32 g, u32 b, i32 k)
            { return c.rgb[(size_t(b) * c.size * c.size + size_t(g) * c.size + r) * 3 + k]; };
            for (i32 k = 0; k < 3; k++)
            {
                f32 acc = 0.0f;
                for (u32 corner = 0; corner < 8; corner++)
                {
                    const u32 r = corner & 1u ? i1[0] : i0[0];
                    const u32 g = corner & 2u ? i1[1] : i0[1];
                    const u32 b = corner & 4u ? i1[2] : i0[2];
                    const f32 wr = corner & 1u ? f[0] : 1.0f - f[0];
                    const f32 wg = corner & 2u ? f[1] : 1.0f - f[1];
                    const f32 wb = corner & 4u ? f[2] : 1.0f - f[2];
                    acc += wr * wg * wb * at(r, g, b, k);
                }
                out[k] = acc;
            }
            return out;
        }

    } // namespace

    // RGBA16F 3D over [0, 1]^3, red along x; a 3D file over [0, 1] copied, others resampled
    bool cook_lut(const std::string& input_path, const std::string& output_path)
    {
        std::ifstream file(input_path, std::ios::binary);
        const std::vector<u8> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        const std::string& owner = input_path;
        cube_t cube;
        if (!parse_cube(bytes, owner, cube)) { return false; }
        bool unit = true;
        for (i32 k = 0; k < 3; k++) { unit = unit && cube.domain_min[k] == 0.0f && cube.domain_max[k] == 1.0f; }
        const u32 side = cube.is_3d ? cube.size : LUT_FROM_1D;

        std::vector<u16> texels(size_t(side) * side * side * 4);
        for (u32 b = 0; b < side; b++)
        {
            for (u32 g = 0; g < side; g++)
            {
                for (u32 r = 0; r < side; r++)
                {
                    const size_t i = (size_t(b) * side * side + size_t(g) * side + r);
                    std::array<f32, 3> v;
                    if (cube.is_3d && unit) { v = {cube.rgb[i * 3], cube.rgb[i * 3 + 1], cube.rgb[i * 3 + 2]}; }
                    else
                    {
                        const f32 scale = 1.0f / static_cast<f32>(side - 1);
                        const f32 in[3] = {r * scale, g * scale, b * scale};
                        v = cube_at(cube, in);
                    }
                    for (i32 k = 0; k < 3; k++) { texels[i * 4 + k] = to_half(v[k]); }
                    texels[i * 4 + 3] = to_half(1.0f);
                }
            }
        }

        const ktxTextureCreateInfo create_info = {
            .vkFormat = static_cast<u32>(VK_FORMAT_R16G16B16A16_SFLOAT),
            .baseWidth = side,
            .baseHeight = side,
            .baseDepth = side,
            .numDimensions = 3,
            .numLevels = 1,
            .numLayers = 1,
            .numFaces = 1,
            .isArray = KTX_FALSE,
            .generateMipmaps = KTX_FALSE,
        };
        ktxTexture2* tex = nullptr;
        if (ktxTexture2_Create(&create_info, KTX_TEXTURE_CREATE_ALLOC_STORAGE, &tex) != KTX_SUCCESS)
        {
            TAU_LOG_ERROR("TEXTURE_COOKER", "Failed to create ktx2 3D texture: {}", owner);
            return false;
        }
        const size_t slice = size_t(side) * side * 4;
        for (u32 z = 0; z < side; z++)
        {
            ktxTexture_SetImageFromMemory(ktxTexture(tex), 0, 0, z,
                                          reinterpret_cast<const ktx_uint8_t*>(texels.data() + z * slice),
                                          slice * sizeof(u16));
        }
        TAU_LOG_INFO("TEXTURE_COOKER", "LUT {}: {} {}{} -> {}^3", owner, cube.is_3d ? "3D" : "1D", cube.size,
                     unit ? "" : " (domain resampled)", side);

        const bool ok = deflate(tex, owner) && save(tex, output_path, owner);
        ktxTexture_Destroy(ktxTexture(tex));
        return ok;
    }

    void init_encoder() { basisu::basisu_encoder_init(false, false); }

    nlohmann::json prepare_meta(const std::string& input_path, const nlohmann::json& project_defaults)
    {
        nlohmann::json meta = asset_sources::read_meta(input_path);
        if (meta.contains(import_settings::META_KEY)) { return meta; }

        const u64 type_id = get_type_id<texture_t>();
        const reflection::value_t base = import_settings::base(type_id, project_defaults);
        reflection::value_t value = base;
        texture_import_t* typed = value.as<texture_import_t>();
        if (!typed) { return meta; }
        texture_import_t& settings = *typed;

        const bool migrating = meta.contains("type") || meta.contains("srgb");
        if (migrating)
        {
            const std::string type = meta.value("type", std::string("color"));
            settings.kind = type == "normal" ? texture_kind_e::NORMAL
                            : type == "data" ? texture_kind_e::DATA
                                             : texture_kind_e::COLOR;
            settings.srgb = meta.value("srgb", settings.kind == texture_kind_e::COLOR);
            meta.erase("type");
            meta.erase("srgb");
        }
        else
        {
            settings.kind = kind_from_name(input_path);
            if (settings.kind != texture_kind_e::COLOR) { settings.srgb = false; }
        }

        meta[import_settings::META_KEY] = import_settings::meta_object(value.cref(), base.cref());
        asset_sources::write_meta(input_path, meta);
        TAU_LOG_INFO("TEXTURE_COOKER", "{} import settings of {}", migrating ? "Migrated the" : "Wrote first",
                     input_path);
        return meta;
    }

    u64 working_set(const std::string& input_path, const texture_import_t& settings, const std::string& normal_path)
    {
        std::error_code ec;
        const u64 file_bytes = std::filesystem::file_size(input_path, ec);
        if (ec) { return 0; }

        if (to_lower(std::filesystem::path(input_path).extension().string()) == ".ktx2") { return file_bytes * 3; }

        // measured peaks: ~30 B per pixel (decode, mips, Basis encoder), an HDRI ~70 (float equirect, cube faces)
        i32 width = 0;
        i32 height = 0;
        i32 channels = 0;
        if (!stbi_info(input_path.c_str(), &width, &height, &channels)) { return file_bytes * 8; }

        // vectors and alpha^2 as floats beside the bytes
        const u64 per_pixel = settings.kind == texture_kind_e::HDRI     ? 72
                              : settings.kind == texture_kind_e::NORMAL ? 64
                              : !normal_path.empty()                    ? 64
                                                                        : 32;
        u64 normals = 0;
        i32 nw = 0;
        i32 nh = 0;
        // the normal map's own size: its floats, the levels and the bytes they come from
        if (!normal_path.empty() && stbi_info(normal_path.c_str(), &nw, &nh, &channels))
        {
            const u64 normal_bytes = std::filesystem::file_size(normal_path, ec);
            normals = (ec ? 0 : normal_bytes) + static_cast<u64>(nw) * static_cast<u64>(nh) * 26;
        }
        return file_bytes + static_cast<u64>(width) * static_cast<u64>(height) * per_pixel + normals;
    }

    bool cook_texture(const std::string& input_path, const std::string& output_path, const texture_import_t& settings,
                      const std::string& normal_path, u32 threads)
    {
        const auto read = [](const std::string& path)
        {
            std::ifstream file(path, std::ios::binary);
            return std::vector<u8>((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        };
        const std::vector<u8> bytes = read(input_path);
        if (bytes.empty())
        {
            TAU_LOG_ERROR("TEXTURE_COOKER", "Failed to read texture: {}", input_path);
            return false;
        }

        const std::string extension = to_lower(std::filesystem::path(input_path).extension().string());
        const std::vector<u8> normal_map = normal_path.empty() ? std::vector<u8>{} : read(normal_path);
        return cook_texture_bytes(bytes, extension, output_path, settings, input_path, normal_map, threads);
    }

    bool cook_texture_bytes(std::span<const u8> bytes, const std::string& extension, const std::string& output_path,
                            const texture_import_t& settings, const std::string& owner, std::span<const u8> normal_map,
                            u32 threads)
    {
        const std::string& input_path = owner;
        TAU_LOG_INFO("TEXTURE_COOKER", "Cooking texture: {} -> {}", input_path, output_path);

        if (extension == ".ktx2") { return pass_through(bytes, output_path, settings, owner); }
        if (settings.kind == texture_kind_e::HDRI) { return cook_hdri(bytes, output_path, settings, owner); }

        const bool srgb = settings.kind == texture_kind_e::COLOR && settings.srgb;

        i32 width = 0;
        i32 height = 0;
        i32 channels = 0;
        stbi_uc* pixels = stbi_load_from_memory(bytes.data(), static_cast<i32>(bytes.size()), &width, &height,
                                                &channels, STBI_rgb_alpha);
        if (!pixels)
        {
            TAU_LOG_ERROR("TEXTURE_COOKER", "Failed to decode texture: {}", input_path);
            return false;
        }

        const std::string mean = mean_rgb(pixels, static_cast<size_t>(width) * height, srgb);
        image_t top{static_cast<u32>(width), static_cast<u32>(height), {}};
        top.rgba.assign(pixels, pixels + static_cast<size_t>(width) * height * 4);
        stbi_image_free(pixels);

        const bool is_normal = settings.kind == texture_kind_e::NORMAL;
        image_f_t vectors = is_normal ? unit_normals(top) : image_f_t{};
        const bool is_roughness = settings.kind == texture_kind_e::DATA && !normal_map.empty();
        image_f_t alpha2 = is_roughness ? alpha2_of(top) : image_f_t{};
        const auto halve = [&]
        {
            top = half_size(top, srgb);
            if (is_normal) { vectors = half_size(vectors); }
            if (is_roughness) { alpha2 = half_size(alpha2); }
        };

        if (settings.max_size > 0)
        {
            while (std::max(top.width, top.height) > settings.max_size && std::max(top.width, top.height) > 1)
            {
                halve();
            }
        }

        image_f_t bumps = is_roughness ? roughness_bumps(normal_map, owner, top.width, top.height) : image_f_t{};
        const bool baked = !bumps.rgba.empty();

        const u32 mip_count =
            settings.mips ? static_cast<u32>(std::floor(std::log2(std::max(top.width, top.height)))) + 1 : 1;

        const ktxTextureCreateInfo create_info = {
            .vkFormat = static_cast<u32>(srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM),
            .baseWidth = top.width,
            .baseHeight = top.height,
            .baseDepth = 1,
            .numDimensions = 2,
            .numLevels = mip_count,
            .numLayers = 1,
            .numFaces = 1,
            .isArray = KTX_FALSE,
            .generateMipmaps = KTX_FALSE,
        };

        ktxTexture2* tex = nullptr;
        if (ktxTexture2_Create(&create_info, KTX_TEXTURE_CREATE_ALLOC_STORAGE, &tex) != KTX_SUCCESS)
        {
            TAU_LOG_ERROR("TEXTURE_COOKER", "Failed to create ktx2 texture: {}", input_path);
            return false;
        }

        for (u32 i = 0; i < mip_count; i++)
        {
            if (i > 0) { halve(); }
            image_t level =
                is_normal ? normal_texels(vectors, settings.compression != texture_compression_e::NONE) : top;
            if (baked)
            {
                fit(bumps, level.width, level.height);
                bake_roughness(level, alpha2, bumps);
            }
            ktxTexture_SetImageFromMemory(ktxTexture(tex), i, 0, 0, level.rgba.data(), level.rgba.size());
        }

        add_kv(tex, "tau_tex_type", kind_key(settings.kind));
        if (baked)
        {
            // green differs from red now
            channels = std::max(channels, 3);
            add_kv(tex, "tau_tex_baked_normals", "1");
        }
        add_kv(tex, "tau_tex_channels", std::to_string(channels));
        add_kv(tex, "tau_tex_mean", mean);

        const bool ok = encode(tex, settings, input_path, threads) && save(tex, output_path, input_path);
        ktxTexture_Destroy(ktxTexture(tex));
        return ok;
    }
} // namespace tau::cooker::texture
