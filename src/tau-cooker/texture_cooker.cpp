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
        u16_t to_half(f32 value)
        {
            const u32_t bits = std::bit_cast<u32_t>(value);
            const u32_t sign = (bits >> 16) & 0x8000u;
            const u32_t abs = bits & 0x7fffffffu;
            // nan, inf, or rounds to inf (>= 65520)
            if (abs >= 0x7f800000u) { return static_cast<u16_t>(sign | (abs > 0x7f800000u ? 0x7e00u : 0x7c00u)); }
            if (abs >= 0x477ff000u) { return static_cast<u16_t>(sign | 0x7c00u); }

            const auto round = [](u32_t kept, u32_t rest, u32_t halfway)
            { return kept + ((rest > halfway || (rest == halfway && (kept & 1u))) ? 1u : 0u); };

            // below 2^-14: a subnormal half, 2^-25 and less round to zero
            if (abs < 0x38800000u)
            {
                if (abs <= 0x33000000u) { return static_cast<u16_t>(sign); }
                const u32_t shift = 126u - (abs >> 23);
                const u32_t mantissa = (abs & 0x7fffffu) | 0x800000u;
                return static_cast<u16_t>(
                    sign | round(mantissa >> shift, mantissa & ((1u << shift) - 1u), 1u << (shift - 1u)));
            }
            return static_cast<u16_t>(sign | round((abs - 0x38000000u) >> 13, abs & 0x1fffu, 0x1000u));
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
            u32_t width = 0;
            u32_t height = 0;
            std::vector<u8_t> rgba;
        };

        // box filter from the previous level, sRGB in linear light, alpha unweighted
        image_t half_size(const image_t& from, bool srgb)
        {
            image_t to{std::max(1u, from.width / 2), std::max(1u, from.height / 2), {}};
            to.rgba.resize(static_cast<std::size_t>(to.width) * to.height * 4);
            stbir_resize(from.rgba.data(), static_cast<i32>(from.width), static_cast<i32>(from.height), 0,
                         to.rgba.data(), static_cast<i32>(to.width), static_cast<i32>(to.height), 0, STBIR_RGBA_NO_AW,
                         srgb ? STBIR_TYPE_UINT8_SRGB : STBIR_TYPE_UINT8, STBIR_EDGE_CLAMP, STBIR_FILTER_BOX);
            return to;
        }

        void add_kv(ktxTexture2* tex, const char* key, const std::string& value)
        { ktxHashList_AddKVPair(&tex->kvDataHead, key, static_cast<u32_t>(value.length()) + 1, value.c_str()); }

        // the linear mean colour of the source pixels, before any resize (an emissive decal's light takes its strength
        // from it); "r g b"
        std::string mean_rgb(const stbi_uc* pixels, std::size_t count, bool srgb)
        {
            double acc[3] = {0.0, 0.0, 0.0};
            for (std::size_t k = 0; k < count; ++k)
            {
                for (int c = 0; c < 3; ++c)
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

        constexpr u32_t ZSTD_LEVEL = 18;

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

        bool encode(ktxTexture2* tex, const texture_import_t& settings, const std::string& owner, u32_t threads)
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
            const bool ok = os::write_file_atomic(output_path, std::span<const u8_t>(bytes, size));
            std::free(bytes);
            return ok;
        }

        // already Basis (KHR_texture_basisu) or GPU-ready
        bool pass_through(std::span<const u8_t> bytes, const std::string& output_path, const texture_import_t& settings,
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
        vec3 face_dir(u32_t face, f32 u, f32 v)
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

            const f32* at(i32 x, i32 y) const { return &rgb[(static_cast<std::size_t>(y) * width + x) * 3]; }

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
                for (int k = 0; k < 3; k++)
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

        constexpr u32_t HDRI_SUBSAMPLES = 4;
        constexpr f32 HALF_MAX = 65504.0f;

        bool cook_hdri(std::span<const u8_t> bytes, const std::string& output_path, const texture_import_t& settings,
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
            img.rgb.assign(pixels, pixels + static_cast<std::size_t>(img.width) * img.height * 3);
            stbi_image_free(pixels);
            for (f32& c : img.rgb) { c = std::isfinite(c) ? std::max(c, 0.0f) : 0.0f; }

            // the clip is relative to the mean after it: iterated, the mean only falls
            const f64 raw_mean = upward_mean(img, INFINITY);
            f64 mean = raw_mean;
            f32 cap = INFINITY;
            if (settings.clip > 0.0f && mean > 0.0)
            {
                for (int i = 0; i < 32; i++)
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
            u64_t overflow = 0;
            f32 peak = 0.0f;
            for (std::size_t k = 0; k < img.rgb.size(); k += 3)
            {
                f32* c = &img.rgb[k];
                const f32 l = luminance(c);
                const f32 s = (l > cap ? cap / l : 1.0f) * scale;
                for (int j = 0; j < 3; j++)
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

            const u32_t natural = std::bit_floor(std::max(1u, static_cast<u32_t>(img.width) / 4));
            const u32_t cap_size = settings.max_size > 0 ? std::bit_floor(settings.max_size) : natural;
            const u32_t size = std::min(natural, cap_size);

            // sampled at the source's density, box filtered down to the face size
            cube_level_t level;
            {
                std::vector<std::thread> workers;
                for (u32_t face = 0; face < 6; face++)
                {
                    workers.emplace_back(
                        [&, face]
                        {
                            std::vector<f32>& out = level[face];
                            out.assign(static_cast<std::size_t>(natural) * natural * 4, 1.0f);
                            const f32 inv = 1.0f / static_cast<f32>(natural * HDRI_SUBSAMPLES);
                            for (u32_t y = 0; y < natural; y++)
                            {
                                for (u32_t x = 0; x < natural; x++)
                                {
                                    vec3 acc = {0.0f, 0.0f, 0.0f};
                                    for (u32_t b = 0; b < HDRI_SUBSAMPLES; b++)
                                    {
                                        for (u32_t a = 0; a < HDRI_SUBSAMPLES; a++)
                                        {
                                            const f32 u = (static_cast<f32>(x * HDRI_SUBSAMPLES + a) + 0.5f) * inv;
                                            const f32 v = (static_cast<f32>(y * HDRI_SUBSAMPLES + b) + 0.5f) * inv;
                                            acc +=
                                                img.sample(normalize(face_dir(face, u * 2.0f - 1.0f, v * 2.0f - 1.0f)));
                                        }
                                    }
                                    acc = acc * (1.0f / static_cast<f32>(HDRI_SUBSAMPLES * HDRI_SUBSAMPLES));
                                    f32* o = &out[(static_cast<std::size_t>(y) * natural + x) * 4];
                                    o[0] = acc.x;
                                    o[1] = acc.y;
                                    o[2] = acc.z;
                                }
                            }
                        });
                }
                for (std::thread& w : workers) { w.join(); }
            }

            const auto half_level = [](const cube_level_t& from, u32_t from_size)
            {
                const u32_t to_size = std::max(1u, from_size / 2);
                cube_level_t to;
                for (u32_t face = 0; face < 6; face++)
                {
                    to[face].resize(static_cast<std::size_t>(to_size) * to_size * 4);
                    for (u32_t y = 0; y < to_size; y++)
                    {
                        for (u32_t x = 0; x < to_size; x++)
                        {
                            for (u32_t c = 0; c < 4; c++)
                            {
                                const auto src = [&](u32_t sx, u32_t sy)
                                { return from[face][(static_cast<std::size_t>(sy) * from_size + sx) * 4 + c]; };
                                to[face][(static_cast<std::size_t>(y) * to_size + x) * 4 + c] =
                                    0.25f * (src(2 * x, 2 * y) + src(2 * x + 1, 2 * y) + src(2 * x, 2 * y + 1) +
                                             src(2 * x + 1, 2 * y + 1));
                            }
                        }
                    }
                }
                return to;
            };

            u32_t level_size = natural;
            while (level_size > size)
            {
                level = half_level(level, level_size);
                level_size /= 2;
            }

            const u32_t mip_count = static_cast<u32_t>(std::countr_zero(size)) + 1;
            const ktxTextureCreateInfo create_info = {
                .vkFormat = static_cast<u32_t>(VK_FORMAT_R16G16B16A16_SFLOAT),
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

            std::vector<u16_t> halfs;
            for (u32_t mip = 0; mip < mip_count; mip++)
            {
                if (mip > 0) { level = half_level(level, size >> (mip - 1)); }
                for (u32_t face = 0; face < 6; face++)
                {
                    halfs.resize(level[face].size());
                    for (std::size_t k = 0; k < halfs.size(); k++) { halfs[k] = to_half(level[face][k]); }
                    ktxTexture_SetImageFromMemory(ktxTexture(tex), mip, 0, face,
                                                  reinterpret_cast<const ktx_uint8_t*>(halfs.data()),
                                                  halfs.size() * sizeof(u16_t));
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
        constexpr u32_t LUT_FROM_1D = 33;

        struct cube_t
        {
            u32_t size = 0;
            bool is_3d = true;
            f32 domain_min[3] = {0.0f, 0.0f, 0.0f};
            f32 domain_max[3] = {1.0f, 1.0f, 1.0f};
            // rgb triples, red fastest (3D)
            std::vector<f32> rgb;
        };

        // the Adobe / Resolve .cube text: TITLE, LUT_3D_SIZE or LUT_1D_SIZE, DOMAIN_MIN / MAX, *_INPUT_RANGE, '#'
        // comments, then the rows
        bool parse_cube(std::span<const u8_t> bytes, const std::string& owner, cube_t& out)
        {
            const std::string text(bytes.begin(), bytes.end());
            u32_t size_3d = 0, size_1d = 0, line_no = 0;
            const auto fail = [&](const std::string& why)
            {
                if (line_no == 0) { TAU_LOG_ERROR("TEXTURE_COOKER", "{}: {}", owner, why); }
                else
                {
                    TAU_LOG_ERROR("TEXTURE_COOKER", "{}:{}: {}", owner, line_no, why);
                }
                return false;
            };
            std::size_t at = 0;
            while (at < text.size())
            {
                std::size_t end = text.find('\n', at);
                if (end == std::string::npos) { end = text.size(); }
                std::string line = text.substr(at, end - at);
                at = end + 1;
                line_no++;
                if (const std::size_t hash = line.find('#'); hash != std::string::npos) { line.resize(hash); }

                std::vector<std::string> words;
                std::size_t w = 0;
                while (w < line.size())
                {
                    while (w < line.size() && std::isspace(static_cast<unsigned char>(line[w]))) { w++; }
                    const std::size_t start = w;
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
                const auto count = [&](u32_t& v, u32_t lo, u32_t hi)
                {
                    char* stop = nullptr;
                    const unsigned long n = words.size() == 2 ? std::strtoul(words[1].c_str(), &stop, 10) : 0;
                    if (!stop || *stop != '\0' || n < lo || n > hi) { return false; }
                    v = static_cast<u32_t>(n);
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
                    for (int c = 0; c < 3; c++)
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
            const std::size_t rows = out.is_3d ? std::size_t(out.size) * out.size * out.size : out.size;
            if (out.rgb.size() != rows * 3)
            {
                return fail(std::format("{} rows, the size needs {}", out.rgb.size() / 3, rows));
            }
            for (int c = 0; c < 3; c++)
            {
                if (!(out.domain_max[c] > out.domain_min[c])) { return fail("DOMAIN_MAX must exceed DOMAIN_MIN"); }
            }
            return true;
        }

        // the file's output at an input in [0, 1]^3: through its domain, interpolated (trilinear / per channel)
        std::array<f32, 3> cube_at(const cube_t& c, const f32 in[3])
        {
            f32 u[3];
            u32_t i0[3], i1[3];
            f32 f[3];
            for (int k = 0; k < 3; k++)
            {
                u[k] = std::clamp((in[k] - c.domain_min[k]) / (c.domain_max[k] - c.domain_min[k]), 0.0f, 1.0f);
                const f32 x = u[k] * static_cast<f32>(c.size - 1);
                i0[k] = std::min(static_cast<u32_t>(x), c.size - 2);
                i1[k] = i0[k] + 1;
                f[k] = x - static_cast<f32>(i0[k]);
            }
            std::array<f32, 3> out = {};
            if (!c.is_3d)
            {
                for (int k = 0; k < 3; k++)
                {
                    out[k] = c.rgb[i0[k] * 3 + k] * (1.0f - f[k]) + c.rgb[i1[k] * 3 + k] * f[k];
                }
                return out;
            }
            const auto at = [&](u32_t r, u32_t g, u32_t b, int k)
            { return c.rgb[(std::size_t(b) * c.size * c.size + std::size_t(g) * c.size + r) * 3 + k]; };
            for (int k = 0; k < 3; k++)
            {
                f32 acc = 0.0f;
                for (u32_t corner = 0; corner < 8; corner++)
                {
                    const u32_t r = corner & 1u ? i1[0] : i0[0];
                    const u32_t g = corner & 2u ? i1[1] : i0[1];
                    const u32_t b = corner & 4u ? i1[2] : i0[2];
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
        const std::vector<u8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        const std::string& owner = input_path;
        cube_t cube;
        if (!parse_cube(bytes, owner, cube)) { return false; }
        bool unit = true;
        for (int k = 0; k < 3; k++) { unit = unit && cube.domain_min[k] == 0.0f && cube.domain_max[k] == 1.0f; }
        const u32_t side = cube.is_3d ? cube.size : LUT_FROM_1D;

        std::vector<u16_t> texels(std::size_t(side) * side * side * 4);
        for (u32_t b = 0; b < side; b++)
        {
            for (u32_t g = 0; g < side; g++)
            {
                for (u32_t r = 0; r < side; r++)
                {
                    const std::size_t i = (std::size_t(b) * side * side + std::size_t(g) * side + r);
                    std::array<f32, 3> v;
                    if (cube.is_3d && unit) { v = {cube.rgb[i * 3], cube.rgb[i * 3 + 1], cube.rgb[i * 3 + 2]}; }
                    else
                    {
                        const f32 scale = 1.0f / static_cast<f32>(side - 1);
                        const f32 in[3] = {r * scale, g * scale, b * scale};
                        v = cube_at(cube, in);
                    }
                    for (int k = 0; k < 3; k++) { texels[i * 4 + k] = to_half(v[k]); }
                    texels[i * 4 + 3] = to_half(1.0f);
                }
            }
        }

        const ktxTextureCreateInfo create_info = {
            .vkFormat = static_cast<u32_t>(VK_FORMAT_R16G16B16A16_SFLOAT),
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
        const std::size_t slice = std::size_t(side) * side * 4;
        for (u32_t z = 0; z < side; z++)
        {
            ktxTexture_SetImageFromMemory(ktxTexture(tex), 0, 0, z,
                                          reinterpret_cast<const ktx_uint8_t*>(texels.data() + z * slice),
                                          slice * sizeof(u16_t));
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

        const u64_t type_id = get_type_id<texture_t>();
        const reflection::any_t base = import_settings::base(type_id, project_defaults);
        reflection::any_t value = base;
        texture_import_t& settings = value.cast<texture_import_t&>();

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

        meta[import_settings::META_KEY] = import_settings::meta_object(value, base);
        asset_sources::write_meta(input_path, meta);
        TAU_LOG_INFO("TEXTURE_COOKER", "{} import settings of {}", migrating ? "Migrated the" : "Wrote first",
                     input_path);
        return meta;
    }

    u64_t working_set(const std::string& input_path, const texture_import_t& settings)
    {
        std::error_code ec;
        const u64_t file_bytes = std::filesystem::file_size(input_path, ec);
        if (ec) { return 0; }

        if (to_lower(std::filesystem::path(input_path).extension().string()) == ".ktx2") { return file_bytes * 3; }

        // measured peaks: ~30 B per pixel (decode, mips, Basis encoder), an HDRI ~70 (float equirect, cube faces)
        i32 width = 0;
        i32 height = 0;
        i32 channels = 0;
        if (!stbi_info(input_path.c_str(), &width, &height, &channels)) { return file_bytes * 8; }

        const u64_t per_pixel = settings.kind == texture_kind_e::HDRI ? 72 : 32;
        return file_bytes + static_cast<u64_t>(width) * static_cast<u64_t>(height) * per_pixel;
    }

    bool cook_texture(const std::string& input_path, const std::string& output_path, const texture_import_t& settings,
                      u32_t threads)
    {
        std::ifstream file(input_path, std::ios::binary);
        const std::vector<u8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (bytes.empty())
        {
            TAU_LOG_ERROR("TEXTURE_COOKER", "Failed to read texture: {}", input_path);
            return false;
        }

        const std::string extension = to_lower(std::filesystem::path(input_path).extension().string());
        return cook_texture_bytes(bytes, extension, output_path, settings, input_path, threads);
    }

    bool cook_texture_bytes(std::span<const u8_t> bytes, const std::string& extension, const std::string& output_path,
                            const texture_import_t& settings, const std::string& owner, u32_t threads)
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

        const std::string mean = mean_rgb(pixels, static_cast<std::size_t>(width) * height, srgb);
        image_t top{static_cast<u32_t>(width), static_cast<u32_t>(height), {}};
        top.rgba.assign(pixels, pixels + static_cast<std::size_t>(width) * height * 4);
        stbi_image_free(pixels);

        if (settings.max_size > 0)
        {
            while (std::max(top.width, top.height) > settings.max_size && std::max(top.width, top.height) > 1)
            {
                top = half_size(top, srgb);
            }
        }

        const u32_t mip_count =
            settings.mips ? static_cast<u32_t>(std::floor(std::log2(std::max(top.width, top.height)))) + 1 : 1;

        const ktxTextureCreateInfo create_info = {
            .vkFormat = static_cast<u32_t>(srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM),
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

        image_t level = std::move(top);
        for (u32_t i = 0; i < mip_count; i++)
        {
            if (i > 0) { level = half_size(level, srgb); }
            ktxTexture_SetImageFromMemory(ktxTexture(tex), i, 0, 0, level.rgba.data(), level.rgba.size());
        }

        add_kv(tex, "tau_tex_type", kind_key(settings.kind));
        add_kv(tex, "tau_tex_channels", std::to_string(channels));
        add_kv(tex, "tau_tex_mean", mean);

        const bool ok = encode(tex, settings, input_path, threads) && save(tex, output_path, input_path);
        ktxTexture_Destroy(ktxTexture(tex));
        return ok;
    }
} // namespace tau::cooker::texture
