#include "unpack.h"

#include "stb/stb_image.h"
#include "xz.h"
#include "zstd.h"

#include <cstdio>
#include <cstring>
#include <map>

namespace fs = std::filesystem;

namespace tau_toolchain::unpack
{
    namespace
    {
        // one decompressor over a file, by format
        struct reader_t
        {
            format_e format = format_e::UNKNOWN;
            FILE* file = nullptr;
            std::vector<u8> in = std::vector<u8>(1 << 20);
            size_t in_pos = 0;
            size_t in_size = 0;
            bool in_eof = false;

            ZSTD_DStream* zstd = nullptr;
            xz_dec* xz = nullptr;
            // gzip: the whole tar, decoded at once (only small tool archives come as .tar.gz)
            std::vector<u8> plain;
            size_t plain_pos = 0;

            std::string error;

            ~reader_t()
            {
                if (zstd) { ZSTD_freeDStream(zstd); }
                if (xz) { xz_dec_end(xz); }
                if (file) { std::fclose(file); }
            }

            void refill()
            {
                if (in_pos < in_size || in_eof) { return; }
                in_size = std::fread(in.data(), 1, in.size(), file);
                in_pos = 0;
                in_eof = in_size == 0;
            }

            bool open(const fs::path& path, format_e f)
            {
                format = f;
                file = std::fopen(path.string().c_str(), "rb");
                if (!file)
                {
                    error = "cannot open " + path.string();
                    return false;
                }
                switch (format)
                {
                case format_e::TAR_ZSTD:
                    zstd = ZSTD_createDStream();
                    // archives made with --long reach for a 2 GB window
                    ZSTD_DCtx_setParameter(zstd, ZSTD_d_windowLogMax, 31);
                    return true;
                case format_e::TAR_XZ:
                    xz_crc32_init();
                    xz_crc64_init();
                    xz = xz_dec_init(XZ_DYNALLOC, 1u << 30);
                    return xz != nullptr;
                case format_e::TAR_GZ: return open_gzip();
                case format_e::ZIP:
                case format_e::UNKNOWN: break;
                }
                error = "unknown archive type";
                return false;
            }

            bool open_gzip()
            {
                std::vector<u8> all;
                size_t n = 0;
                while ((n = std::fread(in.data(), 1, in.size(), file)) > 0)
                {
                    all.insert(all.end(), in.data(), in.data() + n);
                }
                if (all.size() < 18 || all[0] != 0x1f || all[1] != 0x8b || all[2] != 8)
                {
                    error = "not a gzip file";
                    return false;
                }
                // header: fixed 10 bytes, then the optional fields its flags name
                const u8 flags = all[3];
                size_t pos = 10;
                if (flags & 4) { pos += 2 + (all[pos] | (all[pos + 1] << 8)); }
                if (flags & 8) { pos = std::strlen(reinterpret_cast<const char*>(all.data() + pos)) + pos + 1; }
                if (flags & 16) { pos = std::strlen(reinterpret_cast<const char*>(all.data() + pos)) + pos + 1; }
                if (flags & 2) { pos += 2; }
                int out_len = 0;
                char* out = stbi_zlib_decode_noheader_malloc(reinterpret_cast<const char*>(all.data() + pos),
                                                             static_cast<int>(all.size() - pos), &out_len);
                if (!out)
                {
                    error = "gzip data is corrupt";
                    return false;
                }
                plain.assign(out, out + out_len);
                std::free(out);
                return true;
            }

            // exactly n bytes, false at the end or on a broken stream
            bool read(u8* out, size_t n)
            {
                size_t got = 0;
                switch (format)
                {
                case format_e::TAR_GZ:
                    if (plain.size() - plain_pos < n) { return false; }
                    std::memcpy(out, plain.data() + plain_pos, n);
                    plain_pos += n;
                    return true;
                case format_e::TAR_ZSTD:
                    while (got < n)
                    {
                        refill();
                        ZSTD_inBuffer src{in.data(), in_size, in_pos};
                        ZSTD_outBuffer dst{out, n, got};
                        const size_t ret = ZSTD_decompressStream(zstd, &dst, &src);
                        if (ZSTD_isError(ret))
                        {
                            error = std::string("zstd: ") + ZSTD_getErrorName(ret);
                            return false;
                        }
                        const bool progressed = dst.pos != got || src.pos != in_pos;
                        in_pos = src.pos;
                        got = dst.pos;
                        if (!progressed && in_eof) { return false; }
                    }
                    return true;
                case format_e::TAR_XZ:
                    while (got < n)
                    {
                        refill();
                        xz_buf b{in.data(), in_pos, in_size, out, got, n};
                        const xz_ret ret = xz_dec_catrun(xz, &b, in_eof ? 1 : 0);
                        const bool progressed = b.out_pos != got || b.in_pos != in_pos;
                        in_pos = b.in_pos;
                        got = b.out_pos;
                        if (ret == XZ_STREAM_END) { return got == n; }
                        if (ret != XZ_OK)
                        {
                            error = "xz: corrupt or unsupported data (" + std::to_string(static_cast<int>(ret)) + ")";
                            return false;
                        }
                        if (!progressed && in_eof) { return false; }
                    }
                    return true;
                case format_e::ZIP:
                case format_e::UNKNOWN: break;
                }
                return false;
            }

            bool skip(u64 n)
            {
                u8 buf[65536];
                while (n > 0)
                {
                    const size_t step = n < sizeof(buf) ? static_cast<size_t>(n) : sizeof(buf);
                    if (!read(buf, step)) { return false; }
                    n -= step;
                }
                return true;
            }
        };

        u64 octal(const char* p, size_t n)
        {
            // base-256 for sizes past 8 GB
            if (static_cast<u8>(p[0]) & 0x80)
            {
                u64 v = static_cast<u8>(p[0]) & 0x7f;
                for (size_t i = 1; i < n; ++i) { v = (v << 8) | static_cast<u8>(p[i]); }
                return v;
            }
            u64 v = 0;
            for (size_t i = 0; i < n && p[i]; ++i)
            {
                if (p[i] >= '0' && p[i] <= '7') { v = v * 8 + static_cast<u64>(p[i] - '0'); }
            }
            return v;
        }

        std::string field(const char* p, size_t n) { return std::string(p, strnlen(p, n)); }

        // "len key=value\n" records
        void parse_pax(const std::string& data, std::string& path, std::string& link, u64& size, bool& has_size)
        {
            size_t pos = 0;
            while (pos < data.size())
            {
                const size_t space = data.find(' ', pos);
                if (space == std::string::npos) { break; }
                const size_t len = std::strtoull(data.c_str() + pos, nullptr, 10);
                if (len == 0) { break; }
                const std::string record = data.substr(space + 1, pos + len - space - 2);
                const size_t eq = record.find('=');
                if (eq != std::string::npos)
                {
                    const std::string key = record.substr(0, eq);
                    const std::string value = record.substr(eq + 1);
                    if (key == "path") { path = value; }
                    else if (key == "linkpath") { link = value; }
                    else if (key == "size")
                    {
                        size = std::strtoull(value.c_str(), nullptr, 10);
                        has_size = true;
                    }
                }
                pos += len;
            }
        }

        std::string strip_path(const std::string& path, int strip)
        {
            size_t pos = 0;
            if (path.rfind("./", 0) == 0) { pos = 2; }
            for (int i = 0; i < strip; ++i)
            {
                const size_t slash = path.find('/', pos);
                if (slash == std::string::npos) { return {}; }
                pos = slash + 1;
            }
            return path.substr(pos);
        }

        // where a kept path goes, empty when nothing keeps it
        std::string destination(const plan_t& plan, const std::string& rel)
        {
            for (const std::string& k : plan.keep)
            {
                const size_t arrow = k.find("=>");
                if (arrow == std::string::npos)
                {
                    if (glob_match(k, rel)) { return rel; }
                }
                else if (glob_match(std::string_view(k).substr(0, arrow), rel)) { return k.substr(arrow + 2); }
            }
            return {};
        }

        bool write_entry(reader_t& r, const fs::path& to, u64 size, bool executable, std::string& error)
        {
            std::error_code ec;
            fs::create_directories(to.parent_path(), ec);
            FILE* out = std::fopen(to.string().c_str(), "wb");
            if (!out)
            {
                error = "cannot write " + to.string();
                return false;
            }
            std::vector<u8> buf(1 << 20);
            u64 left = size;
            bool ok = true;
            while (left > 0 && ok)
            {
                const size_t step = left < buf.size() ? static_cast<size_t>(left) : buf.size();
                ok = r.read(buf.data(), step) && std::fwrite(buf.data(), 1, step, out) == step;
                left -= step;
            }
            ok = std::fclose(out) == 0 && ok;
            if (!ok)
            {
                error = r.error.empty() ? "cannot write " + to.string() : r.error;
                return false;
            }
#if !defined(_WIN32)
            if (executable)
            {
                fs::permissions(to, fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec,
                                fs::perm_options::add, ec);
            }
#else
            (void)executable;
#endif
            return true;
        }

        // sha-256, FIPS 180-4
        struct sha256_t
        {
            u32 h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
            u8 block[64] = {};
            size_t used = 0;
            u64 total = 0;

            static u32 rotr(u32 x, u32 n) { return (x >> n) | (x << (32 - n)); }

            void compress(const u8* p)
            {
                static constexpr u32 K[64] = {
                    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
                    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
                    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
                    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
                    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
                    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
                    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
                    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
                u32 w[64];
                for (u32 i = 0; i < 16; ++i)
                {
                    w[i] = (u32(p[i * 4]) << 24) | (u32(p[i * 4 + 1]) << 16) | (u32(p[i * 4 + 2]) << 8) |
                           u32(p[i * 4 + 3]);
                }
                for (u32 i = 16; i < 64; ++i)
                {
                    const u32 s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
                    const u32 s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
                    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
                }
                u32 a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
                for (u32 i = 0; i < 64; ++i)
                {
                    const u32 t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
                    const u32 t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
                    hh = g;
                    g = f;
                    f = e;
                    e = d + t1;
                    d = c;
                    c = b;
                    b = a;
                    a = t1 + t2;
                }
                h[0] += a;
                h[1] += b;
                h[2] += c;
                h[3] += d;
                h[4] += e;
                h[5] += f;
                h[6] += g;
                h[7] += hh;
            }

            void update(const u8* p, size_t n)
            {
                total += n;
                while (n > 0)
                {
                    if (used == 0 && n >= 64)
                    {
                        compress(p);
                        p += 64;
                        n -= 64;
                        continue;
                    }
                    const size_t step = n < 64 - used ? n : 64 - used;
                    std::memcpy(block + used, p, step);
                    used += step;
                    p += step;
                    n -= step;
                    if (used == 64)
                    {
                        compress(block);
                        used = 0;
                    }
                }
            }

            std::string hex()
            {
                const u64 bits = total * 8;
                const u8 one = 0x80;
                update(&one, 1);
                const u8 zero = 0;
                while (used != 56) { update(&zero, 1); }
                u8 len[8];
                for (int i = 0; i < 8; ++i) { len[i] = static_cast<u8>(bits >> (56 - 8 * i)); }
                update(len, 8);
                std::string out;
                char buf[9];
                for (u32 v : h)
                {
                    std::snprintf(buf, sizeof(buf), "%08x", v);
                    out += buf;
                }
                return out;
            }
        };
    } // namespace

    format_e format_of(const std::string& type)
    {
        if (type == "tar.zst") { return format_e::TAR_ZSTD; }
        if (type == "tar.xz") { return format_e::TAR_XZ; }
        if (type == "tar.gz") { return format_e::TAR_GZ; }
        if (type == "zip" || type == "vsix") { return format_e::ZIP; }
        return format_e::UNKNOWN;
    }

    bool glob_match(std::string_view pattern, std::string_view path)
    {
        if (pattern.empty()) { return path.empty(); }
        if (pattern.substr(0, 2) == "**")
        {
            std::string_view rest = pattern.substr(2);
            if (!rest.empty() && rest[0] == '/') { rest = rest.substr(1); }
            for (size_t i = 0; i <= path.size(); ++i)
            {
                if (glob_match(rest, path.substr(i))) { return true; }
            }
            return false;
        }
        if (pattern[0] == '*')
        {
            for (size_t i = 0; i <= path.size(); ++i)
            {
                if (glob_match(pattern.substr(1), path.substr(i))) { return true; }
                if (i < path.size() && path[i] == '/') { break; }
            }
            return false;
        }
        if (path.empty()) { return false; }
        if (pattern[0] == '?' ? path[0] != '/' : pattern[0] == path[0])
        {
            return glob_match(pattern.substr(1), path.substr(1));
        }
        return false;
    }

    std::vector<fs::path> glob(const fs::path& root, const std::string& pattern)
    {
        std::vector<fs::path> out;
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(root, ec); !ec && it != fs::recursive_directory_iterator();
             it.increment(ec))
        {
            const std::string rel = fs::relative(it->path(), root, ec).generic_string();
            if (glob_match(pattern, rel)) { out.push_back(it->path()); }
        }
        return out;
    }

    std::string sha256_file(const fs::path& file)
    {
        FILE* f = std::fopen(file.string().c_str(), "rb");
        if (!f) { return {}; }
        sha256_t sha;
        std::vector<u8> buf(1 << 20);
        size_t n = 0;
        while ((n = std::fread(buf.data(), 1, buf.size(), f)) > 0) { sha.update(buf.data(), n); }
        std::fclose(f);
        return sha.hex();
    }

    namespace
    {
        u32 le16(const u8* p) { return u32(p[0]) | (u32(p[1]) << 8); }
        u32 le32(const u8* p) { return le16(p) | (le16(p + 2) << 16); }

        // small archives only (vsix packages): read whole, entries through the central directory
        stats_t unpack_zip(const fs::path& archive, const plan_t& plan, std::string& error)
        {
            stats_t stats;
            std::vector<u8> data;
            if (FILE* f = std::fopen(archive.string().c_str(), "rb"))
            {
                u8 buf[65536];
                size_t n = 0;
                while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) { data.insert(data.end(), buf, buf + n); }
                std::fclose(f);
            }

            // the end record: its signature, searched back over a trailing comment
            size_t end = std::string::npos;
            for (size_t i = data.size() >= 22 ? data.size() - 22 : 0; data.size() >= 22; --i)
            {
                if (le32(&data[i]) == 0x06054b50)
                {
                    end = i;
                    break;
                }
                if (i == 0 || data.size() - i > 65557) { break; }
            }
            if (end == std::string::npos)
            {
                error = "not a zip archive";
                return stats;
            }

            const u32 count = le16(&data[end + 10]);
            size_t pos = le32(&data[end + 16]);
            for (u32 i = 0; i < count; ++i)
            {
                if (pos + 46 > data.size() || le32(&data[pos]) != 0x02014b50)
                {
                    error = "broken zip directory";
                    return stats;
                }
                const u32 method = le16(&data[pos + 10]);
                const u32 packed = le32(&data[pos + 20]);
                const u32 size = le32(&data[pos + 24]);
                const u32 name_len = le16(&data[pos + 28]);
                const u32 skip = name_len + le16(&data[pos + 30]) + le16(&data[pos + 32]);
                const size_t local = le32(&data[pos + 42]);
                const std::string name(reinterpret_cast<const char*>(&data[pos + 46]), name_len);
                pos += 46 + skip;

                const std::string rel = strip_path(name, plan.strip);
                const std::string dest = rel.empty() || name.back() == '/' ? std::string() : destination(plan, rel);
                if (dest.empty()) { continue; }

                const size_t at = local + 30 + le16(&data[local + 26]) + le16(&data[local + 28]);
                if (at + packed > data.size())
                {
                    error = "broken zip entry " + name;
                    return stats;
                }
                std::vector<u8> plain;
                if (method == 0)
                {
                    plain.assign(data.begin() + static_cast<std::ptrdiff_t>(at),
                                 data.begin() + static_cast<std::ptrdiff_t>(at + packed));
                }
                else if (method == 8)
                {
                    int out_len = 0;
                    char* out = stbi_zlib_decode_noheader_malloc(reinterpret_cast<const char*>(&data[at]),
                                                                 static_cast<int>(packed), &out_len);
                    if (!out || static_cast<u32>(out_len) != size)
                    {
                        std::free(out);
                        error = "cannot inflate " + name;
                        return stats;
                    }
                    plain.assign(out, out + out_len);
                    std::free(out);
                }
                else
                {
                    error = "unsupported zip method in " + name;
                    return stats;
                }

                const fs::path to = plan.to / dest;
                std::error_code ec;
                fs::create_directories(to.parent_path(), ec);
                FILE* out = std::fopen(to.string().c_str(), "wb");
                const bool ok = out && std::fwrite(plain.data(), 1, plain.size(), out) == plain.size();
                if (out && std::fclose(out) != 0) { error = "cannot write " + to.string(); }
                if (!ok)
                {
                    error = "cannot write " + to.string();
                    return stats;
                }
                ++stats.files;
                stats.bytes += plain.size();
            }
            if (stats.files == 0) { error = "nothing in the archive matched the keep list"; }
            return stats;
        }
    } // namespace

    stats_t unpack_archive(const fs::path& archive, format_e format, const plan_t& plan, std::string& error)
    {
        if (format == format_e::ZIP) { return unpack_zip(archive, plan, error); }

        stats_t stats;
        reader_t r;
        if (!r.open(archive, format))
        {
            error = r.error;
            return stats;
        }
        std::error_code size_ec;
        const u64 archive_size = fs::file_size(archive, size_ec);

        // archive path -> written file, for hard links to earlier entries
        std::map<std::string, fs::path> written;
        std::string long_name;
        std::string long_link;
        std::string pax_path;
        std::string pax_link;
        u64 pax_size = 0;
        bool pax_has_size = false;

        u8 header[512];
        while (true)
        {
            if (plan.progress)
            {
#if defined(_WIN32)
                const i64 at = _ftelli64(r.file);
#else
                const i64 at = ftello(r.file);
#endif
                plan.progress(at > 0 ? static_cast<u64>(at) : 0, size_ec ? 0 : archive_size);
            }
            if (!r.read(header, 512))
            {
                error = r.error.empty() ? "the archive ends early" : r.error;
                return stats;
            }
            const char* h = reinterpret_cast<const char*>(header);
            if (h[0] == '\0') { break; }

            const char type = h[156];
            u64 size = octal(h + 124, 12);
            const u32 mode = static_cast<u32>(octal(h + 100, 8));
            std::string name = field(h, 100);
            const std::string prefix = std::memcmp(h + 257, "ustar", 5) == 0 ? field(h + 345, 155) : std::string();
            if (!prefix.empty()) { name = prefix + "/" + name; }
            std::string link = field(h + 157, 100);

            const u64 padded = (size + 511) & ~u64(511);

            // metadata entries describe the next one
            if (type == 'L' || type == 'K' || type == 'x' || type == 'g')
            {
                std::string data(static_cast<size_t>(size), '\0');
                if (!r.read(reinterpret_cast<u8*>(data.data()), data.size()) || !r.skip(padded - size))
                {
                    error = r.error.empty() ? "the archive ends early" : r.error;
                    return stats;
                }
                if (type == 'L') { long_name = data.c_str(); }
                else if (type == 'K') { long_link = data.c_str(); }
                else if (type == 'x') { parse_pax(data, pax_path, pax_link, pax_size, pax_has_size); }
                continue;
            }

            if (!long_name.empty()) { name = long_name; }
            if (!pax_path.empty()) { name = pax_path; }
            if (!long_link.empty()) { link = long_link; }
            if (!pax_link.empty()) { link = pax_link; }
            if (pax_has_size) { size = pax_size; }
            long_name.clear();
            long_link.clear();
            pax_path.clear();
            pax_link.clear();
            pax_has_size = false;
            const u64 data_padded = (size + 511) & ~u64(511);

            const std::string rel = strip_path(name, plan.strip);
            const std::string dest = rel.empty() ? std::string() : destination(plan, rel);
            const bool is_file = type == '0' || type == '\0' || type == '7';

            if (dest.empty() || !is_file)
            {
                if (!dest.empty())
                {
                    const fs::path to = plan.to / dest;
                    std::error_code ec;
                    if (type == '2')
                    {
#if !defined(_WIN32)
                        fs::create_directories(to.parent_path(), ec);
                        fs::remove(to, ec);
                        fs::create_symlink(link, to, ec);
#else
                        // no symlinks without developer mode: a copy of a target already written
                        const fs::path target = to.parent_path() / link;
                        if (fs::is_regular_file(target, ec)) { fs::copy_file(target, to, ec); }
#endif
                    }
                    else if (type == '1')
                    {
                        const auto it = written.find(strip_path(link, plan.strip));
                        if (it != written.end())
                        {
                            fs::create_directories(to.parent_path(), ec);
                            fs::copy_file(it->second, to, fs::copy_options::overwrite_existing, ec);
                        }
                    }
                    if (ec)
                    {
                        error = "cannot link " + to.string() + ": " + ec.message();
                        return stats;
                    }
                }
                if (!r.skip(type == '2' || type == '1' || type == '5' ? 0 : data_padded))
                {
                    error = r.error.empty() ? "the archive ends early" : r.error;
                    return stats;
                }
                continue;
            }

            const fs::path to = plan.to / dest;
            if (!write_entry(r, to, size, (mode & 0111) != 0, error)) { return stats; }
            if (!r.skip(data_padded - size))
            {
                error = r.error.empty() ? "the archive ends early" : r.error;
                return stats;
            }
            written[rel] = to;
            ++stats.files;
            stats.bytes += size;
        }

        if (stats.files == 0) { error = "nothing in the archive matched the keep list"; }
        return stats;
    }
} // namespace tau_toolchain::unpack
