#include "at2i_compiler_core.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <zlib.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace at2i {

namespace {

constexpr uint64_t MAX_SAFETENSORS_HEADER = 128ULL * 1024ULL * 1024ULL;
constexpr uint64_t MAX_TEMPLATE_BYTES = 128ULL * 1024ULL * 1024ULL;

struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj };
    Type type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JsonVal> a;
    std::unordered_map<std::string, JsonVal> o;

    bool has(const std::string& k) const {
        return type == Obj && o.find(k) != o.end();
    }

    const JsonVal& get(const std::string& k) const {
        static JsonVal kNull;
        if (type != Obj) {
            return kNull;
        }
        auto it = o.find(k);
        return it == o.end() ? kNull : it->second;
    }

    std::string as_str(const std::string& def = "") const {
        return type == Str ? s : def;
    }

    int64_t as_i64(int64_t def = 0) const {
        return type == Num ? static_cast<int64_t>(n) : def;
    }

    bool as_bool(bool def = false) const {
        return type == Bool ? b : def;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : p_(text.c_str()), end_(text.c_str() + text.size()) {}

    bool parse(JsonVal& out) {
        skip_ws();
        if (!parse_val(out)) {
            return false;
        }
        skip_ws();
        return p_ == end_;
    }

private:
    const char* p_;
    const char* end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
            ++p_;
        }
    }

    static bool hex_val(char c, uint32_t& out) {
        if (c >= '0' && c <= '9') {
            out = static_cast<uint32_t>(c - '0');
            return true;
        }
        if (c >= 'a' && c <= 'f') {
            out = static_cast<uint32_t>(10 + c - 'a');
            return true;
        }
        if (c >= 'A' && c <= 'F') {
            out = static_cast<uint32_t>(10 + c - 'A');
            return true;
        }
        return false;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7Fu) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_str(std::string& out) {
        if (p_ >= end_ || *p_ != '"') {
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (p_ >= end_) {
                    return false;
                }
                char e = *p_++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (end_ - p_ < 4) {
                            return false;
                        }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            uint32_t v = 0;
                            if (!hex_val(p_[i], v)) {
                                return false;
                            }
                            cp = (cp << 4) | v;
                        }
                        p_ += 4;
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_num(double& out) {
        char* next = nullptr;
        out = std::strtod(p_, &next);
        if (next == p_ || next > end_) {
            return false;
        }
        p_ = next;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p_ >= end_) {
            return false;
        }
        char c = *p_;
        if (c == '"') {
            out.type = JsonVal::Str;
            return parse_str(out.s);
        }
        if (c == '{') {
            out.type = JsonVal::Obj;
            ++p_;
            skip_ws();
            if (p_ < end_ && *p_ == '}') {
                ++p_;
                return true;
            }
            while (p_ < end_) {
                skip_ws();
                std::string k;
                if (!parse_str(k)) {
                    return false;
                }
                skip_ws();
                if (p_ >= end_ || *p_ != ':') {
                    return false;
                }
                ++p_;
                JsonVal v;
                if (!parse_val(v)) {
                    return false;
                }
                out.o.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p_ >= end_) {
                    return false;
                }
                if (*p_ == ',') {
                    ++p_;
                    continue;
                }
                if (*p_ == '}') {
                    ++p_;
                    return true;
                }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JsonVal::Arr;
            ++p_;
            skip_ws();
            if (p_ < end_ && *p_ == ']') {
                ++p_;
                return true;
            }
            while (p_ < end_) {
                JsonVal v;
                if (!parse_val(v)) {
                    return false;
                }
                out.a.push_back(std::move(v));
                skip_ws();
                if (p_ >= end_) {
                    return false;
                }
                if (*p_ == ',') {
                    ++p_;
                    continue;
                }
                if (*p_ == ']') {
                    ++p_;
                    return true;
                }
                return false;
            }
            return false;
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            out.type = JsonVal::Bool;
            out.b = true;
            p_ += 4;
            return true;
        }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            out.type = JsonVal::Bool;
            out.b = false;
            p_ += 5;
            return true;
        }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            out.type = JsonVal::Null;
            p_ += 4;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out.type = JsonVal::Num;
            return parse_num(out.n);
        }
        return false;
    }
};

std::string json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool pread_exact(int fd, void* dst, size_t n, uint64_t offset, std::string& err) {
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::pread(fd, ptr + got, n - got, static_cast<off_t>(offset + got));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = "读取文件失败 (pread errno=" + std::to_string(errno) + ")";
            return false;
        }
        if (r == 0) {
            err = "文件意外结束或下载不完整";
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_exact(int fd, const void* src, size_t n, uint64_t offset, std::string& err) {
    const uint8_t* ptr = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::pwrite(fd, ptr + done, n - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = "写入文件失败 (pwrite errno=" + std::to_string(errno) + ")";
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
        | (static_cast<uint32_t>(p[1]) << 8)
        | (static_cast<uint32_t>(p[2]) << 16)
        | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

void write_u32_le(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

bool starts_with(const std::string& s, const std::string& pfx) {
    return s.size() >= pfx.size() && s.compare(0, pfx.size(), pfx) == 0;
}

bool ends_with(const std::string& s, const std::string& sfx) {
    return s.size() >= sfx.size() && s.compare(s.size() - sfx.size(), sfx.size(), sfx) == 0;
}

std::string to_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t fp32_to_fp16(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (half_m & 1u))) {
            ++half_m;
        }
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x0400u) {
            half_m = 0;
            ++exp;
            if (exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
}

float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

const std::array<float, 256>& fp8_e4m3fn_lut() {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            int s = (i >> 7) & 1;
            int e = (i >> 3) & 0xF;
            int m = i & 0x7;
            float v = 0.0f;
            if (e == 15 && m == 7) {
                v = std::numeric_limits<float>::quiet_NaN();
            } else if (e == 0) {
                v = std::ldexp(static_cast<float>(m), -9);
            } else {
                v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
            }
            t[static_cast<size_t>(i)] = s ? -v : v;
        }
        return t;
    }();
    return lut;
}

const std::array<float, 256>& fp8_e5m2_lut() {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            int s = (i >> 7) & 1;
            int e = (i >> 2) & 0x1F;
            int m = i & 0x3;
            float v = 0.0f;
            if (e == 31) {
                v = m == 0 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
            } else if (e == 0) {
                v = std::ldexp(static_cast<float>(m), -16);
            } else {
                v = std::ldexp(1.0f + static_cast<float>(m) / 4.0f, e - 15);
            }
            t[static_cast<size_t>(i)] = s ? -v : v;
        }
        return t;
    }();
    return lut;
}

size_t dtype_bytes(const std::string& dt) {
    if (dt == "F64" || dt == "I64") return 8;
    if (dt == "F32" || dt == "I32") return 4;
    if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
    if (dt == "I8" || dt == "U8" || dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "BOOL") return 1;
    return 0;
}

struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t start = 0;
    uint64_t end = 0;
    int ggml_type = -1;
};

struct SafetensorsDoc {
    uint64_t data_base = 0;
    int64_t file_size = 0;
    bool is_gguf = false;
    uint32_t gguf_align = 32;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, std::string> meta;
    JsonVal qmeta;
    bool has_qmeta = false;
    bool is_aio = false;
    std::string role = "unsupported";
    std::string prefix;
    std::string embed_prefix;
    std::string vae_prefix;
    std::string qkv_layout = "unknown";
    std::string quant_format = "unknown";
    bool convrot = false;
    int convrot_gs = 0;
    bool unmarked_convrot_risk = false;
    int layer_count = 0;
    int tensor_count = 0;
};

struct GgufReader {
    int fd = -1;
    uint64_t pos = 0;
    uint64_t file_size = 0;

    bool read_bytes(void* dst, size_t n, std::string& err) {
        if (pos + n > file_size) {
            err = "GGUF 文件截断";
            return false;
        }
        if (!pread_exact(fd, dst, n, pos, err)) {
            return false;
        }
        pos += n;
        return true;
    }

    bool read_u32(uint32_t& out, std::string& err) {
        uint8_t b[4];
        if (!read_bytes(b, 4, err)) return false;
        out = read_u32_le(b);
        return true;
    }

    bool read_u64(uint64_t& out, std::string& err) {
        uint8_t b[8];
        if (!read_bytes(b, 8, err)) return false;
        out = read_u64_le(b);
        return true;
    }

    bool read_str(std::string& out, std::string& err) {
        uint64_t len = 0;
        if (!read_u64(len, err)) return false;
        if (len > (16ULL << 20)) {
            err = "GGUF 字符串长度异常";
            return false;
        }
        out.assign(static_cast<size_t>(len), '\0');
        if (len > 0 && !read_bytes(out.data(), static_cast<size_t>(len), err)) return false;
        return true;
    }

    bool skip_val(uint32_t vtype, std::string& err) {
        switch (vtype) {
            case 0: case 1: case 7: pos += 1; return pos <= file_size;
            case 2: case 3: pos += 2; return pos <= file_size;
            case 4: case 5: case 6: pos += 4; return pos <= file_size;
            case 10: case 11: case 12: pos += 8; return pos <= file_size;
            case 8: {
                std::string tmp;
                return read_str(tmp, err);
            }
            case 9: {
                uint32_t elem_type = 0;
                uint64_t count = 0;
                if (!read_u32(elem_type, err) || !read_u64(count, err)) return false;
                if (elem_type <= 7 || (elem_type >= 10 && elem_type <= 12)) {
                    size_t esz = (elem_type == 0 || elem_type == 1 || elem_type == 7) ? 1
                               : (elem_type == 2 || elem_type == 3) ? 2
                               : (elem_type <= 6) ? 4 : 8;
                    pos += count * esz;
                    return pos <= file_size;
                }
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_val(elem_type, err)) return false;
                }
                return true;
            }
            default:
                err = "未知的 GGUF 元数据类型：" + std::to_string(vtype);
                return false;
        }
    }
};

std::string ggml_type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "GGML_Q4_0";
        case 8: return "GGML_Q8_0";
        case 12: return "GGML_Q4_K";
        case 13: return "GGML_Q5_K";
        case 14: return "GGML_Q6_K";
        case 30: return "BF16";
        default: return "GGML_T" + std::to_string(t);
    }
}

void ggml_block_info(const std::string& dt, int64_t& block_elems, size_t& block_bytes) {
    if (dt == "GGML_Q4_0") { block_elems = 32; block_bytes = 18; return; }
    if (dt == "GGML_Q8_0") { block_elems = 32; block_bytes = 34; return; }
    if (dt == "GGML_Q4_K") { block_elems = 256; block_bytes = 144; return; }
    if (dt == "GGML_Q5_K") { block_elems = 256; block_bytes = 176; return; }
    if (dt == "GGML_Q6_K") { block_elems = 256; block_bytes = 210; return; }
    block_elems = 1;
    block_bytes = dtype_bytes(dt);
}

bool load_gguf_doc(int fd, const std::string& display_name, int64_t known_size, SafetensorsDoc& doc, std::string& err) {
    (void)display_name;
    doc.is_gguf = true;
    doc.gguf_align = 32;
    GgufReader r;
    r.fd = fd;
    r.pos = 4;
    r.file_size = static_cast<uint64_t>(doc.file_size > 0 ? doc.file_size : known_size);
    uint32_t ver = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_u32(ver, err) || !r.read_u64(n_tensors, err) || !r.read_u64(n_kv, err)) {
        return false;
    }
    if (ver < 2 || ver > 3) {
        err = "不支持的 GGUF 版本：" + std::to_string(ver);
        return false;
    }
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_str(key, err) || !r.read_u32(vtype, err)) return false;
        if (key == "general.alignment" && vtype == 4) {
            uint32_t al = 32;
            if (!r.read_u32(al, err)) return false;
            if (al > 0) doc.gguf_align = al;
        } else {
            if (!r.skip_val(vtype, err)) return false;
        }
    }
    std::vector<std::string> keys;
    keys.reserve(static_cast<size_t>(n_tensors));
    std::map<std::string, int> dtype_counts;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name;
        uint32_t ndims = 0;
        if (!r.read_str(name, err) || !r.read_u32(ndims, err)) return false;
        if (ndims > 8) {
            err = "GGUF 张量维度异常：" + name;
            return false;
        }
        std::vector<int64_t> raw_dims(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            uint64_t dim_val = 0;
            if (!r.read_u64(dim_val, err)) return false;
            raw_dims[d] = static_cast<int64_t>(dim_val);
        }
        uint32_t gtype = 0;
        uint64_t off = 0;
        if (!r.read_u32(gtype, err) || !r.read_u64(off, err)) return false;
        TensorInfo ti;
        ti.dtype = ggml_type_name(gtype);
        ti.ggml_type = static_cast<int>(gtype);
        ti.shape.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            ti.shape[d] = raw_dims[ndims - 1 - d];
        }
        int64_t be = 1;
        size_t bb = 0;
        ggml_block_info(ti.dtype, be, bb);
        int64_t numel = 1;
        for (int64_t dv : ti.shape) numel *= dv;
        uint64_t nbytes = (bb > 0) ? (static_cast<uint64_t>((numel + be - 1) / be) * bb) : 0;
        ti.start = off;
        ti.end = off + nbytes;
        dtype_counts[ti.dtype]++;
        keys.push_back(name);
        doc.tensors.emplace(name, std::move(ti));
    }
    uint64_t al = doc.gguf_align > 0 ? doc.gguf_align : 32;
    doc.data_base = ((r.pos + al - 1) / al) * al;
    doc.tensor_count = static_cast<int>(keys.size());
    if (dtype_counts["GGML_Q4_K"] > 0) doc.quant_format = "gguf_q4_k";
    else if (dtype_counts["GGML_Q5_K"] > 0) doc.quant_format = "gguf_q5_k";
    else if (dtype_counts["GGML_Q6_K"] > 0) doc.quant_format = "gguf_q6_k";
    else if (dtype_counts["GGML_Q8_0"] > 0) doc.quant_format = "gguf_q8_0";
    else if (dtype_counts["GGML_Q4_0"] > 0) doc.quant_format = "gguf_q4_0";
    else if (dtype_counts["BF16"] > 0) doc.quant_format = "gguf_bf16";
    else if (dtype_counts["F16"] > 0) doc.quant_format = "gguf_fp16";
    else doc.quant_format = "gguf";

    bool has_moss_dit = false;
    const std::vector<std::string> dit_prefixes = {"model.diffusion_model.", "diffusion_model.", ""};
    for (const auto& pfx : dit_prefixes) {
        std::string marker = pfx + "layers.0.";
        for (const auto& k : keys) {
            if (starts_with(k, marker) && (k.find(".proj.qkv.") != std::string::npos || k.find(".proj.q.") != std::string::npos || k.find(".norm1.") != std::string::npos)) {
                has_moss_dit = true;
                doc.prefix = pfx;
                break;
            }
        }
        if (has_moss_dit) break;
    }
    doc.role = has_moss_dit ? "moss_dit" : "unsupported";
    if (has_moss_dit) {
        std::set<int> layer_ids;
        std::string count_pfx = doc.prefix + "layers.";
        for (const auto& k : keys) {
            if (starts_with(k, count_pfx)) {
                size_t pos = count_pfx.size();
                size_t dot = k.find('.', pos);
                if (dot != std::string::npos) {
                    std::string idx_s = k.substr(pos, dot - pos);
                    if (!idx_s.empty() && std::all_of(idx_s.begin(), idx_s.end(), ::isdigit)) {
                        layer_ids.insert(std::stoi(idx_s));
                    }
                }
            }
        }
        doc.layer_count = static_cast<int>(layer_ids.size());
        if (doc.tensors.count(doc.prefix + "layers.0.proj.qkv.weight")) {
            doc.qkv_layout = "fused";
        } else if (doc.tensors.count(doc.prefix + "layers.0.proj.q.weight")) {
            doc.qkv_layout = "separate";
        }
    }
    return true;
}

void dequant_row_q4_0(const uint8_t* src, float* dst, int64_t k) {
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 18;
        float d = fp16_to_fp32(read_u16_le(blk));
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
            int x0 = (qs[j] & 0x0F) - 8;
            int x1 = (qs[j] >> 4) - 8;
            dst[i * 32 + j] = x0 * d;
            dst[i * 32 + j + 16] = x1 * d;
        }
    }
}

void dequant_row_q8_0(const uint8_t* src, float* dst, int64_t k) {
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 34;
        float d = fp16_to_fp32(read_u16_le(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int j = 0; j < 32; ++j) {
            dst[i * 32 + j] = qs[j] * d;
        }
    }
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void dequant_row_q4_k(const uint8_t* src, float* dst, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 144;
        float d = fp16_to_fp32(read_u16_le(blk));
        float dmin = fp16_to_fp32(read_u16_le(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        float* y = dst + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0, m = 0;
            get_scale_min_k4(is + 0, scales, sc, m);
            float d1 = d * sc;
            float m1 = dmin * m;
            get_scale_min_k4(is + 1, scales, sc, m);
            float d2 = d * sc;
            float m2 = dmin * m;
            for (int l = 0; l < 32; ++l) {
                *y++ = d1 * (q[l] & 0xF) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                *y++ = d2 * (q[l] >> 4) - m2;
            }
            q += 32;
            is += 2;
        }
    }
}

void dequant_row_q5_k(const uint8_t* src, float* dst, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 176;
        float d = fp16_to_fp32(read_u16_le(blk));
        float dmin = fp16_to_fp32(read_u16_le(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        float* y = dst + i * 256;
        int is = 0;
        uint8_t u1 = 1;
        uint8_t u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc = 0, m = 0;
            get_scale_min_k4(is + 0, scales, sc, m);
            float d1 = d * sc;
            float m1 = dmin * m;
            get_scale_min_k4(is + 1, scales, sc, m);
            float d2 = d * sc;
            float m2 = dmin * m;
            for (int l = 0; l < 32; ++l) {
                *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

void dequant_row_q6_k(const uint8_t* src, float* dst, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        float d = fp16_to_fp32(read_u16_le(blk + 208));
        float* y = dst + i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

bool load_safetensors_doc(int fd, const std::string& display_name, int64_t known_size, SafetensorsDoc& doc, std::string& err) {
    struct stat st{};
    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
        doc.file_size = static_cast<int64_t>(st.st_size);
    } else if (known_size > 0) {
        doc.file_size = known_size;
    } else {
        err = "无法获取文件大小";
        return false;
    }
    if (doc.file_size < 16) {
        err = "文件过小，不是有效的 .safetensors 或模型文件";
        return false;
    }
    uint8_t head8[8];
    if (!pread_exact(fd, head8, 8, 0, err)) {
        return false;
    }
    if (std::memcmp(head8, "GGUF", 4) == 0) {
        return load_gguf_doc(fd, display_name, known_size, doc, err);
    }
    if (std::memcmp(head8, "PK\x03\x04", 4) == 0) {
        err = "检测到压缩包或 PyTorch .pt/.pth 文件：请选择解压后的 .safetensors 模型文件";
        return false;
    }
    uint64_t hlen = read_u64_le(head8);
    if (hlen == 0 || hlen > MAX_SAFETENSORS_HEADER || 8ULL + hlen > static_cast<uint64_t>(doc.file_size)) {
        err = "无效的 safetensors 头部长度（可能不是 .safetensors 格式或文件已损坏）";
        return false;
    }
    std::string hdr_json(hlen, '\0');
    if (!pread_exact(fd, hdr_json.data(), hlen, 8, err)) {
        return false;
    }
    JsonVal root;
    if (!JsonParser(hdr_json).parse(root) || root.type != JsonVal::Obj) {
        err = "无法解析 safetensors JSON 头部";
        return false;
    }
    doc.data_base = 8ULL + hlen;
    uint64_t max_end = 0;
    std::map<std::string, int> dtype_counts;
    std::map<std::string, int> top_counts;
    bool has_qdata = false;
    bool has_wscale = false;
    bool has_scale2 = false;
    int comfy_quant_count = 0;
    std::string first_comfy_quant_key;
    std::vector<std::string> keys;
    keys.reserve(root.o.size());

    for (const auto& kv : root.o) {
        if (kv.first == "__metadata__") {
            if (kv.second.type == JsonVal::Obj) {
                for (const auto& mkv : kv.second.o) {
                    if (mkv.second.type == JsonVal::Str) {
                        doc.meta[mkv.first] = mkv.second.s;
                    }
                }
            }
            continue;
        }
        const JsonVal& obj = kv.second;
        if (obj.type != JsonVal::Obj || !obj.has("dtype") || !obj.has("shape") || !obj.has("data_offsets")) {
            continue;
        }
        TensorInfo ti;
        ti.dtype = obj.get("dtype").as_str();
        const JsonVal& sh = obj.get("shape");
        if (sh.type == JsonVal::Arr) {
            for (const auto& d : sh.a) {
                ti.shape.push_back(d.as_i64());
            }
        }
        const JsonVal& offs = obj.get("data_offsets");
        if (offs.type != JsonVal::Arr || offs.a.size() != 2) {
            err = "张量偏移量字段损坏：" + kv.first;
            return false;
        }
        ti.start = static_cast<uint64_t>(offs.a[0].as_i64());
        ti.end = static_cast<uint64_t>(offs.a[1].as_i64());
        if (ti.end < ti.start || doc.data_base + ti.end > static_cast<uint64_t>(doc.file_size)) {
            err = "文件不完整或已截断（张量超出文件末尾：" + kv.first + "）";
            return false;
        }
        if (ti.end > max_end) {
            max_end = ti.end;
        }
        dtype_counts[ti.dtype]++;
        size_t dot = kv.first.find('.');
        top_counts[dot == std::string::npos ? kv.first : kv.first.substr(0, dot)]++;
        if (ends_with(kv.first, "._weight_qdata")) has_qdata = true;
        if (ends_with(kv.first, ".weight_scale") || ends_with(kv.first, "._weight_scale")) has_wscale = true;
        if (ends_with(kv.first, ".weight_scale_2")) has_scale2 = true;
        if (ends_with(kv.first, ".comfy_quant")) {
            ++comfy_quant_count;
            if (first_comfy_quant_key.empty()) {
                first_comfy_quant_key = kv.first;
            }
        }
        keys.push_back(kv.first);
        doc.tensors.emplace(kv.first, std::move(ti));
    }
    doc.tensor_count = static_cast<int>(keys.size());

    auto qmit = doc.meta.find("_quantization_metadata");
    if (qmit != doc.meta.end()) {
        if (JsonParser(qmit->second).parse(doc.qmeta) && doc.qmeta.type == JsonVal::Obj) {
            doc.has_qmeta = true;
            if (doc.qmeta.has("format")) {
                doc.quant_format = doc.qmeta.get("format").as_str("unknown");
            }
            const JsonVal& lmap = doc.qmeta.get("layers");
            if (lmap.type == JsonVal::Obj) {
                for (const auto& lkv : lmap.o) {
                    if (lkv.second.as_bool(false) || lkv.second.get("convrot").as_bool(false)) {
                        doc.convrot = true;
                        int gs = static_cast<int>(lkv.second.get("convrot_groupsize").as_i64(0));
                        if (gs > 0) {
                            doc.convrot_gs = gs;
                        }
                        break;
                    }
                }
            }
        }
    }

    if (comfy_quant_count > 0 && !first_comfy_quant_key.empty()) {
        auto it = doc.tensors.find(first_comfy_quant_key);
        if (it != doc.tensors.end() && it->second.end > it->second.start && (it->second.end - it->second.start) < 4096) {
            std::string raw(it->second.end - it->second.start, '\0');
            std::string tmp_err;
            if (pread_exact(fd, raw.data(), raw.size(), doc.data_base + it->second.start, tmp_err)) {
                JsonVal cq;
                if (JsonParser(raw).parse(cq) && cq.type == JsonVal::Obj) {
                    if (doc.quant_format == "unknown" && cq.has("format")) {
                        doc.quant_format = cq.get("format").as_str("comfy_quant");
                    }
                    if (cq.get("convrot").as_bool(false)) {
                        doc.convrot = true;
                        doc.convrot_gs = static_cast<int>(cq.get("convrot_groupsize").as_i64(256));
                    }
                }
            }
        }
    }

    std::string torchao_type;
    for (const auto& mkv : doc.meta) {
        JsonVal mv;
        if (JsonParser(mkv.second).parse(mv) && mv.type == JsonVal::Obj) {
            std::string t = mv.get("_type").as_str();
            if (t == "Int8Tensor" || t == "Float8Tensor") {
                torchao_type = t;
                break;
            }
        }
    }

    if (doc.quant_format == "unknown") {
        if (has_scale2) {
            doc.quant_format = "nvfp4";
        } else if (dtype_counts["F8_E4M3"] > 0 && dtype_counts["U8"] > 0 && has_wscale) {
            doc.quant_format = "mxfp8";
        } else if (dtype_counts["F8_E4M3"] > 0) {
            doc.quant_format = has_wscale ? "float8_e4m3fn" : "float8_e4m3fn_unscaled";
        } else if (!torchao_type.empty()) {
            doc.quant_format = "torchao_" + torchao_type;
        } else if (dtype_counts["I8"] > 0 && doc.convrot) {
            doc.quant_format = "int8_convrot";
        } else if (dtype_counts["I8"] > 0) {
            doc.quant_format = "int8";
        } else if (dtype_counts["BF16"] > 0) {
            doc.quant_format = "bf16";
        } else if (dtype_counts["F16"] > 0) {
            doc.quant_format = "fp16";
        } else if (dtype_counts["F32"] > 0) {
            doc.quant_format = "fp32";
        }
    }

    bool has_lora = false;
    bool has_moss_dit = false;
    bool has_te = false;
    bool has_vae = false;
    bool has_other_dit = false;
    for (const auto& k : keys) {
        if (k.find("lora_down") != std::string::npos || k.find("lora_up") != std::string::npos
            || k.find("lora_A") != std::string::npos || k.find("lora_B") != std::string::npos) {
            has_lora = true;
        }
        if (k.find("linear_attn.in_proj_qkv") != std::string::npos || k.find("embed_tokens.weight") != std::string::npos) {
            has_te = true;
            if (doc.embed_prefix.empty()) {
                size_t p = k.find("layers.");
                if (p != std::string::npos) {
                    doc.embed_prefix = k.substr(0, p);
                } else {
                    size_t ep = k.find("embed_tokens.");
                    if (ep != std::string::npos) {
                        doc.embed_prefix = k.substr(0, ep);
                    }
                }
            }
        }
        if (k.find("decoder.conv_in.weight") != std::string::npos) {
            size_t p = k.find("decoder.conv_in.weight");
            std::string vpfx = k.substr(0, p);
            if (doc.tensors.count(vpfx + "bn.running_mean") || doc.tensors.count("bn.running_mean")) {
                has_vae = true;
                doc.vae_prefix = vpfx;
            }
        }
        if (k.find("blocks.0.") != std::string::npos || k.find("transformer_blocks.0.") != std::string::npos) {
            has_other_dit = true;
        }
    }

    const std::vector<std::string> dit_prefixes = {"model.diffusion_model.", "diffusion_model.", ""};
    for (const auto& pfx : dit_prefixes) {
        std::string marker = pfx + "layers.0.";
        for (const auto& k : keys) {
            if (starts_with(k, marker) && (k.find(".proj.qkv.") != std::string::npos || k.find(".proj.q.") != std::string::npos || k.find(".norm1.") != std::string::npos)) {
                has_moss_dit = true;
                doc.prefix = pfx;
                break;
            }
        }
        if (has_moss_dit) {
            break;
        }
    }

    if (has_lora) {
        doc.role = "moss_lora";
    } else if (has_moss_dit && has_te && has_vae) {
        doc.role = "moss_aio";
        doc.is_aio = true;
    } else if (has_moss_dit) {
        doc.role = "moss_dit";
    } else if (has_te) {
        doc.role = "qwen35_te";
    } else if (has_vae) {
        doc.role = "flux2_vae";
    } else if (has_other_dit) {
        doc.role = "unsupported";
    } else {
        doc.role = "unsupported";
    }

    std::set<int> layer_ids;
    std::string count_pfx = (doc.role == "qwen35_te") ? (doc.embed_prefix + "layers.") : (doc.prefix + "layers.");
    for (const auto& k : keys) {
        if (starts_with(k, count_pfx)) {
            size_t pos = count_pfx.size();
            size_t dot = k.find('.', pos);
            if (dot != std::string::npos) {
                std::string idx_s = k.substr(pos, dot - pos);
                bool digits = !idx_s.empty() && std::all_of(idx_s.begin(), idx_s.end(), ::isdigit);
                if (digits) {
                    layer_ids.insert(std::stoi(idx_s));
                }
            }
        }
    }
    doc.layer_count = static_cast<int>(layer_ids.size());

    if (has_moss_dit) {
        if (doc.tensors.count(doc.prefix + "layers.0.proj.qkv.weight") || doc.tensors.count(doc.prefix + "layers.0.proj.qkv._weight_qdata")) {
            doc.qkv_layout = "fused";
        } else if (doc.tensors.count(doc.prefix + "layers.0.proj.q.weight") || doc.tensors.count(doc.prefix + "layers.0.proj.q._weight_qdata")) {
            doc.qkv_layout = "separate";
        }
    }

    if (doc.quant_format == "torchao_Int8Tensor" && !doc.convrot) {
        if (to_lower(display_name).find("convrot") != std::string::npos) {
            doc.unmarked_convrot_risk = true;
        }
    }
    (void)has_qdata;
    return true;
}

bool get_layer_convrot(
    int fd,
    const SafetensorsDoc& doc,
    const std::string& base_key,
    bool has_override,
    bool force_convrot,
    int gs_override,
    bool& out_use,
    int& out_gs) {
    if (has_override) {
        out_use = force_convrot;
        out_gs = gs_override > 0 ? gs_override : 256;
        return true;
    }
    out_use = false;
    out_gs = 0;
    std::string cq_key = base_key + ".comfy_quant";
    auto cqit = doc.tensors.find(cq_key);
    if (cqit != doc.tensors.end() && cqit->second.end > cqit->second.start && (cqit->second.end - cqit->second.start) < 4096) {
        std::string raw(cqit->second.end - cqit->second.start, '\0');
        std::string tmp_err;
        if (pread_exact(fd, raw.data(), raw.size(), doc.data_base + cqit->second.start, tmp_err)) {
            JsonVal cq;
            if (JsonParser(raw).parse(cq) && cq.type == JsonVal::Obj) {
                out_use = cq.get("convrot").as_bool(false);
                out_gs = static_cast<int>(cq.get("convrot_groupsize").as_i64(256));
                return true;
            }
        }
    }
    if (doc.has_qmeta && doc.qmeta.has("layers")) {
        const JsonVal& layers = doc.qmeta.get("layers");
        if (layers.has(base_key)) {
            const JsonVal& lc = layers.get(base_key);
            out_use = lc.get("convrot").as_bool(false);
            out_gs = static_cast<int>(lc.get("convrot_groupsize").as_i64(256));
            return true;
        }
    }
    return true;
}

int64_t tensor_numel(const TensorInfo& ti) {
    int64_t n = 1;
    for (int64_t d : ti.shape) {
        n *= d;
    }
    return n;
}

bool read_tensor_f32_slice(
    int fd,
    const SafetensorsDoc& doc,
    const std::string& key,
    int64_t row_start,
    int64_t row_count,
    std::vector<float>& out,
    std::vector<int64_t>& out_shape,
    std::string& err) {
    auto it = doc.tensors.find(key);
    if (it == doc.tensors.end()) {
        err = "缺少张量：" + key;
        return false;
    }
    const TensorInfo& ti = it->second;
    int64_t total_elems = tensor_numel(ti);
    int64_t outer = ti.shape.empty() ? 1 : ti.shape[0];
    int64_t inner = outer > 0 ? (total_elems / outer) : total_elems;
    int64_t r0 = 0;
    int64_t rc = outer;
    if (row_count > 0) {
        if (row_start < 0 || row_start + row_count > outer) {
            err = "张量切片越界：" + key;
            return false;
        }
        r0 = row_start;
        rc = row_count;
    }
    out_shape = ti.shape;
    if (row_count > 0 && !out_shape.empty()) {
        out_shape[0] = rc;
    }
    size_t slice_elems = static_cast<size_t>(rc) * static_cast<size_t>(inner);
    if (starts_with(ti.dtype, "GGML_")) {
        int64_t be = 1;
        size_t bb = 0;
        ggml_block_info(ti.dtype, be, bb);
        if (bb == 0 || inner % be != 0) {
            err = "不支持的 GGML 量化块维度：" + ti.dtype + " (" + key + ")";
            return false;
        }
        size_t row_bytes = static_cast<size_t>(inner / be) * bb;
        size_t byte_off = static_cast<size_t>(r0) * row_bytes;
        size_t byte_len = static_cast<size_t>(rc) * row_bytes;
        std::vector<uint8_t> raw(byte_len);
        if (byte_len > 0 && !pread_exact(fd, raw.data(), byte_len, doc.data_base + ti.start + byte_off, err)) {
            return false;
        }
        out.resize(slice_elems);
        for (int64_t r = 0; r < rc; ++r) {
            const uint8_t* rsrc = raw.data() + static_cast<size_t>(r) * row_bytes;
            float* rdst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(inner);
            if (ti.dtype == "GGML_Q4_0") dequant_row_q4_0(rsrc, rdst, inner);
            else if (ti.dtype == "GGML_Q8_0") dequant_row_q8_0(rsrc, rdst, inner);
            else if (ti.dtype == "GGML_Q4_K") dequant_row_q4_k(rsrc, rdst, inner);
            else if (ti.dtype == "GGML_Q5_K") dequant_row_q5_k(rsrc, rdst, inner);
            else if (ti.dtype == "GGML_Q6_K") dequant_row_q6_k(rsrc, rdst, inner);
            else {
                err = "暂不支持反量化的 GGML 类型：" + ti.dtype;
                return false;
            }
        }
        return true;
    }
    size_t elem_sz = dtype_bytes(ti.dtype);
    if (elem_sz == 0) {
        err = "不支持的张量数据类型：" + ti.dtype + " (" + key + ")";
        return false;
    }
    size_t byte_off = static_cast<size_t>(r0) * static_cast<size_t>(inner) * elem_sz;
    size_t byte_len = slice_elems * elem_sz;
    if (byte_off + byte_len > ti.end - ti.start) {
        err = "张量字节范围异常：" + key;
        return false;
    }
    std::vector<uint8_t> raw(byte_len);
    if (byte_len > 0 && !pread_exact(fd, raw.data(), byte_len, doc.data_base + ti.start + byte_off, err)) {
        return false;
    }
    out.resize(slice_elems);
    if (ti.dtype == "F32") {
        std::memcpy(out.data(), raw.data(), byte_len);
    } else if (ti.dtype == "BF16") {
        const uint8_t* p = raw.data();
        for (size_t i = 0; i < slice_elems; ++i) {
            out[i] = bf16_to_fp32(read_u16_le(p + i * 2));
        }
    } else if (ti.dtype == "F16") {
        const uint8_t* p = raw.data();
        for (size_t i = 0; i < slice_elems; ++i) {
            out[i] = fp16_to_fp32(read_u16_le(p + i * 2));
        }
    } else if (ti.dtype == "F8_E4M3") {
        const auto& lut = fp8_e4m3fn_lut();
        for (size_t i = 0; i < slice_elems; ++i) {
            out[i] = lut[raw[i]];
        }
    } else if (ti.dtype == "F8_E5M2") {
        const auto& lut = fp8_e5m2_lut();
        for (size_t i = 0; i < slice_elems; ++i) {
            out[i] = lut[raw[i]];
        }
    } else if (ti.dtype == "I8") {
        const int8_t* p = reinterpret_cast<const int8_t*>(raw.data());
        for (size_t i = 0; i < slice_elems; ++i) {
            out[i] = static_cast<float>(p[i]);
        }
    } else if (ti.dtype == "U8") {
        for (size_t i = 0; i < slice_elems; ++i) {
            out[i] = static_cast<float>(raw[i]);
        }
    } else if (ti.dtype == "F64") {
        const double* p = reinterpret_cast<const double*>(raw.data());
        for (size_t i = 0; i < slice_elems; ++i) {
            out[i] = static_cast<float>(p[i]);
        }
    } else if (ti.dtype == "I64") {
        const int64_t* p = reinterpret_cast<const int64_t*>(raw.data());
        for (size_t i = 0; i < slice_elems; ++i) {
            out[i] = static_cast<float>(p[i]);
        }
    } else if (ti.dtype == "I32") {
        const int32_t* p = reinterpret_cast<const int32_t*>(raw.data());
        for (size_t i = 0; i < slice_elems; ++i) {
            out[i] = static_cast<float>(p[i]);
        }
    } else {
        err = "不支持的张量数据类型转换：" + ti.dtype;
        return false;
    }
    return true;
}

bool load_dequant_weight(
    int fd,
    const SafetensorsDoc& doc,
    const std::string& full_key,
    int64_t slice_start,
    int64_t slice_len,
    bool has_convrot_override,
    bool force_convrot,
    int convrot_gs_override,
    std::vector<float>& out,
    std::vector<int64_t>& out_shape,
    std::string& err) {
    std::string base_key = full_key;
    if (ends_with(base_key, ".weight")) {
        base_key = base_key.substr(0, base_key.size() - 7);
    }
    std::string wkey = full_key;
    std::string skey = base_key + ".weight_scale";
    std::string zkey;
    if (!doc.tensors.count(wkey) && doc.tensors.count(base_key + "._weight_qdata")) {
        wkey = base_key + "._weight_qdata";
        skey = base_key + "._weight_scale";
        if (doc.tensors.count(base_key + "._weight_zero_point")) {
            zkey = base_key + "._weight_zero_point";
        }
    }
    auto wit = doc.tensors.find(wkey);
    if (wit == doc.tensors.end()) {
        err = "找不到权重张量：" + full_key;
        return false;
    }
    const std::string raw_dt = wit->second.dtype;
    if (!read_tensor_f32_slice(fd, doc, wkey, slice_start, slice_len, out, out_shape, err)) {
        return false;
    }
    if (!zkey.empty() && doc.tensors.count(zkey)) {
        std::vector<float> zp;
        std::vector<int64_t> zshape;
        int64_t z_start = 0;
        int64_t z_len = 0;
        if (slice_len > 0 && !doc.tensors.at(zkey).shape.empty() && doc.tensors.at(zkey).shape[0] == wit->second.shape[0]) {
            z_start = slice_start;
            z_len = slice_len;
        }
        if (read_tensor_f32_slice(fd, doc, zkey, z_start, z_len, zp, zshape, err)) {
            int64_t rows = out_shape.empty() ? 1 : out_shape[0];
            int64_t cols = rows > 0 ? static_cast<int64_t>(out.size()) / rows : 0;
            if (zp.size() == 1) {
                float z = zp[0];
                for (float& v : out) v -= z;
            } else if (static_cast<int64_t>(zp.size()) == rows) {
                for (int64_t r = 0; r < rows; ++r) {
                    float z = zp[static_cast<size_t>(r)];
                    float* row = out.data() + r * cols;
                    for (int64_t c = 0; c < cols; ++c) row[c] -= z;
                }
            } else if (zp.size() == out.size()) {
                for (size_t i = 0; i < out.size(); ++i) out[i] -= zp[i];
            }
        }
    }
    if (raw_dt == "F8_E4M3" || raw_dt == "F8_E5M2" || raw_dt == "I8") {
        if (!doc.tensors.count(skey)) {
            if (raw_dt == "F8_E4M3" || raw_dt == "F8_E5M2") {
                err = "缺少 FP8 缩放张量：" + skey;
                return false;
            }
        } else {
            int64_t rows = out_shape.empty() ? 1 : out_shape[0];
            int64_t cols = rows > 0 ? static_cast<int64_t>(out.size()) / rows : 0;
            const TensorInfo& si = doc.tensors.at(skey);
            int64_t s_start = 0;
            int64_t s_len = 0;
            if (slice_len > 0 && !si.shape.empty() && si.shape[0] == wit->second.shape[0]) {
                s_start = slice_start;
                s_len = slice_len;
            }
            std::vector<float> sc;
            std::vector<int64_t> sshape;
            if (!read_tensor_f32_slice(fd, doc, skey, s_start, s_len, sc, sshape, err)) {
                return false;
            }
            if (sc.size() == 1) {
                float s = sc[0];
                for (float& v : out) v *= s;
            } else if (static_cast<int64_t>(sc.size()) == rows) {
                for (int64_t r = 0; r < rows; ++r) {
                    float s = sc[static_cast<size_t>(r)];
                    float* row = out.data() + r * cols;
                    for (int64_t c = 0; c < cols; ++c) row[c] *= s;
                }
            } else if (sc.size() == out.size()) {
                for (size_t i = 0; i < out.size(); ++i) out[i] *= sc[i];
            } else {
                err = "无法匹配的 weight_scale 形状：" + skey;
                return false;
            }
        }
    }
    bool is_quant_dt = (raw_dt == "I8" || raw_dt == "F8_E4M3" || raw_dt == "F8_E5M2");
    bool use_cr = false;
    int gs = 0;
    if (is_quant_dt) {
        get_layer_convrot(fd, doc, base_key, has_convrot_override, force_convrot, convrot_gs_override, use_cr, gs);
    }
    if (use_cr && gs >= 4 && out_shape.size() == 2) {
        int rows = static_cast<int>(out_shape[0]);
        int cols = static_cast<int>(out_shape[1]);
        if (cols % gs == 0) {
            inverse_regular_hadamard_rows(out.data(), rows, cols, gs);
        }
    }
    return true;
}

void hadamard4_group_inplace(float* vec, int group_size) {
    int stride = 1;
    while (stride < group_size) {
        int step = stride * 4;
        for (int base = 0; base < group_size; base += step) {
#if defined(__aarch64__)
            int j = 0;
            for (; j + 4 <= stride; j += 4) {
                float* p0 = vec + base + j;
                float* p1 = p0 + stride;
                float* p2 = p1 + stride;
                float* p3 = p2 + stride;
                float32x4_t a = vld1q_f32(p0);
                float32x4_t b = vld1q_f32(p1);
                float32x4_t c = vld1q_f32(p2);
                float32x4_t d = vld1q_f32(p3);
                float32x4_t apb = vaddq_f32(a, b);
                float32x4_t amb = vsubq_f32(a, b);
                float32x4_t cmd = vsubq_f32(c, d);
                float32x4_t cpd = vaddq_f32(c, d);
                vst1q_f32(p0, vaddq_f32(apb, cmd));
                vst1q_f32(p1, vsubq_f32(apb, cmd));
                vst1q_f32(p2, vaddq_f32(amb, cpd));
                vst1q_f32(p3, vsubq_f32(cpd, amb));
            }
            for (; j < stride; ++j) {
#else
            for (int j = 0; j < stride; ++j) {
#endif
                float a = vec[base + j];
                float b = vec[base + j + stride];
                float c = vec[base + j + 2 * stride];
                float d = vec[base + j + 3 * stride];
                vec[base + j] = a + b + c - d;
                vec[base + j + stride] = a + b - c + d;
                vec[base + j + 2 * stride] = a - b + c + d;
                vec[base + j + 3 * stride] = -a + b + c + d;
            }
        }
        stride = step;
    }
    const float inv_norm = 1.0f / std::sqrt(static_cast<float>(group_size));
#if defined(__aarch64__)
    const float32x4_t vn = vdupq_n_f32(inv_norm);
    int i = 0;
    for (; i + 4 <= group_size; i += 4) {
        vst1q_f32(vec + i, vmulq_f32(vld1q_f32(vec + i), vn));
    }
    for (; i < group_size; ++i) {
        vec[i] *= inv_norm;
    }
#else
    for (int i = 0; i < group_size; ++i) {
        vec[i] *= inv_norm;
    }
#endif
}

template <typename Fn>
void parallel_rows(int rows, Fn fn) {
    int n_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 4) n_threads = 4;
    if (rows < 64 || n_threads == 1) {
        fn(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));
    int chunk = (rows + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        int r0 = t * chunk;
        int r1 = std::min(rows, r0 + chunk);
        if (r0 >= r1) break;
        pool.emplace_back([r0, r1, &fn]() { fn(r0, r1); });
    }
    for (auto& th : pool) {
        th.join();
    }
}

struct StaticSpan {
    uint64_t offset = 0;
    std::vector<uint8_t> data;
};

struct SlotMeta {
    uint64_t offset = 0;
    uint64_t size = 0;
    std::string src_key;
    std::string alt_key;
    std::string transform;
    int layer_offset = -1;
    int out_dim = 0;
    int in_dim = 0;
    int slice_start = 0;
    int slice_len = 0;
    int pad_to = 0;
};

struct TemplateBundle {
    uint64_t total_pte_size = 0;
    std::vector<StaticSpan> spans;
    std::string model_kind;
    std::string quant;
    int width = 0;
    int height = 0;
    int text_len = 0;
    int layer_count = 0;
    std::vector<SlotMeta> slots;
};

bool gunzip_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    gzFile gz = gzopen(path.c_str(), "rb");
    if (!gz) {
        err = "无法打开模板文件：" + path;
        return false;
    }
    out.clear();
    uint8_t buf[65536];
    while (true) {
        int n = gzread(gz, buf, sizeof(buf));
        if (n < 0) {
            int zerr = 0;
            const char* zmsg = gzerror(gz, &zerr);
            gzclose(gz);
            err = std::string("解压模板失败：") + (zmsg ? zmsg : "zlib error");
            return false;
        }
        if (n == 0) {
            break;
        }
        if (out.size() + static_cast<size_t>(n) > MAX_TEMPLATE_BYTES) {
            gzclose(gz);
            err = "模板解压体积超出限制";
            return false;
        }
        out.insert(out.end(), buf, buf + n);
    }
    gzclose(gz);
    return true;
}

bool load_template(const std::string& path, TemplateBundle& tpl, std::string& err) {
    std::vector<uint8_t> raw;
    if (!gunzip_file(path, raw, err)) {
        return false;
    }
    if (raw.size() < 20 || std::memcmp(raw.data(), "AT2T", 4) != 0) {
        err = "无效的模板魔数：" + path;
        return false;
    }
    size_t pos = 4;
    auto need = [&](size_t n) { return pos + n <= raw.size(); };
    uint32_t ver = read_u32_le(raw.data() + pos);
    pos += 4;
    if (ver != 1) {
        err = "不支持的模板版本：" + std::to_string(ver);
        return false;
    }
    tpl.total_pte_size = read_u64_le(raw.data() + pos);
    pos += 8;
    uint32_t num_spans = read_u32_le(raw.data() + pos);
    pos += 4;
    tpl.spans.clear();
    tpl.spans.reserve(num_spans);
    for (uint32_t i = 0; i < num_spans; ++i) {
        if (!need(16)) {
            err = "模板静态段损坏";
            return false;
        }
        StaticSpan sp;
        sp.offset = read_u64_le(raw.data() + pos);
        pos += 8;
        uint64_t len = read_u64_le(raw.data() + pos);
        pos += 8;
        if (!need(static_cast<size_t>(len))) {
            err = "模板静态段数据截断";
            return false;
        }
        sp.data.assign(raw.data() + pos, raw.data() + pos + len);
        pos += static_cast<size_t>(len);
        tpl.spans.push_back(std::move(sp));
    }
    if (!need(4)) {
        err = "模板缺少元数据长度";
        return false;
    }
    uint32_t jlen = read_u32_le(raw.data() + pos);
    pos += 4;
    if (!need(jlen)) {
        err = "模板元数据截断";
        return false;
    }
    std::string jtext(reinterpret_cast<const char*>(raw.data() + pos), jlen);
    JsonVal meta;
    if (!JsonParser(jtext).parse(meta) || meta.type != JsonVal::Obj) {
        err = "模板 JSON 元数据解析失败";
        return false;
    }
    tpl.model_kind = meta.get("model_kind").as_str();
    tpl.quant = meta.get("quant").as_str();
    tpl.width = static_cast<int>(meta.get("width").as_i64());
    tpl.height = static_cast<int>(meta.get("height").as_i64());
    tpl.text_len = static_cast<int>(meta.get("text_len").as_i64());
    tpl.layer_count = static_cast<int>(meta.get("layer_count").as_i64());
    const JsonVal& slots = meta.get("slots");
    tpl.slots.clear();
    if (slots.type == JsonVal::Arr) {
        tpl.slots.reserve(slots.a.size());
        for (const auto& s : slots.a) {
            SlotMeta sm;
            sm.offset = static_cast<uint64_t>(s.get("offset").as_i64());
            sm.size = static_cast<uint64_t>(s.get("size").as_i64());
            sm.src_key = s.get("src_key").as_str();
            sm.alt_key = s.get("alt_key").as_str();
            sm.transform = s.get("transform").as_str();
            sm.layer_offset = static_cast<int>(s.get("layer_offset").as_i64(-1));
            sm.out_dim = static_cast<int>(s.get("out_dim").as_i64());
            sm.in_dim = static_cast<int>(s.get("in_dim").as_i64());
            sm.slice_start = static_cast<int>(s.get("slice_start").as_i64());
            sm.slice_len = static_cast<int>(s.get("slice_len").as_i64());
            sm.pad_to = static_cast<int>(s.get("pad_to").as_i64());
            tpl.slots.push_back(std::move(sm));
        }
    }
    return true;
}

std::string replace_layer_token(const std::string& tmpl, int layer_idx) {
    size_t pos = tmpl.find("{L}");
    if (pos == std::string::npos) {
        return tmpl;
    }
    std::string out = tmpl;
    out.replace(pos, 3, std::to_string(layer_idx));
    return out;
}

std::string resolve_key(
    const SafetensorsDoc& doc,
    const std::string& prefix,
    const SlotMeta& sm,
    int layer_base,
    int& out_slice_start,
    int& out_slice_len) {
    out_slice_start = 0;
    out_slice_len = 0;
    int li = sm.layer_offset >= 0 ? (layer_base + sm.layer_offset) : 0;
    std::string k1 = prefix + replace_layer_token(sm.src_key, li);
    std::string b1 = ends_with(k1, ".weight") ? k1.substr(0, k1.size() - 7) : k1;
    if (doc.tensors.count(k1) || doc.tensors.count(b1 + "._weight_qdata")) {
        return k1;
    }
    if (!sm.alt_key.empty()) {
        std::string k2 = prefix + replace_layer_token(sm.alt_key, li);
        std::string b2 = ends_with(k2, ".weight") ? k2.substr(0, k2.size() - 7) : k2;
        if (doc.tensors.count(k2) || doc.tensors.count(b2 + "._weight_qdata")) {
            out_slice_start = sm.slice_start;
            out_slice_len = sm.slice_len;
            return k2;
        }
    }
    return k1;
}

std::string slot_match_id(const SlotMeta& sm) {
    return sm.src_key + "|" + sm.transform + "|" + std::to_string(sm.layer_offset)
        + "|" + std::to_string(sm.slice_start) + "|" + std::to_string(sm.slice_len)
        + "|" + std::to_string(sm.size);
}

struct Sha256Ctx {
    uint32_t h[8];
    uint64_t total = 0;
    uint8_t buf[64];
    size_t buf_len = 0;

    Sha256Ctx() {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t* block) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24)
                 | (static_cast<uint32_t>(block[i * 4 + 1]) << 16)
                 | (static_cast<uint32_t>(block[i * 4 + 2]) << 8)
                 | static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        total += len;
        size_t i = 0;
        if (buf_len > 0) {
            size_t take = std::min(64 - buf_len, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            i += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (i + 64 <= len) {
            compress(data + i);
            i += 64;
        }
        if (i < len) {
            std::memcpy(buf, data + i, len - i);
            buf_len = len - i;
        }
    }

    std::string final_hex() {
        uint64_t bits = total * 8ULL;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            while (buf_len < 64) buf[buf_len++] = 0;
            compress(buf);
            buf_len = 0;
        }
        while (buf_len < 56) buf[buf_len++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buf_len++] = static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu);
        }
        compress(buf);
        static const char* hex = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[i * 8 + j] = hex[(h[i] >> (28 - j * 4)) & 0xFu];
            }
        }
        return out;
    }
};

struct Q4CacheEntry {
    std::string key_id;
    int out_dim = 0;
    int in_dim = 0;
    int scale_stride = 0;
    int sum_stride = 0;
    std::vector<uint8_t> packed;
    std::vector<float> scales;
    std::vector<int32_t> sums;
};

}

void inverse_regular_hadamard_rows(float* data, int rows, int cols, int group_size) {
    if (group_size < 4 || cols % group_size != 0) {
        return;
    }
    parallel_rows(rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            float* row = data + static_cast<size_t>(r) * cols;
            for (int g = 0; g < cols; g += group_size) {
                hadamard4_group_inplace(row + g, group_size);
            }
        }
    });
}

void quantize_q4_group128_row(
    const float* w_row,
    int cols,
    int group_size,
    uint8_t* packed_row,
    float* scales_transposed,
    int32_t* sums_transposed,
    int row_idx,
    int scale_stride,
    int sum_stride) {
    const int num_groups = cols / group_size;
    const int pad_cols = ((cols + 7) / 8) * 8;
    const float eps = FLT_EPSILON;
    for (int g = 0; g < num_groups; ++g) {
        const float* src = w_row + g * group_size;
        float max_abs = 0.0f;
        for (int i = 0; i < group_size; ++i) {
            float a = std::fabs(src[i]);
            if (a > max_abs) max_abs = a;
        }
        float sc = max_abs / 7.5f;
        if (sc < eps) sc = eps;
        const float inv_sc = 1.0f / sc;
        if (scales_transposed) {
            scales_transposed[static_cast<size_t>(g) * scale_stride + row_idx] = sc;
        }
        int32_t gsum = 0;
        const int base = g * group_size;
        for (int i = 0; i < group_size; i += 2) {
            float v0 = std::nearbyintf(src[i] * inv_sc);
            float v1 = std::nearbyintf(src[i + 1] * inv_sc);
            int q0 = std::max(-8, std::min(7, static_cast<int>(v0)));
            int q1 = std::max(-8, std::min(7, static_cast<int>(v1)));
            gsum += q0 + q1;
            if (packed_row) {
                packed_row[(base + i) / 2] = static_cast<uint8_t>(((q1 + 8) << 4) | (q0 + 8));
            }
        }
        if (sums_transposed) {
            sums_transposed[static_cast<size_t>(g) * sum_stride + row_idx] = gsum;
        }
    }
    if (packed_row && pad_cols > cols) {
        for (int i = cols; i < pad_cols; i += 2) {
            packed_row[i / 2] = static_cast<uint8_t>((8 << 4) | 8);
        }
    }
}

std::string inspect_safetensors_fd(int fd, const std::string& display_name, int64_t known_size) {
    SafetensorsDoc doc;
    std::string err;
    if (!load_safetensors_doc(fd, display_name, known_size, doc, err)) {
        return "{\"ok\":false,\"error\":\"" + json_esc(err) + "\"}";
    }
    std::ostringstream oss;
    oss << "{\"ok\":true"
        << ",\"role\":\"" << json_esc(doc.role) << "\""
        << ",\"prefix\":\"" << json_esc(doc.prefix) << "\""
        << ",\"embed_prefix\":\"" << json_esc(doc.embed_prefix) << "\""
        << ",\"vae_prefix\":\"" << json_esc(doc.vae_prefix) << "\""
        << ",\"qkv_layout\":\"" << json_esc(doc.qkv_layout) << "\""
        << ",\"quant_format\":\"" << json_esc(doc.quant_format) << "\""
        << ",\"convrot\":" << (doc.convrot ? "true" : "false")
        << ",\"convrot_groupsize\":" << doc.convrot_gs
        << ",\"unmarked_convrot_risk\":" << (doc.unmarked_convrot_risk ? "true" : "false")
        << ",\"is_aio\":" << (doc.is_aio ? "true" : "false")
        << ",\"layer_count\":" << doc.layer_count
        << ",\"tensor_count\":" << doc.tensor_count
        << ",\"file_bytes\":" << doc.file_size
        << "}";
    return oss.str();
}

bool compile_pte_from_fd(
    int src_fd,
    const std::string& at2t_gz_path,
    const std::string& out_pte_path,
    int layer_base,
    const std::string& prefix_override,
    bool has_convrot_override,
    bool force_convrot,
    int convrot_gs_override,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err) {
    std::vector<LoraSpec> empty_loras;
    return compile_pte_with_loras_fd(
        src_fd, at2t_gz_path, out_pte_path, layer_base, prefix_override,
        has_convrot_override, force_convrot, convrot_gs_override, empty_loras, cb, cancel, err);
}

namespace {

struct LoraModuleRef {
    std::string down_key;
    std::string up_key;
    std::string alpha_key;
};

struct LoadedLora {
    int fd = -1;
    float strength = 1.0f;
    SafetensorsDoc doc;
    std::unordered_map<std::string, LoraModuleRef> modules;
};

std::string normalize_lora_target(const std::string& raw_key, std::string& kind_out) {
    kind_out.clear();
    std::string k = raw_key;
    if (ends_with(k, ".lora_down.weight")) {
        kind_out = "down";
        k = k.substr(0, k.size() - 17);
    } else if (ends_with(k, ".lora_up.weight")) {
        kind_out = "up";
        k = k.substr(0, k.size() - 15);
    } else if (ends_with(k, ".lora_A.weight")) {
        kind_out = "down";
        k = k.substr(0, k.size() - 14);
    } else if (ends_with(k, ".lora_B.weight")) {
        kind_out = "up";
        k = k.substr(0, k.size() - 14);
    } else if (ends_with(k, ".alpha")) {
        kind_out = "alpha";
        k = k.substr(0, k.size() - 6);
    } else {
        return "";
    }
    if (starts_with(k, "model.diffusion_model.")) k = k.substr(22);
    else if (starts_with(k, "diffusion_model.")) k = k.substr(16);
    else if (starts_with(k, "lora_unet_")) {
        std::string rest = k.substr(10);
        if (starts_with(rest, "layers_")) {
            size_t p = 7;
            size_t u = rest.find('_', p);
            if (u != std::string::npos) {
                std::string lidx = rest.substr(p, u - p);
                std::string tail = rest.substr(u + 1);
                if (starts_with(tail, "proj_")) {
                    return "layers." + lidx + ".proj." + tail.substr(5);
                }
            }
        }
        return "";
    }
    if (starts_with(k, "layers.")) {
        return k;
    }
    return "";
}

bool load_lora_list(const std::vector<LoraSpec>& specs, std::vector<LoadedLora>& out, std::string& err) {
    out.clear();
    out.reserve(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        if (specs[i].fd < 0 || std::fabs(specs[i].strength) < 1e-6f) {
            continue;
        }
        LoadedLora ll;
        ll.fd = specs[i].fd;
        ll.strength = specs[i].strength;
        if (!load_safetensors_doc(specs[i].fd, "lora_" + std::to_string(i) + ".safetensors", -1, ll.doc, err)) {
            return false;
        }
        for (const auto& kv : ll.doc.tensors) {
            std::string kind;
            std::string target = normalize_lora_target(kv.first, kind);
            if (target.empty()) continue;
            auto& ref = ll.modules[target];
            if (kind == "down") ref.down_key = kv.first;
            else if (kind == "up") ref.up_key = kv.first;
            else if (kind == "alpha") ref.alpha_key = kv.first;
        }
        out.push_back(std::move(ll));
    }
    return true;
}

std::string canonical_dit_target(const SlotMeta& sm, int layer_base, int& qkv_slice_start, int& qkv_slice_len) {
    qkv_slice_start = 0;
    qkv_slice_len = 0;
    if (sm.layer_offset < 0) return "";
    int li = layer_base + sm.layer_offset;
    std::string k = replace_layer_token(sm.src_key, li);
    if (ends_with(k, ".weight")) k = k.substr(0, k.size() - 7);
    if (ends_with(k, ".proj.q")) { qkv_slice_start = 0; qkv_slice_len = sm.out_dim; }
    else if (ends_with(k, ".proj.k")) { qkv_slice_start = sm.out_dim; qkv_slice_len = sm.out_dim; }
    else if (ends_with(k, ".proj.v")) { qkv_slice_start = sm.out_dim * 2; qkv_slice_len = sm.out_dim; }
    return k;
}

bool slot_has_any_lora(const std::vector<LoadedLora>& loras, const SlotMeta& sm, int layer_base) {
    if (loras.empty()) return false;
    int qs = 0, ql = 0;
    std::string target = canonical_dit_target(sm, layer_base, qs, ql);
    if (target.empty()) return false;
    std::string fused_target;
    if (ql > 0) {
        fused_target = target.substr(0, target.size() - 1) + "qkv";
    }
    for (const auto& ll : loras) {
        auto it = ll.modules.find(target);
        if (it != ll.modules.end() && !it->second.down_key.empty() && !it->second.up_key.empty()) return true;
        if (!fused_target.empty()) {
            auto fit = ll.modules.find(fused_target);
            if (fit != ll.modules.end() && !fit->second.down_key.empty() && !fit->second.up_key.empty()) return true;
        }
    }
    return false;
}

bool apply_loras_to_weight(
    const std::vector<LoadedLora>& loras,
    const SlotMeta& sm,
    int layer_base,
    int out_d,
    int in_d,
    std::vector<float>& w,
    std::string& err) {
    if (loras.empty()) return true;
    int qs = 0, ql = 0;
    std::string target = canonical_dit_target(sm, layer_base, qs, ql);
    if (target.empty()) return true;
    std::string fused_target;
    if (ql > 0) {
        fused_target = target.substr(0, target.size() - 1) + "qkv";
    }
    for (const auto& ll : loras) {
        const LoraModuleRef* ref = nullptr;
        int row_off = 0;
        int row_cnt = 0;
        auto it = ll.modules.find(target);
        if (it != ll.modules.end() && !it->second.down_key.empty() && !it->second.up_key.empty()) {
            ref = &it->second;
        } else if (!fused_target.empty()) {
            auto fit = ll.modules.find(fused_target);
            if (fit != ll.modules.end() && !fit->second.down_key.empty() && !fit->second.up_key.empty()) {
                ref = &fit->second;
                row_off = qs;
                row_cnt = out_d;
            }
        }
        if (ref == nullptr) continue;
        std::vector<float> down_w;
        std::vector<int64_t> down_sh;
        if (!read_tensor_f32_slice(ll.fd, ll.doc, ref->down_key, 0, 0, down_w, down_sh, err)) {
            return false;
        }
        std::vector<float> up_w;
        std::vector<int64_t> up_sh;
        if (!read_tensor_f32_slice(ll.fd, ll.doc, ref->up_key, row_off, row_cnt, up_w, up_sh, err)) {
            return false;
        }
        if (down_sh.size() != 2 || up_sh.size() != 2) {
            err = "LoRA 权重必须为 2D：" + target;
            return false;
        }
        int rank = static_cast<int>(down_sh[0]);
        int l_in = static_cast<int>(down_sh[1]);
        int l_out = static_cast<int>(up_sh[0]);
        int l_r2 = static_cast<int>(up_sh[1]);
        if (rank <= 0 || rank != l_r2 || l_in != in_d || l_out != out_d) {
            err = "LoRA 维度与底座不匹配：" + target;
            return false;
        }
        float alpha = static_cast<float>(rank);
        if (!ref->alpha_key.empty()) {
            std::vector<float> av;
            std::vector<int64_t> ash;
            if (read_tensor_f32_slice(ll.fd, ll.doc, ref->alpha_key, 0, 0, av, ash, err) && !av.empty()) {
                alpha = av[0];
            }
        }
        const float scale = ll.strength * (alpha / static_cast<float>(rank));
        if (rank == 1) {
            const float* drow = down_w.data();
            parallel_rows(out_d, [&](int r0, int r1) {
                for (int o = r0; o < r1; ++o) {
                    float* wrow = w.data() + static_cast<size_t>(o) * in_d;
                    const float uk = up_w[static_cast<size_t>(o)] * scale;
                    int i = 0;
#if defined(__aarch64__)
                    const float32x4_t vuk = vdupq_n_f32(uk);
                    for (; i + 8 <= in_d; i += 8) {
                        vst1q_f32(wrow + i, vmlaq_f32(vld1q_f32(wrow + i), vld1q_f32(drow + i), vuk));
                        vst1q_f32(wrow + i + 4, vmlaq_f32(vld1q_f32(wrow + i + 4), vld1q_f32(drow + i + 4), vuk));
                    }
#endif
                    for (; i < in_d; ++i) {
                        wrow[i] += uk * drow[i];
                    }
                }
            });
        } else {
            parallel_rows(out_d, [&](int r0, int r1) {
                for (int o = r0; o < r1; ++o) {
                    float* wrow = w.data() + static_cast<size_t>(o) * in_d;
                    const float* urow = up_w.data() + static_cast<size_t>(o) * rank;
                    for (int k = 0; k < rank; ++k) {
                        float uk = urow[k] * scale;
                        const float* drow = down_w.data() + static_cast<size_t>(k) * in_d;
                        int i = 0;
#if defined(__aarch64__)
                        const float32x4_t vuk = vdupq_n_f32(uk);
                        for (; i + 8 <= in_d; i += 8) {
                            vst1q_f32(wrow + i, vmlaq_f32(vld1q_f32(wrow + i), vld1q_f32(drow + i), vuk));
                            vst1q_f32(wrow + i + 4, vmlaq_f32(vld1q_f32(wrow + i + 4), vld1q_f32(drow + i + 4), vuk));
                        }
#endif
                        for (; i < in_d; ++i) {
                            wrow[i] += uk * drow[i];
                        }
                    }
                }
            });
        }
    }
    return true;
}

}

bool compile_pte_with_loras_fd(
    int src_fd,
    const std::string& at2t_gz_path,
    const std::string& out_pte_path,
    int layer_base,
    const std::string& prefix_override,
    bool has_convrot_override,
    bool force_convrot,
    int convrot_gs_override,
    const std::vector<LoraSpec>& loras,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err) {
    std::fesetround(FE_TONEAREST);
    SafetensorsDoc doc;
    if (!load_safetensors_doc(src_fd, out_pte_path, -1, doc, err)) {
        return false;
    }
    std::vector<LoadedLora> loaded_loras;
    if (!loras.empty() && !load_lora_list(loras, loaded_loras, err)) {
        return false;
    }
    TemplateBundle tpl;
    if (!load_template(at2t_gz_path, tpl, err)) {
        return false;
    }
    std::string pfx = prefix_override.empty() ? (tpl.model_kind == "qwen35_te" ? doc.embed_prefix : (tpl.model_kind == "flux2_vae" ? doc.vae_prefix : doc.prefix)) : prefix_override;

    std::string tmp_path = out_pte_path + ".part";
    int out_fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (out_fd < 0) {
        err = "无法创建输出文件：" + tmp_path;
        return false;
    }
    auto fail = [&](const std::string& msg) {
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
        err = msg;
        return false;
    };

    if (::ftruncate(out_fd, static_cast<off_t>(tpl.total_pte_size)) != 0) {
        return fail("无法分配输出文件空间（可能存储空间不足）");
    }
    for (const auto& sp : tpl.spans) {
        if (cancel && cancel->load()) {
            return fail("已取消编译");
        }
        if (!sp.data.empty() && !pwrite_exact(out_fd, sp.data.data(), sp.data.size(), sp.offset, err)) {
            return fail(err);
        }
    }

    std::unordered_map<std::string, std::shared_ptr<Q4CacheEntry>> q4_cache;
    std::unordered_map<std::string, int> q4_uses;
    for (const auto& sm : tpl.slots) {
        if (sm.transform == "q4_packed" || sm.transform == "q4_scales" || sm.transform == "q4_sums") {
            int ss = 0, sl = 0;
            std::string rk = resolve_key(doc, pfx, sm, layer_base, ss, sl);
            std::string cid = rk + "|" + std::to_string(ss) + "|" + std::to_string(sl);
            q4_uses[cid]++;
        }
    }

    const int64_t total_slots = static_cast<int64_t>(tpl.slots.size());
    for (int64_t i = 0; i < total_slots; ++i) {
        if (cancel && cancel->load()) {
            return fail("已取消编译");
        }
        const SlotMeta& sm = tpl.slots[static_cast<size_t>(i)];
        if (sm.offset + sm.size > tpl.total_pte_size) {
            return fail("模板槽位越界：" + sm.src_key);
        }
        int ss = 0, sl = 0;
        std::string rk = resolve_key(doc, pfx, sm, layer_base, ss, sl);

        if (sm.transform == "q4_packed" || sm.transform == "q4_scales" || sm.transform == "q4_sums") {
            std::string cid = rk + "|" + std::to_string(ss) + "|" + std::to_string(sl);
            auto cit = q4_cache.find(cid);
            std::shared_ptr<Q4CacheEntry> entry;
            if (cit == q4_cache.end()) {
                std::vector<float> w;
                std::vector<int64_t> wshape;
                if (!load_dequant_weight(src_fd, doc, rk, ss, sl, has_convrot_override, force_convrot, convrot_gs_override, w, wshape, err)) {
                    return fail(err);
                }
                if (wshape.size() != 2) {
                    return fail("量化槽位要求 2D 权重：" + rk);
                }
                int out_d = static_cast<int>(wshape[0]);
                int in_d = static_cast<int>(wshape[1]);
                if (in_d % 128 != 0) {
                    return fail("权重输入维度不是 128 的倍数：" + rk);
                }
                if (!loaded_loras.empty()) {
                    if (!apply_loras_to_weight(loaded_loras, sm, layer_base, out_d, in_d, w, err)) {
                        return fail(err);
                    }
                }
                int num_groups = in_d / 128;
                int pad_in_half = (((in_d + 7) / 8) * 8) / 2;
                int scale_stride = ((out_d + 3) / 4) * 4;
                int sum_stride = ((out_d + 7) / 8) * 8;
                entry = std::make_shared<Q4CacheEntry>();
                entry->key_id = cid;
                entry->out_dim = out_d;
                entry->in_dim = in_d;
                entry->scale_stride = scale_stride;
                entry->sum_stride = sum_stride;
                entry->packed.assign(static_cast<size_t>(out_d) * pad_in_half, 0);
                entry->scales.assign(static_cast<size_t>(num_groups) * scale_stride, 0.0f);
                entry->sums.assign(static_cast<size_t>(num_groups) * sum_stride, 0);
                parallel_rows(out_d, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        quantize_q4_group128_row(
                            w.data() + static_cast<size_t>(r) * in_d,
                            in_d,
                            128,
                            entry->packed.data() + static_cast<size_t>(r) * pad_in_half,
                            entry->scales.data(),
                            entry->sums.data(),
                            r,
                            scale_stride,
                            sum_stride);
                    }
                });
                q4_cache.emplace(cid, entry);
            } else {
                entry = cit->second;
            }
            if (sm.transform == "q4_packed") {
                if (entry->packed.size() != sm.size) {
                    return fail("q4_packed 字节数不匹配：" + rk + " got=" + std::to_string(entry->packed.size()) + " exp=" + std::to_string(sm.size));
                }
                if (!pwrite_exact(out_fd, entry->packed.data(), entry->packed.size(), sm.offset, err)) {
                    return fail(err);
                }
            } else if (sm.transform == "q4_scales") {
                size_t bytes = entry->scales.size() * sizeof(float);
                if (bytes != sm.size) {
                    return fail("q4_scales 字节数不匹配：" + rk + " got=" + std::to_string(bytes) + " exp=" + std::to_string(sm.size));
                }
                if (!pwrite_exact(out_fd, entry->scales.data(), bytes, sm.offset, err)) {
                    return fail(err);
                }
            } else {
                size_t bytes = entry->sums.size() * sizeof(int32_t);
                if (bytes != sm.size) {
                    return fail("q4_sums 字节数不匹配：" + rk + " got=" + std::to_string(bytes) + " exp=" + std::to_string(sm.size));
                }
                if (!pwrite_exact(out_fd, entry->sums.data(), bytes, sm.offset, err)) {
                    return fail(err);
                }
            }
            if (--q4_uses[cid] <= 0) {
                q4_cache.erase(cid);
            }
        } else {
            std::vector<float> t;
            std::vector<int64_t> tshape;
            if (!load_dequant_weight(src_fd, doc, rk, ss, sl, has_convrot_override, force_convrot, convrot_gs_override, t, tshape, err)) {
                return fail(err);
            }
            if (sm.transform == "neg_exp_f32") {
                for (float& v : t) {
                    v = -std::exp(v);
                }
                if (t.size() * 4 != sm.size) {
                    return fail("neg_exp_f32 大小不匹配：" + rk);
                }
                if (!pwrite_exact(out_fd, t.data(), t.size() * 4, sm.offset, err)) {
                    return fail(err);
                }
            } else if (sm.transform == "conv1d_to_2d_f32" || sm.transform == "f32_raw") {
                if (t.size() * 4 != sm.size) {
                    return fail("f32_raw 大小不匹配：" + rk + " got=" + std::to_string(t.size() * 4) + " exp=" + std::to_string(sm.size));
                }
                if (!pwrite_exact(out_fd, t.data(), t.size() * 4, sm.offset, err)) {
                    return fail(err);
                }
            } else if (sm.transform == "f32_pad4") {
                size_t exp_elems = static_cast<size_t>(sm.size / 4);
                if (t.size() > exp_elems) {
                    return fail("f32_pad4 溢出：" + rk);
                }
                t.resize(exp_elems, 0.0f);
                if (!pwrite_exact(out_fd, t.data(), sm.size, sm.offset, err)) {
                    return fail(err);
                }
            } else if (sm.transform == "f16_raw" || sm.transform == "f16_pad4" || sm.transform == "conv1d_to_2d_f16") {
                size_t exp_elems = static_cast<size_t>(sm.size / 2);
                if (sm.transform == "f16_raw" && t.size() != exp_elems) {
                    return fail("f16_raw 大小不匹配：" + rk + " got=" + std::to_string(t.size() * 2) + " exp=" + std::to_string(sm.size));
                }
                if (t.size() > exp_elems) {
                    return fail("f16 溢出：" + rk);
                }
                std::vector<uint16_t> h(exp_elems, 0);
                for (size_t k = 0; k < t.size(); ++k) {
                    float v = std::isfinite(t[k]) ? std::max(-65504.0f, std::min(65504.0f, t[k])) : t[k];
                    h[k] = fp32_to_fp16(v);
                }
                if (!pwrite_exact(out_fd, h.data(), sm.size, sm.offset, err)) {
                    return fail(err);
                }
            } else if (sm.transform == "f32_plus1_raw") {
                for (float& v : t) v += 1.0f;
                if (t.size() * 4 != sm.size) {
                    return fail("f32_plus1_raw 大小不匹配：" + rk);
                }
                if (!pwrite_exact(out_fd, t.data(), t.size() * 4, sm.offset, err)) {
                    return fail(err);
                }
            } else if (sm.transform == "f16_plus1_raw") {
                size_t exp_elems = static_cast<size_t>(sm.size / 2);
                if (t.size() != exp_elems) {
                    return fail("f16_plus1_raw 大小不匹配：" + rk);
                }
                std::vector<uint16_t> h(exp_elems, 0);
                for (size_t k = 0; k < t.size(); ++k) {
                    float v = t[k] + 1.0f;
                    v = std::isfinite(v) ? std::max(-65504.0f, std::min(65504.0f, v)) : v;
                    h[k] = fp32_to_fp16(v);
                }
                if (!pwrite_exact(out_fd, h.data(), sm.size, sm.offset, err)) {
                    return fail(err);
                }
            } else if (sm.transform == "f32_scale_inv_raw") {
                if (t.size() * 4 != sm.size) {
                    return fail("f32_scale_inv_raw 大小不匹配：" + rk);
                }
                if (!pwrite_exact(out_fd, t.data(), t.size() * 4, sm.offset, err)) {
                    return fail(err);
                }
            } else if (sm.transform == "q4_scales_f16" || sm.transform == "f32_transpose") {
                return fail("暂未实现的槽位变换：" + sm.transform);
            } else {
                return fail("未知槽位变换：" + sm.transform);
            }
        }
        if (cb) {
            cb(i + 1, total_slots, sm.src_key);
        }
    }

    ::fsync(out_fd);
    ::close(out_fd);
    ::unlink(out_pte_path.c_str());
    if (::rename(tmp_path.c_str(), out_pte_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "重命名输出文件失败：" + out_pte_path;
        return false;
    }
    return true;
}

bool compile_embed_bin_fd(
    int src_fd,
    const std::string& out_bin_path,
    const std::string& embed_prefix_override,
    bool has_convrot_override,
    bool force_convrot,
    int convrot_gs_override,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err) {
    SafetensorsDoc doc;
    if (!load_safetensors_doc(src_fd, out_bin_path, -1, doc, err)) {
        return false;
    }
    std::string epfx = embed_prefix_override.empty() ? doc.embed_prefix : embed_prefix_override;
    std::string base_key = epfx + "embed_tokens";
    std::string wkey = base_key + ".weight";
    std::string skey = base_key + ".weight_scale";
    if (!doc.tensors.count(wkey) && doc.tensors.count(base_key + "._weight_qdata")) {
        wkey = base_key + "._weight_qdata";
        skey = base_key + "._weight_scale";
    }
    if (!doc.tensors.count(wkey)) {
        base_key = "model.language_model.embed_tokens";
        wkey = base_key + ".weight";
        skey = base_key + ".weight_scale";
        if (!doc.tensors.count(wkey) && doc.tensors.count(base_key + "._weight_qdata")) {
            wkey = base_key + "._weight_qdata";
            skey = base_key + "._weight_scale";
        }
    }
    auto wit = doc.tensors.find(wkey);
    if (wit == doc.tensors.end() || wit->second.shape.size() != 2) {
        err = "找不到有效的 Qwen3.5 embed_tokens 权重";
        return false;
    }
    int vocab_size = static_cast<int>(wit->second.shape[0]);
    int dim = static_cast<int>(wit->second.shape[1]);
    bool use_cr = false;
    int gs = 0;
    get_layer_convrot(src_fd, doc, base_key, has_convrot_override, force_convrot, convrot_gs_override, use_cr, gs);
    if (!use_cr) {
        gs = 0;
    }

    std::string tmp_path = out_bin_path + ".part";
    int out_fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (out_fd < 0) {
        err = "无法创建词表嵌入文件：" + tmp_path;
        return false;
    }
    auto fail = [&](const std::string& msg) {
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
        err = msg;
        return false;
    };

    uint8_t hdr[16];
    write_u32_le(hdr, 0x454D4231u);
    write_u32_le(hdr + 4, static_cast<uint32_t>(vocab_size));
    write_u32_le(hdr + 8, static_cast<uint32_t>(dim));
    write_u32_le(hdr + 12, static_cast<uint32_t>(wit->second.dtype == "I8" && doc.tensors.count(skey) ? gs : 0));
    if (!pwrite_exact(out_fd, hdr, 16, 0, err)) {
        return fail(err);
    }

    uint64_t scales_off = 16ULL;
    uint64_t weights_off = scales_off + static_cast<uint64_t>(vocab_size) * 4ULL;
    if (wit->second.dtype == "I8" && doc.tensors.count(skey)) {
        std::vector<float> sc;
        std::vector<int64_t> sshape;
        if (!read_tensor_f32_slice(src_fd, doc, skey, 0, 0, sc, sshape, err)) {
            return fail(err);
        }
        if (sc.size() == 1) {
            sc.assign(static_cast<size_t>(vocab_size), sc[0]);
        }
        if (static_cast<int>(sc.size()) != vocab_size) {
            return fail("embed_tokens 缩放长度与词表不匹配");
        }
        if (!pwrite_exact(out_fd, sc.data(), sc.size() * 4, scales_off, err)) {
            return fail(err);
        }
        const int chunk_rows = 4096;
        std::vector<uint8_t> buf(static_cast<size_t>(chunk_rows) * dim);
        for (int r = 0; r < vocab_size; r += chunk_rows) {
            if (cancel && cancel->load()) {
                return fail("已取消编译");
            }
            int cnt = std::min(chunk_rows, vocab_size - r);
            size_t bytes = static_cast<size_t>(cnt) * dim;
            if (!pread_exact(src_fd, buf.data(), bytes, doc.data_base + wit->second.start + static_cast<uint64_t>(r) * dim, err)) {
                return fail(err);
            }
            if (!pwrite_exact(out_fd, buf.data(), bytes, weights_off + static_cast<uint64_t>(r) * dim, err)) {
                return fail(err);
            }
            if (cb) {
                cb(r + cnt, vocab_size, "qwen35_embed");
            }
        }
    } else {
        const int chunk_rows = 2048;
        std::vector<float> sc_all(static_cast<size_t>(vocab_size), 1.0f);
        std::vector<int8_t> wi8(static_cast<size_t>(chunk_rows) * dim);
        for (int r = 0; r < vocab_size; r += chunk_rows) {
            if (cancel && cancel->load()) {
                return fail("已取消编译");
            }
            int cnt = std::min(chunk_rows, vocab_size - r);
            std::vector<float> chunk_f;
            std::vector<int64_t> cshape;
            if (!load_dequant_weight(src_fd, doc, base_key + ".weight", r, cnt, has_convrot_override, force_convrot, convrot_gs_override, chunk_f, cshape, err)) {
                return fail(err);
            }
            for (int i = 0; i < cnt; ++i) {
                const float* row = chunk_f.data() + static_cast<size_t>(i) * dim;
                float mabs = 0.0f;
                for (int c = 0; c < dim; ++c) {
                    float a = std::fabs(row[c]);
                    if (a > mabs) mabs = a;
                }
                float sc = mabs / 127.0f;
                if (sc < 1e-8f) sc = 1e-8f;
                sc_all[static_cast<size_t>(r + i)] = sc;
                float inv = 1.0f / sc;
                int8_t* dst = wi8.data() + static_cast<size_t>(i) * dim;
                for (int c = 0; c < dim; ++c) {
                    int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyintf(row[c] * inv))));
                    dst[c] = static_cast<int8_t>(q);
                }
            }
            if (!pwrite_exact(out_fd, wi8.data(), static_cast<size_t>(cnt) * dim, weights_off + static_cast<uint64_t>(r) * dim, err)) {
                return fail(err);
            }
            if (cb) {
                cb(r + cnt, vocab_size, "qwen35_embed");
            }
        }
        if (!pwrite_exact(out_fd, sc_all.data(), sc_all.size() * 4, scales_off, err)) {
            return fail(err);
        }
    }

    ::fsync(out_fd);
    ::close(out_fd);
    ::unlink(out_bin_path.c_str());
    if (::rename(tmp_path.c_str(), out_bin_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "无法完成词表嵌入写入";
        return false;
    }
    return true;
}

bool compile_vae_bn_fd(
    int src_fd,
    const std::string& out_bin_path,
    const std::string& vae_prefix_override,
    std::string& err) {
    SafetensorsDoc doc;
    if (!load_safetensors_doc(src_fd, out_bin_path, -1, doc, err)) {
        return false;
    }
    std::string vpfx = vae_prefix_override.empty() ? doc.vae_prefix : vae_prefix_override;
    std::string mkey = vpfx + "bn.running_mean";
    std::string vkey = vpfx + "bn.running_var";
    if (!doc.tensors.count(mkey)) {
        mkey = "bn.running_mean";
        vkey = "bn.running_var";
    }
    std::vector<float> mean;
    std::vector<float> var;
    std::vector<int64_t> ms, vs;
    if (!read_tensor_f32_slice(src_fd, doc, mkey, 0, 0, mean, ms, err)) {
        return false;
    }
    if (!read_tensor_f32_slice(src_fd, doc, vkey, 0, 0, var, vs, err)) {
        return false;
    }
    if (mean.size() != 128 || var.size() != 128) {
        err = "VAE bn.running_mean/var 维度异常";
        return false;
    }
    std::string tmp_path = out_bin_path + ".part";
    int out_fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (out_fd < 0) {
        err = "无法创建 vae_bn.bin";
        return false;
    }
    bool ok = pwrite_exact(out_fd, mean.data(), 512, 0, err) && pwrite_exact(out_fd, var.data(), 512, 512, err);
    ::fsync(out_fd);
    ::close(out_fd);
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    ::unlink(out_bin_path.c_str());
    if (::rename(tmp_path.c_str(), out_bin_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "无法保存 vae_bn.bin";
        return false;
    }
    return true;
}

bool compile_dit_lora_from_pte(
    const std::string& base_pte_path,
    const std::string& at2t_gz_path,
    const std::string& out_pte_path,
    int layer_base,
    const std::vector<LoraSpec>& loras,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err) {
    std::fesetround(FE_TONEAREST);
    TemplateBundle tpl;
    if (!load_template(at2t_gz_path, tpl, err)) {
        return false;
    }
    std::vector<LoadedLora> loaded_loras;
    if (!load_lora_list(loras, loaded_loras, err)) {
        return false;
    }
    int in_fd = ::open(base_pte_path.c_str(), O_RDONLY);
    if (in_fd < 0) {
        err = "无法打开底座分片：" + base_pte_path;
        return false;
    }
    std::string tmp_path = out_pte_path + ".part";
    int out_fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (out_fd < 0) {
        ::close(in_fd);
        err = "无法创建 LoRA 分片：" + tmp_path;
        return false;
    }
    auto fail = [&](const std::string& msg) {
        ::close(in_fd);
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
        err = msg;
        return false;
    };
    if (::ftruncate(out_fd, static_cast<off_t>(tpl.total_pte_size)) != 0) {
        return fail("存储空间不足，无法生成 LoRA 分片");
    }
    for (const auto& sp : tpl.spans) {
        if (cancel && cancel->load()) return fail("已取消 LoRA 编译");
        if (!sp.data.empty() && !pwrite_exact(out_fd, sp.data.data(), sp.data.size(), sp.offset, err)) {
            return fail(err);
        }
    }

    auto slot_group_key = [](const SlotMeta& sm) {
        return sm.src_key + "|" + std::to_string(sm.layer_offset) + "|" + std::to_string(sm.slice_start) + "|" + std::to_string(sm.slice_len);
    };
    std::unordered_map<std::string, const SlotMeta*> packed_slots;
    std::unordered_map<std::string, const SlotMeta*> scale_slots;
    for (const auto& sm : tpl.slots) {
        if (sm.transform == "q4_packed") packed_slots[slot_group_key(sm)] = &sm;
        else if (sm.transform == "q4_scales") scale_slots[slot_group_key(sm)] = &sm;
    }

    std::unordered_map<std::string, std::shared_ptr<Q4CacheEntry>> q4_cache;
    std::unordered_map<std::string, int> q4_uses;
    for (const auto& sm : tpl.slots) {
        if (sm.transform == "q4_packed" || sm.transform == "q4_scales" || sm.transform == "q4_sums") {
            q4_uses[slot_group_key(sm)]++;
        }
    }

    std::vector<uint8_t> copy_buf(1024 * 1024);
    const int64_t total = static_cast<int64_t>(tpl.slots.size());
    for (int64_t i = 0; i < total; ++i) {
        if (cancel && cancel->load()) return fail("已取消 LoRA 编译");
        const SlotMeta& sm = tpl.slots[static_cast<size_t>(i)];
        bool is_q4 = (sm.transform == "q4_packed" || sm.transform == "q4_scales" || sm.transform == "q4_sums");
        if (!is_q4 || !slot_has_any_lora(loaded_loras, sm, layer_base)) {
            uint64_t rem = sm.size;
            uint64_t off = sm.offset;
            while (rem > 0) {
                size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
                if (!pread_exact(in_fd, copy_buf.data(), chunk, off, err)) return fail(err);
                if (!pwrite_exact(out_fd, copy_buf.data(), chunk, off, err)) return fail(err);
                rem -= chunk;
                off += chunk;
            }
            if (is_q4) {
                q4_uses[slot_group_key(sm)]--;
            }
            if (cb) cb(i + 1, total, sm.src_key);
            continue;
        }
        std::string gkey = slot_group_key(sm);
        auto cit = q4_cache.find(gkey);
        std::shared_ptr<Q4CacheEntry> entry;
        if (cit == q4_cache.end()) {
            const SlotMeta* ps = packed_slots[gkey];
            const SlotMeta* ss = scale_slots[gkey];
            if (!ps || !ss) return fail("底座分片缺少量化槽位：" + sm.src_key);
            int out_d = ps->out_dim;
            int in_d = ps->in_dim;
            int num_groups = in_d / 128;
            int pad_in_half = (((in_d + 7) / 8) * 8) / 2;
            int scale_stride = ((out_d + 3) / 4) * 4;
            int sum_stride = ((out_d + 7) / 8) * 8;
            std::vector<uint8_t> old_packed(static_cast<size_t>(ps->size));
            std::vector<float> old_scales(static_cast<size_t>(ss->size / 4));
            if (!pread_exact(in_fd, old_packed.data(), old_packed.size(), ps->offset, err)) return fail(err);
            if (!pread_exact(in_fd, old_scales.data(), ss->size, ss->offset, err)) return fail(err);
            std::vector<float> w(static_cast<size_t>(out_d) * in_d);
            parallel_rows(out_d, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* prow = old_packed.data() + static_cast<size_t>(r) * pad_in_half;
                    float* wrow = w.data() + static_cast<size_t>(r) * in_d;
                    for (int g = 0; g < num_groups; ++g) {
                        float sc = old_scales[static_cast<size_t>(g) * scale_stride + r];
                        int base = g * 128;
                        for (int k = 0; k < 128; k += 2) {
                            uint8_t byte_v = prow[(base + k) / 2];
                            int q0 = static_cast<int>(byte_v & 0x0F) - 8;
                            int q1 = static_cast<int>(byte_v >> 4) - 8;
                            wrow[base + k] = q0 * sc;
                            wrow[base + k + 1] = q1 * sc;
                        }
                    }
                }
            });
            if (!apply_loras_to_weight(loaded_loras, sm, layer_base, out_d, in_d, w, err)) return fail(err);
            entry = std::make_shared<Q4CacheEntry>();
            entry->key_id = gkey;
            entry->out_dim = out_d;
            entry->in_dim = in_d;
            entry->scale_stride = scale_stride;
            entry->sum_stride = sum_stride;
            entry->packed.assign(static_cast<size_t>(out_d) * pad_in_half, 0);
            entry->scales.assign(static_cast<size_t>(num_groups) * scale_stride, 0.0f);
            entry->sums.assign(static_cast<size_t>(num_groups) * sum_stride, 0);
            parallel_rows(out_d, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    quantize_q4_group128_row(
                        w.data() + static_cast<size_t>(r) * in_d,
                        in_d,
                        128,
                        entry->packed.data() + static_cast<size_t>(r) * pad_in_half,
                        entry->scales.data(),
                        entry->sums.data(),
                        r,
                        scale_stride,
                        sum_stride);
                }
            });
            q4_cache.emplace(gkey, entry);
        } else {
            entry = cit->second;
        }
        if (sm.transform == "q4_packed") {
            if (!pwrite_exact(out_fd, entry->packed.data(), entry->packed.size(), sm.offset, err)) return fail(err);
        } else if (sm.transform == "q4_scales") {
            if (!pwrite_exact(out_fd, entry->scales.data(), entry->scales.size() * 4, sm.offset, err)) return fail(err);
        } else {
            if (!pwrite_exact(out_fd, entry->sums.data(), entry->sums.size() * 4, sm.offset, err)) return fail(err);
        }
        if (--q4_uses[gkey] <= 0) {
            q4_cache.erase(gkey);
        }
        if (cb) cb(i + 1, total, sm.src_key);
    }
    ::fsync(out_fd);
    ::close(in_fd);
    ::close(out_fd);
    ::unlink(out_pte_path.c_str());
    if (::rename(tmp_path.c_str(), out_pte_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "无法完成 LoRA 分片重命名";
        return false;
    }
    return true;
}

bool compile_dit_lora_bypass_from_pte(
    const std::string& base_pte_path,
    const std::string& base_at2t_gz_path,
    const std::string& lora_at2t_gz_path,
    const std::string& out_pte_path,
    int layer_base,
    const std::vector<LoraSpec>& loras,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err) {
    TemplateBundle base_tpl;
    TemplateBundle lora_tpl;
    if (!load_template(base_at2t_gz_path, base_tpl, err) || !load_template(lora_at2t_gz_path, lora_tpl, err)) {
        return false;
    }
    std::vector<LoadedLora> loaded_loras;
    if (!load_lora_list(loras, loaded_loras, err)) {
        return false;
    }
    std::unordered_map<std::string, SlotMeta> base_map;
    for (const auto& s : base_tpl.slots) {
        base_map[slot_match_id(s)] = s;
    }
    int in_fd = ::open(base_pte_path.c_str(), O_RDONLY);
    if (in_fd < 0) {
        err = "无法打开底座分片：" + base_pte_path;
        return false;
    }
    std::string tmp_path = out_pte_path + ".part";
    int out_fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (out_fd < 0) {
        ::close(in_fd);
        err = "无法创建 LoRA 旁路分片：" + tmp_path;
        return false;
    }
    auto fail = [&](const std::string& msg) {
        ::close(in_fd);
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
        err = msg;
        return false;
    };
    if (::ftruncate(out_fd, static_cast<off_t>(lora_tpl.total_pte_size)) != 0) {
        return fail("存储空间不足，无法生成 LoRA 旁路分片");
    }
    for (const auto& sp : lora_tpl.spans) {
        if (cancel && cancel->load()) return fail("已取消 LoRA 旁路编译");
        if (!sp.data.empty() && !pwrite_exact(out_fd, sp.data.data(), sp.data.size(), sp.offset, err)) {
            return fail(err);
        }
    }

    std::vector<uint8_t> copy_buf(1024 * 1024);
    const int64_t total = static_cast<int64_t>(lora_tpl.slots.size());
    for (int64_t i = 0; i < total; ++i) {
        if (cancel && cancel->load()) return fail("已取消 LoRA 旁路编译");
        const SlotMeta& ds = lora_tpl.slots[static_cast<size_t>(i)];
        if (ds.transform == "lora_down_f16" || ds.transform == "lora_up_f16") {
            const bool is_down = (ds.transform == "lora_down_f16");
            int li = layer_base + ds.layer_offset;
            std::string k = replace_layer_token(ds.src_key, li);
            std::string suffix = is_down ? ".lora_down.weight" : ".lora_up.weight";
            std::string target = ends_with(k, suffix) ? k.substr(0, k.size() - suffix.size()) : k;
            std::string fused_target;
            int qkv_slice_start = ds.slice_start;
            int qkv_slice_len = ds.slice_len;
            if (ends_with(target, ".proj.q") || ends_with(target, ".proj.k") || ends_with(target, ".proj.v")) {
                fused_target = target.substr(0, target.size() - 1) + "qkv";
            }
            const int slot_rank = is_down ? ds.out_dim : ds.in_dim;
            const int other_dim = is_down ? ds.in_dim : ds.out_dim;
            const size_t expected_elems = static_cast<size_t>(slot_rank) * static_cast<size_t>(other_dim);
            if (expected_elems * 2 != ds.size) {
                return fail("LoRA 旁路槽位大小不匹配：" + ds.src_key);
            }
            std::vector<uint16_t> out_f16(expected_elems, 0);
            int r_off = 0;
            for (const auto& ll : loaded_loras) {
                const LoraModuleRef* ref = nullptr;
                int row_off = 0;
                int row_cnt = 0;
                auto it = ll.modules.find(target);
                if (it != ll.modules.end() && !it->second.down_key.empty() && !it->second.up_key.empty()) {
                    ref = &it->second;
                } else if (!fused_target.empty()) {
                    auto fit = ll.modules.find(fused_target);
                    if (fit != ll.modules.end() && !fit->second.down_key.empty() && !fit->second.up_key.empty()) {
                        ref = &fit->second;
                        if (!is_down && qkv_slice_len > 0) {
                            row_off = qkv_slice_start;
                            row_cnt = qkv_slice_len;
                        }
                    }
                }
                if (ref == nullptr) continue;
                std::vector<float> tw;
                std::vector<int64_t> tsh;
                const std::string& tkey = is_down ? ref->down_key : ref->up_key;
                if (!read_tensor_f32_slice(ll.fd, ll.doc, tkey, row_off, row_cnt, tw, tsh, err)) {
                    return fail(err);
                }
                if (tsh.size() != 2) {
                    return fail("LoRA 权重必须为 2D：" + target);
                }
                int r = is_down ? static_cast<int>(tsh[0]) : static_cast<int>(tsh[1]);
                int od = is_down ? static_cast<int>(tsh[1]) : static_cast<int>(tsh[0]);
                if (r <= 0 || od != other_dim) {
                    return fail("LoRA 维度与旁路槽位不匹配：" + target);
                }
                if (r_off + r > slot_rank) {
                    return fail("BYPASS_RANK_EXCEEDED");
                }
                if (is_down) {
                    for (int ri = 0; ri < r; ++ri) {
                        const float* src_row = tw.data() + static_cast<size_t>(ri) * other_dim;
                        uint16_t* dst_row = out_f16.data() + static_cast<size_t>(r_off + ri) * other_dim;
                        for (int j = 0; j < other_dim; ++j) {
                            dst_row[j] = fp32_to_fp16(src_row[j]);
                        }
                    }
                } else {
                    float alpha = static_cast<float>(r);
                    if (!ref->alpha_key.empty()) {
                        std::vector<float> av;
                        std::vector<int64_t> ash;
                        if (read_tensor_f32_slice(ll.fd, ll.doc, ref->alpha_key, 0, 0, av, ash, err) && !av.empty()) {
                            alpha = av[0];
                        }
                    }
                    const float scale = ll.strength * (alpha / static_cast<float>(r));
                    for (int o = 0; o < other_dim; ++o) {
                        const float* src_row = tw.data() + static_cast<size_t>(o) * r;
                        uint16_t* dst_row = out_f16.data() + static_cast<size_t>(o) * slot_rank + r_off;
                        for (int ri = 0; ri < r; ++ri) {
                            dst_row[ri] = fp32_to_fp16(src_row[ri] * scale);
                        }
                    }
                }
                r_off += r;
            }
            if (!pwrite_exact(out_fd, out_f16.data(), ds.size, ds.offset, err)) {
                return fail(err);
            }
            if (cb) cb(i + 1, total, ds.src_key);
            continue;
        }
        auto it = base_map.find(slot_match_id(ds));
        if (it == base_map.end()) {
            return fail("底座与 LoRA 旁路模板槽位不兼容：" + ds.src_key);
        }
        const SlotMeta& ss = it->second;
        uint64_t rem = ds.size;
        uint64_t soff = ss.offset;
        uint64_t doff = ds.offset;
        while (rem > 0) {
            size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
            if (!pread_exact(in_fd, copy_buf.data(), chunk, soff, err)) return fail(err);
            if (!pwrite_exact(out_fd, copy_buf.data(), chunk, doff, err)) return fail(err);
            rem -= chunk;
            soff += chunk;
            doff += chunk;
        }
        if (cb) cb(i + 1, total, ds.src_key);
    }
    ::fsync(out_fd);
    ::close(in_fd);
    ::close(out_fd);
    ::unlink(out_pte_path.c_str());
    if (::rename(tmp_path.c_str(), out_pte_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "无法完成 LoRA 旁路分片重命名";
        return false;
    }
    return true;
}

bool repack_quant(
    const std::string& src_pte_path,
    const std::string& src_at2t_gz,
    const std::string& dst_at2t_gz,
    const std::string& dst_pte_path,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err) {
    TemplateBundle src_tpl;
    TemplateBundle dst_tpl;
    if (!load_template(src_at2t_gz, src_tpl, err) || !load_template(dst_at2t_gz, dst_tpl, err)) {
        return false;
    }
    std::unordered_map<std::string, SlotMeta> src_map;
    std::unordered_map<std::string, SlotMeta> src_packed_map;
    auto base_id = [](const SlotMeta& s) {
        return s.src_key + "|" + std::to_string(s.layer_offset) + "|" + std::to_string(s.slice_start) + "|" + std::to_string(s.slice_len);
    };
    for (const auto& s : src_tpl.slots) {
        src_map[slot_match_id(s)] = s;
        if (s.transform == "q4_packed") {
            src_packed_map[base_id(s)] = s;
        }
    }
    int in_fd = ::open(src_pte_path.c_str(), O_RDONLY);
    if (in_fd < 0) {
        err = "无法打开源分片：" + src_pte_path;
        return false;
    }
    std::string tmp_path = dst_pte_path + ".part";
    int out_fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (out_fd < 0) {
        ::close(in_fd);
        err = "无法创建目标分片：" + tmp_path;
        return false;
    }
    auto fail = [&](const std::string& msg) {
        ::close(in_fd);
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
        err = msg;
        return false;
    };
    if (::ftruncate(out_fd, static_cast<off_t>(dst_tpl.total_pte_size)) != 0) {
        return fail("存储空间不足，无法转换内核分片");
    }
    for (const auto& sp : dst_tpl.spans) {
        if (cancel && cancel->load()) return fail("已取消内核转换");
        if (!sp.data.empty() && !pwrite_exact(out_fd, sp.data.data(), sp.data.size(), sp.offset, err)) {
            return fail(err);
        }
    }
    std::vector<uint8_t> buf(1024 * 1024);
    const int64_t total = static_cast<int64_t>(dst_tpl.slots.size());
    for (int64_t i = 0; i < total; ++i) {
        if (cancel && cancel->load()) return fail("已取消内核转换");
        const SlotMeta& ds = dst_tpl.slots[static_cast<size_t>(i)];
        auto it = src_map.find(slot_match_id(ds));
        if (it != src_map.end()) {
            const SlotMeta& ss = it->second;
            uint64_t rem = ds.size;
            uint64_t soff = ss.offset;
            uint64_t doff = ds.offset;
            while (rem > 0) {
                size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
                if (!pread_exact(in_fd, buf.data(), chunk, soff, err)) return fail(err);
                if (!pwrite_exact(out_fd, buf.data(), chunk, doff, err)) return fail(err);
                rem -= chunk;
                soff += chunk;
                doff += chunk;
            }
        } else if (ds.transform == "q4_sums") {
            auto pit = src_packed_map.find(base_id(ds));
            if (pit == src_packed_map.end()) {
                return fail("缺少用于派生 q4_sums 的 q4_packed 槽位：" + ds.src_key);
            }
            const SlotMeta& ps = pit->second;
            int out_d = ds.out_dim > 0 ? ds.out_dim : ps.out_dim;
            int in_d = ds.in_dim > 0 ? ds.in_dim : ps.in_dim;
            int num_groups = in_d / 128;
            int pad_in_half = (((in_d + 7) / 8) * 8) / 2;
            int sum_stride = ((out_d + 7) / 8) * 8;
            std::vector<uint8_t> packed(static_cast<size_t>(ps.size));
            if (!pread_exact(in_fd, packed.data(), packed.size(), ps.offset, err)) return fail(err);
            std::vector<int32_t> sums(static_cast<size_t>(num_groups) * sum_stride, 0);
            parallel_rows(out_d, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* prow = packed.data() + static_cast<size_t>(r) * pad_in_half;
                    for (int g = 0; g < num_groups; ++g) {
                        int32_t gsum = 0;
                        int base = g * 128;
                        for (int k = 0; k < 128; k += 2) {
                            uint8_t bv = prow[(base + k) / 2];
                            int q0 = static_cast<int>(bv & 0x0F) - 8;
                            int q1 = static_cast<int>(bv >> 4) - 8;
                            gsum += q0 + q1;
                        }
                        sums[static_cast<size_t>(g) * sum_stride + r] = gsum;
                    }
                }
            });
            size_t bytes = sums.size() * sizeof(int32_t);
            if (bytes != ds.size) {
                return fail("派生 q4_sums 大小不匹配：" + ds.src_key);
            }
            if (!pwrite_exact(out_fd, sums.data(), bytes, ds.offset, err)) return fail(err);
        } else {
            return fail("内核转换缺少兼容槽位：" + ds.src_key + " (" + ds.transform + ")");
        }
        if (cb) cb(i + 1, total, ds.src_key);
    }
    ::fsync(out_fd);
    ::close(in_fd);
    ::close(out_fd);
    ::unlink(dst_pte_path.c_str());
    if (::rename(tmp_path.c_str(), dst_pte_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "无法完成内核分片重命名";
        return false;
    }
    return true;
}

bool repack_dit_resolution(
    const std::string& src_pte_path,
    const std::string& src_at2t_gz,
    const std::string& dst_at2t_gz,
    const std::string& dst_pte_path,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err) {
    TemplateBundle src_tpl;
    TemplateBundle dst_tpl;
    if (!load_template(src_at2t_gz, src_tpl, err) || !load_template(dst_at2t_gz, dst_tpl, err)) {
        return false;
    }
    std::unordered_map<std::string, SlotMeta> src_map;
    for (const auto& s : src_tpl.slots) {
        src_map[slot_match_id(s)] = s;
    }
    int in_fd = ::open(src_pte_path.c_str(), O_RDONLY);
    if (in_fd < 0) {
        err = "无法打开源分片：" + src_pte_path;
        return false;
    }
    std::string tmp_path = dst_pte_path + ".part";
    int out_fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (out_fd < 0) {
        ::close(in_fd);
        err = "无法创建目标分片：" + tmp_path;
        return false;
    }
    auto fail = [&](const std::string& msg) {
        ::close(in_fd);
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
        err = msg;
        return false;
    };
    if (::ftruncate(out_fd, static_cast<off_t>(dst_tpl.total_pte_size)) != 0) {
        return fail("存储空间不足，无法重打包分辨率分片");
    }
    for (const auto& sp : dst_tpl.spans) {
        if (cancel && cancel->load()) {
            return fail("已取消分辨率适配");
        }
        if (!sp.data.empty() && !pwrite_exact(out_fd, sp.data.data(), sp.data.size(), sp.offset, err)) {
            return fail(err);
        }
    }
    std::vector<uint8_t> buf(1024 * 1024);
    const int64_t total = static_cast<int64_t>(dst_tpl.slots.size());
    for (int64_t i = 0; i < total; ++i) {
        if (cancel && cancel->load()) {
            return fail("已取消分辨率适配");
        }
        const SlotMeta& ds = dst_tpl.slots[static_cast<size_t>(i)];
        auto it = src_map.find(slot_match_id(ds));
        if (it == src_map.end()) {
            return fail("源与目标模板槽位不兼容：" + ds.src_key);
        }
        const SlotMeta& ss = it->second;
        uint64_t rem = ds.size;
        uint64_t soff = ss.offset;
        uint64_t doff = ds.offset;
        while (rem > 0) {
            size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
            if (!pread_exact(in_fd, buf.data(), chunk, soff, err)) {
                return fail(err);
            }
            if (!pwrite_exact(out_fd, buf.data(), chunk, doff, err)) {
                return fail(err);
            }
            rem -= chunk;
            soff += chunk;
            doff += chunk;
        }
        if (cb) {
            cb(i + 1, total, ds.src_key);
        }
    }
    ::fsync(out_fd);
    ::close(in_fd);
    ::close(out_fd);
    ::unlink(dst_pte_path.c_str());
    if (::rename(tmp_path.c_str(), dst_pte_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "无法完成分辨率分片重命名";
        return false;
    }
    return true;
}

std::string sha256_fd(int fd, ProgressFn cb, std::atomic<bool>* cancel, std::string& err) {
    struct stat st{};
    int64_t total = 0;
    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
        total = static_cast<int64_t>(st.st_size);
    }
    Sha256Ctx ctx;
    std::vector<uint8_t> buf(1024 * 1024);
    uint64_t off = 0;
    int64_t last_report = 0;
    while (true) {
        if (cancel && cancel->load()) {
            err = "已取消校验";
            return "";
        }
        ssize_t r = ::pread(fd, buf.data(), buf.size(), static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            err = "校验读取失败";
            return "";
        }
        if (r == 0) break;
        ctx.update(buf.data(), static_cast<size_t>(r));
        off += static_cast<uint64_t>(r);
        if (cb && total > 0 && (static_cast<int64_t>(off) - last_report >= 16LL * 1024 * 1024 || static_cast<int64_t>(off) >= total)) {
            last_report = static_cast<int64_t>(off);
            cb(static_cast<int64_t>(off), total, "sha256");
        }
    }
    return ctx.final_hex();
}

bool compile_dit_w8_cache_from_fd(
    int src_fd,
    const std::string& out_w8_path,
    const std::vector<LoraSpec>& loras,
    ProgressFn cb,
    std::atomic<bool>* cancel,
    std::string& err) {
    std::fesetround(FE_TONEAREST);
    SafetensorsDoc doc;
    if (!load_safetensors_doc(src_fd, out_w8_path, -1, doc, err)) {
        return false;
    }
    std::vector<LoadedLora> loaded_loras;
    if (!loras.empty() && !load_lora_list(loras, loaded_loras, err)) {
        return false;
    }
    const uint32_t num_layers = 42;
    const uint32_t dim = 3072;
    const uint32_t ffn_dim = 8192;
    const uint32_t heads = 24;
    const uint32_t head_dim = 128;
    constexpr uint64_t kW8Align = 16384ULL;
    auto align_up = [](uint64_t v) -> uint64_t {
        return (v + kW8Align - 1ULL) & ~(kW8Align - 1ULL);
    };
    const uint64_t off_norm1 = 0ULL;
    const uint64_t off_norm2 = off_norm1 + sizeof(float) * dim;
    const uint64_t off_q_norm = off_norm2 + sizeof(float) * dim;
    const uint64_t off_k_norm = off_q_norm + sizeof(float) * head_dim;
    const uint64_t off_q_sc = off_k_norm + sizeof(float) * head_dim;
    const uint64_t off_k_sc = off_q_sc + sizeof(float) * dim;
    const uint64_t off_v_sc = off_k_sc + sizeof(float) * dim;
    const uint64_t off_o_sc = off_v_sc + sizeof(float) * dim;
    const uint64_t off_up_sc = off_o_sc + sizeof(float) * dim;
    const uint64_t off_dn_sc = off_up_sc + sizeof(float) * (2 * ffn_dim);
    const uint64_t meta_end = off_dn_sc + sizeof(float) * dim;

    uint64_t rel_offsets[10] = {};
    uint64_t cur = align_up(meta_end);
    rel_offsets[0] = cur; cur = align_up(cur + static_cast<uint64_t>(dim) * dim);
    rel_offsets[1] = cur; cur = align_up(cur + static_cast<uint64_t>(dim) * dim);
    rel_offsets[2] = cur; cur = align_up(cur + static_cast<uint64_t>(dim) * dim);
    rel_offsets[3] = cur; cur = align_up(cur + static_cast<uint64_t>(dim) * dim);
    rel_offsets[4] = cur; cur = align_up(cur + static_cast<uint64_t>(2 * ffn_dim) * dim);
    rel_offsets[5] = cur; cur = align_up(cur + static_cast<uint64_t>(dim) * (ffn_dim / 2));
    rel_offsets[6] = cur; cur = align_up(cur + static_cast<uint64_t>(dim) * (ffn_dim / 2));
    const uint64_t layer_stride = cur;
    const uint64_t header_bytes = kW8Align;
    const uint64_t total_size = header_bytes + static_cast<uint64_t>(num_layers) * layer_stride;

    std::string tmp_path = out_w8_path + ".part";
    int out_fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (out_fd < 0) {
        err = "无法创建 W8 缓存文件：" + tmp_path;
        return false;
    }
    auto fail = [&](const std::string& msg) {
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
        err = msg;
        return false;
    };
    if (::ftruncate(out_fd, static_cast<off_t>(total_size)) != 0) {
        return fail("无法分配 W8 缓存空间");
    }

    std::vector<uint8_t> hdr(static_cast<size_t>(header_bytes), 0);
    std::memcpy(hdr.data(), "AT2W8V02", 8);
    uint32_t meta[6] = {num_layers, dim, ffn_dim, heads, head_dim, static_cast<uint32_t>(kW8Align)};
    std::memcpy(hdr.data() + 8, meta, sizeof(meta));
    std::memcpy(hdr.data() + 32, &layer_stride, sizeof(layer_stride));
    std::memcpy(hdr.data() + 40, &header_bytes, sizeof(header_bytes));
    std::memcpy(hdr.data() + 48, rel_offsets, sizeof(rel_offsets));
    if (!pwrite_exact(out_fd, hdr.data(), hdr.size(), 0, err)) {
        return fail(err);
    }

    const std::string pfx = doc.prefix;
    const bool has_fused_qkv = doc.tensors.count(pfx + "layers.0.proj.qkv.weight") > 0
        || doc.tensors.count(pfx + "layers.0.proj.qkv._weight_qdata") > 0;

    auto apply_lora_direct = [&](const std::string& target, int qs, int ql, int out_d, int in_d, std::vector<float>& w) -> bool {
        if (loaded_loras.empty()) return true;
        std::string fused_target;
        if (ql > 0) {
            fused_target = target.substr(0, target.size() - 1) + "qkv";
        }
        for (const auto& ll : loaded_loras) {
            const LoraModuleRef* ref = nullptr;
            int row_off = 0;
            int row_cnt = 0;
            auto it = ll.modules.find(target);
            if (it != ll.modules.end() && !it->second.down_key.empty() && !it->second.up_key.empty()) {
                ref = &it->second;
            } else if (!fused_target.empty()) {
                auto fit = ll.modules.find(fused_target);
                if (fit != ll.modules.end() && !fit->second.down_key.empty() && !fit->second.up_key.empty()) {
                    ref = &fit->second;
                    row_off = qs;
                    row_cnt = out_d;
                }
            }
            if (ref == nullptr) continue;
            std::vector<float> down_w, up_w;
            std::vector<int64_t> down_sh, up_sh;
            if (!read_tensor_f32_slice(ll.fd, ll.doc, ref->down_key, 0, 0, down_w, down_sh, err)) return false;
            if (!read_tensor_f32_slice(ll.fd, ll.doc, ref->up_key, row_off, row_cnt, up_w, up_sh, err)) return false;
            if (down_sh.size() != 2 || up_sh.size() != 2) {
                err = "LoRA 权重必须为 2D：" + target;
                return false;
            }
            int rank = static_cast<int>(down_sh[0]);
            if (rank <= 0 || rank != static_cast<int>(up_sh[1]) || static_cast<int>(down_sh[1]) != in_d || static_cast<int>(up_sh[0]) != out_d) {
                err = "LoRA 维度与底座不匹配：" + target;
                return false;
            }
            float alpha = static_cast<float>(rank);
            if (!ref->alpha_key.empty()) {
                std::vector<float> av;
                std::vector<int64_t> ash;
                if (read_tensor_f32_slice(ll.fd, ll.doc, ref->alpha_key, 0, 0, av, ash, err) && !av.empty()) {
                    alpha = av[0];
                }
            }
            const float scale = ll.strength * (alpha / static_cast<float>(rank));
            if (rank == 1) {
                const float* drow = down_w.data();
                parallel_rows(out_d, [&](int r0, int r1) {
                    for (int o = r0; o < r1; ++o) {
                        float* wrow = w.data() + static_cast<size_t>(o) * in_d;
                        const float uk = up_w[static_cast<size_t>(o)] * scale;
                        int i = 0;
#if defined(__aarch64__)
                        const float32x4_t vuk = vdupq_n_f32(uk);
                        for (; i + 8 <= in_d; i += 8) {
                            vst1q_f32(wrow + i, vmlaq_f32(vld1q_f32(wrow + i), vld1q_f32(drow + i), vuk));
                            vst1q_f32(wrow + i + 4, vmlaq_f32(vld1q_f32(wrow + i + 4), vld1q_f32(drow + i + 4), vuk));
                        }
#endif
                        for (; i < in_d; ++i) {
                            wrow[i] += uk * drow[i];
                        }
                    }
                });
            } else {
                parallel_rows(out_d, [&](int r0, int r1) {
                    for (int o = r0; o < r1; ++o) {
                        float* wrow = w.data() + static_cast<size_t>(o) * in_d;
                        const float* urow = up_w.data() + static_cast<size_t>(o) * rank;
                        for (int k = 0; k < rank; ++k) {
                            float uk = urow[k] * scale;
                            const float* drow = down_w.data() + static_cast<size_t>(k) * in_d;
                            int i = 0;
#if defined(__aarch64__)
                            const float32x4_t vuk = vdupq_n_f32(uk);
                            for (; i + 8 <= in_d; i += 8) {
                                vst1q_f32(wrow + i, vmlaq_f32(vld1q_f32(wrow + i), vld1q_f32(drow + i), vuk));
                                vst1q_f32(wrow + i + 4, vmlaq_f32(vld1q_f32(wrow + i + 4), vld1q_f32(drow + i + 4), vuk));
                            }
#endif
                            for (; i < in_d; ++i) {
                                wrow[i] += uk * drow[i];
                            }
                        }
                    }
                });
            }
        }
        return true;
    };

    auto quant_per_channel = [](const std::vector<float>& w, int out_d, int in_d, float* sc_out, int8_t* q_out) {
        parallel_rows(out_d, [&](int r0, int r1) {
            for (int o = r0; o < r1; ++o) {
                const float* row = w.data() + static_cast<size_t>(o) * in_d;
                float mx = 1e-8f;
                int i = 0;
#if defined(__aarch64__)
                float32x4_t vmax0 = vdupq_n_f32(1e-8f);
                float32x4_t vmax1 = vdupq_n_f32(1e-8f);
                for (; i + 8 <= in_d; i += 8) {
                    vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(row + i)));
                    vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(row + i + 4)));
                }
                mx = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
                for (; i < in_d; ++i) {
                    float a = std::fabs(row[i]);
                    if (a > mx) mx = a;
                }
                sc_out[o] = mx / 127.0f;
                float inv = 127.0f / mx;
                int8_t* qrow = q_out + static_cast<size_t>(o) * in_d;
                i = 0;
#if defined(__aarch64__)
                const float32x4_t vinv = vdupq_n_f32(inv);
                const int8x8_t v127 = vdup_n_s8(127);
                const int8x8_t vm127 = vdup_n_s8(-127);
                for (; i + 8 <= in_d; i += 8) {
                    int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + i), vinv));
                    int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + i + 4), vinv));
                    int8x8_t q8 = vmax_s8(vmin_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))), v127), vm127);
                    vst1_s8(qrow + i, q8);
                }
#endif
                for (; i < in_d; ++i) {
                    int v = static_cast<int>(std::lrintf(row[i] * inv));
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    qrow[i] = static_cast<int8_t>(v);
                }
            }
        });
    };

    const uint64_t norm_offs[4] = {off_norm1, off_norm2, off_q_norm, off_k_norm};
    const uint64_t qkvo_sc_offs[4] = {off_q_sc, off_k_sc, off_v_sc, off_o_sc};
    std::vector<uint8_t> layer_buf(static_cast<size_t>(layer_stride), 0);
    for (uint32_t li = 0; li < num_layers; ++li) {
        if (cancel && cancel->load()) {
            return fail("已取消编译");
        }
        std::memset(layer_buf.data(), 0, layer_buf.size());
        std::string lp = pfx + "layers." + std::to_string(li) + ".";
        std::string lcanon = "layers." + std::to_string(li) + ".";

        const char* norm_names[4] = {"norm1.weight", "norm2.weight", "q_norm.weight", "k_norm.weight"};
        const uint32_t norm_lens[4] = {dim, dim, head_dim, head_dim};
        for (int ni = 0; ni < 4; ++ni) {
            std::vector<float> nv;
            std::vector<int64_t> nsh;
            if (!read_tensor_f32_slice(src_fd, doc, lp + norm_names[ni], 0, 0, nv, nsh, err)) {
                return fail(err);
            }
            if (nv.size() != norm_lens[ni]) {
                return fail("Norm 维度不匹配：" + lp + norm_names[ni]);
            }
            std::memcpy(layer_buf.data() + norm_offs[ni], nv.data(), sizeof(float) * norm_lens[ni]);
        }

        const char* qkvo_names[4] = {"q", "k", "v", "o"};
        for (int qi = 0; qi < 4; ++qi) {
            std::vector<float> wf;
            std::vector<int64_t> wsh;
            int slice_s = 0;
            int slice_l = 0;
            std::string key;
            if (qi < 3 && has_fused_qkv) {
                key = lp + "proj.qkv.weight";
                slice_s = qi * static_cast<int>(dim);
                slice_l = static_cast<int>(dim);
            } else {
                key = lp + "proj." + qkvo_names[qi] + ".weight";
            }
            if (!load_dequant_weight(src_fd, doc, key, slice_s, slice_l, false, false, 0, wf, wsh, err)) {
                return fail(err);
            }
            int lora_qs = (qi < 3) ? (qi * static_cast<int>(dim)) : 0;
            int lora_ql = (qi < 3) ? static_cast<int>(dim) : 0;
            if (!apply_lora_direct(lcanon + "proj." + qkvo_names[qi], lora_qs, lora_ql, static_cast<int>(dim), static_cast<int>(dim), wf)) {
                return fail(err);
            }
            float* sc_ptr = reinterpret_cast<float*>(layer_buf.data() + qkvo_sc_offs[qi]);
            int8_t* qw_ptr = reinterpret_cast<int8_t*>(layer_buf.data() + rel_offsets[qi]);
            quant_per_channel(wf, static_cast<int>(dim), static_cast<int>(dim), sc_ptr, qw_ptr);
        }

        {
            std::vector<float> wf;
            std::vector<int64_t> wsh;
            if (!load_dequant_weight(src_fd, doc, lp + "proj.ffn_up_gate.weight", 0, 0, false, false, 0, wf, wsh, err)) {
                return fail(err);
            }
            if (!apply_lora_direct(lcanon + "proj.ffn_up_gate", 0, 0, static_cast<int>(2 * ffn_dim), static_cast<int>(dim), wf)) {
                return fail(err);
            }
            float* sc_ptr = reinterpret_cast<float*>(layer_buf.data() + off_up_sc);
            int8_t* qw_ptr = reinterpret_cast<int8_t*>(layer_buf.data() + rel_offsets[4]);
            quant_per_channel(wf, static_cast<int>(2 * ffn_dim), static_cast<int>(dim), sc_ptr, qw_ptr);
        }

        {
            std::vector<float> wf;
            std::vector<int64_t> wsh;
            if (!load_dequant_weight(src_fd, doc, lp + "proj.ffn_down.weight", 0, 0, false, false, 0, wf, wsh, err)) {
                return fail(err);
            }
            if (!apply_lora_direct(lcanon + "proj.ffn_down", 0, 0, static_cast<int>(dim), static_cast<int>(ffn_dim), wf)) {
                return fail(err);
            }
            float* sc_ptr = reinterpret_cast<float*>(layer_buf.data() + off_dn_sc);
            int8_t* qw0 = reinterpret_cast<int8_t*>(layer_buf.data() + rel_offsets[5]);
            int8_t* qw1 = reinterpret_cast<int8_t*>(layer_buf.data() + rel_offsets[6]);
            const uint32_t half_k = ffn_dim / 2;
            parallel_rows(static_cast<int>(dim), [&](int r0, int r1) {
                for (int o = r0; o < r1; ++o) {
                    const float* row = wf.data() + static_cast<size_t>(o) * ffn_dim;
                    float mx = 1e-8f;
                    uint32_t i = 0;
#if defined(__aarch64__)
                    float32x4_t vmax0 = vdupq_n_f32(1e-8f);
                    float32x4_t vmax1 = vdupq_n_f32(1e-8f);
                    for (; i + 8 <= ffn_dim; i += 8) {
                        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(row + i)));
                        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(row + i + 4)));
                    }
                    mx = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
                    for (; i < ffn_dim; ++i) {
                        float a = std::fabs(row[i]);
                        if (a > mx) mx = a;
                    }
                    sc_ptr[o] = mx / 127.0f;
                    float inv = 127.0f / mx;
                    int8_t* d0 = qw0 + static_cast<size_t>(o) * half_k;
                    int8_t* d1 = qw1 + static_cast<size_t>(o) * half_k;
                    i = 0;
#if defined(__aarch64__)
                    const float32x4_t vinv = vdupq_n_f32(inv);
                    const int8x8_t v127 = vdup_n_s8(127);
                    const int8x8_t vm127 = vdup_n_s8(-127);
                    for (; i + 8 <= half_k; i += 8) {
                        int32x4_t a0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + i), vinv));
                        int32x4_t a1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + i + 4), vinv));
                        vst1_s8(d0 + i, vmax_s8(vmin_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1))), v127), vm127));
                        int32x4_t b0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + half_k + i), vinv));
                        int32x4_t b1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row + half_k + i + 4), vinv));
                        vst1_s8(d1 + i, vmax_s8(vmin_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(b0), vqmovn_s32(b1))), v127), vm127));
                    }
#endif
                    for (; i < half_k; ++i) {
                        int v0 = static_cast<int>(std::lrintf(row[i] * inv));
                        int v1 = static_cast<int>(std::lrintf(row[i + half_k] * inv));
                        d0[i] = static_cast<int8_t>(v0 > 127 ? 127 : (v0 < -127 ? -127 : v0));
                        d1[i] = static_cast<int8_t>(v1 > 127 ? 127 : (v1 < -127 ? -127 : v1));
                    }
                }
            });
        }

        uint64_t off = header_bytes + static_cast<uint64_t>(li) * layer_stride;
        if (!pwrite_exact(out_fd, layer_buf.data(), layer_buf.size(), off, err)) {
            return fail(err);
        }
        if (cb) {
            cb(static_cast<int64_t>(li + 1), static_cast<int64_t>(num_layers), "W8 层 " + std::to_string(li + 1) + "/42");
        }
    }

    ::fsync(out_fd);
    ::close(out_fd);
    if (::rename(tmp_path.c_str(), out_w8_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "重命名 W8 缓存失败";
        return false;
    }
    return true;
}

}
