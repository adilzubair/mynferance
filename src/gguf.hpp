// Minimal GGUF reader: parses metadata + tensor directory of one or more shards and mmaps them.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <stdexcept>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gguf {

enum Type : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ4_NL = 20, BF16 = 30,
};

inline size_t block_elems(uint32_t t) {
    switch (t) {
        case F32: case F16: case BF16: return 1;
        case Q8_0: case IQ4_NL: case Q4_0: return 32;
        case Q4_K: case Q5_K: case Q6_K: return 256;
    }
    throw std::runtime_error("unsupported ggml type " + std::to_string(t));
}
inline size_t block_bytes(uint32_t t) {
    switch (t) {
        case F32: return 4; case F16: case BF16: return 2;
        case Q8_0: return 34; case IQ4_NL: return 18; case Q4_0: return 18;
        case Q4_K: return 144; case Q5_K: return 176; case Q6_K: return 210;
    }
    throw std::runtime_error("unsupported ggml type " + std::to_string(t));
}
inline const char *type_name(uint32_t t) {
    switch (t) {
        case F32: return "F32"; case F16: return "F16"; case BF16: return "BF16"; case Q8_0: return "Q8_0";
        case IQ4_NL: return "IQ4_NL"; case Q4_K: return "Q4_K"; case Q5_K: return "Q5_K"; case Q6_K: return "Q6_K";
    }
    return "?";
}

struct Value {
    uint32_t type = 0;           // gguf value type
    uint32_t arr_type = 0;
    std::vector<uint8_t> raw;    // scalar bytes or array element bytes
    std::string str;
    std::vector<std::string> strs;
    uint64_t n = 0;              // array length
};

struct Tensor {
    std::string name;
    uint32_t type = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
    int file = 0;
    uint64_t offset = 0;   // absolute file offset
    uint64_t nbytes = 0;
    const uint8_t *data = nullptr;
    uint64_t row_bytes() const { return ne[0] / block_elems(type) * block_bytes(type); }
    uint64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
};

struct File {
    std::string path;
    int fd = -1;
    uint8_t *map = nullptr;
    size_t size = 0;
};

class Reader {
public:
    std::vector<File> files;
    std::map<std::string, Value> kv;
    std::map<std::string, Tensor> tensors;

    void open(const std::vector<std::string> &paths) {
        for (auto &p : paths) open_one(p);
    }
    ~Reader() {
        for (auto &f : files) { if (f.map) munmap(f.map, f.size); if (f.fd >= 0) close(f.fd); }
    }

    bool has(const std::string &k) const { return kv.count(k); }
    const Value &get(const std::string &k) const {
        auto it = kv.find(k);
        if (it == kv.end()) throw std::runtime_error("missing gguf key " + k);
        return it->second;
    }
    uint64_t u(const std::string &k) const {
        const Value &v = get(k);
        switch (v.type) {
            case 0: return *(uint8_t *)v.raw.data(); case 1: return *(int8_t *)v.raw.data();
            case 2: return *(uint16_t *)v.raw.data(); case 3: return *(int16_t *)v.raw.data();
            case 4: return *(uint32_t *)v.raw.data(); case 5: return *(int32_t *)v.raw.data();
            case 7: return *(uint8_t *)v.raw.data();
            case 10: return *(uint64_t *)v.raw.data(); case 11: return *(int64_t *)v.raw.data();
        }
        throw std::runtime_error("key not integer: " + k);
    }
    double f(const std::string &k) const {
        const Value &v = get(k);
        if (v.type == 6) return *(float *)v.raw.data();
        if (v.type == 12) return *(double *)v.raw.data();
        return (double)u(k);
    }
    std::vector<uint64_t> arr_u(const std::string &k) const {
        const Value &v = get(k);
        std::vector<uint64_t> out(v.n);
        size_t es = scalar_size(v.arr_type);
        for (uint64_t i = 0; i < v.n; i++) {
            const uint8_t *p = v.raw.data() + i * es;
            switch (v.arr_type) {
                case 0: case 7: out[i] = *p; break; case 1: out[i] = (int64_t)*(int8_t *)p; break;
                case 4: out[i] = *(uint32_t *)p; break; case 5: out[i] = (int64_t)*(int32_t *)p; break;
                case 10: out[i] = *(uint64_t *)p; break; case 11: out[i] = *(int64_t *)p; break;
                default: throw std::runtime_error("array not integer: " + k);
            }
        }
        return out;
    }
    const Tensor &t(const std::string &name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
    const Tensor *find(const std::string &name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

private:
    static size_t scalar_size(uint32_t t) {
        switch (t) { case 0: case 1: case 7: return 1; case 2: case 3: return 2; case 4: case 5: case 6: return 4;
                     case 10: case 11: case 12: return 8; }
        return 0;
    }

    struct Cur {
        const uint8_t *p, *end;
        template <class T> T rd() { if (p + sizeof(T) > end) throw std::runtime_error("gguf truncated"); T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
        std::string str() { uint64_t n = rd<uint64_t>(); std::string s((const char *)p, n); p += n; return s; }
    };

    void open_one(const std::string &path) {
        File f; f.path = path;
        f.fd = ::open(path.c_str(), O_RDONLY);
        if (f.fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st; fstat(f.fd, &st); f.size = st.st_size;
        void *m = mmap(nullptr, f.size, PROT_READ, MAP_SHARED, f.fd, 0);
        if (m == MAP_FAILED) throw std::runtime_error("mmap failed " + path);
        f.map = (uint8_t *)m;
        int fi = (int)files.size();
        files.push_back(f);

        Cur c{f.map, f.map + f.size};
        if (c.rd<uint32_t>() != 0x46554747) throw std::runtime_error("not gguf: " + path);
        uint32_t ver = c.rd<uint32_t>(); (void)ver;
        uint64_t n_t = c.rd<uint64_t>(), n_kv = c.rd<uint64_t>();
        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; i++) {
            std::string key = c.str();
            Value v; v.type = c.rd<uint32_t>();
            if (v.type == 8) { v.str = c.str(); }
            else if (v.type == 9) {
                v.arr_type = c.rd<uint32_t>(); v.n = c.rd<uint64_t>();
                if (v.arr_type == 8) { v.strs.reserve(v.n); for (uint64_t j = 0; j < v.n; j++) v.strs.push_back(c.str()); }
                else { size_t es = scalar_size(v.arr_type); v.raw.assign(c.p, c.p + es * v.n); c.p += es * v.n; }
            } else { size_t es = scalar_size(v.type); v.raw.assign(c.p, c.p + es); c.p += es; }
            if (key == "general.alignment") align = *(uint32_t *)v.raw.data();
            if (!kv.count(key)) kv[key] = std::move(v);
        }
        std::vector<Tensor> ts;
        for (uint64_t i = 0; i < n_t; i++) {
            Tensor t; t.name = c.str(); t.n_dims = c.rd<uint32_t>();
            for (int d = 0; d < t.n_dims; d++) t.ne[d] = c.rd<uint64_t>();
            t.type = c.rd<uint32_t>(); t.offset = c.rd<uint64_t>(); t.file = fi;
            ts.push_back(t);
        }
        uint64_t data_start = ((uint64_t)(c.p - f.map) + align - 1) / align * align;
        for (auto &t : ts) {
            t.offset += data_start;
            uint64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            t.nbytes = n / block_elems(t.type) * block_bytes(t.type);
            t.data = f.map + t.offset;
            if (t.offset + t.nbytes > f.size) throw std::runtime_error("tensor out of file: " + t.name);
            tensors[t.name] = t;
        }
    }
};

// ---------------------------------------------------------------- CPU dequant helpers
inline float fp16_to_f32(uint16_t h) {
    __fp16 v; memcpy(&v, &h, 2); return (float)v;
}
static const int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// dequantize one row (ne0 elements) of an IQ4_NL / Q8_0 / F32 / F16 / BF16 tensor
inline void dequant_row(const Tensor &t, uint64_t row, float *out) {
    const uint8_t *p = t.data + row * t.row_bytes();
    const uint64_t n = t.ne[0];
    switch (t.type) {
        case F32: memcpy(out, p, n * 4); return;
        case F16: for (uint64_t i = 0; i < n; i++) out[i] = fp16_to_f32(((const uint16_t *)p)[i]); return;
        case BF16: for (uint64_t i = 0; i < n; i++) { uint32_t u = (uint32_t)((const uint16_t *)p)[i] << 16; memcpy(out + i, &u, 4); } return;
        case IQ4_NL:
            for (uint64_t b = 0; b < n / 32; b++) {
                const uint8_t *blk = p + b * 18;
                float d = fp16_to_f32(*(const uint16_t *)blk);
                const uint8_t *qs = blk + 2;
                for (int j = 0; j < 16; j++) {
                    out[b * 32 + j] = d * kvalues_iq4nl[qs[j] & 0xf];
                    out[b * 32 + j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
                }
            }
            return;
        case Q8_0:
            for (uint64_t b = 0; b < n / 32; b++) {
                const uint8_t *blk = p + b * 34;
                float d = fp16_to_f32(*(const uint16_t *)blk);
                for (int j = 0; j < 32; j++) out[b * 32 + j] = d * (int8_t)blk[2 + j];
            }
            return;
    }
    throw std::runtime_error(std::string("dequant_row: unsupported type ") + type_name(t.type) + " for " + t.name);
}

} // namespace gguf
