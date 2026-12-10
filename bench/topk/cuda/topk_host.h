// Host-side C++17 for the CUDA twin of the Top-K scaling microbenchmark (issue #97):
// TKS1 stream files, the synthetic generator, the edge cases, the CPU reference and the
// checksums. Mirrors bench/topk/TopkBench.swift so both backends see bit-identical streams.
// No CUDA dependency: also compiled by host_check.cpp with plain clang++ / g++.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tk {

static const uint32_t kInvalid = 0xFFFFFFFFu;

inline bool lt(float da, uint32_t ia, float db, uint32_t ib) { return da < db || (da == db && ia < ib); }

struct Workload {
    std::string name, kind, note;
    std::vector<uint32_t> beg, end;  // per query: candidates [beg, end)
    std::vector<float> d, r2;
    std::vector<uint32_t> id;
    size_t queries() const { return beg.size(); }
    size_t cands() const {
        size_t n = 0;
        for (size_t q = 0; q < beg.size(); ++q) n += end[q] - beg[q];
        return n;
    }
    void append(const std::vector<std::pair<float, uint32_t>>& s, float qr2) {
        beg.push_back((uint32_t)d.size());
        for (auto& c : s) { d.push_back(c.first); id.push_back(c.second); }
        end.push_back((uint32_t)d.size());
        r2.push_back(qr2);
    }
};

// ---------------------------------------------------------------- TKS1 files
static const char* kKinds[] = {"st-knn VT", "st-knn EE", "meshlet Top-M", "synthetic"};

inline bool readTKS1(const std::string& path, Workload& w, std::string& label) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<unsigned char> buf;
    unsigned char tmp[1 << 16];
    size_t n;
    while ((n = fread(tmp, 1, sizeof(tmp), f)) > 0) buf.insert(buf.end(), tmp, tmp + n);
    fclose(f);
    if (buf.size() < 28 || memcmp(buf.data(), "TKS1", 4) != 0) return false;
    size_t off = 4;
    auto u32 = [&]() { uint32_t v; memcpy(&v, &buf[off], 4); off += 4; return v; };
    auto f32 = [&]() { float v; memcpy(&v, &buf[off], 4); off += 4; return v; };
    if (u32() != 1) return false;
    uint32_t kind = u32();
    float r2 = f32();
    uint32_t q = u32(), nc = u32(), ll = u32();
    label.assign((const char*)&buf[off], ll);
    off += (ll + 3) & ~3u;
    if (buf.size() < off + 4ull * (q + 1) + 8ull * nc) return false;
    std::vector<uint32_t> offs(q + 1);
    for (auto& o : offs) o = u32();
    w.kind = kind < 4 ? kKinds[kind] : "unknown";
    w.name = label;
    std::vector<float> d(nc);
    std::vector<uint32_t> id(nc);
    for (auto& x : d) x = f32();
    for (auto& x : id) x = u32();
    uint32_t base = (uint32_t)w.d.size();
    w.d.insert(w.d.end(), d.begin(), d.end());
    w.id.insert(w.id.end(), id.begin(), id.end());
    for (uint32_t i = 0; i < q; ++i) {
        w.beg.push_back(base + offs[i]);
        w.end.push_back(base + offs[i + 1]);
        w.r2.push_back(r2);
    }
    return true;
}

// ---------------------------------------------------------------- synthetic streams
struct SplitMix64 {
    uint64_t s;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

enum class Order { iid, desc, asc };

// Same definition as syntheticStream() in TopkBench.swift (checked with --checksums on both sides).
inline std::vector<std::pair<float, uint32_t>> syntheticStream(int q, int len, double pIn, Order order, int qbits, uint64_t seed) {
    SplitMix64 rng{seed ^ ((uint64_t)q * 0xD1B54A32D192ED03ull)};
    const uint32_t salt = (uint32_t)rng.next() & 0x7FFFFFFFu;
    const uint64_t thr = (uint64_t)(pIn * 4294967296.0);
    const float scale = (float)(1u << qbits);
    std::vector<std::pair<float, uint32_t>> s;
    s.reserve(len);
    for (int j = 0; j < len; ++j) {
        const uint64_t x = rng.next();
        const bool inside = (x & 0xFFFFFFFFull) < thr;
        const float u = (float)(x >> (64 - qbits)) / scale;
        const float d = inside ? u : 1.0f + u;
        const uint32_t id = (((uint32_t)j * 0x9E3779B1u) & 0x7FFFFFFFu) ^ salt;
        s.push_back({d, id});
    }
    auto less = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) { return lt(a.first, a.second, b.first, b.second); };
    if (order == Order::asc) std::sort(s.begin(), s.end(), less);
    if (order == Order::desc) std::sort(s.begin(), s.end(), [&](auto& a, auto& b) { return less(b, a); });
    return s;
}

struct SynthSpec { int len; double pIn; Order order; int qbits; int queries; };

inline std::string synthName(const SynthSpec& s) {
    char b[128];
    const char* o = s.order == Order::iid ? "iid" : (s.order == Order::desc ? "desc" : "asc");
    // Swift prints Double pIn with its shortest round-trip form: 0.05, 0.25, 1.0, 0.5.
    char p[32];
    snprintf(p, sizeof(p), "%g", s.pIn);
    if (!strchr(p, '.')) strcat(p, ".0");
    snprintf(b, sizeof(b), "synthetic L=%d pIn=%s %s%s", s.len, p, o, s.qbits != 24 ? (" qbits=" + std::to_string(s.qbits)).c_str() : "");
    return b;
}

inline Workload makeSynthetic(const SynthSpec& sp, uint64_t seed = 97) {
    Workload w;
    w.name = synthName(sp);
    w.kind = "synthetic";
    for (int q = 0; q < sp.queries; ++q) w.append(syntheticStream(q, sp.len, sp.pIn, sp.order, sp.qbits, seed), 1.0f);
    return w;
}

inline std::vector<SynthSpec> timedSynth() {
    return {{32, 0.05, Order::iid, 24, 262144}, {32, 0.25, Order::iid, 24, 262144}, {32, 1.0, Order::iid, 24, 262144},
            {128, 0.05, Order::iid, 24, 65536}, {128, 0.25, Order::iid, 24, 65536}, {128, 1.0, Order::iid, 24, 65536},
            {512, 0.05, Order::iid, 24, 32768}, {512, 0.25, Order::iid, 24, 32768}, {512, 1.0, Order::iid, 24, 32768},
            {128, 1.0, Order::desc, 24, 65536}};
}

inline std::vector<SynthSpec> checkSynth() {
    return {{100, 0.5, Order::iid, 4, 4099}, {33, 1.0, Order::asc, 24, 4097}, {47, 1.0, Order::desc, 24, 4097}};
}

// Hand-built cases (mirror of makeEdgeCases() in TopkBench.swift).
inline Workload makeEdgeCases() {
    Workload w;
    w.name = w.kind = "edge cases";
    SplitMix64 rng{0xE06E};
    const int lens[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 200, 300};
    const float r2s[] = {1.0f, 0.25f, 3.0e-5f, 1.0e6f};
    for (int li = 0; li < (int)(sizeof(lens) / sizeof(lens[0])); ++li) {
        for (int variant = 0; variant < 8; ++variant) {
            const float r2 = r2s[(li + variant) % 4];
            std::vector<std::pair<float, uint32_t>> s;
            for (int j = 0; j < lens[li]; ++j) {
                const uint64_t x = rng.next();
                float d;
                switch (variant) {
                    case 0: d = r2 * (float)(x >> 40) / (float)(1 << 24); break;
                    case 1: d = r2 * (float)(x >> 61) / 8.0f; break;
                    case 2: d = r2 * 0.5f; break;
                    case 3: d = (x & 3) == 0 ? r2 : std::nextafter(r2, 0.0f); break;
                    case 4: d = r2 * (float)(x >> 40) / (float)(1 << 23); break;
                    default: d = r2 * (float)(x >> 40) / (float)(1 << 24) * 1.25f; break;
                }
                if (d < 0) d = 0;
                uint32_t id = (uint32_t)(x >> 7) & 0x7FFFFFFFu;
                if (variant == 6) { const uint32_t ex[] = {0u, 1u, 0x7FFFFFFFu, 0xFFFFFFFEu}; id = ex[j % 4] ^ (uint32_t)(j / 4); }
                if (variant == 2) id = (uint32_t)(j * 7919 % 100003);
                s.push_back({d, id});
            }
            std::unordered_set<uint32_t> seen;
            std::vector<std::pair<float, uint32_t>> u;
            for (auto& c : s) if (seen.insert(c.second).second) u.push_back(c);
            auto less = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) { return lt(a.first, a.second, b.first, b.second); };
            if (variant == 5) std::sort(u.begin(), u.end(), less);
            if (variant == 7) std::sort(u.begin(), u.end(), [&](auto& a, auto& b) { return less(b, a); });
            w.append(u, r2);
        }
    }
    return w;
}

// ---------------------------------------------------------------- CPU reference
struct TopK { std::vector<float> d; std::vector<uint32_t> id; };

// Top-K under (d, id), keeping d < r2, padded with (r2, INVALID); query-major (q * K + j).
inline TopK reference(const Workload& w, int k) {
    TopK r;
    r.d.assign(w.queries() * k, 0.0f);
    r.id.assign(w.queries() * k, kInvalid);
    std::vector<std::pair<float, uint32_t>> buf;
    for (size_t q = 0; q < w.queries(); ++q) {
        buf.clear();
        for (uint32_t p = w.beg[q]; p < w.end[q]; ++p) if (w.d[p] < w.r2[q]) buf.push_back({w.d[p], w.id[p]});
        std::sort(buf.begin(), buf.end(), [](auto& a, auto& b) { return lt(a.first, a.second, b.first, b.second); });
        for (int j = 0; j < k; ++j) {
            if (j < (int)buf.size()) { r.d[q * k + j] = buf[j].first; r.id[q * k + j] = buf[j].second; }
            else { r.d[q * k + j] = w.r2[q]; r.id[q * k + j] = kInvalid; }
        }
    }
    return r;
}

// Thread variants (lanes == 1) write slot j of query q at j * Q + q; team variants at q * K + j.
inline size_t slot(int lanes, size_t q, int j, int k, size_t Q) { return lanes == 1 ? (size_t)j * Q + q : q * k + j; }

inline size_t mismatches(const Workload& w, int k, int lanes, const float* d, const uint32_t* id, const TopK& ref, std::string* first) {
    size_t bad = 0;
    for (size_t q = 0; q < w.queries(); ++q) {
        for (int j = 0; j < k; ++j) {
            const size_t o = slot(lanes, q, j, k, w.queries());
            uint32_t a, b;
            memcpy(&a, &d[o], 4);
            memcpy(&b, &ref.d[q * k + j], 4);
            if (a != b || id[o] != ref.id[q * k + j]) {
                if (bad == 0 && first) {
                    char m[256];
                    snprintf(m, sizeof(m), "q=%zu slot=%d gpu=(%.9g, %u) ref=(%.9g, %u) len=%u", q, j, d[o], id[o], ref.d[q * k + j], ref.id[q * k + j], w.end[q] - w.beg[q]);
                    *first = m;
                }
                ++bad;
                break;
            }
        }
    }
    return bad;
}

inline uint64_t fnv1a(const Workload& w) {
    uint64_t h = 0xCBF29CE484222325ull;
    auto mix = [&](uint32_t v) { for (int b = 0; b < 4; ++b) { h ^= (v >> (8 * b)) & 0xFF; h *= 0x100000001B3ull; } };
    for (size_t q = 0; q < w.queries(); ++q) {
        mix(w.end[q] - w.beg[q]);
        for (uint32_t p = w.beg[q]; p < w.end[q]; ++p) { uint32_t bits; memcpy(&bits, &w.d[p], 4); mix(bits); mix(w.id[p]); }
    }
    return h;
}

}  // namespace tk
