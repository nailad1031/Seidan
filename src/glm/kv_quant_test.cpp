// src/glm/kv_quant_test.cpp - strata-glm-kv-quant-test: host-only checks of the opt-in MLA latent KV cache
// quantization (include/strata/glm/kv_quant.hpp).  No GPU, no model.
//
//  1. layout: bytes per row, 32-byte strides, VRAM at 128K / 256K for the 13 MLA caches (12 trunk + NextN)
//  2. F16 conversion: the host float_to_half is IEEE RNE (exhaustive half round trip, ties, subnormals, overflow)
//  3. q8 / q4 round trip on realistic latent rows (Gaussian x per-channel gain, plus outlier channels): max abs error,
//     RMSE, SQNR, cosine; and the attention-level effect on one head (softmax KL, o_lat cosine) vs the fp16 cache
//  4. export -> import idempotence (quantize(f16(dequantize(row))) == row), the PrefixImage interoperability path
//  5. elastic_fine / W14 context segment math with the quantized strides (fp16 == the legacy formula)
//  6. CLI / env parsing and resolution, fp16 default invariance (EngineOptions, DsaCache defaults)
#include "strata/glm/kv_quant.hpp"
#include "strata/glm/dsa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::glm;

namespace {

int failures = 0;
#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } \
    } while (0)

float bits_to_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t float_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ------------------------------------------------------------------------------------------------------ 1 layout
void test_layout() {
    CHECK(kvq::kWidth == kLatent);
    CHECK(kvq::row_bytes(kvq::kFp16) == 1024);
    CHECK(kvq::row_bytes(kvq::kQ8) == 544);
    CHECK(kvq::row_bytes(kvq::kQ4) == 288);
    CHECK(kvq::scale_offset(kvq::kQ8) == 512 && kvq::scale_offset(kvq::kQ4) == 256);
    const int layers = 13;
    for (int64_t ctx : {int64_t(131072), int64_t(262144)}) {
        for (int m : {kvq::kFp16, kvq::kQ8, kvq::kQ4}) {
            const uint64_t b = kvq::latent_bytes(m, ctx, layers), s = kvq::saved_bytes(m, ctx, layers);
            std::printf("layout ctx=%lld mode=%s row=%lld latent=%llu B (%.3f GiB) saved=%llu B (%.3f GiB, %.1f%%)\n",
                        (long long) ctx, kvq::name(m), (long long) kvq::row_bytes(m), (unsigned long long) b,
                        b / 1073741824.0, (unsigned long long) s, s / 1073741824.0,
                        100.0 * double(s) / double(kvq::latent_bytes(kvq::kFp16, ctx, layers)));
        }
    }
    // exact figures (13 layers): 128K fp16 1,744,830,464 B = 1.625 GiB
    CHECK(kvq::latent_bytes(kvq::kFp16, 131072, 13) == 1744830464ull);
    CHECK(kvq::saved_bytes(kvq::kQ8, 131072, 13) == 131072ull * 480 * 13);    // 817,889,280 B = 0.762 GiB
    CHECK(kvq::saved_bytes(kvq::kQ4, 131072, 13) == 131072ull * 736 * 13);    // 1,254,096,896 B = 1.168 GiB
    CHECK(kvq::saved_bytes(kvq::kQ8, 262144, 13) == 2 * kvq::saved_bytes(kvq::kQ8, 131072, 13));
    CHECK(kvq::saved_bytes(kvq::kFp16, 262144, 13) == 0);
}

// ------------------------------------------------------------------------------------------------------ 2 F16
void test_f16() {
    int bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint16_t x = uint16_t(h);
        if ((x & 0x7C00u) == 0x7C00u && (x & 0x3FFu)) continue;        // NaN payloads
        if (kvq::float_to_half(kvq::half_to_float(x)) != x) ++bad;
    }
    CHECK(bad == 0);
    // ties to even between two neighbours, and just above the tie
    for (uint32_t h = 0x0001; h < 0x7BFF; h += 97) {
        const float a = kvq::half_to_float(uint16_t(h)), b = kvq::half_to_float(uint16_t(h + 1));
        const float mid = (a + b) * 0.5f;                               // exact in F32 for F16 neighbours
        const uint16_t even = (h & 1) ? uint16_t(h + 1) : uint16_t(h);
        if (kvq::float_to_half(mid) != even) ++bad;
        const float above = bits_to_float(float_bits(mid) + 1);
        if (kvq::float_to_half(above) != uint16_t(h + 1)) ++bad;
        const float below = bits_to_float(float_bits(mid) - 1);
        if (kvq::float_to_half(below) != uint16_t(h)) ++bad;
    }
    CHECK(bad == 0);
    CHECK(kvq::float_to_half(65504.0f) == 0x7BFF);
    CHECK(kvq::float_to_half(65519.0f) == 0x7BFF);
    CHECK(kvq::float_to_half(65520.0f) == 0x7C00);
    CHECK(kvq::float_to_half(-1e9f) == 0xFC00);
    CHECK(kvq::float_to_half(std::ldexp(1.0f, -24)) == 0x0001);
    CHECK(kvq::float_to_half(std::ldexp(1.0f, -25)) == 0x0000);        // tie to even (0)
    CHECK(kvq::float_to_half(std::ldexp(1.5f, -25)) == 0x0001);
    CHECK(kvq::float_to_half(-0.0f) == 0x8000);
    CHECK(kvq::half_to_float(0x3C00) == 1.0f && kvq::half_to_float(0xC000) == -2.0f);
}

// ------------------------------------------------------------------------------------------------------ 3 accuracy
struct Stats { double max_abs = 0, se = 0, sig = 0, dot = 0, nx = 0, ny = 0; int64_t n = 0; };
void add(Stats& s, const float* x, const float* y, int n) {
    for (int i = 0; i < n; ++i) {
        const double e = double(y[i]) - double(x[i]);
        s.max_abs = std::max(s.max_abs, std::fabs(e));
        s.se += e * e; s.sig += double(x[i]) * x[i];
        s.dot += double(x[i]) * y[i]; s.nx += double(x[i]) * x[i]; s.ny += double(y[i]) * y[i];
        ++s.n;
    }
}
double rmse(const Stats& s) { return std::sqrt(s.se / double(s.n)); }
double sqnr_db(const Stats& s) { return 10.0 * std::log10(s.sig / s.se); }
double cosine(const Stats& s) { return s.dot / std::sqrt(s.nx * s.ny); }

/// Latent-like rows: the cache holds RMS-normed rows times the attn_kv_a_norm gain, so per-channel gains (log-normal,
/// a few channels much larger) times N(0, 1), plus rare per-element outliers.
std::vector<float> make_rows(int rows, bool outliers, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::lognormal_distribution<float> gain(0.0f, 0.5f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<float> g(kLatent);
    for (int j = 0; j < kLatent; ++j) g[j] = 0.08f * gain(rng);
    if (outliers) for (int j = 0; j < kLatent; j += 61) g[j] *= 12.0f;   // ~9 hot channels (gain outliers)
    std::vector<float> x(size_t(rows) * kLatent);
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < kLatent; ++j) {
            float v = g[j] * n01(rng);
            if (outliers && u(rng) < 0.002f) v *= 20.0f;                  // rare element outliers
            x[size_t(r) * kLatent + j] = v;
        }
    return x;
}

/// fp16 cache value (what the legacy kernel reads)
std::vector<float> f16_cache(const std::vector<float>& x) {
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = kvq::half_to_float(kvq::float_to_half(x[i]));
    return y;
}
std::vector<float> quant_cache(const std::vector<float>& x, int mode, std::vector<uint8_t>* bytes = nullptr) {
    const int rows = int(x.size() / kLatent);
    const size_t rb = size_t(kvq::row_bytes(mode));
    std::vector<uint8_t> b(size_t(rows) * rb);
    std::vector<float> y(x.size());
    for (int r = 0; r < rows; ++r) {
        kvq::quantize_row(x.data() + size_t(r) * kLatent, b.data() + size_t(r) * rb, mode);
        kvq::dequant_row(b.data() + size_t(r) * rb, mode, y.data() + size_t(r) * kLatent);
    }
    if (bytes) *bytes = std::move(b);
    return y;
}

/// One head over `cells` rows: logits = f16(q) . lat / 16, softmax, o = sum p lat (double for the reference math).
void attend(const std::vector<float>& lat, const std::vector<float>& q, std::vector<double>& p, std::vector<double>& o) {
    const int cells = int(lat.size() / kLatent);
    p.assign(cells, 0.0); o.assign(kLatent, 0.0);
    double mx = -1e300;
    for (int c = 0; c < cells; ++c) {
        double d = 0;
        for (int j = 0; j < kLatent; ++j) d += double(q[j]) * lat[size_t(c) * kLatent + j];
        p[c] = d / 16.0;
        mx = std::max(mx, p[c]);
    }
    double sum = 0;
    for (double& v : p) { v = std::exp(v - mx); sum += v; }
    for (double& v : p) v /= sum;
    for (int c = 0; c < cells; ++c)
        for (int j = 0; j < kLatent; ++j) o[j] += p[c] * lat[size_t(c) * kLatent + j];
}

void test_accuracy() {
    const int rows = 2051;                                                // one decode query's selection (kSelCap)
    for (bool outliers : {false, true}) {
        const std::vector<float> x = make_rows(rows, outliers, outliers ? 7u : 3u);
        const std::vector<float> ref = f16_cache(x);
        Stats sf; add(sf, x.data(), ref.data(), int(x.size()));
        std::printf("accuracy %-9s fp16: max_abs=%.3e rmse=%.3e sqnr=%.2f dB cos=%.8f\n", outliers ? "outliers" : "gaussian",
                    sf.max_abs, rmse(sf), sqnr_db(sf), cosine(sf));
        // a query that attends sharply to a few cells (as real heads do): q aligned with a few rows plus noise
        std::mt19937 rng(11);
        std::normal_distribution<float> n01(0.0f, 1.0f);
        std::vector<float> q(kLatent);
        for (int j = 0; j < kLatent; ++j)
            q[j] = (x[size_t(5) * kLatent + j] + x[size_t(900) * kLatent + j]) / 0.08f + 0.5f * n01(rng);
        {   // scale q so the logits q . lat / 16 have a standard deviation of 2.5 (a peaked, unsaturated head)
            double s1 = 0, s2 = 0;
            for (int c = 0; c < rows; ++c) {
                double d = 0;
                for (int j = 0; j < kLatent; ++j) d += double(q[j]) * ref[size_t(c) * kLatent + j];
                s1 += d / 16; s2 += (d / 16) * (d / 16);
            }
            const double sd = std::sqrt(std::max(1e-30, s2 / rows - (s1 / rows) * (s1 / rows)));
            for (float& v : q) v = kvq::half_to_float(kvq::float_to_half(float(v * 2.5 / sd)));
        }
        // a diffuse head: q pure noise, scaled to the same logit spread (the softmax is spread over many cells)
        std::vector<float> qd(kLatent);
        for (int j = 0; j < kLatent; ++j) qd[j] = n01(rng);
        {
            double s1 = 0, s2 = 0;
            for (int c = 0; c < rows; ++c) {
                double d = 0;
                for (int j = 0; j < kLatent; ++j) d += double(qd[j]) * ref[size_t(c) * kLatent + j];
                s1 += d / 16; s2 += (d / 16) * (d / 16);
            }
            const double sd = std::sqrt(std::max(1e-30, s2 / rows - (s1 / rows) * (s1 / rows)));
            for (float& v : qd) v = kvq::half_to_float(kvq::float_to_half(float(v * 1.5 / sd)));
        }
        struct Head { double kl, pmax, ocos; };
        auto head = [&](const std::vector<float>& y, const std::vector<float>& qq) {
            std::vector<double> p_ref, o_ref, p, o;
            attend(ref, qq, p_ref, o_ref);
            attend(y, qq, p, o);
            Head hd{0, 0, 0};
            double dot = 0, n1 = 0, n2 = 0;
            for (int c = 0; c < rows; ++c) {
                if (p_ref[c] > 0) hd.kl += p_ref[c] * std::log(p_ref[c] / std::max(p[c], 1e-300));
                hd.pmax = std::max(hd.pmax, p_ref[c]);
            }
            for (int j = 0; j < kLatent; ++j) { dot += o_ref[j] * o[j]; n1 += o_ref[j] * o_ref[j]; n2 += o[j] * o[j]; }
            hd.ocos = dot / std::sqrt(n1 * n2);
            return hd;
        };
        for (int m : {kvq::kQ8, kvq::kQ4}) {
            const std::vector<float> y = quant_cache(x, m);
            Stats s; add(s, x.data(), y.data(), int(x.size()));
            Stats s16; add(s16, ref.data(), y.data(), int(x.size()));
            const Head hp = head(y, q), hdf = head(y, qd);
            const double kl = std::max(hp.kl, hdf.kl), ocos = std::min(hp.ocos, hdf.ocos);
            std::printf("accuracy %-9s %-4s: max_abs=%.3e rmse=%.3e sqnr=%.2f dB cos=%.8f (vs fp16 cache: sqnr=%.2f dB)\n"
                        "accuracy %-9s %-4s: attention vs fp16 cache: peaked head KL=%.3e (p_max %.3f) o_lat cos=%.8f | "
                        "diffuse head KL=%.3e (p_max %.4f) o_lat cos=%.8f\n",
                        outliers ? "outliers" : "gaussian", kvq::name(m), s.max_abs, rmse(s), sqnr_db(s), cosine(s),
                        sqnr_db(s16), outliers ? "outliers" : "gaussian", kvq::name(m), hp.kl, hp.pmax, hp.ocos,
                        hdf.kl, hdf.pmax, hdf.ocos);
            if (m == kvq::kQ8) {
                CHECK(sqnr_db(s) > 38.0);
                CHECK(cosine(s) > 0.9999);
                CHECK(kl < 1e-3);
                CHECK(ocos > 0.9999);
            } else {
                CHECK(sqnr_db(s) > 17.0);
                CHECK(cosine(s) > 0.99);
                CHECK(kl < 5e-2);
                CHECK(ocos > 0.99);
            }
            // per-element bound: |x - x'| <= d / 2 inside the clamp range (q8: d = amax / 127; q4: d = |m| / 8,
            // except the clamped +8 code of the side opposite the extreme, bounded by d); the F16 rounding of d adds
            // at most 2^-11 relative to x / d (127 x 2^-11 = 0.06 d for q8, 8 x 2^-11 = 0.004 d for q4)
            const size_t rb = size_t(kvq::row_bytes(m));
            std::vector<uint8_t> b;
            (void) quant_cache(x, m, &b);
            int over = 0;
            double worst = 0;
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < kLatent; ++j) {
                    const float d = std::fabs(kvq::row_scale(b.data() + size_t(r) * rb, m, j / kvq::kGroup));
                    const float e = std::fabs(x[size_t(r) * kLatent + j] - y[size_t(r) * kLatent + j]);
                    if (d > 0) worst = std::max(worst, double(e) / d);
                    if (e > d * (m == kvq::kQ8 ? 0.5f : 1.005f) + 1e-12f) ++over;
                }
            std::printf("accuracy %-9s %-4s: worst |x - x'| / d = %.4f\n", outliers ? "outliers" : "gaussian",
                        kvq::name(m), worst);
            CHECK(over == 0);
        }
    }
    // degenerate groups: all zero, single spike, constant, negative extreme
    for (int m : {kvq::kQ8, kvq::kQ4}) {
        std::vector<float> x(kLatent, 0.0f), y(kLatent);
        std::vector<uint8_t> b(size_t(kvq::row_bytes(m)));
        kvq::quantize_row(x.data(), b.data(), m);
        kvq::dequant_row(b.data(), m, y.data());
        bool zero = true;
        for (float v : y) zero = zero && v == 0.0f;
        CHECK(zero);
        x[3] = -2.5f; x[40] = 1.0f;                                       // group 0 extreme negative, group 1 positive
        for (int j = 64; j < 96; ++j) x[j] = 0.75f;                       // group 2 constant
        kvq::quantize_row(x.data(), b.data(), m);
        kvq::dequant_row(b.data(), m, y.data());
        CHECK(std::fabs(y[3] + 2.5f) < 2e-3f);
        CHECK(std::fabs(y[40] - 1.0f) < 1e-3f);
        CHECK(std::fabs(y[70] - 0.75f) < 1e-3f);
        CHECK(y[0] == 0.0f);
    }
}

// ------------------------------------------------------------------------------------------------------ 4 export/import
void test_roundtrip_idempotence() {
    for (int m : {kvq::kQ8, kvq::kQ4}) {
        const std::vector<float> x = make_rows(4096, true, 21u);
        const size_t rb = size_t(kvq::row_bytes(m));
        std::vector<uint8_t> b;
        (void) quant_cache(x, m, &b);
        int64_t same_rows = 0, diff_codes = 0;
        Stats first, second;
        std::vector<uint16_t> img(kLatent);
        std::vector<float> back(kLatent);
        std::vector<uint8_t> again(rb);
        double max_abs = 0;
        for (int r = 0; r < 4096; ++r) {
            const uint8_t* row = b.data() + size_t(r) * rb;
            kvq::dequant_row_f16(row, m, img.data());                     // export_prefix's F16 image row
            for (int j = 0; j < kLatent; ++j) back[j] = kvq::half_to_float(img[j]);
            kvq::quantize_row(back.data(), again.data(), m);              // import_prefix's quantization
            if (std::memcmp(row, again.data(), rb) == 0) ++same_rows;
            else for (size_t k = 0; k < rb; ++k) diff_codes += row[k] != again[k];
            std::vector<float> d1(kLatent), d2(kLatent);
            kvq::dequant_row(row, m, d1.data());
            kvq::dequant_row(again.data(), m, d2.data());
            for (int j = 0; j < kLatent; ++j) max_abs = std::max(max_abs, double(std::fabs(d1[j] - d2[j])));
            add(first, x.data() + size_t(r) * kLatent, d1.data(), kLatent);
            add(second, x.data() + size_t(r) * kLatent, d2.data(), kLatent);
        }
        std::printf("export->import %s: identical rows %lld / 4096, differing bytes %lld, max |dequant diff| %.3e, "
                    "sqnr vs x: %.2f dB -> %.2f dB after the F16 image round trip\n",
                    kvq::name(m), (long long) same_rows, (long long) diff_codes, max_abs, sqnr_db(first), sqnr_db(second));
        // q8: a re-import may move a group's F16 scale by one ulp (the F16 image of 127 d is rounded); never more
        CHECK(same_rows >= 4096 * 80 / 100);
        CHECK(sqnr_db(second) > sqnr_db(first) - 0.5);
    }
}

// ------------------------------------------------------------------------------------------------------ 5 elastic
uint64_t legacy_floor(int64_t begin, uint64_t bytes, int64_t pos_need, uint64_t min_blob) {   // the 8a pre-change code
    if (pos_need <= begin) return 0;
    const uint64_t off = (uint64_t) (pos_need - begin) * kLatent * 2;
    if (off >= bytes || bytes - off < min_blob) return bytes;
    return off;
}
void test_elastic() {
    constexpr int64_t kStep = 4096, kBlock = 65536;
    std::mt19937_64 rng(5);
    const uint64_t blob = 9437184;                                         // ~9 MiB expert blob
    for (int64_t ctx : {int64_t(16384), int64_t(131072), int64_t(262144)}) {
        const uint64_t seg16 = kvq::el_fine_segment_bytes(ctx, kStep, 1024);
        CHECK(seg16 == uint64_t(ctx - kStep) * kLatent * 2);
        for (int i = 0; i < 2000; ++i) {
            const int64_t need = int64_t(rng() % uint64_t(ctx + 8192)) - 4096;
            CHECK(kvq::el_fine_floor(kStep, seg16, need, 1024, blob) == legacy_floor(kStep, seg16, need, blob));
        }
        for (int m : {kvq::kQ8, kvq::kQ4}) {
            const uint64_t row = uint64_t(kvq::row_bytes(m));
            const uint64_t seg = kvq::el_fine_segment_bytes(ctx, kStep, row);
            CHECK(seg == uint64_t(ctx - kStep) * row);
            CHECK((kStep * row) % 256 == 0);                               // segment bases stay 256-byte aligned
            CHECK((kBlock * row) % 256 == 0);
            for (int i = 0; i < 2000; ++i) {
                const int64_t need = int64_t(rng() % uint64_t(ctx)) + 1;
                const uint64_t f = kvq::el_fine_floor(kStep, seg, need, row, blob);
                CHECK(f <= seg);
                if (need <= kStep) CHECK(f == 0);
                else if (f < seg) {
                    CHECK(f == uint64_t(need - kStep) * row);              // rows below need are kept, no more
                    CHECK(kvq::el_floor_pos(kStep, f, row) == need);
                    CHECK(seg - f >= blob);
                }
            }
        }
        // lendable bytes at a short conversation (pos 8192 -> kept up to 8192 + margin, rounded to the 4096 step)
        const int64_t keep = 12288;
        for (int m : {kvq::kFp16, kvq::kQ8, kvq::kQ4}) {
            const uint64_t row = uint64_t(kvq::row_bytes(m));
            const uint64_t seg = kvq::el_fine_segment_bytes(ctx, kStep, row);
            const uint64_t lend = seg - kvq::el_fine_floor(kStep, seg, keep, row, blob);
            std::printf("elastic_fine ctx=%lld %s: segment %.3f GiB/layer, lendable at pos %lld: %.3f GiB/layer\n",
                        (long long) ctx, kvq::name(m), seg / 1073741824.0, (long long) keep, lend / 1073741824.0);
        }
    }
}

// ------------------------------------------------------------------------------------------------------ 6 CLI / defaults
void test_cli() {
    int m = -1;
    CHECK(kvq::parse("fp16", m) && m == kvq::kFp16);
    CHECK(kvq::parse("q8", m) && m == kvq::kQ8);
    CHECK(kvq::parse("q4", m) && m == kvq::kQ4);
    for (const char* bad : {"", "FP16", "Q8", "q5", "int8", "q8 ", "fp32", "0", "1"}) {
        int k = 7;
        CHECK(!kvq::parse(bad, k) && k == 7);
    }
    CHECK(!kvq::parse(nullptr, m));
    CHECK(std::strcmp(kvq::name(kvq::kFp16), "fp16") == 0 && std::strcmp(kvq::name(kvq::kQ8), "q8") == 0 &&
          std::strcmp(kvq::name(kvq::kQ4), "q4") == 0);
    std::string err;
    int r = -1;
    CHECK(kvq::resolve(0, false, nullptr, r, err) && r == 0);              // default: fp16
    CHECK(kvq::resolve(0, false, "", r, err) && r == 0);                   // empty env: ignored
    CHECK(kvq::resolve(0, false, "q8", r, err) && r == 1);                 // env applies when not explicit
    CHECK(kvq::resolve(0, false, "q4", r, err) && r == 2);
    CHECK(kvq::resolve(0, true, "q4", r, err) && r == 0);                  // explicit --kv-cache-quant fp16 wins
    CHECK(kvq::resolve(1, true, "fp16", r, err) && r == 1);
    CHECK(!kvq::resolve(0, false, "q3", r, err) && !err.empty());          // a bad env value refuses
    err.clear();
    CHECK(!kvq::resolve(1, true, "bad", r, err) && !err.empty());
    err.clear();
    CHECK(!kvq::resolve(3, true, nullptr, r, err) && !err.empty());        // a bad option refuses
    const DsaCache c{};
    CHECK(c.latent_quant == 0);                                            // fp16 default layout
    // fp16 mode stores the plain F16 bits: quantize_row(fp16) == float_to_half per element (the legacy write)
    const std::vector<float> x = make_rows(4, true, 9u);
    std::vector<uint8_t> b(1024);
    for (int rr = 0; rr < 4; ++rr) {
        kvq::quantize_row(x.data() + size_t(rr) * kLatent, b.data(), kvq::kFp16);
        bool same = true;
        for (int j = 0; j < kLatent; ++j) {
            uint16_t h; std::memcpy(&h, b.data() + 2 * j, 2);
            same = same && h == kvq::float_to_half(x[size_t(rr) * kLatent + j]);
            same = same && kvq::dequant(b.data(), kvq::kFp16, j) == kvq::half_to_float(h);
        }
        CHECK(same);
    }
}

}  // namespace

int main() {
    test_layout();
    test_f16();
    test_accuracy();
    test_roundtrip_idempotence();
    test_elastic();
    test_cli();
    if (failures) { std::fprintf(stderr, "strata-glm-kv-quant-test: %d FAILED\n", failures); return 1; }
    std::printf("strata-glm-kv-quant-test: all checks passed\n");
    return 0;
}
