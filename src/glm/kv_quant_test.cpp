// src/glm/kv_quant_test.cpp - strata-glm-kv-quant-test: host-only checks of the opt-in MLA latent KV cache
// quantization (include/strata/glm/kv_quant.hpp).  No GPU, no model.
//
//  1. layout: bytes per row, 32-byte strides, latent bytes at 128K / 256K (arithmetic for 13 caches; production has 12 MLA
//     caches = 11 trunk + NextN)
//  2. F16 conversion: the host float_to_half is IEEE RNE (exhaustive half round trip, ties, subnormals, overflow)
//  3. q8 / q4 round trip on realistic latent rows (Gaussian x per-channel gain, plus outlier channels): max abs error,
//     RMSE, SQNR, cosine; and the attention-level effect on one head (softmax KL, o_lat cosine) vs the fp16 cache
//  4. export -> import idempotence (quantize(f16(dequantize(row))) == row), the PrefixImage interoperability path
//  5. elastic_fine / W14 context segment math with the quantized strides (fp16 == the legacy formula)
//  6. CLI / env parsing and resolution, fp16 default invariance (EngineOptions, DsaCache defaults)
//  7. native KV native q8 / q4 PrefixImage rows (latent_format, row_valid on every quantizer output, the 11 trunk +
//     NextN latents through prefix_image_check_layout of an engine layout and back byte for byte, vs the F16 path)
#include "strata/glm/kv_quant.hpp"
#include "strata/glm/dsa.hpp"
#include "strata/glm/prefix_image.hpp"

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

// ------------------------------------------------------------------------------------------------------ 7 Phase 3 unpack
/// Host parity check for the 4-byte Q8 / 2-byte Q4 bit extraction used in Phase 3 of dsa_attn_partial_v2_q_kernel
/// (and dsa_attn_partial_q_kernel) against kvq::dequant(row, mode, 4*tid + k) across all 128 threads and 16 groups,
/// plus Phase 1 lane indexing (d = lane + 32*k) and 256K row-offset arithmetic.
void test_phase3_vector_unpack() {
    for (int mode : {kvq::kQ8, kvq::kQ4}) {
        const int64_t rb = kvq::row_bytes(mode);
        const int so = kvq::scale_offset(mode);
        CHECK((mode == kvq::kQ8 ? rb % 4 == 0 : rb % 2 == 0) && so % 2 == 0);
        // 256K end-of-context byte offset fits safely in int64_t without overflow
        const int64_t end_off = int64_t(262143) * rb;
        CHECK(end_off > 0 && end_off / rb == 262143);

        // Build diverse quantized rows: realistic outlier rows + synthetic rows covering all Q8/Q4 codes & signed-zero scales
        std::vector<uint8_t> rows;
        const std::vector<float> x = make_rows(16, true, mode == kvq::kQ8 ? 101u : 202u);
        (void) quant_cache(x, mode, &rows);

        const size_t base_rows = rows.size() / size_t(rb);
        const size_t extra_rows = 3;
        rows.resize((base_rows + extra_rows) * size_t(rb), 0);
        // Extra row 0: all-zero codes, alternating +0.0 and -0.0 F16 scales
        uint8_t* r0 = rows.data() + base_rows * size_t(rb);
        for (int g = 0; g < kvq::kGroups; ++g) {
            const uint16_t sc = (g & 1) ? 0x8000u : 0x0000u;
            std::memcpy(r0 + so + 2 * g, &sc, 2);
        }
        // Extra row 1: exhaustive Q8 int8 codes [-127..127] or Q4 nibbles [0..15] across all 16 groups
        uint8_t* r1 = rows.data() + (base_rows + 1) * size_t(rb);
        for (int g = 0; g < kvq::kGroups; ++g) {
            const uint16_t sc = kvq::float_to_half((g & 1) ? -0.125f * float(g + 1) : 0.25f * float(g + 1));
            std::memcpy(r1 + so + 2 * g, &sc, 2);
        }
        if (mode == kvq::kQ8) {
            for (int j = 0; j < kLatent; ++j) r1[j] = uint8_t(int8_t((j % 255) - 127));
        } else {
            for (int b = 0; b < kLatent / 2; ++b) {
                const uint8_t lo = uint8_t((2 * b) & 15);
                const uint8_t hi = uint8_t((2 * b + 1) & 15);
                r1[b] = uint8_t(lo | (hi << 4));
            }
        }
        // Extra row 2: extreme negative codes (-127 / nibble 0 = -8) and positive codes (+127 / nibble 15 = +7)
        uint8_t* r2 = rows.data() + (base_rows + 2) * size_t(rb);
        for (int g = 0; g < kvq::kGroups; ++g) {
            const uint16_t sc = kvq::float_to_half(g == 0 ? 512.0f : -0.00390625f);
            std::memcpy(r2 + so + 2 * g, &sc, 2);
        }
        if (mode == kvq::kQ8) {
            for (int j = 0; j < kLatent; ++j) r2[j] = uint8_t(int8_t((j & 1) ? 127 : -127));
        } else {
            for (int b = 0; b < kLatent / 2; ++b) r2[b] = uint8_t((b & 1) ? 0x0Fu : 0xF0u);
        }

        const size_t total_rows = base_rows + extra_rows;
        int mismatches = 0;
        for (size_t r = 0; r < total_rows; ++r) {
            const uint8_t* row = rows.data() + r * size_t(rb);
            // Phase 3: 128 threads, each extracts 4 consecutive features in group g = tid >> 3
            for (int tid = 0; tid < 128; ++tid) {
                const int g = tid >> 3;
                uint16_t sc_bits = 0;
                std::memcpy(&sc_bits, row + so + 2 * g, 2);
                const float dg = kvq::half_to_float(sc_bits);
                float unpacked[4];
                if (mode == kvq::kQ8) {
                    uint32_t w = 0;
                    std::memcpy(&w, row + tid * 4, 4);
                    unpacked[0] = kvq::q8_value(int8_t(w & 0xFFu), dg);
                    unpacked[1] = kvq::q8_value(int8_t((w >> 8) & 0xFFu), dg);
                    unpacked[2] = kvq::q8_value(int8_t((w >> 16) & 0xFFu), dg);
                    unpacked[3] = kvq::q8_value(int8_t(w >> 24), dg);
                } else {
                    uint16_t w16 = 0;
                    std::memcpy(&w16, row + tid * 2, 2);
                    const uint32_t w = w16;
                    unpacked[0] = kvq::q4_value(int(w & 15u), dg);
                    unpacked[1] = kvq::q4_value(int((w >> 4) & 15u), dg);
                    unpacked[2] = kvq::q4_value(int((w >> 8) & 15u), dg);
                    unpacked[3] = kvq::q4_value(int((w >> 12) & 15u), dg);
                }
                for (int k = 0; k < 4; ++k) {
                    const int j = 4 * tid + k;
                    if (g != j / kvq::kGroup) ++mismatches;
                    const float ref = kvq::dequant(row, mode, j);
                    if (float_bits(unpacked[k]) != float_bits(ref)) ++mismatches;
                }
            }
            // Phase 1: 32 lanes x 16 groups, d = lane + 32 * k
            for (int k = 0; k < kvq::kGroups; ++k) {
                uint16_t sc_bits = 0;
                std::memcpy(&sc_bits, row + so + 2 * k, 2);
                const float dk = kvq::half_to_float(sc_bits);
                for (int lane = 0; lane < 32; ++lane) {
                    const int d = lane + 32 * k;
                    float xval;
                    if (mode == kvq::kQ8) {
                        xval = kvq::q8_value(int8_t(row[d]), dk);
                    } else {
                        const uint8_t b = row[d >> 1];
                        xval = kvq::q4_value((d & 1) ? (b >> 4) : (b & 15), dk);
                    }
                    if (float_bits(xval) != float_bits(kvq::dequant(row, mode, d))) ++mismatches;
                }
            }
        }
        CHECK(mismatches == 0);
    }
}

// ------------------------------------------------------------------------------------------------------ 7 native KV
void test_native_rows() {
    CHECK(std::strcmp(kvq::latent_format(kvq::kQ8), "kvq-g32-f16scale-v1") == 0);
    CHECK(std::strcmp(kvq::latent_format(kvq::kQ4), "kvq-g32-f16scale-v1") == 0);
    CHECK(std::strcmp(kvq::latent_format(kvq::kFp16), "") == 0);
    // every quantizer output row is valid (also all-zero rows, outliers), q8 never produces 0x80
    for (int m : {kvq::kQ8, kvq::kQ4}) {
        const std::vector<float> x = make_rows(4096, true, 31u);
        std::vector<uint8_t> b;
        (void) quant_cache(x, m, &b);
        const size_t rb = size_t(kvq::row_bytes(m));
        int64_t bad = 0;
        for (int r = 0; r < 4096; ++r) bad += !kvq::row_valid(b.data() + size_t(r) * rb, m);
        CHECK(bad == 0);
        std::vector<float> z(kLatent, 0.0f), big(kLatent, 0.0f);
        for (int j = 0; j < kLatent; j += 7) big[j] = (j % 2 ? -1.0f : 1.0f) * 60000.0f;
        std::vector<uint8_t> row(rb);
        kvq::quantize_row(z.data(), row.data(), m);
        CHECK(kvq::row_valid(row.data(), m));
        kvq::quantize_row(big.data(), row.data(), m);
        CHECK(kvq::row_valid(row.data(), m));
        if (m == kvq::kQ8) CHECK(std::memchr(row.data(), 0x80, kLatent) == nullptr);
    }
    CHECK(!kvq::row_valid(std::vector<uint8_t>(1024, 0).data(), kvq::kFp16));
    CHECK(!kvq::row_valid(std::vector<uint8_t>(1024, 0).data(), 3));
    // the engine layout (34 KDA, 11 trunk MLA + NextN, real geometry but n small): native rows go through the layout
    // check and come back byte for byte (the bit-exact restore the engine's plain H2D gives); the F16 path does not
    const int64_t n = 517;
    PrefixLayout lay;
    for (int il = 0; il < 45; ++il) (il % 4 == 3 && lay.mla.size() < 11 ? lay.mla : lay.kda).push_back(il);
    lay.nextn = true;
    lay.kda_heads = 2; lay.kda_dim = 4; lay.kda_inner = 8; lay.embd = 8; lay.vocab = 16;   // small KDA / hprev (bytes only)
    for (int m : {kvq::kQ8, kvq::kQ4}) {
        lay.kv_quant = m;
        lay.latent_row_bytes = kvq::row_bytes(m);
        const size_t rb = size_t(kvq::row_bytes(m));
        std::vector<int> mla = lay.mla;
        mla.push_back(kPrefixNextN);
        std::vector<std::vector<uint8_t>> device(mla.size());   // the "device" latent caches
        PrefixImage img;
        std::vector<int32_t> ids(size_t(n), 5);
        const int64_t R = std::min<int64_t>(8, n);
        img.meta = {{"position", std::to_string(n)}, {"mpos", std::to_string(n)}, {"nextn", "1"}, {"raw_rows", std::to_string(R)},
                    {"raw_begin", std::to_string(n - R)}, {"tokens_sha256", prefix_tokens_sha256(ids.data(), ids.size())},
                    {"producer", "test"}, {"layout", "prod-v1"}, {"kv_cache_quant", kvq::name(m)},
                    {"latent_row_bytes", std::to_string(rb)}, {"latent_format", kvq::latent_format(m)}};
        for (int L : lay.kda) {
            img.put("kda/" + std::to_string(L) + "/state", "f32", {lay.kda_heads, lay.kda_dim, lay.kda_dim});
            img.put("kda/" + std::to_string(L) + "/hist", "f32", {3, 3, lay.kda_inner});
        }
        for (size_t k = 0; k < mla.size(); ++k) {
            (void) quant_cache(make_rows(int(n), true, 100u + uint32_t(k) + uint32_t(m) * 50u), m, &device[k]);
            const std::string p = "mla/" + std::to_string(mla[k]) + "/";
            auto& a = img.put(p + "latent", "u8", {n, int64_t(rb)}, false);
            std::memcpy(a.data.data(), device[k].data(), a.data.size());       // export: one D2H of the stored rows
            img.put(p + "pooled", "f16", {n / 4, lay.idx});
            img.put(p + "raw_key", "f16", {R, lay.idx});
            img.put(p + "raw_gate", "f16", {R, lay.idx});
        }
        img.put("hprev", "f32", {lay.embd});
        img.put("logits", "f32", {lay.vocab});
        bool ignored = true;
        std::string err;
        CHECK(prefix_image_check_layout(img, lay, 4096, &ignored, err) == n && !ignored);
        CHECK(prefix_image_check_layout(img, lay, 4096, &ignored, err, false) == n);
        int64_t same = 0, f16_same_rows = 0;
        std::vector<uint16_t> f16row(kLatent);
        std::vector<float> back(kLatent);
        std::vector<uint8_t> again(rb);
        for (size_t k = 0; k < mla.size(); ++k) {
            const PrefixArray* a = img.find("mla/" + std::to_string(mla[k]) + "/latent");
            std::vector<uint8_t> restored(a->data.begin(), a->data.end());   // import: one H2D of the same bytes
            same += restored == device[k];
            for (int64_t r = 0; r < n; ++r) {                                 // the F16 image path: F16 image, re-quantized
                const uint8_t* row = device[k].data() + size_t(r) * rb;
                kvq::dequant_row_f16(row, m, f16row.data());
                for (int j = 0; j < kLatent; ++j) back[j] = kvq::half_to_float(f16row[j]);
                kvq::quantize_row(back.data(), again.data(), m);
                f16_same_rows += std::memcmp(row, again.data(), rb) == 0;
            }
        }
        std::printf("native %s: %lld / %zu caches byte-identical after export -> import (n=%lld); F16 path: %lld / %lld rows identical\n",
                    kvq::name(m), (long long) same, mla.size(), (long long) n, (long long) f16_same_rows,
                    (long long) (n * int64_t(mla.size())));
        CHECK(same == int64_t(mla.size()));
        // a native image of this engine's layout is refused by an engine of the other mode / fp16
        PrefixLayout other = lay;
        other.kv_quant = m == kvq::kQ8 ? kvq::kQ4 : kvq::kQ8;
        other.latent_row_bytes = kvq::row_bytes(other.kv_quant);
        CHECK(prefix_image_check_layout(img, other, 4096, &ignored, err) < 0);
        other.kv_quant = kvq::kFp16;
        other.latent_row_bytes = 1024;
        CHECK(prefix_image_check_layout(img, other, 4096, &ignored, err) < 0);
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
    test_phase3_vector_unpack();
    test_native_rows();                        // native KV
    if (failures) { std::fprintf(stderr, "strata-glm-kv-quant-test: %d FAILED\n", failures); return 1; }
    std::printf("strata-glm-kv-quant-test: all checks passed\n");
    return 0;
}
