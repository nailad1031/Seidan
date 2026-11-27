// src/glm/prefix_image_test.cpp - host test of include/strata/glm/prefix_image.hpp (GLMNEXT-1 W7-P0PREP). No GPU.
//
//   strata-glm-prefix-image-test [scratch dir]      (default: the current directory; files are created, never reused)
//
// 1. the tiny vector: the same bytes as glmnext reviews/p0_prefix_20261116/test_p0_prefix.py (whole-file sha256 below);
// 2. the incremental SHA-256 equals rank_sha256 at the block-boundary lengths;
// 3. the reader rejects every structural corruption the Python reader rejects;
// 4. prefix_image_check_layout: exact array set, dtype / shape, finiteness, mpos / raw tail meta, NextN rules, capacity.
#include "strata/glm/prefix_image.hpp"
#include "strata/glm/rank_snapshot.hpp"

#include <chrono>
#include <cstdio>
#include <random>

using namespace strata::glm;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
// test_p0_prefix.py TinyFormat.test_tiny_vector (tiny_vector.sha256 in that directory)
const char* kTinySha256 = "1bd07283240ad635f5568ad2bd5eb52f0f9d77050091ba0803f3a2a62b54ee02";

std::vector<uint8_t> slurp(const std::string& p) {
    std::vector<uint8_t> b; std::FILE* f = prefix_detail::open_file(p, "rb"); if (!f) return b;
    uint8_t buf[65536]; size_t n; while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
    std::fclose(f); return b;
}
bool spit(const std::string& p, const std::vector<uint8_t>& b) {
    std::FILE* f = prefix_detail::open_file(p, "wb"); if (!f) return false;
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size(); std::fclose(f); return ok;
}
uint16_t f16(float x) {   // exact for the small values used here
    if (x == 0) return 0;
    uint32_t u; std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000; const int e = int((u >> 23) & 255) - 127 + 15; const uint32_t m = (u >> 13) & 0x3FF;
    return uint16_t(s | (uint32_t(e) << 10) | m);
}
PrefixImage tiny() {
    PrefixImage t;
    const int32_t ids[5] = {1, 2, 3, 4, 5};
    t.meta = {{"position", "5"}, {"mpos", "0"}, {"nextn", "0"}, {"raw_rows", "5"}, {"raw_begin", "0"},
              {"tokens_sha256", prefix_tokens_sha256(ids, 5)}, {"producer", "test"}, {"layout", "prod-v1"}};
    auto& a = t.put("a", "f32", {2, 3});
    for (int i = 0; i < 6; ++i) { const float v = 0.5f * float(i); std::memcpy(a.data.data() + 4 * i, &v, 4); }
    auto& b = t.put("b/c", "f16", {4});
    const float bv[4] = {1, -2, 0.5f, 3};
    for (int i = 0; i < 4; ++i) { const uint16_t h = f16(bv[i]); std::memcpy(b.data.data() + 2 * i, &h, 2); }
    return t;
}
PrefixLayout small_layout(bool nextn) {
    PrefixLayout l; l.kda = {0, 1}; l.mla = {3}; l.nextn = nextn;
    l.kda_heads = 2; l.kda_dim = 4; l.kda_inner = 8; l.latent = 8; l.idx = 4; l.embd = 8; l.vocab = 16;
    return l;
}
PrefixImage model_image(int64_t n, bool nextn, const PrefixLayout& l) {
    PrefixImage m;
    std::vector<int32_t> ids(size_t(n), 7);
    const int64_t R = std::min<int64_t>(8, n);
    m.meta = {{"position", std::to_string(n)}, {"mpos", nextn ? std::to_string(n) : "0"}, {"nextn", nextn ? "1" : "0"},
              {"raw_rows", std::to_string(R)}, {"raw_begin", std::to_string(n - R)},
              {"tokens_sha256", prefix_tokens_sha256(ids.data(), ids.size())}, {"producer", "test"}, {"layout", "prod-v1"}};
    for (int L : l.kda) {
        m.put("kda/" + std::to_string(L) + "/state", "f32", {l.kda_heads, l.kda_dim, l.kda_dim});
        m.put("kda/" + std::to_string(L) + "/hist", "f32", {3, 3, l.kda_inner});
    }
    std::vector<int> mla = l.mla; if (nextn) mla.push_back(45);
    for (int L : mla) {
        const std::string p = "mla/" + std::to_string(L) + "/";
        m.put(p + "latent", "f16", {n, l.latent}); m.put(p + "pooled", "f16", {n / 4, l.idx});
        m.put(p + "raw_key", "f16", {R, l.idx}); m.put(p + "raw_gate", "f16", {R, l.idx});
    }
    if (nextn) m.put("hprev", "f32", {l.embd});
    m.put("logits", "f32", {l.vocab});
    return m;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? std::string(argv[1]) + "/" : std::string();
    const std::string stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    auto path = [&](const char* name) { return dir + "pfx-test-" + stamp + "-" + name + ".p0img"; };
    std::string err;

    // 1. tiny vector
    const std::string tp = path("tiny");
    check(prefix_image_write(tp, tiny(), err), "write tiny");
    const auto raw = slurp(tp);
    check(raw.size() == 4096 + 64 + 8, "tiny size 4168");
    check(prefix_sha256(raw.data(), raw.size()) == kTinySha256, "tiny bytes == the Python writer's (sha256)");
    PrefixImage back;
    check(prefix_image_read(tp, back, err), "read tiny");
    check(back.meta == tiny().meta && back.arrays.size() == 2 && back.arrays[0].data == tiny().arrays[0].data &&
          back.arrays[1].data == tiny().arrays[1].data && back.arrays[1].shape == std::vector<int64_t>{4}, "tiny round trip");
    check(!prefix_image_write(tp, tiny(), err), "write refuses to overwrite");

    // 2. SHA-256
    std::mt19937 rng(1);
    bool same = true;
    for (size_t n : {0, 1, 55, 56, 63, 64, 65, 127, 128, 1000, 100000}) {
        std::vector<uint8_t> b(n); for (auto& x : b) x = uint8_t(rng());
        PrefixSha256 s; s.update(b.data(), n / 3); s.update(b.data() + n / 3, n - n / 3);
        same = same && s.hex() == rank_sha256(b) && prefix_sha256(b.data(), n) == rank_sha256(b);
    }
    check(same, "incremental sha256 == rank_sha256 (0..100000 bytes, split updates)");
    check(prefix_sha256("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256(abc) FIPS vector");

    // 3. corruption
    const uint64_t hlen = raw[8] | (uint64_t(raw[9]) << 8);
    const std::string header(raw.begin() + 16, raw.begin() + 16 + long(hlen));
    auto with_header = [&](const std::string& from, const std::string& to) {
        std::string h = header; const size_t at = h.find(from);
        if (at == std::string::npos || from.size() != to.size()) return std::vector<uint8_t>();
        h.replace(at, from.size(), to);
        std::vector<uint8_t> b(raw); std::memcpy(b.data() + 16, h.data(), h.size()); return b;
    };
    std::vector<std::pair<const char*, std::vector<uint8_t>>> bad;
    { auto b = raw; b[0] = 'X'; bad.push_back({"magic", b}); }
    { auto b = raw; b[4096] ^= 1; bad.push_back({"payload flip", b}); }
    { auto b = raw; b.pop_back(); bad.push_back({"truncated", b}); }
    { auto b = raw; b.push_back(0); bad.push_back({"trailing", b}); }
    { auto b = raw; b[4095] = 1; bad.push_back({"header padding", b}); }
    { auto b = raw; b[4096 + 30] = 1; bad.push_back({"array padding", b}); }
    { auto b = raw; b[13] = 0x40; bad.push_back({"header length", b}); }
    bad.push_back({"schema", with_header("prefix-image.v1", "prefix-image.v2")});
    bad.push_back({"shape bytes", with_header(" 2x3 ", " 2x4 ")});
    bad.push_back({"byte count", with_header(" 24 ", " 28 ")});
    bad.push_back({"dtype", with_header(" f16 ", " f64 ")});
    bad.push_back({"duplicate meta", with_header("meta producer test", "meta mpos 0xxxxxxx")});
    for (auto& [label, bytes] : bad) {
        const std::string p = path("bad");
        const bool wrote = !bytes.empty() && spit(p + label[0] + std::to_string(bytes.size()), bytes);
        PrefixImage x;
        const bool rejected = wrote && !prefix_image_read(p + label[0] + std::to_string(bytes.size()), x, err);
        check(rejected, (std::string("reject ") + label).c_str());
    }

    // 4. layout
    const auto lay = small_layout(true);
    bool ignored = true;
    auto good = model_image(13, true, lay);
    check(prefix_image_check_layout(good, lay, 64, &ignored, err) == 13 && !ignored, "layout: complete image accepted");
    auto lay_off = small_layout(false);
    check(prefix_image_check_layout(good, lay_off, 64, &ignored, err) == 13 && ignored, "layout: NextN state into an engine without NextN is ignored");
    auto no_nextn = model_image(13, false, lay);
    check(prefix_image_check_layout(no_nextn, lay, 64, &ignored, err) < 0, "layout: engine with NextN needs NextN state");
    check(prefix_image_check_layout(no_nextn, lay_off, 64, &ignored, err) == 13, "layout: no NextN on both sides");
    check(prefix_image_check_layout(good, lay, 12, &ignored, err) < 0, "layout: capacity");
    { auto m = good; m.set("mpos", "12"); check(prefix_image_check_layout(m, lay, 64, &ignored, err) < 0, "layout: mpos"); }
    { auto m = good; m.set("raw_begin", "4"); check(prefix_image_check_layout(m, lay, 64, &ignored, err) < 0, "layout: raw tail meta"); }
    { auto m = good; m.arrays.pop_back(); check(prefix_image_check_layout(m, lay, 64, &ignored, err) == 13, "layout: logits optional"); }
    { auto m = good; m.arrays.erase(m.arrays.begin()); check(prefix_image_check_layout(m, lay, 64, &ignored, err) < 0, "layout: missing array"); }
    { auto m = good; m.arrays[0].shape = {2, 4, 2}; check(prefix_image_check_layout(m, lay, 64, &ignored, err) < 0, "layout: shape"); }
    { auto m = good; uint16_t inf = 0x7C00; auto* a = const_cast<PrefixArray*>(m.find("mla/45/latent"));
      std::memcpy(a->data.data() + 6, &inf, 2); check(prefix_image_check_layout(m, lay, 64, &ignored, err) < 0, "layout: nonfinite f16"); }
    { auto m = good; float nan = std::nanf(""); auto* a = const_cast<PrefixArray*>(m.find("hprev"));
      std::memcpy(a->data.data(), &nan, 4); check(prefix_image_check_layout(m, lay, 64, &ignored, err) < 0, "layout: nonfinite f32"); }
    auto three = model_image(3, true, lay);
    check(prefix_image_check_layout(three, lay, 64, &ignored, err) == 3 && three.find("mla/3/pooled")->data.empty(),
          "layout: n=3 (no completed pool, 3 raw rows)");
    const std::string mp = path("model");
    PrefixImage mb;
    check(prefix_image_write(mp, three, err) && prefix_image_read(mp, mb, err) &&
          prefix_image_check_layout(mb, lay, 64, &ignored, err) == 3, "layout: zero-byte array written and read");

    // 5. GLMNEXT-26 W239 build 5 Part 3: put(zero_init), check_finite = false, the byte count check, PrefixBufferPool,
    //    and (W238 M4) PrefixBytes::resize after reserve is O(1) in Release (1 GiB within a few ms).
    {
        PrefixImage u = tiny();                      // the tiny vector built with zero_init = false: same file bytes
        PrefixImage v;
        v.meta = u.meta;
        for (const auto& a : u.arrays) {
            auto& w = v.put(a.name, a.dtype, a.shape, false);
            check(w.data.size() == a.data.size(), "W239 put(zero_init=false): size of the shape");
            std::memcpy(w.data.data(), a.data.data(), a.data.size());
        }
        const std::string pu = path("uninit");
        PrefixImage back2;
        check(prefix_image_write(pu, v, err) && prefix_sha256(slurp(pu).data(), slurp(pu).size()) == kTinySha256 &&
              prefix_image_read(pu, back2, err) && back2.arrays[0].data == u.arrays[0].data &&
              back2.arrays[1].data == u.arrays[1].data, "W239 put(zero_init=false) + full write: tiny vector sha256, round trip");
        PrefixImage z;
        auto& za = z.put("z", "f32", {1000});
        bool zero = true;
        for (uint8_t c : za.data) zero = zero && c == 0;
        check(zero && za.data.size() == 4000, "W239 put(zero_init=true default): zeroed (resize + memset)");
    }
    {
        check(prefix_image_check_layout(good, lay, 64, &ignored, err, false) == 13, "W239 check_finite=false: complete image, same n");
        check(prefix_image_check_layout(three, lay, 64, &ignored, err, false) == 3, "W239 check_finite=false: n=3");
        { auto m = good; m.set("mpos", "12"); check(prefix_image_check_layout(m, lay, 64, &ignored, err, false) < 0, "W239 check_finite=false: mpos still refused"); }
        { auto m = good; m.set("layout", "prod-v2"); check(prefix_image_check_layout(m, lay, 64, &ignored, err, false) < 0, "W239 check_finite=false: meta still refused"); }
        { auto m = good; m.arrays.erase(m.arrays.begin()); check(prefix_image_check_layout(m, lay, 64, &ignored, err, false) < 0, "W239 check_finite=false: missing array still refused"); }
        { auto m = good; m.arrays[0].shape = {2, 4, 2}; check(prefix_image_check_layout(m, lay, 64, &ignored, err, false) < 0, "W239 check_finite=false: shape still refused"); }
        { auto m = good; m.arrays[1].dtype = "f16"; check(prefix_image_check_layout(m, lay, 64, &ignored, err, false) < 0, "W239 check_finite=false: dtype still refused"); }
        for (bool cf : {true, false}) {               // W238 S8: the byte count, in both modes
            auto m = good; m.arrays[0].data.pop_back();
            err.clear();
            check(prefix_image_check_layout(m, lay, 64, &ignored, err, cf) < 0 && err.find("bytes of") != std::string::npos,
                  cf ? "W239 S8 short array refused (check_finite=true)" : "W239 S8 short array refused (check_finite=false)");
            auto m2 = good; m2.arrays[0].data.push_back(0);
            check(prefix_image_check_layout(m2, lay, 64, &ignored, err, cf) < 0, cf ? "W239 S8 long array refused (true)" : "W239 S8 long array refused (false)");
        }
        { auto m = good; uint16_t inf = 0x7C00; auto* a = const_cast<PrefixArray*>(m.find("mla/45/latent"));
          std::memcpy(a->data.data() + 6, &inf, 2);
          check(prefix_image_check_layout(m, lay, 64, &ignored, err, true) < 0 &&
                prefix_image_check_layout(m, lay, 64, &ignored, err, false) == 13, "W239 nonfinite f16: refused with true, passes with false (the skip)"); }
        { auto m = good; float nan = std::nanf(""); auto* a = const_cast<PrefixArray*>(m.find("hprev"));
          std::memcpy(a->data.data(), &nan, 4);
          check(prefix_image_check_layout(m, lay, 64, &ignored, err) < 0 &&
                prefix_image_check_layout(m, lay, 64, &ignored, err, false) == 13, "W239 nonfinite f32: refused by default, passes with false"); }
    }
    {
        PrefixBufferPool pool;
        PrefixImage a;
        a.arrays.push_back(PrefixArray{"x", "f32", {256}, pool.take("x", 1024, false)});
        a.arrays.push_back(PrefixArray{"y", "f16", {64}, pool.take("y", 128, true)});
        std::memset(a.arrays[0].data.data(), 0xFF, 1024);   // NaN bit patterns left in the buffer
        std::memset(a.arrays[1].data.data(), 0xFF, 128);
        const uint8_t* px = a.arrays[0].data.data();
        a.meta = {{"k", "v"}};
        pool.recycle(a);
        check(a.arrays.empty() && a.meta.empty() && pool.bufs.size() == 2 && pool.bufs["x"].empty() &&
              pool.bufs["x"].capacity() >= 1024 && pool.capacity_bytes() >= 1024 + 128, "W239 pool: recycle keeps capacity, size 0");
        PrefixBytes t = pool.take("x", 512, false);
        check(t.size() == 512 && t.data() == px && pool.bufs.count("x") == 0, "W239 pool: take smaller reuses the buffer (no allocation)");
        PrefixBytes t0 = pool.take("y", 128, true);
        bool zero = t0.size() == 128;
        for (uint8_t c : t0) zero = zero && c == 0;
        check(zero, "W239 pool: take(zero_init=true) clears a reused 0xFF buffer (memset)");
        PrefixImage b;
        b.arrays.push_back(PrefixArray{"x", "f32", {128}, std::move(t)});
        b.arrays.push_back(PrefixArray{"y", "f16", {64}, std::move(t0)});
        pool.recycle(b);
        PrefixBytes big = pool.take("x", 4096, false);
        check(big.size() == 4096 && big.capacity() == 4096, "W239 pool: take larger allocates exactly the bytes (old one freed)");
        PrefixImage c;
        c.arrays.push_back(PrefixArray{"x", "f32", {1024}, std::move(big)});
        c.arrays.push_back(PrefixArray{"e", "f32", {0}, PrefixBytes()});   // capacity 0: not kept
        pool.recycle(c);
        check(pool.bufs.count("e") == 0 && pool.bufs["x"].capacity() == 4096, "W239 pool: zero-capacity arrays are not kept");
        pool.max_bytes = 4096;                        // W238 M5: over the cap -> the largest buffers dropped first
        pool.trim();
        check(pool.capacity_bytes() <= 4096 && pool.bufs.count("x") == 0 && pool.bufs.count("y") == 1, "W239 M5 pool: trim drops the largest first");
        PrefixImage d;
        d.arrays.push_back(PrefixArray{"x", "f32", {2048}, pool.take("x", 8192, false)});
        pool.recycle(d);                              // recycle trims too
        check(pool.capacity_bytes() <= 4096, "W239 M5 pool: recycle trims to max_bytes");
        pool.clear();
        check(pool.bufs.empty() && pool.capacity_bytes() == 0, "W239 pool: clear");
    }
    {
        // W238 M4: 1 GiB reserve + resize.  The allocator's default-init construct must compile to nothing (no loop over
        // 2^30 bytes); judged in Release builds only (NDEBUG).  std::vector<uint8_t>::resize (value-init) for reference.
        using Clock = std::chrono::steady_clock;
        const size_t G = size_t(1) << 30;
        auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            PrefixBytes pb;
            pb.reserve(G);
            const auto t0 = Clock::now();
            pb.resize(G);
            const auto t1 = Clock::now();
            best = std::min(best, ms(t0, t1));
            pb[G - 1] = 1;                            // keep the vector alive past the timed call
            if (pb[G - 1] != 1) best = 1e30;
        }
        PrefixBufferPool pool;
        {
            PrefixImage im;
            im.arrays.push_back(PrefixArray{"big", "f16", {int64_t(G / 2)}, pool.take("big", G, false)});
            std::memset(im.arrays[0].data.data(), 0x11, 4096);
            pool.recycle(im);
        }
        const auto p0 = Clock::now();
        PrefixBytes again = pool.take("big", G, false);
        const auto p1 = Clock::now();
        const double take_ms = ms(p0, p1);
        double ref_ms = 0;
        {
            std::vector<uint8_t> rv;
            rv.reserve(G);
            const auto r0 = Clock::now();
            rv.resize(G);
            const auto r1 = Clock::now();
            ref_ms = ms(r0, r1);
            if (rv[G - 1] != 0) ref_ms = -1;
        }
        std::printf("W239 M4 timing: PrefixBytes 1 GiB reserve + resize best of 3 %.4f ms; pool.take(1 GiB, reused) %.4f ms; "
                    "std::vector<uint8_t> resize (value-init, reference) %.1f ms\n", best, take_ms, ref_ms);
#ifdef NDEBUG
        check(best < 5.0, "W239 M4: PrefixBytes 1 GiB resize after reserve within 5 ms (O(1), Release)");
        check(take_ms < 5.0 && again.size() == G, "W239 M4: pool.take of a kept 1 GiB buffer within 5 ms (Release)");
#else
        std::printf("note W239 M4 timing not judged (not a Release build)\n");
#endif
    }

    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
