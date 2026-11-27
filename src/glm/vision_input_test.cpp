// GLMNEXT-26 W91-IMGCAP / W93-IMGCAPIMPL: host test of load_image_input (GPI1) and image_spans_parallel.
// No CUDA, no model, no engine.
// - The limit is the context (h[2] == ids.size() <= context, h[3] <= h[2]); the old fixed 512 MiB is gone.
// - Every file the R2 loader (996c09ba, kept verbatim below as load_image_input_r2) sees must give the same positions,
//   rows and error text with the new loader (W92 S2 / M3): the default output stays R2's.
// - image_spans_parallel gives exactly image_spans' spans and digests for 1..16 threads (W92 S3, case 1b).
// Writes GPI1 files to a unique temp dir that is removed also on a failure.  The large cases (31 x 1024 rows = 496 MiB,
// under the old cap, and 33 x 1024 = 528 MiB, over it) are opt-in: STRATA_GLM_GPI1_LARGE=1.
#include "vision_input.hpp"
#include "image_signature.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

using namespace strata::glm::serve;
using strata::glm::ImageEmbeddings;
static int checks = 0;
void check(bool ok, const char* what) { ++checks; if (!ok) throw std::runtime_error(what); }
template <class F> std::string error_of(F f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}
namespace fs = std::filesystem;

// The R2 loader verbatim (996c09ba src/glm/vision_input.hpp:9-24), renamed.
inline ImageEmbeddings load_image_input_r2(const std::string& filename,const std::vector<int32_t>& ids) {
    std::ifstream f(std::filesystem::u8path(filename),std::ios::binary|std::ios::ate);
    if(!f)throw std::invalid_argument("cannot open image embedding input");
    const auto bytes=f.tellg();f.seekg(0);
    std::array<uint32_t,8> h{};f.read((char*)h.data(),sizeof(h));
    if(!f || h[0]!=0x31495047u || h[1]!=1 || h[2]!=ids.size() || !h[3] || h[3]>h[2] || h[4]!=4096 || h[5] || h[6] || h[7])
        throw std::invalid_argument("invalid GPI1 image header");
    const uint64_t expected=sizeof(h)+uint64_t(h[2])*4+uint64_t(h[3])*(4+4096*4);
    if(expected>512ull*1024*1024 || bytes<0 || uint64_t(bytes)!=expected)throw std::invalid_argument("invalid image input size");
    std::vector<int32_t> stored(h[2]);f.read((char*)stored.data(),stored.size()*4);
    if(!f || stored!=ids)throw std::invalid_argument("image input does not match prompt token IDs");
    ImageEmbeddings out;out.positions.resize(h[3]);out.rows.resize(size_t(h[3])*4096);
    f.read((char*)out.positions.data(),out.positions.size()*4);f.read((char*)out.rows.data(),out.rows.size()*4);
    if(!f)throw std::invalid_argument("truncated image embeddings");
    return out;
}
// same result and same error text, R2 vs new (context 262144 as in production)
void same_as_r2(const std::string& file, const std::vector<int32_t>& ids, const char* what) {
    ImageEmbeddings a, b;
    const auto ea = error_of([&] { a = load_image_input_r2(file, ids); });
    const auto eb = error_of([&] { b = load_image_input(file, ids, 262144); });
    check(ea == eb, what);
    if (ea.empty())
        check(a.positions == b.positions && a.rows.size() == b.rows.size() &&
              std::memcmp(a.rows.data(), b.rows.data(), a.rows.size() * 4) == 0, what);
}

// ids: `text` plain tokens, then `images` images of `n` rows each (begin, image*n, end), as glm_vision.py writes them.
struct Gpi { std::vector<int32_t> ids, positions; std::vector<float> rows; };
Gpi make(int text, int images, int n) {
    Gpi g;
    for (int i = 0; i < text; ++i) g.ids.push_back(1000 + i);
    for (int k = 0; k < images; ++k) {
        g.ids.push_back(100001);
        for (int t = 0; t < n; ++t) { g.positions.push_back(int32_t(g.ids.size())); g.ids.push_back(100002); }
        g.ids.push_back(100003);
    }
    g.rows.resize(g.positions.size() * 4096);
    for (size_t i = 0; i < g.rows.size(); ++i) g.rows[i] = float(int(i % 997) - 498) / 64.0f;
    return g;
}
// h2/h3: header overrides (0 = the true value); trim: bytes cut from the end; extra: bytes appended; magic: header[0]
void write(const fs::path& p, const Gpi& g, uint32_t h2 = 0, uint32_t h3 = 0, long long trim = 0, int extra = 0,
           uint32_t magic = 0x31495047u) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    const uint32_t h[8] = {magic, 1, h2 ? h2 : uint32_t(g.ids.size()), h3 ? h3 : uint32_t(g.positions.size()), 4096, 0, 0, 0};
    f.write((const char*)h, sizeof h);
    f.write((const char*)g.ids.data(), std::streamsize(g.ids.size() * 4));
    f.write((const char*)g.positions.data(), std::streamsize(g.positions.size() * 4));
    const uint64_t rows = uint64_t(g.rows.size()) * 4 - uint64_t(trim);
    const char* p8 = (const char*)g.rows.data();
    for (uint64_t done = 0; done < rows;) {
        const uint64_t k = (std::min<uint64_t>)(rows - done, 64ull << 20);
        f.write(p8 + done, std::streamsize(k)); done += k;
    }
    for (int i = 0; i < extra; ++i) f.put(0);
}

// spans of the given sizes (a gap of one position between spans, as begin/end markers make them), small width
void parallel_case(const std::vector<int>& sizes, size_t width, const char* what) {
    std::vector<int32_t> pos;
    int32_t p = 7;
    for (int n : sizes) { ++p; for (int t = 0; t < n; ++t) pos.push_back(p++); ++p; }
    std::vector<float> rows(pos.size() * width);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = float(int((i * 2654435761u) % 4093) - 2046) / 128.0f;
    const auto serial = image_spans(pos, rows.data(), width);
    check(serial.size() == sizes.size(), what);
    for (unsigned t : {0u, 1u, 2u, 3u, 8u, 16u, 64u}) {
        const auto par = image_spans_parallel(pos, rows.data(), width, t);
        check(par == serial, what);
        check(image_set_id(par) == image_set_id(serial), what);
    }
}

int main() {
    const fs::path dir = fs::temp_directory_path() /
        ("w93-gpi1-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Rm { fs::path d; ~Rm() { std::error_code ec; fs::remove_all(d, ec); } } rm{dir};   // also on a failure
    try {
        fs::create_directories(dir);
        const auto file = (dir / "a.gpi").u8string();

        // 1. round trip, small (2 images x 3 rows); the same as R2
        auto g = make(5, 2, 3);
        write(file, g);
        auto e = load_image_input(file, g.ids, 4096);
        check(e.positions == g.positions && e.rows == g.rows, "round trip");
        same_as_r2(file, g.ids, "r2 round trip");
        { auto other = g.ids; other[0] ^= 1; same_as_r2(file, other, "r2 ids mismatch"); }
        { auto shorter = g.ids; shorter.pop_back(); same_as_r2(file, shorter, "r2 ids count mismatch"); }
        check(gpi1_max_bytes(262144) == 32ull + 262144ull * 4 + 262144ull * 16388, "max bytes formula");
        check(gpi1_max_bytes(262144) > (4ull << 30) && gpi1_max_bytes(262144) < (4ull << 30) + (3ull << 20), "max bytes 256K");

        // 2. the context is the limit: ids.size() == context passes, one id more than the context is refused
        check(error_of([&] { load_image_input(file, g.ids, g.ids.size() - 1); }) == "image input exceeds the context", "over context");
        check(error_of([&] { load_image_input(file, g.ids, g.ids.size()); }).empty(), "exactly the context");
        // the 2-argument form (opt-in probes) takes the prompt as the limit
        { auto two = load_image_input(file, g.ids); check(two.positions == g.positions && two.rows == g.rows, "two-argument form"); }

        // 3. the old checks stay, with the R2 error text: ids mismatch, header, size, truncation, missing file
        auto other = g.ids; other[0] ^= 1;
        check(error_of([&] { load_image_input(file, other, 4096); }) == "image input does not match prompt token IDs", "ids mismatch");
        write(file, g, 0, uint32_t(g.ids.size() + 1));
        check(error_of([&] { load_image_input(file, g.ids, 4096); }) == "invalid GPI1 image header", "h3 > h2");
        same_as_r2(file, g.ids, "r2 h3 > h2");
        write(file, g, 0, 0, 0, 0, 0x31495048u);
        check(error_of([&] { load_image_input(file, g.ids, 4096); }) == "invalid GPI1 image header", "bad magic");
        same_as_r2(file, g.ids, "r2 bad magic");
        write(file, g, 0, 0, 4);
        check(error_of([&] { load_image_input(file, g.ids, 4096); }) == "invalid image input size", "short file");
        same_as_r2(file, g.ids, "r2 short file");
        write(file, g, 0, 0, 0, 4);
        check(error_of([&] { load_image_input(file, g.ids, 4096); }) == "invalid image input size", "long file");
        same_as_r2(file, g.ids, "r2 long file");
        write(file, g, 0, uint32_t(g.positions.size() - 1));
        check(error_of([&] { load_image_input(file, g.ids, 4096); }) == "invalid image input size", "size vs header");
        same_as_r2(file, g.ids, "r2 size vs header");
        const auto missing = (dir / "missing.gpi").u8string();
        check(error_of([&] { load_image_input(missing, g.ids, 4096); }) == "cannot open image embedding input", "missing file");
        same_as_r2(missing, g.ids, "r2 missing file");

        // 4. a mid-size prompt (4 images x 1024 rows = 64 MiB) is read the same as R2, also at its exact context
        {
            auto m = make(300, 4, 1024);
            write(file, m);
            same_as_r2(file, m.ids, "r2 4 x 1024 (64 MiB)");
            auto b = load_image_input(file, m.ids, m.ids.size());
            check(b.positions == m.positions && std::memcmp(b.rows.data(), m.rows.data(), m.rows.size() * 4) == 0, "4 x 1024 at its context");
            check(error_of([&] { load_image_input(file, m.ids, m.ids.size() - 1); }) == "image input exceeds the context", "4 x 1024 over context");
            // the real width: parallel digests of the 4 spans == serial
            const auto serial = image_spans(b.positions, b.rows.data(), 4096);
            check(serial.size() == 4, "4 spans");
            for (unsigned t : {1u, 2u, 4u, 8u}) check(image_spans_parallel(b.positions, b.rows.data(), 4096, t) == serial, "parallel 4 x 1024");
        }

        // 5. image_spans_parallel == image_spans: no span, 1 / 2 / 17 / 70 spans, unequal sizes, threads 0..64
        parallel_case({}, 16, "parallel empty");
        parallel_case({5}, 16, "parallel 1 span");
        parallel_case({1, 300}, 16, "parallel 2 spans");
        { std::vector<int> s; for (int k = 0; k < 17; ++k) s.push_back(1 + (k * 37) % 61); parallel_case(s, 16, "parallel 17 spans"); }
        { std::vector<int> s; for (int k = 0; k < 70; ++k) s.push_back(1 + (k * 53) % 97); parallel_case(s, 8, "parallel 70 spans"); }
        // the checks of image_spans stay (thrown before any thread starts)
        {
            std::vector<float> r(3 * 4);
            check(error_of([&] { image_spans_parallel({3, 2, 9}, r.data(), 4, 8); }) == "image positions", "parallel unsorted");
            check(error_of([&] { image_spans_parallel({-1, 2, 9}, r.data(), 4, 8); }) == "image positions", "parallel negative");
            check(error_of([&] { image_spans_parallel({1, 2, 9}, r.data(), 0, 8); }) == "image row width", "parallel width 0");
        }

        // 6. opt-in (each writes ~0.5 GiB to the temp dir): 31 x 1024 under the old cap is the same as R2;
        //    33 x 1024 rows = 528 MiB over the old cap: R2 refused it ("invalid image input size"), the new loader reads it
        if (const char* v = std::getenv("STRATA_GLM_GPI1_LARGE"); v && std::atoi(v)) {
            {
                auto g31 = make(300, 31, 1024);
                write(file, g31);
                check(fs::file_size(file) < (512ull << 20), "31 x 1024 under the old 512 MiB");
                same_as_r2(file, g31.ids, "r2 31 x 1024 (496 MiB, under the old cap)");
            }
            {
                auto big = make(200, 33, 1024);
                write(file, big);
                check(fs::file_size(file) > (512ull << 20), "large file over the old 512 MiB");
                check(error_of([&] { load_image_input_r2(file, big.ids); }) == "invalid image input size", "r2 refused the large file");
                auto b = load_image_input(file, big.ids, 262144);
                check(b.positions == big.positions, "large positions");
                check(std::memcmp(b.rows.data(), big.rows.data(), big.rows.size() * 4) == 0, "large rows");
                check(error_of([&] { load_image_input(file, big.ids, big.ids.size() - 1); }) == "image input exceeds the context", "large over context");
                const auto t0 = std::chrono::steady_clock::now();
                const auto serial = image_spans(b.positions, b.rows.data(), 4096);
                const auto t1 = std::chrono::steady_clock::now();
                const auto par = image_spans_parallel(b.positions, b.rows.data(), 4096, 8);
                const auto t2 = std::chrono::steady_clock::now();
                check(par == serial, "large parallel digests");
                std::printf("vision_input_test: 528 MiB hash serial %.0f ms, 8 threads %.0f ms\n",
                            std::chrono::duration<double, std::milli>(t1 - t0).count(),
                            std::chrono::duration<double, std::milli>(t2 - t1).count());
            }
            std::cout << "vision_input_test: large cases ran\n";
        }
        std::cout << "vision_input_test: " << checks << " checks ok\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vision_input_test FAILED: " << e.what() << "\n";
        return 1;
    }
}
