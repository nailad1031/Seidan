// src/glm/coldstart_test.cpp - GLMNEXT-87 cold start, host only (no GPU call is made: the arena is read with pin off,
// the V100 copies go to a mock DMA engine).
//
//  1. a synthetic ExpertArena: every chunk read once, every byte at its blob, wait_layer returns only after its
//     layer's chunks (readers gated per layer), 1 vs 8 readers give the same bytes
//  2. read failure / cancel: every waiter wakes with the first error, wait_read returns it, close joins (watchdog)
//  3. the V100 loader (layer_order + wait_layer + StagePipeline, as V100Tier::Impl::load) against a mock DMA engine
//     that runs copies late and checks staging reuse: every slot gets its exact bytes, once; 1 and 2 stages, direct
//  4. the 2-buffer ping-pong: wait / record order, counts; a broken pipeline (no wait) IS caught by the checker
//  5. switches: SEIDAN_COLD_OVERLAP / SEIDAN_V100_DOUBLE_STAGE default OFF, prefixes, invalid values throw
//  6. INFO startup_ms formatting
//  7. pin_hot against the read (a 0 GiB pin budget: the plan registers nothing, no GPU call): before start_read and
//     after wait_read it runs; while the readers are writing it throws std::logic_error and registers nothing, and
//     the read then completes and the arena closes normally; ExpertArena::open() (read, join, then pin) runs
#include "strata/glm/arena.hpp"
#include "coldstart.hpp"
#include "v100_stage.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace strata::glm;

static int g_pass = 0, g_fail = 0;
#define CHECK(c) do { if (c) ++g_pass; else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}

// ---------------------------------------------------------------- synthetic arena
namespace {

constexpr int kExperts = 40;                              // chunks of 16, 16, 8 per role: 9 items a layer

uint8_t byte_of(int il, int r, int e, uint64_t i) {
    uint64_t x = (uint64_t) il * 0x9E3779B97F4A7C15ull ^ (uint64_t) (r + 1) * 0xC2B2AE3D27D4EB4Full ^
                 (uint64_t) (e + 7) * 0x165667B19E3779F9ull ^ (i + 1) * 0xD6E8FEB86659FD93ull;
    x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 32;
    return (uint8_t) x;
}

std::vector<ArenaLayerSpec> make_spec() {
    std::vector<ArenaLayerSpec> s(6);
    // layer 0 dense, the others with per-layer sizes (not multiples of anything in particular)
    const uint64_t g[6] = {0, 1000, 1328, 512, 900, 2049}, d[6] = {0, 1500, 1100, 777, 1300, 1999};
    for (int il = 1; il < 6; ++il) { s[il].moe = true; s[il].gate_bytes = s[il].up_bytes = g[il]; s[il].down_bytes = d[il]; s[il].gu_type = 21; s[il].d_type = 23; }
    return s;
}

uint64_t slice_of(const ArenaLayerSpec& s, Role r) { return r == Role::gate ? s.gate_bytes : r == Role::up ? s.up_bytes : s.down_bytes; }

// A source of chunks: deterministic bytes, a call count per chunk, optional per-layer gates and a failing chunk.
struct Source {
    std::vector<ArenaLayerSpec> spec;
    std::vector<std::atomic<int>> calls;                  // per (layer, role, chunk)
    std::mutex m;
    std::condition_variable cv;
    int released = 1 << 30;                               // layers <= released may be read
    bool stop = false;
    int fail_layer = -1;
    explicit Source(std::vector<ArenaLayerSpec> s) : spec(std::move(s)), calls(spec.size() * 3 * 3) {}
    void release(int il) { { std::lock_guard<std::mutex> g(m); released = il; } cv.notify_all(); }
    void halt() { { std::lock_guard<std::mutex> g(m); stop = true; } cv.notify_all(); }
    ExpertArena::ChunkReaderFactory factory() {
        return [this]() -> ExpertArena::ChunkReader {
            auto buf = std::make_shared<std::vector<uint8_t>>();
            return [this, buf](int il, Role r, int e0, int n, uint64_t len, std::string& err) -> const uint8_t* {
                {
                    std::unique_lock<std::mutex> g(m);
                    cv.wait(g, [&] { return stop || il <= released; });
                    if (stop) { err = "source stopped"; return nullptr; }
                }
                ++calls[((size_t) il * 3 + (size_t) r) * 3 + (size_t) (e0 / 16)];
                if (il == fail_layer && r == Role::up) { err = "synthetic read error in layer " + std::to_string(il); return nullptr; }
                const uint64_t sl = slice_of(spec[(size_t) il], r);
                if (len != sl * (uint64_t) n) { err = "bad len"; return nullptr; }
                buf->resize(len);
                for (int k = 0; k < n; ++k)
                    for (uint64_t i = 0; i < sl; ++i) (*buf)[(size_t) (k * sl + i)] = byte_of(il, (int) r, e0 + k, i);
                return buf->data();
            };
        };
    }
};

bool blob_ok(const ExpertArena& a, const std::vector<ArenaLayerSpec>& spec, int il, int e) {
    const ArenaLayerSpec& s = spec[(size_t) il];
    const uint8_t* b = a.blob(il, e);
    uint64_t at = 0;
    for (Role r : {Role::gate, Role::up, Role::down}) {
        const uint64_t sl = slice_of(s, r);
        for (uint64_t i = 0; i < sl; ++i) if (b[at + i] != byte_of(il, (int) r, e, i)) return false;
        at += sl;
    }
    return at == a.layer(il).blob;
}

const std::vector<std::pair<int, int>> kCold = {{1, 3}, {1, 39}, {2, 0}, {3, 17}, {3, 18}, {5, 22}, {4, 5}, {2, 31}};

template <class F> bool finishes_within(F f, int seconds) {
    auto fut = std::async(std::launch::async, f);
    return fut.wait_for(std::chrono::seconds(seconds)) == std::future_status::ready;
}

}  // namespace

static void test_arena_read() {
    const auto spec = make_spec();
    for (int threads : {1, 8}) {
        Source src(spec);
        ExpertArena a;
        std::string err;
        CHECK(a.reserve_layout(spec, kExperts, err, &kCold));
        CHECK(!a.has(0) && a.has(1) && a.has(5));
        // the cold experts are stored last in their layer, the rest in expert order
        CHECK(a.layer(1).index[3] == kExperts - 2 && a.layer(1).index[39] == kExperts - 1 && a.layer(1).index[0] == 0);
        CHECK(a.layer(3).index[17] == kExperts - 2 && a.layer(3).index[18] == kExperts - 1);
        src.release(0);                                   // nothing readable yet (layer 0 has no experts)
        CHECK(a.start_read(threads, src.factory(), err));
        CHECK(a.layer_items(1) == 9 && a.layer_items(0) == 0);
        CHECK(a.wait_layer(0));                           // a dense layer: at once
        // gated: wait_layer(2) must not return while layer 2 is held back
        std::atomic<bool> got2{false};
        std::thread w([&] { got2 = a.wait_layer(2); });
        src.release(1);
        CHECK(a.wait_layer(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(!got2.load());
        bool l1_ok = true;
        for (int e = 0; e < kExperts; ++e) l1_ok &= blob_ok(a, spec, 1, e);
        CHECK(l1_ok);                                     // layer 1 complete when its wait returned
        src.release(2);
        w.join();
        CHECK(got2.load());
        src.release(100);
        CHECK(a.wait_read(err));
        bool all = true, once = true;
        for (int il = 1; il < 6; ++il) for (int e = 0; e < kExperts; ++e) all &= blob_ok(a, spec, il, e);
        for (int il = 1; il < 6; ++il) for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c)
            once &= src.calls[((size_t) il * 3 + r) * 3 + c].load() == 1;
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) once &= src.calls[(size_t) r * 3 + c].load() == 0;
        CHECK(all);
        CHECK(once);                                      // every chunk read exactly once (and none of layer 0)
        CHECK(a.wait_layer(5));                           // after the read: at once
        uint64_t expect = 0;
        for (int il = 1; il < 6; ++il) expect += (spec[il].gate_bytes + spec[il].up_bytes + spec[il].down_bytes) * kExperts;
        CHECK(a.bytes() == expect);
        CHECK(a.pinned_bytes() == 0);
        a.close();
        CHECK(!a.has(1));
    }
}

static void test_arena_failure() {
    const auto spec = make_spec();
    {   // a failing chunk in layer 3: the waiters of 3, 4 and 5 wake with its error, wait_read reports it
        Source src(spec);
        src.fail_layer = 3;
        ExpertArena a;
        std::string err;
        CHECK(a.reserve_layout(spec, kExperts, err));
        src.release(2);
        CHECK(a.start_read(4, src.factory(), err));
        std::vector<std::string> errs(3);
        std::vector<int> ok(3, -1);
        std::vector<std::thread> ws;
        for (int k = 0; k < 3; ++k) ws.emplace_back([&, k] { std::string e; ok[k] = a.wait_layer(3 + k, &e); errs[k] = e; });
        CHECK(a.wait_layer(2));
        src.release(100);
        const bool done = finishes_within([&] { for (auto& t : ws) t.join(); }, 20);
        CHECK(done);
        if (!done) std::_Exit(2);
        for (int k = 0; k < 3; ++k) { CHECK(ok[k] == 0); CHECK(errs[k].find("synthetic read error in layer 3") != std::string::npos); }
        std::string rerr;
        CHECK(!a.wait_read(rerr));
        CHECK(rerr.find("synthetic read error in layer 3") != std::string::npos);
        CHECK(!a.wait_layer(1));                          // after a failure even a complete layer is refused: the
        std::string e1;                                   // loader must stop, not upload a half-read arena
        CHECK(!a.wait_layer(4, &e1) && !e1.empty());
        a.close();
    }
    {   // cancel while readers are blocked: waiters wake, close joins once the source lets go
        Source src(spec);
        ExpertArena a;
        std::string err;
        CHECK(a.reserve_layout(spec, kExperts, err));
        src.release(0);
        CHECK(a.start_read(8, src.factory(), err));
        std::string e;
        std::atomic<int> r{-1};
        std::thread w([&] { r = a.wait_layer(4, &e); });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        a.cancel("arena: startup failed");
        const bool woke = finishes_within([&] { w.join(); }, 10);
        CHECK(woke);
        if (!woke) std::_Exit(2);
        CHECK(r.load() == 0 && e == "arena: startup failed");
        src.halt();                                       // the blocked readers return; close joins them
        CHECK(finishes_within([&] { a.close(); }, 10));
    }
    {   // the destructor of an arena whose read is still running: joins without a hang
        Source src(spec);
        src.release(100);
        auto a = std::make_unique<ExpertArena>();
        std::string err;
        CHECK(a->reserve_layout(spec, kExperts, err));
        CHECK(a->start_read(3, src.factory(), err));
        CHECK(finishes_within([&] { a.reset(); }, 10));
    }
    {   // misuse is refused, not crashed
        ExpertArena a;
        std::string err;
        CHECK(!a.wait_read(err) && !err.empty());
        CHECK(a.reserve_layout(make_spec(), kExperts, err));
        CHECK(!a.wait_layer(1, &err));                    // not started
        Source src(make_spec());
        CHECK(a.start_read(1, src.factory(), err));
        CHECK(!a.start_read(1, src.factory(), err));      // twice
        CHECK(a.wait_read(err));
    }
}

// ---------------------------------------------------------------- mock V100 + the loader
namespace {

// A DMA engine that runs copies late: h2d queues, record marks the queue, wait / sync drain; between operations a
// random prefix of the queue may run (the hardware overlapping the host).  A host copy into a staging blob that a
// queued copy still reads is a hazard.
struct MockDma {
    struct Copy { size_t dst; const uint8_t* src; size_t n; };
    std::vector<uint8_t> pool;
    std::vector<int> writes;                              // per pool byte
    std::vector<std::vector<uint8_t>> stage;
    std::deque<Copy> q;
    size_t issued = 0, executed = 0;
    size_t mark[2] = {0, 0};
    int hazards = 0;
    bool honour_wait = true;                              // false: a broken pipeline for the negative control
    bool lazy = false;                                    // true: copies run only in wait / sync
    std::mt19937 rng{1234};
    explicit MockDma(size_t pool_bytes, size_t max_blob) : pool(pool_bytes, 0xEE), writes(pool_bytes, 0), stage(2, std::vector<uint8_t>(max_blob)) {}
    void run(size_t until) {
        while (executed < until && !q.empty()) {
            const Copy c = q.front(); q.pop_front();
            std::memcpy(pool.data() + c.dst, c.src, c.n);
            for (size_t i = 0; i < c.n; ++i) ++writes[c.dst + i];
            ++executed;
        }
    }
    void maybe_progress() { if (!lazy) run(executed + rng() % 3); }
    bool reads(const uint8_t* lo, size_t n) const {
        for (const Copy& c : q) if (c.src < lo + n && lo < c.src + c.n) return true;
        return false;
    }
    // Ops
    uint8_t* staging(int k) { return stage[(size_t) k].data(); }
    void host_copy(uint8_t* dst, const uint8_t* src, size_t n) {
        maybe_progress();
        if (reads(dst, n)) ++hazards;
        std::memcpy(dst, src, n);
    }
    void h2d(size_t off, const uint8_t* src, size_t n) { q.push_back({off, src, n}); ++issued; maybe_progress(); }
    void record(int k) { mark[k] = issued; }
    void wait(int k) { if (honour_wait) run(mark[k]); }
    void sync() { run(issued); }
};

struct Layout { std::vector<size_t> offsets; size_t total = 0, max_blob = 0; };
Layout layout_of(const ExpertArena& a, const std::vector<std::pair<int, int>>& sel) {   // as V100Tier::make_impl
    Layout L;
    for (const auto& [il, e] : sel) {
        const size_t b = a.layer(il).blob;
        L.offsets.push_back(L.total);
        L.total += (b + 255) & ~size_t(255);
        L.max_blob = std::max(L.max_blob, b);
    }
    return L;
}

// V100Tier::Impl::load's loop, on the mock.
void load_like_tier(const ExpertArena& a, const std::vector<std::pair<int, int>>& sel, const Layout& L, MockDma& dma,
                    int stages, const std::vector<char>& pinned, size_t& direct, std::string& err) {
    v100stage::StagePipeline<MockDma> pipe(dma, stages);
    int current = -1;
    for (const size_t i : v100stage::layer_order(sel)) {
        const int il = sel[i].first, e = sel[i].second;
        if (il != current) { if (!a.wait_layer(il, &err)) return; current = il; }
        pipe.push({a.blob(il, e), (size_t) a.layer(il).blob, L.offsets[i], stages == 2 && pinned[i]});
    }
    pipe.finish();
    direct = pipe.counts().direct;
}

}  // namespace

static void test_loader() {
    const auto spec = make_spec();
    // the selection in "rank" order: layers interleaved, so layer_order matters
    std::vector<std::pair<int, int>> sel;
    std::mt19937 rng(7);
    for (int k = 0; k < 120; ++k) {
        const std::pair<int, int> p{1 + (int) (rng() % 5), (int) (rng() % kExperts)};
        if (std::find(sel.begin(), sel.end(), p) == sel.end()) sel.push_back(p);
    }
    for (int stages : {1, 2}) {
        for (bool with_direct : {false, true}) {
            Source src(spec);
            ExpertArena a;
            std::string err;
            CHECK(a.reserve_layout(spec, kExperts, err, &sel));
            src.release(0);
            CHECK(a.start_read(4, src.factory(), err));
            const Layout L = layout_of(a, sel);
            MockDma dma(L.total, L.max_blob);
            std::vector<char> pinned(sel.size(), 0);
            if (with_direct) for (size_t i = 0; i < sel.size(); i += 3) pinned[i] = 1;
            size_t direct = 0;
            std::string lerr;
            std::thread loader([&] { load_like_tier(a, sel, L, dma, stages, pinned, direct, lerr); });
            for (int il = 1; il <= 5; ++il) {             // the read finishes layer by layer behind the loader
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                src.release(il);
            }
            const bool done = finishes_within([&] { loader.join(); }, 30);
            CHECK(done);
            if (!done) std::_Exit(2);
            CHECK(lerr.empty());
            CHECK(a.wait_read(err));
            CHECK(dma.hazards == 0);
            CHECK(dma.q.empty());
            bool exact = true, once = true, pad_untouched = true;
            for (size_t i = 0; i < sel.size(); ++i) {
                const size_t b = a.layer(sel[i].first).blob;
                exact &= std::memcmp(dma.pool.data() + L.offsets[i], a.blob(sel[i].first, sel[i].second), b) == 0;
                for (size_t k = 0; k < b; ++k) once &= dma.writes[L.offsets[i] + k] == 1;
                const size_t end = i + 1 < sel.size() ? L.offsets[i + 1] : L.total;
                for (size_t k = L.offsets[i] + b; k < end; ++k) pad_untouched &= dma.writes[k] == 0;
            }
            CHECK(exact);                                 // every slot holds its blob's exact bytes
            CHECK(once);                                  // written once
            CHECK(pad_untouched);
            size_t want_direct = 0;
            for (size_t i = 0; i < sel.size(); ++i) want_direct += stages == 2 && pinned[i];
            CHECK(direct == want_direct);
        }
    }
    {   // the read fails: the loader stops with the arena's error (no hang)
        Source src(spec);
        src.fail_layer = 4;
        ExpertArena a;
        std::string err;
        CHECK(a.reserve_layout(spec, kExperts, err, &sel));
        src.release(100);
        CHECK(a.start_read(4, src.factory(), err));
        const Layout L = layout_of(a, sel);
        MockDma dma(L.total, L.max_blob);
        std::vector<char> pinned(sel.size(), 0);
        size_t direct = 0;
        std::string lerr;
        CHECK(finishes_within([&] { load_like_tier(a, sel, L, dma, 2, pinned, direct, lerr); }, 20));
        CHECK(lerr.find("synthetic read error in layer 4") != std::string::npos);
        CHECK(!a.wait_read(err));
    }
}

static void test_ping_pong() {
    // stages 2 on 6 staged blobs: waits for k >= 2 only, one final sync; the checker finds no hazard
    std::vector<uint8_t> src(6 * 64);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) (i * 37 + 11);
    for (int stages : {1, 2}) {
        MockDma dma(6 * 256, 64);
        v100stage::StagePipeline<MockDma> pipe(dma, stages);
        for (int k = 0; k < 6; ++k) pipe.push({src.data() + k * 64, 64, (size_t) k * 256, false});
        pipe.finish();
        const auto c = pipe.counts();
        CHECK(dma.hazards == 0);
        CHECK(c.staged == 6 && c.direct == 0);
        CHECK(stages == 2 ? (c.waits == 4 && c.syncs == 1) : (c.waits == 0 && c.syncs == 7));
        bool exact = true;
        for (int k = 0; k < 6; ++k) exact &= std::memcmp(dma.pool.data() + k * 256, src.data() + k * 64, 64) == 0;
        CHECK(exact);
    }
    {   // negative control: a pipeline that ignores its events overwrites staging under a pending DMA
        for (bool honour : {false, true}) {
            MockDma dma(8 * 256, 64);
            dma.honour_wait = honour;
            dma.lazy = true;                              // the DMA engine as slow as it may be
            v100stage::StagePipeline<MockDma> pipe(dma, 2);
            for (int k = 0; k < 6; ++k) pipe.push({src.data() + k * 64, 64, (size_t) k * 256, false});
            pipe.finish();
            CHECK(honour ? dma.hazards == 0 : dma.hazards > 0);
            bool exact = true;
            for (int k = 0; k < 6; ++k) exact &= std::memcmp(dma.pool.data() + k * 256, src.data() + k * 64, 64) == 0;
            CHECK(honour ? exact : !exact);               // the broken one really uploads wrong bytes
        }
    }
    {   // direct blobs: no staging copy, no event
        MockDma dma(4 * 256, 64);
        v100stage::StagePipeline<MockDma> pipe(dma, 2);
        for (int k = 0; k < 4; ++k) pipe.push({src.data() + k * 64, 64, (size_t) k * 256, true});
        pipe.finish();
        CHECK(pipe.counts().direct == 4 && pipe.counts().staged == 0 && pipe.counts().waits == 0);
        CHECK(std::memcmp(dma.pool.data() + 3 * 256, src.data() + 3 * 64, 64) == 0);
    }
    {   // layer_order: grouped by layer ascending, rank order inside a layer
        const std::vector<std::pair<int, int>> sel = {{3, 1}, {1, 5}, {3, 0}, {0, 9}, {1, 2}, {3, 7}};
        const auto idx = v100stage::layer_order(sel);
        const std::vector<size_t> want = {3, 1, 4, 0, 2, 5};
        CHECK(idx == want);
        CHECK(v100stage::layer_order({}).empty());
    }
}

static void test_switches() {
    const char* names[] = {"SEIDAN_COLD_OVERLAP", "SPARSION_COLD_OVERLAP", "STRATA_GLM_COLD_OVERLAP",
                           "SEIDAN_V100_DOUBLE_STAGE", "SPARSION_V100_DOUBLE_STAGE", "STRATA_GLM_V100_DOUBLE_STAGE"};
    auto clear = [&] { for (const char* n : names) set_env(n, ""); };
    clear();
    CHECK(!coldstart::overlap_enabled());                 // default OFF
    CHECK(!coldstart::double_stage_enabled(false));
    CHECK(coldstart::double_stage_enabled(true));         // follows the overlap
    set_env("STRATA_GLM_COLD_OVERLAP", "1");
    CHECK(coldstart::overlap_enabled());
    set_env("SPARSION_COLD_OVERLAP", "0");                // SPARSION_ before STRATA_GLM_
    CHECK(!coldstart::overlap_enabled());
    set_env("SEIDAN_COLD_OVERLAP", "1");                  // SEIDAN_ first
    CHECK(coldstart::overlap_enabled());
    set_env("SEIDAN_COLD_OVERLAP", "2");
    bool threw = false;
    try { (void) coldstart::overlap_enabled(); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    set_env("SEIDAN_COLD_OVERLAP", "0");
    CHECK(!coldstart::overlap_enabled());
    set_env("SEIDAN_V100_DOUBLE_STAGE", "0");
    CHECK(!coldstart::double_stage_enabled(true));
    set_env("SEIDAN_V100_DOUBLE_STAGE", "1");
    CHECK(coldstart::double_stage_enabled(false));
    set_env("SEIDAN_V100_DOUBLE_STAGE", "yes");
    threw = false;
    try { (void) coldstart::double_stage_enabled(true); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    clear();
    CHECK(coldstart::parse_01(nullptr) == 0 && coldstart::parse_01("") == 0 && coldstart::parse_01("1") == 1 &&
          coldstart::parse_01("01") == -1 && coldstart::parse_01(" 1") == -1);
}

static void test_startup_format() {
    coldstart::StartupMs s;
    CHECK(coldstart::format_startup_ms(s) ==
          "INFO startup_ms init=0 arena_read=0 pin_hot=0 v100_alloc=0 v100_load=0 v100_h2d=0 dense=0 warm=0 nextn=0 "
          "fast_open=0 total=0 overlap=0");
    s.init = 2499.5; s.arena_read = 34200.4; s.pin_hot = 5123.0; s.v100_alloc = 87.2; s.v100_load = 45100; s.v100_h2d = 42170.6;
    s.dense = 4000.49; s.warm = 512; s.nextn = 1999.9; s.fast_open = 0.4; s.total = 94012.7; s.overlap = true;
    CHECK(coldstart::format_startup_ms(s) ==
          "INFO startup_ms init=2500 arena_read=34200 pin_hot=5123 v100_alloc=87 v100_load=45100 v100_h2d=42171 dense=4000 "
          "warm=512 nextn=2000 fast_open=0 total=94013 overlap=1");
    s.warm = -3;                                          // never negative
    CHECK(coldstart::format_startup_ms(s).find(" warm=0 ") != std::string::npos);
}

// ---------------------------------------------------------------- pin_hot against the read
namespace {

// A 0 GiB pin budget for the scope (every prefix of the variable, the first one found wins): pin_hot plans 0 pinned
// experts in every layer and makes no CUDA call.  The previous values come back at the end.
struct ZeroPinBudget {
    static constexpr const char* kNames[3] = {"SEIDAN_PIN_GIB", "SPARSION_PIN_GIB", "STRATA_GLM_PIN_GIB"};
    std::string old[3];
    bool had[3] = {false, false, false};
    ZeroPinBudget() {
        for (int i = 0; i < 3; ++i) {
            if (const char* v = std::getenv(kNames[i])) { had[i] = true; old[i] = v; }
            set_env(kNames[i], "0");
        }
    }
    ~ZeroPinBudget() { for (int i = 0; i < 3; ++i) set_env(kNames[i], had[i] ? old[i].c_str() : nullptr); }
};

// pin_hot(); "" when it ran, else the logic_error's text ("<other exception>" for any other type).
std::string pin_outcome(ExpertArena& a) {
    try { a.pin_hot(); } catch (const std::logic_error& ex) { return std::string("logic_error: ") + ex.what(); }
    catch (...) { return "<other exception>"; }
    return "";
}

bool nothing_pinned(const ExpertArena& a, int n_layers) {
    bool ok = a.pinned_bytes() == 0;
    for (int il = 0; il < n_layers; ++il) if (a.has(il)) ok &= a.layer(il).n_pinned == 0;
    return ok;
}

bool all_blobs_ok(const ExpertArena& a, const std::vector<ArenaLayerSpec>& spec) {
    bool all = true;
    for (int il = 1; il < (int) spec.size(); ++il) for (int e = 0; e < kExperts; ++e) all &= blob_ok(a, spec, il, e);
    return all;
}

}  // namespace

static void test_pin_order() {
    ZeroPinBudget zero;
    const auto spec = make_spec();
    const int n_layers = (int) spec.size();
    {   // (i) reserve -> pin_hot -> start_read -> wait_read: the pin runs, the read is complete and exact
        Source src(spec);
        src.release(100);
        ExpertArena a;
        std::string err;
        CHECK(a.reserve_layout(spec, kExperts, err, &kCold));
        CHECK(pin_outcome(a).empty());
        CHECK(nothing_pinned(a, n_layers));
        CHECK(a.start_read(8, src.factory(), err));
        CHECK(a.wait_read(err));
        CHECK(all_blobs_ok(a, spec));
        CHECK(pin_outcome(a).empty());                    // a repeat after the read: permitted after join
        a.close();
        CHECK(!a.has(1));
    }
    {   // (ii) reserve -> start_read (readers held inside the chunk reader) -> pin_hot: refused with logic_error,
        // nothing registered; once the readers are let go, wait_read and close end normally
        Source src(spec);
        src.release(0);                                   // every MoE layer is held back: the readers block
        ExpertArena a;
        std::string err;
        CHECK(a.reserve_layout(spec, kExperts, err, &kCold));
        CHECK(a.start_read(4, src.factory(), err));
        const std::string r1 = pin_outcome(a);
        CHECK(r1.rfind("logic_error: ", 0) == 0);
        CHECK(r1.find("async read is in progress") != std::string::npos);
        CHECK(nothing_pinned(a, n_layers));
        src.release(2);                                   // part of the read lands: still refused
        CHECK(a.wait_layer(2));
        CHECK(pin_outcome(a).rfind("logic_error: ", 0) == 0);
        CHECK(nothing_pinned(a, n_layers));
        src.release(100);
        CHECK(a.wait_read(err));
        CHECK(all_blobs_ok(a, spec));                     // the refused call changed no byte
        CHECK(pin_outcome(a).empty());                    // after the join: runs
        a.close();
        CHECK(!a.has(1));
    }
    {   // (ii') the refusal unwinding a startup: the readers are still blocked, the destructor cancels and joins them
        Source src(spec);
        src.release(0);
        auto a = std::make_unique<ExpertArena>();
        std::string err;
        CHECK(a->reserve_layout(spec, kExperts, err));
        CHECK(a->start_read(4, src.factory(), err));
        CHECK(pin_outcome(*a).rfind("logic_error: ", 0) == 0);
        a->cancel("arena: startup failed");
        src.halt();
        a.reset();
    }
    {   // (iii) reserve -> start_read -> wait_read -> pin_hot: runs
        Source src(spec);
        src.release(100);
        ExpertArena a;
        std::string err;
        CHECK(a.reserve_layout(spec, kExperts, err, &kCold));
        CHECK(a.start_read(8, src.factory(), err));
        CHECK(a.wait_read(err));
        CHECK(pin_outcome(a).empty());
        CHECK(nothing_pinned(a, n_layers));
        CHECK(all_blobs_ok(a, spec));
        a.close();
    }
    {   // (iii') a failed read: after wait_read (joined, false) pin_hot is not refused either
        Source src(spec);
        src.fail_layer = 3;
        src.release(100);
        ExpertArena a;
        std::string err;
        CHECK(a.reserve_layout(spec, kExperts, err));
        CHECK(a.start_read(4, src.factory(), err));
        CHECK(!a.wait_read(err));
        CHECK(pin_outcome(a).empty());
        a.close();
    }
    {   // (iv) ExpertArena::open() itself (reserve, read, join, then pin): a Model without MoE layers opens no shard,
        // so the real open() runs host-only, with pin on; twice (open closes first)
        Model m;
        m.hparams.expert_count = kExperts;
        m.hparams.main_block_count = 3;
        m.layers.resize(3);
        ExpertArena a;
        for (int round = 0; round < 2; ++round) {
            std::string err;
            bool ok = false, refused = false;
            try { ok = a.open(m, 4, true, err); } catch (const std::logic_error&) { refused = true; }
            CHECK(!refused);
            CHECK(ok);
            CHECK(a.bytes() == 0 && a.pinned_bytes() == 0);
        }
        CHECK(pin_outcome(a).empty());                    // the read of open() is joined
        a.close();
    }
}

int main() {
    test_arena_read();
    test_arena_failure();
    test_loader();
    test_ping_pong();
    test_switches();
    test_startup_format();
    test_pin_order();
    std::printf("coldstart_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
