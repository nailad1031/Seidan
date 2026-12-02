// src/glm/arena.cpp - see include/strata/glm/arena.hpp.
#include "strata/glm/arena.hpp"
#include "sparsion_env.hpp"

#include <cuda_runtime.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace strata::glm {

namespace {

inline uint64_t sat_sub_u64(uint64_t a, uint64_t b) noexcept {
    return a > b ? (a - b) : 0ull;
}

uint8_t* reserve_bytes(uint64_t bytes) {
#ifdef _WIN32
    return (uint8_t*) VirtualAlloc(nullptr, (SIZE_T) bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    return (uint8_t*) std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
#endif
}

constexpr int kPer = 16;                                  // experts per read chunk

void release(uint8_t* p) {
#ifdef _WIN32
    if (p) VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

}  // namespace

// GLMNEXT-87: the read's shared state - the chunks, the readers, and per layer the chunks done (a layer is ready when
// all 3 x ceil(experts / 16) of its chunks are scattered into its region).  Readers count under `m` (release), waiters
// read under `m` (acquire); a failure or cancel sets `bad` and wakes every waiter.
struct ExpertArena::ReadState {
    struct Item { int il; Role r; int e0; };
    std::vector<Item> items;
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> done_bytes{0};
    std::atomic<bool> bad{false};
    mutable std::mutex m;
    mutable std::condition_variable cv;
    std::string first_error;                              // under m
    std::vector<int> need, done;                          // per layer, under m
    size_t items_done = 0;                                // under m
    std::vector<std::thread> pool;
    std::chrono::steady_clock::time_point t0;
    bool joined = false;
    void fail(const std::string& msg) {
        {
            std::lock_guard<std::mutex> g(m);
            if (!bad.exchange(true)) first_error = msg;
        }
        cv.notify_all();
    }
    void item_done(int il) {
        bool wake;
        {
            std::lock_guard<std::mutex> g(m);
            ++items_done;
            wake = ++done[(size_t) il] == need[(size_t) il] || items_done == items.size();
        }
        if (wake) cv.notify_all();
    }
    void join() {
        for (auto& t : pool) if (t.joinable()) t.join();
        joined = true;
    }
};

ExpertArena::ExpertArena() = default;
ExpertArena::~ExpertArena() { close(); }

void ExpertArena::close() {
    if (rs_) {                                            // a reader still running: stop it before its memory goes
        if (!rs_->joined) { rs_->fail("arena: closed"); rs_->join(); }
        rs_.reset();
    }
    if (abandoned()) {                                    // a DLL worker may still read the blobs: keep every layer
        layers_.clear();                                  // (only the bookkeeping goes; base pointers are not freed)
        moe_.clear();
        cold_n_.clear();
        n_expert_ = 0;
        bytes_ = pinned_bytes_ = 0;
        return;
    }
    for (ArenaLayer& l : layers_) {
        if (l.n_pinned > 0) cudaHostUnregister(l.base);
        release(l.base);
        l = ArenaLayer{};
    }
    layers_.clear();
    moe_.clear();
    cold_n_.clear();
    n_expert_ = 0;
    bytes_ = pinned_bytes_ = 0;
}

bool ExpertArena::open(const Model& model, int threads, bool pin, std::string& err,
                       const std::vector<std::pair<int, int>>* cold, PinBudgetPolicy policy) {
    close();
    if (!reserve(model, err, cold)) return false;
    if (!start_read(model, threads, err)) { close(); return false; }
    if (!wait_read_impl(err, true)) { close(); return false; }
    if (pin) pin_hot(policy);
    return true;
}

bool ExpertArena::reserve(const Model& model, std::string& err, const std::vector<std::pair<int, int>>* cold) {
    close();
    const int n_main = (int) model.hparams.main_block_count;
    const int n_expert = (int) model.hparams.expert_count;
    std::vector<ArenaLayerSpec> spec((size_t) n_main);
    for (int il = 0; il < n_main; ++il) {
        if (!model.layers[(size_t) il].moe) continue;
        const ExpertRole* g = model.expert_role(il, Role::gate);
        const ExpertRole* u = model.expert_role(il, Role::up);
        const ExpertRole* d = model.expert_role(il, Role::down);
        if (!g || !u || !d) { err = "arena: layer " + std::to_string(il) + " has no expert roles"; return false; }
        if (g->type != u->type) { err = "arena: gate and up types differ in layer " + std::to_string(il); return false; }
        ArenaLayerSpec& s = spec[(size_t) il];
        s.moe = true;
        s.gate_bytes = g->slice_bytes;
        s.up_bytes = u->slice_bytes;
        s.down_bytes = d->slice_bytes;
        s.gu_type = g->type;
        s.d_type = d->type;
    }
    return reserve_layout(spec, n_expert, err, cold);
}

bool ExpertArena::reserve_layout(const std::vector<ArenaLayerSpec>& spec, int n_expert, std::string& err,
                                 const std::vector<std::pair<int, int>>* cold) {
    close();
    if (n_expert <= 0 || n_expert > 65535) { err = "arena: expert count out of range"; return false; }
    const int n_main = (int) spec.size();
    n_expert_ = n_expert;
    layers_.resize((size_t) n_main);
    cold_n_.assign((size_t) n_main, 0);
    for (int il = 0; il < n_main; ++il) {
        const ArenaLayerSpec& s = spec[(size_t) il];
        if (!s.moe) continue;
        ArenaLayer& l = layers_[(size_t) il];
        l.up_off = s.gate_bytes;
        l.down_off = s.gate_bytes + s.up_bytes;
        l.blob = l.down_off + s.down_bytes;
        l.gu_type = s.gu_type;
        l.d_type = s.d_type;
        // storage order: the hot experts in expert order, then the cold ones (never DMA'd) at the end
        std::vector<char> is_cold((size_t) n_expert, 0);
        if (cold)
            for (auto& [cl, ce] : *cold) {
                if (cl == il && ce >= 0 && ce < n_expert) is_cold[(size_t) ce] = 1;
                cold_n_[(size_t) il] += cl == il;         // pin_hot's count (as open always counted it)
            }
        l.index.assign((size_t) n_expert, 0);
        uint16_t at = 0;
        for (int pass = 0; pass < 2; ++pass)
            for (int e = 0; e < n_expert; ++e)
                if (is_cold[(size_t) e] == pass) l.index[(size_t) e] = at++;
        l.base = reserve_bytes(l.blob * (uint64_t) n_expert);
        if (!l.base) { err = "arena: cannot allocate " + std::to_string(l.blob * n_expert) + " B for layer " + std::to_string(il); close(); return false; }
        bytes_ += l.blob * (uint64_t) n_expert;
        moe_.push_back(il);
    }
    std::fprintf(stderr, "glm arena: %zu MoE layers, %.2f GiB of experts\n", moe_.size(), bytes_ / 1073741824.0);
    return true;
}

bool ExpertArena::start_read(const Model& model, int threads, std::string& err) {
    // Windows: unbuffered reads (FILE_FLAG_NO_BUFFERING, sector-aligned) - through the file cache the 102 GiB went at
    // 0.4-0.66 GiB/s with the RAM nearly full, the drive does 3 GiB/s raw (design/tools/disk_read_probe.cpp).
    const Model* mp = &model;
    return start_read(threads, [mp]() -> ChunkReader {
#ifdef _WIN32
        struct Files {
            std::vector<HANDLE> h;
            uint8_t* buf = nullptr;
            uint64_t cap = 0;
            ~Files() {
                if (buf) VirtualFree(buf, 0, MEM_RELEASE);
                for (HANDLE f : h) if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
            }
        };
        auto fs = std::make_shared<Files>();
        for (const auto& p : mp->shard_paths())
            fs->h.push_back(CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_NO_BUFFERING, nullptr));
        return [mp, fs](int il, Role r, int e0, int, uint64_t len, std::string& e) -> const uint8_t* {
            constexpr uint64_t kSector = 4096;
            const ExpertRole* er = mp->expert_role(il, r);
            const uint64_t off = er->offset + (uint64_t) e0 * er->slice_bytes;
            HANDLE f = fs->h[(size_t) er->shard];
            if (f == INVALID_HANDLE_VALUE) { e = "arena: cannot open shard " + std::to_string(er->shard); return nullptr; }
            const uint64_t a0 = off / kSector * kSector, a1 = (off + len + kSector - 1) / kSector * kSector;
            if (a1 - a0 > fs->cap) {
                if (fs->buf) VirtualFree(fs->buf, 0, MEM_RELEASE);
                fs->cap = a1 - a0;
                fs->buf = (uint8_t*) VirtualAlloc(nullptr, (SIZE_T) fs->cap, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            }
            uint64_t got = 0;
            while (got < a1 - a0) {                        // one ReadFile per 64 MiB at most
                OVERLAPPED ov{};
                ov.Offset = (DWORD) (a0 + got);
                ov.OffsetHigh = (DWORD) ((a0 + got) >> 32);
                DWORD rd = 0;
                const DWORD want = (DWORD) std::min<uint64_t>(a1 - a0 - got, 64ull << 20);
                if (!ReadFile(f, fs->buf + got, want, &rd, &ov) || rd == 0) break;
                got += rd;
            }
            if (got < off + len - a0) { e = "arena: short read in layer " + std::to_string(il); return nullptr; }
            return fs->buf + (off - a0);
        };
#else
        auto files = std::make_shared<std::vector<std::ifstream>>();
        for (const auto& p : mp->shard_paths()) files->emplace_back(p, std::ios::binary);
        auto vbuf = std::make_shared<std::vector<uint8_t>>();
        return [mp, files, vbuf](int il, Role r, int e0, int, uint64_t len, std::string& e) -> const uint8_t* {
            const ExpertRole* er = mp->expert_role(il, r);
            const uint64_t off = er->offset + (uint64_t) e0 * er->slice_bytes;
            auto& f = (*files)[(size_t) er->shard];
            vbuf->resize(len);
            f.clear();
            f.seekg((std::streamoff) off);
            f.read((char*) vbuf->data(), (std::streamsize) len);
            if ((uint64_t) f.gcount() != len) { e = "arena: short read in layer " + std::to_string(il); return nullptr; }
            return vbuf->data();
        };
#endif
    }, err);
}

bool ExpertArena::start_read(int threads, ChunkReaderFactory factory, std::string& err) {
    if (rs_) { err = "arena: the read was already started"; return false; }
    if (!factory) { err = "arena: no chunk reader"; return false; }
    // read: every layer's three role tensors in chunks of 16 experts (the work items, shared by the threads), each
    // slice scattered into its blob, layer by layer (the order the V100 loader of STRATA_GLM_COLD_OVERLAP waits in)
    auto rs = std::make_unique<ReadState>();
    const int n_expert = n_expert_;
    rs->need.assign(layers_.size(), 0);
    rs->done.assign(layers_.size(), 0);
    for (int il : moe_)
        for (Role r : {Role::gate, Role::up, Role::down})
            for (int e0 = 0; e0 < n_expert; e0 += kPer) { rs->items.push_back({il, r, e0}); ++rs->need[(size_t) il]; }
    rs->t0 = std::chrono::steady_clock::now();
    ReadState* st = rs.get();
    auto worker = [this, st, n_expert, factory]() {
        ChunkReader read;
        try { read = factory(); } catch (const std::exception& ex) { st->fail(std::string("arena: ") + ex.what()); return; }
        for (;;) {
            const size_t k = st->next.fetch_add(1);
            if (k >= st->items.size() || st->bad) break;
            const auto [il, r, e0] = st->items[k];
            const ArenaLayer& l = layers_[(size_t) il];
            const uint64_t at = r == Role::gate ? 0 : r == Role::up ? l.up_off : l.down_off;
            const uint64_t slice = r == Role::gate ? l.up_off : r == Role::up ? l.down_off - l.up_off : l.blob - l.down_off;
            const int n = std::min(kPer, n_expert - e0);
            const uint64_t len = slice * (uint64_t) n;
            std::string e;
            const uint8_t* src = nullptr;
            try { src = read(il, r, e0, n, len, e); } catch (const std::exception& ex) { e = std::string("arena: ") + ex.what(); }
            if (!src) { st->fail(e.empty() ? "arena: read failed in layer " + std::to_string(il) : e); break; }
            for (int i = 0; i < n; ++i)
                std::memcpy(l.base + (uint64_t) l.index[(size_t) (e0 + i)] * l.blob + at, src + (uint64_t) i * slice, slice);
            st->done_bytes += len;
            st->item_done(il);
        }
    };
    rs_ = std::move(rs);
    try {
        for (int i = 0; i < std::max(1, threads); ++i) st->pool.emplace_back(worker);
    } catch (const std::exception& ex) {
        st->fail(std::string("arena: cannot start the readers: ") + ex.what());
        st->join();
        err = st->first_error;
        return false;
    }
    return true;
}

bool ExpertArena::wait_layer(int il, std::string* err) const {
    if (il < 0 || il >= (int) layers_.size() || !layers_[(size_t) il].base) return true;   // no experts: nothing to wait for
    if (!rs_) { if (err) *err = "arena: the read was not started"; return false; }
    std::unique_lock<std::mutex> g(rs_->m);
    rs_->cv.wait(g, [&] { return rs_->bad.load() || rs_->done[(size_t) il] >= rs_->need[(size_t) il]; });
    if (rs_->bad) { if (err) *err = rs_->first_error; return false; }
    return true;
}

int ExpertArena::layer_items(int il) const {
    if (!rs_ || il < 0 || il >= (int) rs_->need.size()) return 0;
    return rs_->need[(size_t) il];
}

void ExpertArena::cancel(const std::string& why) { if (rs_) rs_->fail(why); }

bool ExpertArena::wait_read(std::string& err) { return wait_read_impl(err, false); }

bool ExpertArena::wait_read_impl(std::string& err, bool legacy_poll) {
    if (!rs_) { err = "arena: the read was not started"; return false; }
    ReadState& st = *rs_;
    if (!st.joined) {
        if (legacy_poll) {                                // open(): the progress loop as it always ran
            for (uint64_t last = 0; st.done_bytes.load() < bytes_ && !st.bad;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                const uint64_t d = st.done_bytes.load();
                if (d / (8ull << 30) != last / (8ull << 30))
                    std::fprintf(stderr, "glm arena: %.1f / %.1f GiB\n", d / 1073741824.0, bytes_ / 1073741824.0);
                last = d;
            }
        } else {                                          // overlap: wake as soon as the last chunk lands
            uint64_t last = st.done_bytes.load();
            std::unique_lock<std::mutex> g(st.m);
            while (!st.bad && st.items_done < st.items.size()) {
                st.cv.wait_for(g, std::chrono::milliseconds(500));
                const uint64_t d = st.done_bytes.load();
                if (d / (8ull << 30) != last / (8ull << 30))
                    std::fprintf(stderr, "glm arena: %.1f / %.1f GiB\n", d / 1073741824.0, bytes_ / 1073741824.0);
                last = d;
            }
        }
        st.join();
    }
    if (st.bad) {
        std::lock_guard<std::mutex> g(st.m);
        err = st.first_error;
        return false;
    }
    load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - st.t0).count();
    std::fprintf(stderr, "glm arena: read %.2f GiB in %.1f s (%.2f GiB/s)\n", bytes_ / 1073741824.0, load_s_,
                 bytes_ / 1073741824.0 / load_s_);
    return true;
}

uint64_t query_phys_ram_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return static_cast<uint64_t>(st.ullTotalPhys);
    return 0ull;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
    return 0ull;
#endif
}

PinBudgetResult compute_pin_budget(const char* pin_gib_env, uint64_t phys_ram_bytes,
                                   PinBudgetPolicy policy) noexcept {
    PinBudgetResult out{};
    if (!policy.apply_phys_ram_clamp && policy.reserve_bytes == 0) {
        // Default (non-host) mode: preserve legacy formula bit-for-bit.
        const uint64_t budget = (uint64_t) ((pin_gib_env ? std::atof(pin_gib_env) : 74.0) * 1073741824.0);
        out.raw_cap = budget;
        out.base_cap = budget;
        out.effective_budget = budget;
        out.host_policy_active = false;
        return out;
    }

    out.host_policy_active = true;
    out.env_explicit = (pin_gib_env != nullptr && *pin_gib_env != '\0');
    const double raw_gib = out.env_explicit ? std::atof(pin_gib_env) : 74.0;
    uint64_t raw_cap = 0;
    if (std::isfinite(raw_gib) && raw_gib > 0.0) {
        constexpr double kTwoPow64 = 18446744073709551616.0;
        const double scaled = raw_gib * 1073741824.0;
        raw_cap = scaled >= kTwoPow64 ? (std::numeric_limits<uint64_t>::max)() : static_cast<uint64_t>(scaled);
    }
    out.raw_cap = raw_cap;

    uint64_t base_cap = raw_cap;
    if (policy.apply_phys_ram_clamp && phys_ram_bytes > 0) {
        const uint64_t ratio_cap = static_cast<uint64_t>(static_cast<double>(phys_ram_bytes) * kHostPinPhysRamRatio);
        const uint64_t phys_safe = sat_sub_u64(ratio_cap, kExistingNonArenaPinReserveBytes);
        out.phys_safe = phys_safe;
        if (!out.env_explicit) {
            base_cap = std::min(raw_cap, phys_safe);
        } else if (raw_cap > phys_safe) {
            out.env_override_exceeds_safe = true;
        }
    }
    out.base_cap = base_cap;
    out.effective_budget = sat_sub_u64(base_cap, policy.reserve_bytes);
    return out;
}

uint64_t plan_arena_pin_counts(const std::vector<uint64_t>& layer_blobs,
                               const std::vector<int>& layer_cold_counts,
                               int n_expert, uint64_t budget,
                               std::vector<PinLayerPlan>& out_plan) {
    const size_t n_layers = layer_blobs.size();
    out_plan.assign(n_layers, PinLayerPlan{});
    if (n_layers == 0 || n_expert <= 0 || layer_cold_counts.size() != n_layers) return 0;

    uint64_t hot_bytes = 0;
    for (size_t k = 0; k < n_layers; ++k) {
        // Malformed-input guard only (valid callers always pass 0 <= cold_n <= n_expert).
        const int cold_n = std::clamp(layer_cold_counts[k], 0, n_expert);
        const int hot_n = n_expert - cold_n;
        out_plan[k].n_hot = hot_n;
        hot_bytes += layer_blobs[k] * static_cast<uint64_t>(hot_n);
    }
    const double hot_share = (hot_bytes == 0 || hot_bytes <= budget)
        ? 1.0
        : static_cast<double>(budget) / static_cast<double>(hot_bytes);
    uint64_t left = budget;
    for (size_t k = 0; k < n_layers; ++k) {
        const int np = static_cast<int>(out_plan[k].n_hot * hot_share);
        out_plan[k].n_pinned = np;
        const uint64_t bytes = layer_blobs[k] * static_cast<uint64_t>(np);
        out_plan[k].pinned_bytes = bytes;
        left -= std::min<uint64_t>(left, bytes);
    }
    for (size_t k = 0; k < n_layers && hot_share >= 1.0; ++k) {
        // Malformed-input guard only (prevents division by zero when a synthetic layer has blob == 0).
        if (layer_blobs[k] == 0) continue;
        const int more = static_cast<int>(
            std::min<uint64_t>(static_cast<uint64_t>(n_expert - out_plan[k].n_pinned), left / layer_blobs[k]));
        out_plan[k].n_pinned += more;
        const uint64_t add = layer_blobs[k] * static_cast<uint64_t>(more);
        out_plan[k].pinned_bytes += add;
        left -= add;
    }
    return hot_bytes;
}

void ExpertArena::pin_hot(PinBudgetPolicy policy) {
    // Never register a range while a reader may still be writing into it: cudaHostRegister over pages that are being
    // written concurrently is not safe (a written byte can be lost).  Call it before start_read or after wait_read.
    // Fail-stop rather than return: a silent return would start without any pinned expert.  `joined` is not atomic;
    // pin_hot, start_read and wait_read are called from the thread that owns the arena.
    if (rs_ && !rs_->joined) {
        throw std::logic_error("ExpertArena::pin_hot called while async read is in progress");
    }
    if (pinned_bytes_ > 0) return;                        // idempotent: never re-register already pinned slabs
    const auto t0 = std::chrono::steady_clock::now();
    const int n_expert = n_expert_;
    // On Windows the WDDM driver maps page-locked host memory into the GPU's "shared GPU memory", which is capped
    // at about half the physical RAM (~78 GB here): registration of whole layers stopped at 75.6 of the 102 GiB,
    // and raising the process working set did not lift it - it pinned less (51.5 GiB) and a later
    // cudaStreamCreate failed with out of memory.  So each layer's hot prefix is registered, cold experts (at the
    // end of the region) only while the budget allows (STRATA_GLM_PIN_GIB, default 74); an unpinned expert's
    // misses go to the CPU pool, which does not need pinning.
    const char* env = sparsion::getenv_prefixed("STRATA_GLM_PIN_GIB");
    const uint64_t phys_ram = policy.apply_phys_ram_clamp ? query_phys_ram_bytes() : 0ull;
    const PinBudgetResult res = compute_pin_budget(env, phys_ram, policy);
    if (res.host_policy_active) {
        if (res.env_override_exceeds_safe) {
            std::fprintf(stderr, "WARN arena_pin_override: explicit STRATA_GLM_PIN_GIB=%.2f GiB exceeds "
                                 "phys_safe=%.2f GiB (phys_ram=%.1f GiB)\n",
                         res.raw_cap / 1073741824.0, res.phys_safe / 1073741824.0, phys_ram / 1073741824.0);
        }
        std::fprintf(stderr, "INFO arena_pin_budget: mode=host raw_cap_gib=%.2f base_cap_gib=%.2f "
                             "kv_reserve_gib=%.3f effective_arena_cap_gib=%.2f\n",
                     res.raw_cap / 1073741824.0, res.base_cap / 1073741824.0,
                     policy.reserve_bytes / 1073741824.0, res.effective_budget / 1073741824.0);
    }
    const uint64_t budget = res.effective_budget;

    std::vector<uint64_t> blobs;
    std::vector<int> colds;
    blobs.reserve(moe_.size());
    colds.reserve(moe_.size());
    for (int il : moe_) {                                 // hot = the experts not named cold
        blobs.push_back(layers_[(size_t) il].blob);
        colds.push_back(cold_n_[(size_t) il]);
    }
    std::vector<PinLayerPlan> plan;
    const uint64_t hot_bytes = plan_arena_pin_counts(blobs, colds, n_expert, budget, plan);
    for (size_t k = 0; k < moe_.size(); ++k) {
        layers_[(size_t) moe_[k]].n_pinned = plan[k].n_pinned;
    }
    for (int il : moe_) {
        ArenaLayer& l = layers_[(size_t) il];
        const uint64_t n = l.blob * (uint64_t) l.n_pinned;
        if (n == 0) continue;
        const cudaError_t re = cudaHostRegister(l.base, n, cudaHostRegisterPortable);
        if (re == cudaSuccess) {
            pinned_bytes_ += n;
        } else {
            cudaGetLastError();
            std::fprintf(stderr, "glm arena: pin layer %d (%.2f GiB) failed: %s\n",
                         il, n / 1073741824.0, cudaGetErrorString(re));
            l.n_pinned = 0;
        }
    }
    pin_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "glm arena: pinned %.2f of %.2f GiB (hot part %.2f GiB)\n", pinned_bytes_ / 1073741824.0,
                 bytes_ / 1073741824.0, hot_bytes / 1073741824.0);
}

bool read_unbuffered(const std::filesystem::path& path, uint64_t off, uint64_t n, void* dst, std::string& err) {
#ifdef _WIN32
    // sector-aligned 16 MiB pieces on up to 8 threads, a handle each (synchronous I/O on one handle is serialized)
    constexpr uint64_t kSector = 4096, kPiece = 16ull << 20;
    const uint64_t a0 = off / kSector * kSector, a1 = (off + n + kSector - 1) / kSector * kSector, len = a1 - a0;
    uint8_t* buf = (uint8_t*) VirtualAlloc(nullptr, (SIZE_T) len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!buf) { err = "read: cannot allocate " + std::to_string(len) + " bytes"; return false; }
    std::atomic<uint64_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&] {
        HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING,
                               nullptr);
        if (f == INVALID_HANDLE_VALUE) { ok = false; return; }
        for (;;) {
            const uint64_t p = next.fetch_add(kPiece);
            if (p >= len || !ok) break;
            const uint64_t want = std::min(kPiece, len - p);
            uint64_t got = 0;
            while (got < want) {
                OVERLAPPED ov{};
                ov.Offset = (DWORD) (a0 + p + got);
                ov.OffsetHigh = (DWORD) ((a0 + p + got) >> 32);
                DWORD rd = 0;
                if (!ReadFile(f, buf + p + got, (DWORD) (want - got), &rd, &ov) || rd == 0) break;
                got += rd;
            }
            if (got < want && a0 + p + got < off + n) ok = false;   // short of the bytes asked for (not just the end)
        }
        CloseHandle(f);
    };
    const int nt = (int) std::min<uint64_t>(8, (len + kPiece - 1) / kPiece);
    std::vector<std::thread> th;
    for (int i = 1; i < nt; ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
    if (ok) std::memcpy(dst, buf + (off - a0), (size_t) n);
    VirtualFree(buf, 0, MEM_RELEASE);
    if (!ok) err = "unbuffered read failed: " + path.string();
    return ok;
#else
    std::ifstream f(path, std::ios::binary);
    f.seekg((std::streamoff) off);
    f.read((char*) dst, (std::streamsize) n);
    if ((uint64_t) f.gcount() != n) { err = "short read: " + path.string(); return false; }
    return true;
#endif
}

}  // namespace strata::glm
