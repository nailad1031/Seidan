// Host only: no CUDA headers, libraries, contexts, model weights or DLL (the loader is a fake).
//
// The engine side of the prefix DLL v3.3 (opt-in, default OFF), and the no_drain_proof isolation every fast prefill
// call shares:
//   (1) the five ABI records' sizes and offsets, the version word's decode and the rule major == 3 && minor >= 3
//       (unknown feature bits ignored), and fast_dll_open with fake DLLs: no v3.3 exports, v3.3 with / without the bind
//       export, versions 3.2 / 4.3 / 3.9, get_abi without the run (never called), an api 1 DLL, a DLL that lacks a
//       required export (get_abi never called: the required exports are checked first);
//   (2) the staging trio's token and its lease: double lend refused, every exit of a call that never reached the DLL
//       gives the token back, a proof gives it back before import, no proof (or an exit with no proof noted) keeps it
//       quarantined for good, the knob lock, engine-side checks refused while lent, from any thread, a null owner;
//   (3) the DLL's copy callback: refuses (copies nothing) unless the token is FastPF's, from several OS threads; a
//       throwing copy becomes a status; bad arguments; the memcpy fallback;
//   (4) the IQ stage and run option checks, the unused-cell picker (no allocation), the teardown rule and the v3.3
//       completion proof;
//   (5) the weight table: a valid table's records, an unverified BF16-from-Q8_0 tensor refused, names, duplicates,
//       sizes, ranges, the host embedding's size rule, counts, overflow; the Q8_0 -> BF16 expansion's own finiteness
//       result (one pass) against the separate scan;
//   (6) WEIGHTS' off reasons (MTP off among them) and the v3.3 env parsers;
//   (7) fast_kv_in_place_active's rule, the open line's capability / tail keys in their fixed buffers (an old DLL's
//       line unchanged) and the v3.3 line, and import_prefix's 3-way kv_in_place quant check (absent key vs empty);
//   (8) the call guard (any feature): an exception before the dispatch gives the span back, one after it (an LT_CACHE /
//       WEIGHTS call without IQ_RING included) quarantines; the quarantine and the teardown allocate nothing, and the
//       call frame a quarantined engine keeps stays readable for a late callback;
//   (9) the v3.3 preflight before the lend: the IQ state's allocation failing, a slot refused and the token's CAS
//       failing, each with the span's state and the route that follows; an exception after the cut;
//  (10) the five engine-side staging sections with the trio lent / quarantined: the cursor, the slots' events, the ss
//       wait and the copies untouched;
//  (11) WEIGHTS' origin check: the loaded model's manifest row against the bound pack's - a fixture of the same layout,
//       types and sizes whose rows differ only by shard or by offset is refused - and the metadata digests;
//  (12) the serve's quarantine exit: ERR written and flushed, the exit code returned while the engine and the arena live
//       (no destructor ran), nothing when not quarantined.
#include "fast_prefill_dll.hpp"
#include "serve_fast_prefill.hpp"
#include "strata/glm/fast_call_guard.hpp"
#include "strata/glm/fast_lend_plan.hpp"
#include "strata/glm/fast_prefill_adapter.hpp"
#include "strata/glm/fast_stage_owner.hpp"
#include "strata/glm/fast_weight_table.hpp"
#include "strata/glm/q8_bf16.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

// (8) every allocation of this binary is counted: the quarantine paths must make none
static std::atomic<long> g_news{0};
static std::atomic<bool> g_fail_new{false};               // (13-15) while set, every allocation fails
void* operator new(std::size_t n) {
    g_news.fetch_add(1, std::memory_order_relaxed);
    if (g_fail_new.load(std::memory_order_relaxed)) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) {
    g_news.fetch_add(1, std::memory_order_relaxed);
    if (g_fail_new.load(std::memory_order_relaxed)) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

using namespace strata::glm;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
}

// ---- (1) a fake DLL
void* f_pi_open() { return reinterpret_cast<void*>(uintptr_t(0x1000)); }
void f_pi_close(void*) {}
const char* f_pi_error() { return "fake"; }
int f_run(void*, const char*, const char*, const int32_t*, int, const int*, int, const char*, FastEmitFn, void*,
          const PrefixBorrow*, PrefixCompletion*) { return 0; }
int f_guard_v1(const char*, const char*, const char*, int64_t) { return 0; }
int f_guard_v2(const char*, int64_t) { return 0; }
uint64_t g_abi = 0;
int g_abi_calls = 0;
uint64_t f_get_abi() { ++g_abi_calls; return g_abi; }
int f_bind(void*, const char*, const FastWeightTable33*) { return 0; }
int f_run_v33(void*, const char*, const char*, const int32_t*, int32_t, const int32_t*, int32_t, const char*, FastEmitFn,
              void*, const PrefixBorrow*, PrefixCompletion*, const FastRunOptions33*) { return 0; }

const std::string kSha = "6c1f2b9a8d7e5f4c3b2a1908f7e6d5c4b3a29180f7e6d5c4b3a29180f7e6d5c4";

FastDllLoader fake_loader(const std::map<std::string, void*>& syms) {
    FastDllLoader L;
    L.file_sha256 = [](const std::string&, std::string& hex, std::string&) { hex = kSha; return true; };
    L.load = [](const std::string&, std::string&) -> void* { return reinterpret_cast<void*>(uintptr_t(0x2000)); };
    L.symbol = [syms](void*, const char* name) -> void* {
        const auto it = syms.find(name);
        return it == syms.end() ? nullptr : it->second;
    };
    return L;
}
std::map<std::string, void*> v2_syms() {
    return {{kFastSymPiOpen, reinterpret_cast<void*>(&f_pi_open)},   {kFastSymPiClose, reinterpret_cast<void*>(&f_pi_close)},
            {kFastSymPiError, reinterpret_cast<void*>(&f_pi_error)}, {kFastSymRunV1, reinterpret_cast<void*>(&f_run)},
            {kFastSymGuardV1, reinterpret_cast<void*>(&f_guard_v1)}, {kFastSymRunV2, reinterpret_cast<void*>(&f_run)},
            {kFastSymGuardV2, reinterpret_cast<void*>(&f_guard_v2)}};
}

void abi_records_and_negotiation() {
    std::printf("-- 1. v3.3 ABI records and negotiation\n");
    check(sizeof(FastWeightView33) == 80 && sizeof(FastWeightTable33) == 128 && sizeof(FastStageSlot33) == 16 &&
              sizeof(FastIqStage33) == 40 && sizeof(FastRunOptions33) == 48,
          "record sizes 80 / 128 / 16 / 40 / 48 B");
    check(offsetof(FastWeightView33, ne) == 16 && offsetof(FastWeightView33, data) == 72 &&
              offsetof(FastWeightTable33, metadata_sha256) == 24 && offsetof(FastWeightTable33, entries) == 120 &&
              offsetof(FastIqStage33, copy) == 32 && offsetof(FastRunOptions33, stage) == 40,
          "record offsets");
    const FastAbiV33 d = fast_abi_v33_decode(fast_abi_v33_encode(3, 5, 0xABCDu));
    check(d.major == 3 && d.minor == 5 && d.features == 0xABCDu, "version word decode [63:48] / [47:32] / [31:0]");
    check(fast_abi_v33_accepts(fast_abi_v33_encode(3, 3, 0)) && fast_abi_v33_accepts(fast_abi_v33_encode(3, 9, 0)) &&
              !fast_abi_v33_accepts(fast_abi_v33_encode(3, 2, 7)) && !fast_abi_v33_accepts(fast_abi_v33_encode(2, 9, 7)) &&
              !fast_abi_v33_accepts(fast_abi_v33_encode(4, 3, 7)) && !fast_abi_v33_accepts(0),
          "accepted: major 3 and minor >= 3 only");
    check(fast_abi_v33_features(fast_abi_v33_encode(3, 9, 0xFFFFFFFFu)) == kFastFeatKnownMask &&
              fast_abi_v33_features(fast_abi_v33_encode(3, 2, 7)) == 0,
          "unknown feature bits ignored; a refused version has no features");

    std::string err;
    {   // a v3.2 DLL: no v3.3 export at all
        FastPrefillApi a;
        g_abi_calls = 0;
        check(fast_dll_open(fake_loader(v2_syms()), "x.dll", kSha, 2, a, err) && !a.has_v33() && a.v33_usable() == 0 &&
                  a.abi_v33 == 0 && g_abi_calls == 0,
              "v3.2 DLL: loads, no v3.3, every feature off");
    }
    auto with_v33 = [](bool bind, bool run) {
        auto s = v2_syms();
        s[kFastSymGetAbiV33] = reinterpret_cast<void*>(&f_get_abi);
        if (bind) s[kFastSymBindWeightsV33] = reinterpret_cast<void*>(&f_bind);
        if (run) s[kFastSymRunV33] = reinterpret_cast<void*>(&f_run_v33);
        return s;
    };
    {
        FastPrefillApi a;
        g_abi = fast_abi_v33_encode(3, 3, 7);
        check(fast_dll_open(fake_loader(with_v33(true, true)), "x.dll", kSha, 2, a, err) && a.has_v33() &&
                  a.v33_usable() == 7 && a.v33_features == 7,
              "v3.3 DLL with the bind export: LT_CACHE | WEIGHTS | IQ_RING usable");
    }
    {
        FastPrefillApi a;
        g_abi = fast_abi_v33_encode(3, 3, 7);
        check(fast_dll_open(fake_loader(with_v33(false, true)), "x.dll", kSha, 2, a, err) && a.has_v33() &&
                  a.v33_usable() == (kFastFeatLtCache | kFastFeatIqRing),
              "v3.3 DLL without the bind export: WEIGHTS not usable");
    }
    for (uint64_t v : {fast_abi_v33_encode(3, 2, 7), fast_abi_v33_encode(4, 3, 7), fast_abi_v33_encode(2, 3, 7)}) {
        FastPrefillApi a;
        g_abi = v;
        check(fast_dll_open(fake_loader(with_v33(true, true)), "x.dll", kSha, 2, a, err) && !a.has_v33() &&
                  a.v33_usable() == 0 && a.has_v2(),
              "refused version " + std::to_string(v >> 32) + ": loads with v3.3 off (the v2 entries kept)");
    }
    {
        FastPrefillApi a;
        g_abi = fast_abi_v33_encode(3, 9, 0xFFFFFFF7u);
        check(fast_dll_open(fake_loader(with_v33(true, true)), "x.dll", kSha, 2, a, err) && a.has_v33() &&
                  a.v33_usable() == 7,
              "minor 9 with unknown bits: accepted, unknown bits dropped");
    }
    {
        FastPrefillApi a;
        g_abi = fast_abi_v33_encode(3, 3, 7);
        g_abi_calls = 0;
        check(fast_dll_open(fake_loader(with_v33(true, false)), "x.dll", kSha, 2, a, err) && !a.has_v33() &&
                  a.abi_v33 == 0 && g_abi_calls == 0,
              "get_abi without the run: never called, v3.3 off");
    }
    {
        auto s = with_v33(true, true);
        s.erase(kFastSymRunV2);
        s.erase(kFastSymGuardV2);
        FastPrefillApi a;
        g_abi_calls = 0;
        check(fast_dll_open(fake_loader(s), "x.dll", kSha, 1, a, err) && !a.has_v33() && g_abi_calls == 0,
              "a DLL without the v2 pair: v3.3 never read");
    }
    for (const char* missing : {kFastSymPiClose, kFastSymGuardV1, kFastSymRunV1}) {   // a required export absent
        auto s = with_v33(true, true);
        s.erase(missing);
        FastPrefillApi a;
        FastDllOpenCode code = FastDllOpenCode::None;
        int os = 0;
        g_abi = fast_abi_v33_encode(3, 3, 7);
        g_abi_calls = 0;
        check(!fast_dll_open(fake_loader(s), "x.dll", kSha, 2, a, err, code, os) && code == FastDllOpenCode::ExportsV1 &&
                  g_abi_calls == 0 && a.abi_v33 == 0,
              std::string("v1 export ") + missing + " missing: refused before get_abi is asked (0 calls)");
    }
    {
        auto s = with_v33(true, true);
        s.erase(kFastSymGuardV2);
        FastPrefillApi a;
        FastDllOpenCode code = FastDllOpenCode::None;
        int os = 0;
        g_abi_calls = 0;
        check(!fast_dll_open(fake_loader(s), "x.dll", kSha, 2, a, err, code, os) && code == FastDllOpenCode::ExportsV2 &&
                  g_abi_calls == 0,
              "api 2 without the v2 guard: refused before get_abi is asked");
    }
}

// ---- (2) the token and the lease
void owner_and_lease() {
    std::printf("-- 2. staging trio token and lease\n");
    {
        FastStageOwner o;
        check(o.engine_owned() && !o.knob_locked() && fast_stage_engine_check(o), "starts as the engine's");
        check(o.try_lend() && o.fastpf_owned() && !o.try_lend() && o.knob_locked(), "lent once; a second lend refused");
        check(!fast_stage_engine_check(o) && o.violations() == 1, "engine-side check refused while lent (counted)");
        check(o.give_back() && o.engine_owned() && !o.give_back(), "given back once");
        o.quarantine();
        check(o.quarantined() && o.fastpf_owned() && !o.engine_owned() && !o.give_back() && !o.try_lend() &&
                  o.knob_locked() && o.quarantined(),
              "quarantine is for good (one word: neither give_back nor try_lend moves it)");
    }
    {   // refused / failed lend, or the DLL never called: the guard gives the token back on its own
        FastStageOwner o;
        { FastStageLease l(o); check(l.acquire() && o.fastpf_owned(), "lease acquired"); }
        check(o.engine_owned() && !o.quarantined(), "an early return (no call) gives the token back");
    }
    {
        FastStageOwner o;
        {
            FastStageLease l(o);
            l.acquire();
            l.enter_call();
            l.note_proof(true);                           // also what !called gives: proof = true
            check(l.settle() && o.engine_owned() && !l.kept(), "proof: back to the engine before import");
        }
        check(o.engine_owned(), "settled lease's destructor changes nothing");
    }
    {
        FastStageOwner o;
        {
            FastStageLease l(o);
            l.acquire();
            l.enter_call();
            l.note_proof(false);
            check(!l.settle() && l.kept() && o.quarantined(), "no_drain_proof: the token stays quarantined");
        }
        check(o.quarantined() && !o.engine_owned() && o.knob_locked(), "still quarantined after the lease ends");
    }
    {
        FastStageOwner o;
        {
            FastStageLease l(o);
            l.acquire();
            l.enter_call();                               // an exception before note_proof: treated as no proof
        }
        check(o.quarantined(), "an exit after the call with no proof noted keeps the token");
    }
    {
        FastStageOwner o;
        o.try_lend();
        FastStageLease l(o);
        check(!l.acquire() && !l.held(), "a held token cannot be leased again");
        o.give_back();
        check(o.engine_owned(), "the failed lease did not touch the token");
    }
    {   // no IQ_RING: no owner at all - the lease never acquires and its end does nothing; the trio is the engine's
        FastStageLease l(static_cast<FastStageOwner*>(nullptr));
        check(!l.acquire() && !l.held() && l.settle(), "null owner: never acquired, settle reports the engine's");
        check(fast_stage_ring_owned(nullptr), "null owner: every engine-side section may go on");
    }
    {   // the five engine-side sites (decode miss, demand, stager, prompt overlap, staged import) all refuse while lent,
        // whatever thread they run on, and all pass again after settle
        FastStageOwner o;
        FastStageLease l(o);
        l.acquire();
        std::atomic<int> refused{0};
        std::vector<std::thread> th;
        for (int site = 0; site < 5; ++site) th.emplace_back([&] { if (!fast_stage_ring_owned(&o)) ++refused; });
        for (auto& t : th) t.join();
        check(refused.load() == 5, "5 engine-side sites refused while lent (any thread)");
        l.enter_call();
        l.note_proof(true);
        l.settle();
        int ok = 0;
        for (int site = 0; site < 5; ++site) ok += fast_stage_ring_owned(&o) ? 1 : 0;
        check(ok == 5, "5 engine-side sites pass after the lease settled");
    }
}

// ---- (3) the copy callback
int g_pool_calls = 0;
void fake_pool_copy(void* pool, void* dst, const void* src, uint64_t n) {
    ++g_pool_calls;
    (void) pool;
    std::memcpy(dst, src, size_t(n));
}
void throwing_copy(void*, void*, const void*, uint64_t) { throw std::runtime_error("copy failed"); }

void copy_callback() {
    std::printf("-- 3. copy callback\n");
    FastStageOwner o;
    FastStageCopyCtx c;
    c.owner = &o;
    c.copy = &fake_pool_copy;
    std::vector<uint8_t> src(4096, 0xA5), dst(4096, 0);
    g_pool_calls = 0;
    check(fast_stage_copy_cb(&c, dst.data(), src.data(), src.size()) == 1 && dst[0] == 0 && g_pool_calls == 0 &&
              c.refused == 1 && o.violations() == 1,
          "token not FastPF's: refused, nothing copied");
    o.try_lend();
    std::atomic<int> bad{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 3; ++t)                           // serialized calls from different OS threads
        th.emplace_back([&] {
            std::vector<uint8_t> d(4096, 0);
            if (fast_stage_copy_cb(&c, d.data(), src.data(), d.size()) != 0 || d[4095] != 0xA5) ++bad;
        }), th.back().join();
    check(bad.load() == 0 && g_pool_calls == 3, "token FastPF's: copies through the pool from any thread");
    check(fast_stage_copy_cb(nullptr, dst.data(), src.data(), 8) == 2 && fast_stage_copy_cb(&c, nullptr, src.data(), 8) == 2 &&
              fast_stage_copy_cb(&c, dst.data(), src.data(), 0) == 0,
          "bad arguments: 2; zero bytes: 0");
    c.copy = &throwing_copy;
    check(fast_stage_copy_cb(&c, dst.data(), src.data(), 8) == 3 && c.failed >= 1, "a throwing copy becomes status 3");
    c.copy = nullptr;
    std::fill(dst.begin(), dst.end(), uint8_t(0));
    check(fast_stage_copy_cb(&c, dst.data(), src.data(), dst.size()) == 0 && dst[100] == 0xA5, "copy == nullptr: memcpy");
    o.give_back();
    check(fast_stage_copy_cb(&c, dst.data(), src.data(), 8) == 1, "given back: refused again");
}

// ---- (4) stage / options / picker / teardown / proof
bool cells_are(const FastUnusedCells& c, std::vector<int> want) {
    if (c.n != int(want.size())) return false;
    for (int i = 0; i < c.n; ++i)
        if (c.idx[size_t(i)] != want[size_t(i)]) return false;
    return true;
}

void stage_options_teardown() {
    std::printf("-- 4. IQ stage, run options, cell picker, teardown, proof\n");
    std::vector<uint8_t> a(1024), b(1024), c(1024);
    FastStageSlot33 slots[5] = {{a.data(), 1024}, {b.data(), 1024}, {c.data(), 1024}, {a.data() + 512, 512}, {c.data(), 1024}};
    FastIqStage33 s{};
    s.size = sizeof(FastIqStage33);
    s.version = kFastIqStageVersion;
    s.slot_count = 1;
    s.slots = slots;
    const char* why = "";
    check(fast_iq_stage_check(s, 1024, why), "1 slot (the dedicated cell)");
    s.slot_count = 3;
    check(fast_iq_stage_check(s, 1024, why), "3 disjoint slots");
    check(!fast_iq_stage_check(s, 2048, why) && std::string(why) == "stage_slot_small", "a slot smaller than one expert");
    s.slot_count = 4;
    check(!fast_iq_stage_check(s, 256, why) && std::string(why) == "stage_slot_overlap", "overlapping slots refused");
    s.slot_count = 5;
    check(!fast_iq_stage_check(s, 256, why) && std::string(why) == "stage_slots", "5 slots refused");
    s.slot_count = 0;
    check(!fast_iq_stage_check(s, 256, why), "0 slots refused");
    s.slot_count = 1;
    s.reserved = 1;
    check(!fast_iq_stage_check(s, 256, why) && std::string(why) == "stage_header", "reserved != 0 refused");
    s.reserved = 0;

    FastRunOptions33 o = fast_make_run_options33(kFastFeatLtCache, 5, nullptr, nullptr, &s);
    check(fast_run_options33_check(o, why) && o.weight_generation == 0 && o.stage == nullptr,
          "LT_CACHE only: no generation, no stage");
    o = fast_make_run_options33(kFastFeatWeights | kFastFeatIqRing, 9, nullptr, nullptr, &s);
    check(fast_run_options33_check(o, why) && o.weight_generation == 9 && o.stage == &s, "WEIGHTS | IQ_RING");
    FastRunOptions33 bad = o;
    bad.flags |= 8;
    check(!fast_run_options33_check(bad, why) && std::string(why) == "options_flags", "unknown flag refused");
    bad = o;
    bad.reserved = 1;
    check(!fast_run_options33_check(bad, why), "reserved refused");
    bad = o;
    bad.weight_generation = 0;
    check(!fast_run_options33_check(bad, why) && std::string(why) == "options_generation", "WEIGHTS without a generation");
    bad = o;
    bad.stage = nullptr;
    check(!fast_run_options33_check(bad, why) && std::string(why) == "options_stage", "IQ_RING without a stage");

    const long n0 = g_news.load();
    const FastUnusedCells p1 = fast_stage_pick_unused_cells(3, 8, 2, 100, 50);
    const long n1 = g_news.load();                     // before check()'s message is built
    check(n1 == n0, "the cell picker allocates nothing");
    check(cells_are(p1, {3, 4}), "unused cells 3, 4 (ring 0..2 kept)");
    check(cells_are(fast_stage_pick_unused_cells(3, 8, 9, 100, 50), {3, 4, 5}), "at most 3 extra cells");
    check(cells_are(fast_stage_pick_unused_cells(3, 4, 3, 100, 50), {3}), "only the cells past the ring");
    check(fast_stage_pick_unused_cells(8, 8, 2, 100, 50).n == 0, "ring == allocation: none (single slot)");
    check(fast_stage_pick_unused_cells(3, 8, 2, 40, 50).n == 0, "cells smaller than an expert: none");
    check(fast_stage_pick_unused_cells(3, 8, 0, 100, 50).n == 0, "no extra slot asked: none");

    check(!fast_teardown_keep(false, true, false).any() && !fast_teardown_keep(false, false, false).any(),
          "drained: nothing kept (teardown as before)");
    const FastTeardownKeep k1 = fast_teardown_keep(true, false, false);
    check(k1.abandon && !k1.weights && !k1.stage_trio, "no proof (any feature): the whole engine state is abandoned");
    const FastTeardownKeep k2 = fast_teardown_keep(true, true, true);
    check(k2.abandon && k2.weights && k2.stage_trio, "no proof with bound weights and a lent trio: abandoned, both named");
    const FastTeardownKeep k3 = fast_teardown_keep(false, false, true);
    check(k3.abandon && k3.stage_trio, "the trio's quarantine alone (an exit before fast_return): abandoned");

    PrefixCompletion done{};
    done.epoch = done.join_recorded = 7;
    done.join_complete = 1;
    check(fast_completion_proof(done, 7) && fast_completion_proof_v33(done, 7), "proof (both entries)");
    done.worker_alive = 1;
    check(fast_completion_proof(done, 7) && !fast_completion_proof_v33(done, 7), "v3.3: a live worker is no proof");
    done.worker_alive = 0;
    done.cuda_error = 1;
    check(!fast_completion_proof_v33(done, 7), "v3.3: a CUDA error (e.g. the expand stream's sync) is no proof");
    done.cuda_error = 0;
    check(!fast_completion_proof_v33(done, 8) && !fast_completion_proof_v33(done, 0), "v3.3: epoch mismatch / 0");
}

// ---- (5) the weight table
std::vector<FastWeightSource> sources(std::vector<std::vector<uint8_t>>& mem) {
    std::vector<FastWeightSource> v;
    auto add = [&](const std::string& name, uint32_t type, uint32_t storage, std::array<uint64_t, 4> ne, uint64_t bytes) {
        mem.emplace_back(size_t(bytes));
        FastWeightSource s;
        s.name = name;
        s.ggml_type = type;
        s.storage = storage;
        for (int d = 0; d < 4; ++d) s.ne[d] = ne[size_t(d)];
        s.bytes = bytes;
        s.alloc_bytes = bytes;
        s.data = mem.back().data();
        s.bf16_from_q8_verified = storage == kFastWeightStorageBf16FromQ8;
        v.push_back(s);
    };
    add("blk.0.attn_q.weight", kFastGgmlQ6_K, kFastWeightStorageDevice, {4096, 64, 1, 1}, 64 * (4096 / 256 * 210));
    add("blk.0.ssm_beta.weight", kFastGgmlQ8_0, kFastWeightStorageBf16FromQ8, {4096, 64, 1, 1}, 4096 * 64 * 2);
    add("blk.0.attn_norm.weight", kFastGgmlF32, kFastWeightStorageDevice, {4096, 1, 1, 1}, 4096 * 4);
    add("blk.3.attn_k_b.weight", kFastGgmlQ8_0, kFastWeightStorageDevice, {256, 512, 4, 1}, 512 * 4 * (256 / 32 * 34));
    add("token_embd.weight", kFastGgmlQ6_K, kFastWeightStorageHostEmbed, {4096, 32, 1, 1}, 32 * (4096 / 256 * 210));
    return v;
}

void weight_table() {
    std::printf("-- 5. weight table\n");
    std::array<std::array<uint8_t, 32>, 3> dig{};
    for (int k = 0; k < 3; ++k) dig[size_t(k)].fill(uint8_t(0x10 + k));
    std::vector<std::vector<uint8_t>> mem;
    mem.reserve(64);
    const std::vector<FastWeightSource> good = sources(mem);
    std::string why;
    {
        FastWeightTableHolder h;
        check(fast_weight_table_build(good, 0, 3, dig, h, why), "a valid table: " + why);
        check(h.table.size == 128 && h.table.version == 1 && h.table.count == 5 && h.table.generation == 3 &&
                  h.table.entries == h.views.data() && h.table.metadata_sha256[2][31] == 0x12,
              "table header");
        const FastWeightView33& q = h.views[1];
        check(q.storage == kFastWeightStorageBf16FromQ8 && q.ggml_type == kFastGgmlQ8_0 && q.row_bytes == 8192 &&
                  q.bytes == 4096u * 64 * 2 && q.flags == 0 && std::string(q.name, q.name_bytes) == "blk.0.ssm_beta.weight",
              "BF16-from-Q8_0 view: type 8, BF16 row stride");
        check(h.views[0].row_bytes == 3360 && h.views[3].row_bytes == 272 && h.views[3].ne[2] == 4 &&
                  h.views[4].storage == kFastWeightStorageHostEmbed && h.views[4].row_bytes == 3360,
              "Q6_K / Q8_0 head / host embedding row strides");
    }
    auto refuse = [&](std::vector<FastWeightSource> v, const std::string& token, const std::string& what) {
        FastWeightTableHolder h;
        std::string w;
        const bool ok = fast_weight_table_build(v, 0, 3, dig, h, w);
        check(!ok && w == token && h.views.empty(), what + " -> " + token + " (got " + w + ")");
    };
    { auto v = good; v[1].bf16_from_q8_verified = false; refuse(v, "provenance_unverified", "unverified BF16-from-Q8_0"); }
    { auto v = good; v[1].ggml_type = kFastGgmlBF16; refuse(v, "weights_type", "storage 2 not typed Q8_0"); }
    { auto v = good; v[2].name = v[0].name; refuse(v, "weights_duplicate", "duplicate name"); }
    { auto v = good; v[2].name = ""; refuse(v, "weights_name", "empty name"); }
    { auto v = good; v[2].name = std::string(128, 'a'); refuse(v, "weights_name", "128-byte name"); }
    { auto v = good; v[2].name = std::string("a\0b", 3); refuse(v, "weights_name", "name with a NUL"); }
    { auto v = good; v[0].bytes -= 1; refuse(v, "weights_bytes", "payload bytes != rows * row_bytes"); }
    { auto v = good; v[0].alloc_bytes -= 1; refuse(v, "weights_range", "payload past its allocation"); }
    { auto v = good; v[0].data = nullptr; refuse(v, "weights_missing", "null payload"); }
    { auto v = good; v[0].ggml_type = 99; refuse(v, "weights_type", "unknown type"); }
    { auto v = good; v[0].storage = 4; refuse(v, "weights_storage", "unknown storage"); }
    { auto v = good; v[4].bytes += 210; v[4].alloc_bytes += 210; refuse(v, "weights_embed", "host embedding size != N * row"); }
    { auto v = good; v[4].ggml_type = kFastGgmlQ8_0; refuse(v, "weights_embed", "host embedding not Q6_K / Q4_K"); }
    { auto v = good; v.push_back(v[4]); v.back().name = "token_embd2.weight"; refuse(v, "weights_embed", "two host embeddings"); }
    { auto v = good; v[0].ne[1] = UINT64_MAX / 2; v[0].ne[2] = 4; refuse(v, "weights_shape", "rows overflow"); }
    { auto v = good; v[0].ne[0] = 0; refuse(v, "weights_shape", "ne0 0"); }
    { auto v = good; v[1].ne[0] = (UINT64_MAX / 2 + 1) & ~uint64_t(31); refuse(v, "weights_shape", "BF16 row bytes overflow"); }
    check(fast_ggml_row_bytes(kFastGgmlF32, UINT64_MAX / 4 + 1) == 0 && fast_ggml_row_bytes(kFastGgmlF16, UINT64_MAX / 2) == 0 &&
              fast_ggml_row_bytes(kFastGgmlF32, UINT64_MAX / 4) == (UINT64_MAX / 4) * 4,
          "row bytes: an overflowing width is unknown (0)");
    refuse({}, "weights_count", "no source");
    {
        std::vector<FastWeightSource> many(2049, good[2]);
        for (size_t i = 0; i < many.size(); ++i) many[i].name = "t" + std::to_string(i);
        refuse(many, "weights_count", "2049 sources");
    }
    {
        FastWeightTableHolder h;
        check(!fast_weight_table_build(good, 0, 0, dig, h, why) && why == "weights_generation", "generation 0 refused");
    }
    check(fast_embd_host_size_ok(kFastGgmlQ6_K, 154880, 154880ull * 3360) &&
              fast_embd_host_size_ok(kFastGgmlQ4_K, 154880, 154880ull * 2304) &&
              !fast_embd_host_size_ok(kFastGgmlQ6_K, 154880, 154880ull * 2304) && !fast_embd_host_size_ok(kFastGgmlQ6_K, 0, 0),
          "host embedding rule: N x row_bytes(type, 4096), Q6_K 3360 / Q4_K 2304");

    // the Q8_0 scale finiteness (FP16 d = the first 2 bytes of each 34-byte block): the expansion's own result (one
    // pass, no second scan) equals the separate scan, and the BF16 it writes does not depend on the check
    std::vector<uint8_t> q(34 * 4, 0);
    const uint16_t ds[4] = {0x3C00u /* 1.0 */, 0x8000u /* -0 */, 0x0001u /* subnormal */, 0x7BFFu /* 65504 */};
    for (int k = 0; k < 4; ++k) {
        std::memcpy(q.data() + 34 * k, &ds[k], 2);
        for (int j = 0; j < 32; ++j) q[size_t(34 * k + 2 + j)] = uint8_t(j * 7 + k);
    }
    std::vector<uint16_t> bf(128, 0);
    check(q8_0_scales_finite(q.data(), 128) && q8_0_to_bf16(q.data(), 128, bf.data()),
          "finite, -0, subnormal and max scales pass (scan and expansion agree)");
    for (uint16_t badd : {uint16_t(0x7C00u), uint16_t(0xFC00u), uint16_t(0x7E00u), uint16_t(0xFE01u)}) {
        std::vector<uint8_t> r = q;
        std::memcpy(r.data() + 34 * 2, &badd, 2);
        std::vector<uint16_t> bf2(128, 0);
        const bool expanded = q8_0_to_bf16(r.data(), 128, bf2.data());
        check(!q8_0_scales_finite(r.data(), 128) && !expanded &&
                  std::equal(bf.begin(), bf.begin() + 64, bf2.begin()) && std::equal(bf.begin() + 96, bf.end(), bf2.begin() + 96),
              "a non-finite scale (Inf / -Inf / NaN) in block 2: found by the expansion's pass, other blocks unchanged");
    }
}

// ---- (6) WEIGHTS off reasons, env parsers
void reasons_and_env() {
    std::printf("-- 6. WEIGHTS off reasons and env parsers\n");
    check(std::string(fast_weights_unavailable_reason(false, 7, true, true, 7)) == "no_v33", "no v3.3");
    check(std::string(fast_weights_unavailable_reason(true, 5, true, true, 7)) == "not_advertised", "not advertised");
    check(std::string(fast_weights_unavailable_reason(true, 7, false, true, 7)) == "no_bind_export", "no bind export");
    check(std::string(fast_weights_unavailable_reason(true, 7, true, false, 7)) == "mtp_off", "MTP off");
    check(std::string(fast_weights_unavailable_reason(true, 7, true, true, 5)) == "not_requested", "not requested");
    check(std::string(fast_weights_unavailable_reason(true, 7, true, true, 2)).empty(), "usable");
    check(parse_fast_v33_request(nullptr) == 0 && parse_fast_v33_request("") == 0 && parse_fast_v33_request("0") == 0 &&
              parse_fast_v33_request("7") == 7 && parse_fast_v33_request("3") == 3 && parse_fast_v33_request("8") == -1 &&
              parse_fast_v33_request("-1") == -1 && parse_fast_v33_request("1 ") == -1 && parse_fast_v33_request("x") == -1,
          "SEIDAN_FASTPF_V33: 0..7, unset 0, else -1");
    check(parse_fast_v33_slots(nullptr) == 1 && parse_fast_v33_slots("") == 1 && parse_fast_v33_slots("4") == 4 &&
              parse_fast_v33_slots("0") == -1 && parse_fast_v33_slots("5") == -1 && parse_fast_v33_slots("22") == -1,
          "SEIDAN_FASTPF_V33_SLOTS: 1..4, unset 1, else -1");
}

// ---- (7) kv_in_place rule, the open line, the 3-way check
std::string cap_keys(const FastPrefillApi& a) {
    char b[kFastOpenKeysCap];
    return fast_open_cap_keys(a, b, sizeof b);
}
std::string tail_keys(const FastPrefillApi& a, bool active, int q) {
    char b[kFastOpenKeysCap];
    return fast_open_tail_keys(a, active, q, b, sizeof b);
}
std::string v33_line(const FastPrefillApi& a, uint32_t req, uint32_t eff, const char* off, int slots) {
    char b[kFastOpenV33LineCap];
    return fast_open_v33_line(a, req, eff, off, slots, b, sizeof b);
}

void kv_in_place_and_open_line() {
    std::printf("-- 7. kv_in_place rule, open line keys, 3-way check\n");
    FastKvInPlaceGate g;
    g.fast_on = true; g.api = 2; g.faces = 1; g.workspaces = 1; g.dll_kv_in_place = true; g.has_mtp = true;
    g.env_enabled = true; g.has_sink = true; g.kvq_mode = 0;
    check(fast_kv_in_place_active_eval(g), "fp16: active with every common condition");
    {
        FastKvInPlaceGate f = g;
        f.dll_supports_quant = false;
        f.policy_allows_quant = false;
        check(fast_kv_in_place_active_eval(f), "fp16 never depends on caps or policy");
    }
    for (int i = 0; i < 8; ++i) {
        FastKvInPlaceGate f = g;
        switch (i) {
        case 0: f.fast_on = false; break;
        case 1: f.api = 1; break;
        case 2: f.faces = 2; break;
        case 3: f.workspaces = 24; break;
        case 4: f.dll_kv_in_place = false; break;
        case 5: f.has_mtp = false; break;
        case 6: f.env_enabled = false; break;
        case 7: f.has_sink = false; break;
        }
        check(!fast_kv_in_place_active_eval(f), "a common condition off -> inactive (" + std::to_string(i) + ")");
    }
    for (int q : {1, 2}) {
        FastKvInPlaceGate f = g;
        f.kvq_mode = q;
        f.dll_supports_quant = true; f.policy_allows_quant = true;
        check(fast_kv_in_place_active_eval(f), "quant " + std::to_string(q) + ": caps and policy -> active");
        f.dll_supports_quant = false;
        check(!fast_kv_in_place_active_eval(f), "quant " + std::to_string(q) + ": no caps bit -> inactive");
        f.dll_supports_quant = true; f.policy_allows_quant = false;
        check(!fast_kv_in_place_active_eval(f), "quant " + std::to_string(q) + ": policy fp16 only -> inactive");
    }
    {
        FastKvInPlaceGate f = g;
        f.kvq_mode = 3; f.dll_supports_quant = true; f.policy_allows_quant = true;
        check(!fast_kv_in_place_active_eval(f), "unknown mode -> inactive");
    }

    FastPrefillApi old;                                   // a DLL with the v2 pair only
    old.run_borrowed_v2 = &f_run;
    old.lease_guard_v2 = &f_guard_v2;
    check(cap_keys(old).empty() && tail_keys(old, false, 0).empty() && tail_keys(old, false, 1).empty(),
          "old DLL: no capability keys, no tail (its open line unchanged)");
    {   // the open line's keys are formatted into the caller's fixed buffers: no allocation on the open path
        char b1[kFastOpenKeysCap], b2[kFastOpenKeysCap];
        FastPrefillApi kvc = old;
        kvc.kv_in_place = true;
        kvc.run_borrowed_v3 = reinterpret_cast<FastRunBorrowedV3Fn>(&f_run_v33);
        kvc.run_borrowed_img_v2 = reinterpret_cast<FastRunBorrowedImgV2Fn>(&f_run_v33);
        kvc.has_kv_in_place_caps_export = true;
        kvc.kv_in_place_caps = 0x3;
        const long n0 = g_news.load();
        const char* c1 = fast_open_cap_keys(kvc, b1, sizeof b1);
        const char* t1 = fast_open_tail_keys(kvc, true, 1, b2, sizeof b2);
        const bool none = g_news.load() == n0;
        check(none && c1 == b1 && t1 == b2 && std::strcmp(b1, " chunk_iq=0 kv_in_place=1") == 0 &&
                  std::strcmp(b2, " kv_in_place_caps=0x3 kv_in_place_quant=1") == 0,
              "cap / tail keys written into fixed buffers, no allocation");
        char tiny[8];
        check(std::strlen(fast_open_tail_keys(kvc, true, 1, tiny, sizeof tiny)) < sizeof tiny, "a short buffer is cut, never overrun");
    }
    FastPrefillApi chunk = old;
    chunk.chunk_iq = true;
    check(cap_keys(chunk) == " chunk_iq=1 kv_in_place=0", "chunk_iq only: ' chunk_iq=1 kv_in_place=0'");
    FastPrefillApi kv = old;
    kv.kv_in_place = true;
    kv.run_borrowed_v3 = reinterpret_cast<FastRunBorrowedV3Fn>(&f_run_v33);
    kv.run_borrowed_img_v2 = reinterpret_cast<FastRunBorrowedImgV2Fn>(&f_run_v33);
    check(cap_keys(kv) == " chunk_iq=0 kv_in_place=1" && tail_keys(kv, true, 0).empty(),
          "kv_in_place without the caps export (fp16 active): no tail");
    kv.has_kv_in_place_caps_export = true;
    kv.kv_in_place_caps = 0x3;
    check(tail_keys(kv, false, 0) == " kv_in_place_caps=0x3", "caps export: ' kv_in_place_caps=0x3'");
    check(tail_keys(kv, true, 0) == " kv_in_place_caps=0x3", "active fp16: no quant key");
    check(tail_keys(kv, true, 1) == " kv_in_place_caps=0x3 kv_in_place_quant=1", "active q8: quant key");
    check(tail_keys(kv, false, 1) == " kv_in_place_caps=0x3", "inactive q8: no quant key");

    FastPrefillApi v = old;
    v.get_abi_v33 = &f_get_abi;
    v.run_borrowed_v33 = &f_run_v33;
    v.bind_weights_v33 = &f_bind;
    v.abi_v33 = fast_abi_v33_encode(3, 3, 7);
    v.v33_features = 7;
    check(v33_line(v, 7, 5, "mtp_off", 1) ==
              "INFO fast_prefill_v33 abi=0x0003000300000007 usable=0x7 requested=0x7 flags=0x5 weights=mtp_off slots=1",
          "the v3.3 line: " + v33_line(v, 7, 5, "mtp_off", 1));
    check(v33_line(v, 2, 2, "", 0).find(" weights=on slots=0") != std::string::npos, "WEIGHTS on: weights=on");

    const std::string t0 = "0", t1 = "1", t2 = "2", empty, tx = "x", t11 = "11", t3 = "3";
    check(fast_kv_in_place_import_three_way(1, &t1, 1) && fast_kv_in_place_import_three_way(2, &t2, 2) &&
              fast_kv_in_place_import_three_way(0, &t0, 0),
          "armed == image tag == engine: accepted");
    check(!fast_kv_in_place_import_three_way(1, &t0, 1) && !fast_kv_in_place_import_three_way(1, &t2, 1) &&
              !fast_kv_in_place_import_three_way(1, &t1, 0) && !fast_kv_in_place_import_three_way(-1, &t1, 1),
          "any one of the three different / disarmed: refused");
    check(fast_kv_in_place_import_three_way(0, nullptr, 0) && !fast_kv_in_place_import_three_way(1, nullptr, 1),
          "no key: fp16 only");
    check(!fast_kv_in_place_import_three_way(0, &empty, 0) && !fast_kv_in_place_import_three_way(1, &empty, 1),
          "a key present but empty: refused, fp16 included");
    check(!fast_kv_in_place_import_three_way(1, &tx, 1) && !fast_kv_in_place_import_three_way(1, &t11, 1) &&
              !fast_kv_in_place_import_three_way(3, &t3, 3),
          "malformed tag / unknown mode: refused");
}

// ---- (8) the call guard, the frame and the teardown: any feature, no allocation
struct FakeSpan {                                         // the lent span of a fake engine
    bool lent = false, quarantined = false;
    int returns = 0, quarantines = 0;
    bool give_back_ok = true;
};
struct FakeCallOps {
    FakeSpan& s;
    bool give_back() noexcept {
        ++s.returns;
        if (s.give_back_ok) s.lent = false;
        return s.give_back_ok;
    }
    void quarantine() noexcept {
        ++s.quarantines;
        s.quarantined = true;
    }
};
static_assert(noexcept(std::declval<FastStageLease&>().settle()) && noexcept(std::declval<FastStageOwner&>().quarantine()),
              "the token's quarantine path is noexcept");
static_assert(std::is_nothrow_destructible<FastCallGuard<FakeCallOps>>::value &&
                  std::is_nothrow_destructible<FastStageLease>::value && std::is_nothrow_destructible<FastCallFrame>::value,
              "the guards and the frame end without throwing");
static_assert(noexcept(std::declval<FastCallFrame&>().begin()) && noexcept(std::declval<std::unique_ptr<FastCallFrame>&>().release()),
              "clearing the frame and keeping it are noexcept");

/// A sink that records emit calls after the engine side is gone (the late emit of a DLL worker).
struct LateSink final : FastPrefillSink {
    int* emits;
    explicit LateSink(int* e) : emits(e) {}
    int emit(int, int, int, uint64_t, const void*, uint64_t) noexcept override { ++*emits; return 0; }
    bool finish(PrefixImage&, std::string&) override { return false; }
};

/// The engine state a quarantined ~Engine releases whole (the frame, the token, the host view, the STOP cell).
struct FakeEngineState {
    FastCallFrame frame;
    std::unique_ptr<FastStageOwner> owner;
    std::vector<LeaseExpert> view;
    volatile uint32_t stop_cell = 0;
    bool quarantined = false;
};

void call_guard_and_teardown() {
    std::printf("-- 8. call guard, frame, teardown (any feature, no allocation)\n");
    {   // an exception after the lend, before the dispatch: the span goes back (fast_return with a proof), no quarantine
        FakeSpan s;
        FakeCallOps ops{s};
        try {
            FastCallGuard<FakeCallOps> g(ops);
            s.lent = true;
            g.lent();
            throw std::runtime_error("allocation failed before the dispatch");
        } catch (const std::exception&) {}
        check(s.returns == 1 && !s.lent && s.quarantines == 0, "exception before the dispatch: span returned, not quarantined");
    }
    {   // an LT_CACHE / WEIGHTS call (no IQ_RING: no token taken) dispatched, then an exception: quarantined anyway
        for (uint32_t flags : {kFastFeatLtCache, kFastFeatWeights, uint32_t(0)}) {
            FakeSpan s;
            FakeCallOps ops{s};
            FastStageOwner token;                         // present but never taken (no IQ_RING in flags)
            try {
                FastStageLease lease((flags & kFastFeatIqRing) ? &token : nullptr);
                FastCallGuard<FakeCallOps> g(ops);
                s.lent = true;
                g.lent();
                lease.enter_call();
                g.dispatched();
                throw std::runtime_error("worker call threw");
            } catch (const std::exception&) {}
            check(s.quarantines == 1 && s.quarantined && s.returns == 0 && s.lent && token.engine_owned(),
                  "flags " + std::to_string(flags) + ": an exception after the dispatch quarantines (span kept, token untouched)");
        }
    }
    {   // proof(false) quarantines at once (before fast_return), once; returned() then leaves it so
        FakeSpan s;
        FakeCallOps ops{s};
        {
            FastCallGuard<FakeCallOps> g(ops);
            g.lent();
            g.dispatched();
            g.proof(false);
            check(s.quarantines == 1 && g.no_proof(), "no proof: quarantined at once");
            g.returned();
        }
        check(s.quarantines == 1 && s.returns == 0, "... and only once, the span never given back");
    }
    {   // a proven call whose fast_return ran: nothing more at scope end; a proven call whose fast_return did not run
        FakeSpan s;
        FakeCallOps ops{s};
        { FastCallGuard<FakeCallOps> g(ops); g.lent(); g.dispatched(); g.proof(true); g.returned(); }
        check(s.returns == 0 && s.quarantines == 0, "proven and returned: the guard does nothing");
        { FastCallGuard<FakeCallOps> g(ops); g.lent(); g.dispatched(); g.proof(true); }
        check(s.returns == 1 && s.quarantines == 0, "proven, fast_return skipped by an exit: the span goes back");
        { FastCallGuard<FakeCallOps> g(ops); g.lent(); check(g.give_back_now() && !g.give_back_now(), "give_back_now once"); }
        check(s.returns == 2, "give_back_now: the scope end does not return it twice");
        { FastCallGuard<FakeCallOps> g(ops); }
        check(s.returns == 2 && s.quarantines == 0, "never lent: nothing");
    }
    {   // (iii) the quarantine itself, the token's quarantine and the teardown rule allocate nothing
        FakeSpan s;
        FakeCallOps ops{s};
        FastStageOwner token;
        const long n0 = g_news.load();
        {
            FastStageLease lease(token);
            FastCallGuard<FakeCallOps> g(ops);
            lease.acquire();
            g.lent();
            lease.enter_call();
            g.dispatched();
            lease.note_proof(false);
            g.proof(false);
            (void) lease.settle();
        }
        const FastTeardownKeep k = fast_teardown_keep(s.quarantined, true, token.quarantined());
        const long n1 = g_news.load();
        check(n1 == n0 && k.abandon && k.stage_trio && token.quarantined(),
              "quarantine (guard + token) and the teardown rule: 0 allocations");
    }
    {   // (i, host side) the frame a quarantined engine keeps: ~Engine releases the state whole (no allocation, nothing
        // freed); a late DLL callback still finds its user, its owner, its slot and its sink, and copies; the engine
        // side stays refused
        int late_emits = 0;
        std::vector<uint8_t> cell(512, 0), blob(512, 0x3C);
        std::unique_ptr<FakeEngineState> st(new FakeEngineState);
        st->owner.reset(new FastStageOwner);
        st->frame.iq.reset(new FastIqCallState);
        st->frame.sink.reset(new LateSink(&late_emits));
        st->frame.ids.assign(64, 7);
        st->view.assign(4, LeaseExpert{});
        st->view[1].host = blob.data();
        FastIqCallState& cs = *st->frame.iq;
        cs.ctx.owner = st->owner.get();
        cs.ctx.copy = &fake_pool_copy;
        cs.slots[0] = FastStageSlot33{cell.data(), cell.size()};
        cs.stage.slots = cs.slots.data();
        cs.stage.slot_count = 1;
        cs.stage.user = &cs.ctx;
        cs.stage.copy = &fast_stage_copy_cb;
        st->frame.borrow.experts = st->view.data();
        st->frame.borrow.stop = &st->stop_cell;
        check(st->owner->try_lend(), "IQ call: the token lent");
        st->owner->quarantine();
        st->quarantined = true;
        const FastIqStage33* const dll_stage = &cs.stage;               // what the DLL holds
        const PrefixBorrow* const dll_borrow = &st->frame.borrow;
        FastPrefillSink* const dll_user = st->frame.sink.get();
        const long n0 = g_news.load();
        const FastTeardownKeep k = fast_teardown_keep(st->quarantined, false, st->owner->quarantined());
        FakeEngineState* kept = k.any() ? st.release() : nullptr;      // ~Engine: release, never delete
        st.reset();
        const long n1 = g_news.load();
        check(n1 == n0 && kept != nullptr, "~Engine's abandon: the state released, 0 allocations");
        g_pool_calls = 0;
        const LeaseExpert& x = dll_borrow->experts[1];
        const int rc = dll_stage->copy(dll_stage->user, dll_stage->slots[0].host, x.host, 512);
        const int e = fast_prefill_emit(dll_user, kFastEmitHidden, -1, kFastTypeBF16, 0, nullptr, 0);
        check(rc == 0 && cell[511] == 0x3C && g_pool_calls == 1 && *dll_borrow->stop == 0 && e == 0 && late_emits == 1,
              "after ~Engine a late callback copies through the kept frame and a late emit reaches the kept sink");
        check(!fast_stage_ring_owned(kept->owner.get()), "the engine side stays refused under the quarantine");
    }
}

// ---- (9) the v3.3 preflight before the lend, the token at the cut, an exception after the cut
struct FakeLend {                                         // fast_lend_sequence's Ops on a fake span
    FastStageLease* lease = nullptr;
    bool drained = false, cut_done = false;
    int cuts = 0;
    bool el_update0(std::string&) { return true; }
    bool drain(std::string&) { drained = true; return true; }
    void pf_clear() {}
    bool cut(uint64_t keep, std::string& w) {
        return fast_cut_with_token(lease, [this](uint64_t, std::string&) { cut_done = true; ++cuts; return true; }, keep, w);
    }
};
FastLendInputs lend_inputs() {
    FastLendInputs in;
    in.byte_cache = true;
    in.usable_open = in.usable_now = uint64_t(1) << 30;
    in.need = uint64_t(1) << 20;
    in.free_bytes = uint64_t(1) << 33;
    return in;
}

void preflight_and_lend() {
    std::printf("-- 9. v3.3 preflight before the lend, the token at the cut\n");
    std::vector<uint8_t> staging(4096), cell3(4096), cell4(4096);
    FastStageOwner token;
    auto cells = [&](int k) noexcept -> void* { return k == 3 ? static_cast<void*>(cell3.data()) : k == 4 ? static_cast<void*>(cell4.data()) : nullptr; };
    auto base_in = [&] {
        FastV33CallIn in;
        in.flags = kFastFeatLtCache | kFastFeatIqRing;
        in.owner = &token;
        in.staging = staging.data();
        in.staging_bytes = staging.size();
        in.stage_bufs = 3;
        in.stage_alloc = 8;
        in.slots = 3;
        in.cell_bytes = 4096;
        in.need = 2048;
        in.pool_copy = &fake_pool_copy;
        return in;
    };
    auto ok_alloc = []() noexcept { return new (std::nothrow) FastIqCallState; };
    auto no_alloc = []() noexcept -> FastIqCallState* { return nullptr; };
    {   // a good stage: IQ_RING kept, 3 slots (the cell + cells 3, 4), the options point at the frame's stage
        std::unique_ptr<FastIqCallState> iq;
        FastRunOptions33 opt{};
        const FastV33CallOut o = fast_v33_preflight(base_in(), cells, iq, opt, ok_alloc);
        check(o.flags == (kFastFeatLtCache | kFastFeatIqRing) && !*o.dropped && !*o.refused && iq &&
                  iq->stage.slot_count == 3 && opt.stage == &iq->stage && iq->stage.user == &iq->ctx &&
                  iq->ctx.owner == &token && token.engine_owned(),
              "stage set up before the lend: IQ_RING kept, 3 slots, token not taken yet");
        const long n0 = g_news.load();
        const FastV33CallOut again = fast_v33_preflight(base_in(), cells, iq, opt, ok_alloc);
        const long n1 = g_news.load();
        check(again.flags == o.flags && n1 == n0, "the next call reuses the IQ state (no allocation)");
    }
    {   // (a) the IQ state's allocation fails: IQ_RING dropped before the lend; the lend runs without the token
        std::unique_ptr<FastIqCallState> iq;
        FastRunOptions33 opt{};
        const FastV33CallOut o = fast_v33_preflight(base_in(), cells, iq, opt, no_alloc);
        check(o.flags == kFastFeatLtCache && std::string(o.dropped) == "iq_alloc" && !*o.refused && !iq && opt.stage == nullptr,
              "allocation failure: IQ_RING dropped (" + std::string(o.dropped) + "), LT_CACHE kept");
        FastStageLease lease(&token);
        FakeLend L;
        L.lease = (o.flags & kFastFeatIqRing) ? &lease : nullptr;
        uint64_t keep = 0;
        std::string why;
        const FastLendStep step = fast_lend_sequence(L, lend_inputs(), keep, why);
        check(step == FastLendStep::Lent && L.cut_done && token.engine_owned() && !lease.held(),
              "allocation failure: the span is lent for the call without IQ_RING, the token stays the engine's");
    }
    {   // (b) a slot refused (the dedicated cell smaller than an expert): IQ_RING dropped before the lend
        std::unique_ptr<FastIqCallState> iq;
        FastRunOptions33 opt{};
        FastV33CallIn in = base_in();
        in.staging_bytes = 1024;
        in.flags = kFastFeatIqRing;                      // the only bit: the call falls back to the v3.2 entries
        const FastV33CallOut o = fast_v33_preflight(in, cells, iq, opt, ok_alloc);
        check(o.flags == 0 && std::string(o.dropped) == "stage_slot_small" && !*o.refused && opt.size == 0,
              "slot refused: IQ_RING dropped, flags 0 (the v3.2 entries, no options)");
        FakeLend L;
        uint64_t keep = 0;
        std::string why;
        check(fast_lend_sequence(L, lend_inputs(), keep, why) == FastLendStep::Lent && token.engine_owned(),
              "slot refused: the span is lent as a v3.2 call, the token untouched");
    }
    {   // (c) the token's CAS fails (another holder / a quarantine): the lend stops after the drain, nothing is cut
        std::unique_ptr<FastIqCallState> iq;
        FastRunOptions33 opt{};
        const FastV33CallOut o = fast_v33_preflight(base_in(), cells, iq, opt, ok_alloc);
        check(o.flags & kFastFeatIqRing, "CAS case: IQ_RING passes the preflight");
        check(token.try_lend(), "another holder takes the token");
        FastStageLease lease(&token);
        FakeLend L;
        L.lease = &lease;
        uint64_t keep = 0;
        std::string why;
        const FastLendStep step = fast_lend_sequence(L, lend_inputs(), keep, why);
        check(step == FastLendStep::Refused && why == "cut_stage_owner_busy" && L.drained && !L.cut_done && L.cuts == 0 &&
                  keep == lend_inputs().usable_open && !lease.held() && token.fastpf_owned(),
              "CAS failure: refused after the drain (cut_*: the caller resets), nothing cut, the holder's token untouched");
        token.give_back();
    }
    {   // the token at the cut: taken after the drain, before the cut; a refused cut gives it back (no call entered)
        FastStageLease lease(&token);
        struct RefuseCut : FakeLend {
            bool cut(uint64_t keep, std::string& w) {
                return fast_cut_with_token(lease, [](uint64_t, std::string& why) { why = "cut_busy"; return false; }, keep, w);
            }
        } L;
        L.lease = &lease;
        uint64_t keep = 0;
        std::string why;
        check(fast_lend_sequence(L, lend_inputs(), keep, why) == FastLendStep::Refused && why == "cut_busy" && lease.held(),
              "a refused cut: the lend refused, the lease still holds the token");
        (void) lease.settle();
        check(token.engine_owned(), "... and gives it back (no call was entered)");
    }
    {   // an exception after the cut, before the dispatch: the span goes back, then the token
        FakeSpan s;
        FakeCallOps ops{s};
        try {
            FastStageLease lease(&token);
            FastCallGuard<FakeCallOps> g(ops);
            FakeLend L;
            L.lease = &lease;
            uint64_t keep = 0;
            std::string why;
            if (fast_lend_sequence(L, lend_inputs(), keep, why) == FastLendStep::Lent) { s.lent = true; g.lent(); }
            check(lease.held() && token.fastpf_owned(), "IQ call lent: the token is FastPF's");
            throw std::bad_alloc();
        } catch (const std::exception&) {}
        check(s.returns == 1 && !s.lent && s.quarantines == 0 && token.engine_owned(),
              "an exception after the cut: span returned, token back to the engine, no quarantine");
    }
    {   // options that do not pass refuse the call before the lend (nothing changed)
        std::unique_ptr<FastIqCallState> iq;
        FastRunOptions33 opt{};
        FastV33CallIn in = base_in();
        in.flags = kFastFeatWeights;                     // WEIGHTS without a generation
        const FastV33CallOut o = fast_v33_preflight(in, cells, iq, opt, ok_alloc);
        check(std::string(o.refused) == "options_generation" && !iq, "options refused before the lend: " + std::string(o.refused));
    }
    {   // a v3.2 call (flags 0): no options, no IQ state, nothing allocated
        std::unique_ptr<FastIqCallState> iq;
        FastRunOptions33 opt{};
        FastV33CallIn in;
        const long n0 = g_news.load();
        const FastV33CallOut o = fast_v33_preflight(in, cells, iq, opt, ok_alloc);
        const long n1 = g_news.load();
        check(o.flags == 0 && !*o.dropped && !*o.refused && !iq && opt.size == 0 && n1 == n0,
              "flags 0: nothing built, nothing allocated");
    }
}

// ---- (10) the five engine-side staging sections under a lent / quarantined trio
struct FakeRing {
    int cursor = 1, nbufs = 3;
    bool used[3] = {true, false, true};
    int event_waits = 0, ss_waits = 0, copies = 0, issues = 0, records = 0;
};
/// One section in the engine's order: the owner first; then (demand / stager / overlap) an ss wait; per expert the
/// cursor, the slot's previous event, the CPU copy, the H2D issue and the slot's event.
bool stage_section(FastStageOwner* o, FakeRing& r, int experts, bool ss_wait) {
    if (!fast_stage_ring_owned(o)) return false;
    if (ss_wait) ++r.ss_waits;
    for (int i = 0; i < experts; ++i) {
        const int k = r.cursor;
        r.cursor = (r.cursor + 1) % r.nbufs;
        if (r.used[k]) ++r.event_waits;
        ++r.copies;
        ++r.issues;
        ++r.records;
        r.used[k] = true;
    }
    return true;
}

void staging_sections() {
    std::printf("-- 10. engine-side staging sections under a lent / quarantined trio\n");
    const char* names[5] = {"decode miss", "demand staging", "stager job", "prompt overlap", "staged import"};
    const bool ss[5] = {false, true, true, true, false};
    for (int state = 0; state < 2; ++state) {
        FastStageOwner o;
        o.try_lend();
        if (state == 1) o.quarantine();
        for (int site = 0; site < 5; ++site) {
            FakeRing r;
            const uint64_t v0 = o.violations();
            const bool went = stage_section(&o, r, 4, ss[site]);
            check(!went && r.cursor == 1 && r.used[0] && !r.used[1] && r.used[2] && r.event_waits == 0 && r.ss_waits == 0 &&
                      r.copies == 0 && r.issues == 0 && r.records == 0 && o.violations() == v0 + 1,
                  std::string(state ? "quarantined: " : "lent: ") + names[site] +
                      " touches neither the cursor, the events, ss nor a copy (one violation counted)");
        }
    }
    {
        FakeRing r;
        check(stage_section(nullptr, r, 4, true) && r.copies == 4 && r.cursor == 2 && r.ss_waits == 1,
              "no token (default): the section runs as before");
        FastStageOwner o;
        FakeRing r2;
        check(stage_section(&o, r2, 2, false) && r2.copies == 2, "an engine-owned token: the section runs");
    }
}

// ---- (11) WEIGHTS' origin check
FastTensorOrigin origin_row(uint32_t type, std::array<uint64_t, 4> ne, int32_t shard, const std::string& path,
                            uint64_t offset, uint64_t bytes) {
    FastTensorOrigin o;
    o.found = true;
    o.ggml_type = type;
    for (int d = 0; d < 4; ++d) o.ne[d] = ne[size_t(d)];
    o.shard = shard;
    o.shard_name = path.substr(path.find_last_of('/') + 1);
    o.shard_path = path;
    o.offset = offset;
    o.bytes = bytes;
    return o;
}

void weight_origins() {
    std::printf("-- 11. WEIGHTS origins: loaded model vs bound pack\n");
    std::vector<std::vector<uint8_t>> mem;
    mem.reserve(16);
    const std::vector<FastWeightSource> src = sources(mem);
    // the loaded model's manifest rows (storage 2: the original Q8_0 bytes, 4096 * 64 / 32 * 34)
    std::map<std::string, FastTensorOrigin> loaded = {
        {"blk.0.attn_q.weight", origin_row(kFastGgmlQ6_K, {4096, 64, 1, 1}, 0, "/pack/m-00001.gguf", 4096, 64 * 3360)},
        {"blk.0.ssm_beta.weight", origin_row(kFastGgmlQ8_0, {4096, 64, 1, 1}, 0, "/pack/m-00001.gguf", 1 << 20, 4096 * 64 / 32 * 34)},
        {"blk.0.attn_norm.weight", origin_row(kFastGgmlF32, {4096, 1, 1, 1}, 1, "/pack/m-00002.gguf", 0, 4096 * 4)},
        {"blk.3.attn_k_b.weight", origin_row(kFastGgmlQ8_0, {256, 512, 4, 1}, 1, "/pack/m-00002.gguf", 65536, 512 * 4 * 272)},
        {"token_embd.weight", origin_row(kFastGgmlQ6_K, {4096, 32, 1, 1}, 0, "/pack/m-00001.gguf", 1 << 24, 32 * 3360)},
    };
    auto run = [&](const std::map<std::string, FastTensorOrigin>& pack, std::string& why) {
        return fast_weight_manifest_check(
            src, [&](const std::string& n) { auto it = loaded.find(n); return it == loaded.end() ? FastTensorOrigin{} : it->second; },
            [&](const std::string& n) { auto it = pack.find(n); return it == pack.end() ? FastTensorOrigin{} : it->second; }, why);
    };
    std::string why;
    check(run(loaded, why), "the same manifest: every lent tensor matches (" + why + ")");
    {   // same layout, types and sizes; one row in the other shard (the same index, another file / the other index)
        auto pack = loaded;
        pack["blk.0.attn_norm.weight"].shard_path = "/other/m-00002.gguf";
        why.clear();
        check(!run(pack, why) && why == "shard_mismatch", "a row whose shard file differs (same name, size): shard_mismatch");
        pack = loaded;
        pack["blk.0.attn_norm.weight"].shard = 0;
        pack["blk.0.attn_norm.weight"].shard_name = "m-00001.gguf";
        pack["blk.0.attn_norm.weight"].shard_path = "/pack/m-00001.gguf";
        why.clear();
        check(!run(pack, why) && why == "shard_mismatch", "a row in the other shard of the pack: shard_mismatch");
    }
    {   // same layout, types, sizes and shard; only the offset differs
        auto pack = loaded;
        pack["blk.3.attn_k_b.weight"].offset += 256;
        why.clear();
        check(!run(pack, why) && why == "offset_mismatch", "a row at another offset: offset_mismatch");
    }
    {
        auto pack = loaded;
        pack["blk.0.attn_q.weight"].bytes += 3360;
        why.clear();
        check(!run(pack, why) && why == "tensor_mismatch", "a row with other bytes: tensor_mismatch");
        pack = loaded;
        pack.erase("token_embd.weight");
        why.clear();
        check(!run(pack, why) && why == "tensor_mismatch", "a tensor absent from the bound pack: tensor_mismatch");
    }
    {   // the engine's view against its row: storage 2 checked against the Q8_0 bytes it was expanded from
        FastTensorOrigin row = loaded["blk.0.ssm_beta.weight"];
        why.clear();
        check(fast_weight_origin_check(src[1], row, row, why), "storage 2: BF16 view of the Q8_0 row (original bytes)");
        row.bytes += 34;
        why.clear();
        check(!fast_weight_origin_check(src[1], row, row, why) && why == "tensor_mismatch",
              "storage 2 whose row is not the Q8_0 it was expanded from: tensor_mismatch");
        FastWeightSource v = src[0];
        v.ne[1] = 32;
        why.clear();
        check(!fast_weight_origin_check(v, loaded["blk.0.attn_q.weight"], loaded["blk.0.attn_q.weight"], why) &&
                  why == "tensor_mismatch",
              "a view of another shape than its row: tensor_mismatch");
    }
    std::array<std::array<uint8_t, 32>, 3> a{}, b{};
    a[1][5] = 1;
    b[1][5] = 1;
    check(fast_pack_digests_match(a, b), "the same metadata digests: match");
    b[2][31] = 9;
    check(!fast_pack_digests_match(a, b), "a different glm_experts.tsv digest: pack_mismatch");
}

// ---- (12) the serve's quarantine exit
struct Alive {
    bool& flag;
    explicit Alive(bool& f) : flag(f) { flag = true; }
    ~Alive() { flag = false; }
};
std::FILE* temp_stream() {
#ifdef _MSC_VER
    std::FILE* f = nullptr;
    return tmpfile_s(&f) == 0 ? f : nullptr;
#else
    return std::tmpfile();
#endif
}
std::string read_all(std::FILE* f) {
    std::string s;
    std::rewind(f);
    int c;
    while ((c = std::fgetc(f)) != EOF) s.push_back(char(c));
    return s;
}

void serve_quarantine_exit() {
    std::printf("-- 12. serve quarantine exit order\n");
    bool arena_alive = false, engine_alive = false;
    std::FILE* out = temp_stream();
    std::FILE* err = temp_stream();
    check(out && err, "temporary streams");
    if (!out || !err) return;
    int code = -1;
    bool arena_at_exit = false, engine_at_exit = false;
    std::string out_at_exit;
    {
        Alive arena(arena_alive);                         // the serve's stack order: the arena, then the engine
        Alive engine(engine_alive);
        const std::string msg = "fast prefill: the DLL returned\nwithout a drain proof\r";
        check(serve::fast_quarantine_exit_code(false, &msg, out, err) == 0 && read_all(out).empty(),
              "not quarantined: 0, nothing written (no exit)");
        // the serve's own step, as in its on_broken hook: if (code) std::_Exit(code) - here the exit is recorded
        if (const int c = serve::fast_quarantine_exit_code(true, &msg, out, err)) {
            code = c;
            arena_at_exit = arena_alive;
            engine_at_exit = engine_alive;
            out_at_exit = read_all(out);                  // what reached the stream before the exit
        }
        check(code == serve::kServeQuarantineExitCode, "quarantined: the exit code 3");
    }
    check(arena_at_exit && engine_at_exit && !arena_alive && !engine_alive,
          "the exit is taken while the engine and the arena are alive (no destructor before it)");
    check(out_at_exit == "ERR fast prefill: the DLL returned without a drain proof \n",
          "the ERR line (CR / LF as spaces) was flushed before the exit: '" + out_at_exit + "'");
    check(read_all(err).find("without a drain proof") != std::string::npos, "stderr names the reason");
    code = -1;
    std::FILE* out2 = temp_stream();
    if (out2) {
        code = serve::fast_quarantine_exit_code(true, nullptr, out2, nullptr);
        check(code == 3 && read_all(out2).empty(), "the loop's end (no request): no ERR line, still the exit code");
        std::fclose(out2);
    }
    std::fclose(out);
    std::fclose(err);
}

// ---- source scans: the engine and serve code itself (STRATA_GLM_SOURCE_DIR: the worktree, set by CMake)
std::string source_text(const char* rel) {
#ifdef STRATA_GLM_SOURCE_DIR
    std::ifstream in(std::string(STRATA_GLM_SOURCE_DIR) + "/" + rel, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    std::string t = s.str();
    std::string out;
    out.reserve(t.size());
    for (char c : t) if (c != '\r') out.push_back(c);
    return out;
#else
    (void) rel;
    return std::string();
#endif
}
std::vector<std::string> lines_of(const std::string& t) {
    std::vector<std::string> v;
    std::istringstream in(t);
    std::string l;
    while (std::getline(in, l)) v.push_back(l);
    return v;
}
std::string strip(const std::string& l) {             // the code of a line: no // comment, no surrounding blanks
    std::string c = l.substr(0, l.find("//"));
    const size_t a = c.find_first_not_of(" \t"), b = c.find_last_not_of(" \t");
    return a == std::string::npos ? std::string() : c.substr(a, b - a + 1);
}
/// Every definition starting with sig: the first code statement of its body (the line after the one ending in '{').
std::vector<std::string> first_statements(const std::vector<std::string>& L, const std::string& sig) {
    std::vector<std::string> out;
    for (size_t i = 0; i < L.size(); ++i) {
        if (L[i].rfind(sig, 0) != 0) continue;
        size_t j = i;
        while (j < L.size() && (strip(L[j]).empty() || strip(L[j]).back() != '{')) ++j;
        for (++j; j < L.size() && strip(L[j]).empty(); ++j) {}
        out.push_back(j < L.size() ? strip(L[j]) : std::string());
    }
    return out;
}

// ---- (13) a quarantined engine's public entries refuse before any side effect
struct FakeImplQ {
    bool q = false;
    int stager_waits = 0, stream_syncs = 0, graphs_cleared = 0, cache_updates = 0;
    bool fast_no_proof() const noexcept { return q; }
};
// the engine's entries, reduced to their order: the gate, then what reset / set_knob / set_switch do first
void fake_reset(FakeImplQ* p) {
    if (fast_entry_refused(p)) return;
    ++p->stager_waits;
    ++p->stream_syncs;
    ++p->cache_updates;
}
bool fake_set_knob(FakeImplQ* p) {
    if (fast_entry_refused(p)) return false;
    ++p->graphs_cleared;
    ++p->stager_waits;
    return true;
}
bool fake_set_switch(FakeImplQ* p) {
    if (fast_entry_refused(p)) return false;
    ++p->graphs_cleared;
    return true;
}
bool fake_pass(FakeImplQ* p, std::string& err) {
    if (fast_entry_refused(p, &err)) return false;
    ++p->stream_syncs;
    return true;
}

void quarantine_entries() {
    std::printf("-- 13. public entries after a quarantine\n");
    static_assert(noexcept(fast_entry_refused(static_cast<const FakeImplQ*>(nullptr))), "the gate never throws");
    FakeImplQ p;
    std::string err = "untouched";
    check(!fast_entry_refused(&p, &err) && err == "untouched", "not quarantined: the gate passes, err untouched");
    check(!fast_entry_refused(static_cast<const FakeImplQ*>(nullptr), &err), "no engine state: the gate passes");
    fake_reset(&p);
    check(fake_set_knob(&p) && fake_set_switch(&p) && fake_pass(&p, err), "not quarantined: the entries run");
    check(p.stager_waits == 2 && p.stream_syncs == 2 && p.graphs_cleared == 2 && p.cache_updates == 1,
          "not quarantined: their side effects happen");
    FakeImplQ q;
    q.q = true;
    const long n0 = g_news.load();
    fake_reset(&q);
    const bool knob = fake_set_knob(&q), sw = fake_set_switch(&q);
    const long n1 = g_news.load();
    check(!knob && !sw, "quarantined: set_knob / set_switch return false");
    check(q.stager_waits == 0 && q.stream_syncs == 0 && q.graphs_cleared == 0 && q.cache_updates == 0,
          "quarantined: reset / set_knob / set_switch reach no stager wait, stream sync, graph teardown or cache update");
    check(n1 == n0, "quarantined, no err: the refusals allocate nothing");
    err.clear();
    check(!fake_pass(&q, err) && err == kFastQuarantinedError && q.stream_syncs == 0, "a pass: refused with the error text");
    g_fail_new = true;
    std::string e2;
    bool refused = false, threw = false;
    try { refused = fast_entry_refused(&q, &e2); } catch (...) { threw = true; }
    g_fail_new = false;
    check(refused && !threw, "the error text cannot be allocated: still refused, nothing thrown");

    // the engine itself: each public entry's first statement is the gate (before any side effect)
    const std::string src = source_text("src/glm/engine.cu");
    check(!src.empty(), "engine.cu readable for the scan");
    const std::vector<std::string> L = lines_of(src);
    const char* sigs[] = {
        "bool Engine::open(",          "void Engine::reset()",          "bool Engine::set_knob(",
        "bool Engine::set_switch(",    "bool Engine::step(",            "bool Engine::prefill(",
        "bool Engine::prefill_images(", "bool Engine::prefill_images_from(", "bool Engine::step_mtp(",
        "bool Engine::step_mtp_sampling(", "bool Engine::enable_trunk_pick(", "bool Engine::fetch_last_logits(",
        "bool Engine::forward(",       "bool Engine::prepare_prompt_end(", "bool Engine::save_prompt_end(",
        "bool Engine::restore_prompt_end(", "bool Engine::import_prefix(", "bool Engine::export_prefix(",
        "bool Engine::reset_heat_new_prompt()", "template <class F> static bool guarded(",
    };
    int defs = 0;
    for (const char* s : sigs) {
        const std::vector<std::string> first = first_statements(L, s);
        check(!first.empty(), std::string("definition found: ") + s);
        for (const std::string& st : first) {
            ++defs;
            check(st.find("fast_entry_refused(") != std::string::npos && st.find("return") != std::string::npos,
                  std::string(s) + " starts with the quarantine gate: '" + st + "'");
        }
    }
    check(defs == 22, "22 gated definitions (step_mtp_sampling and export_prefix twice): " + std::to_string(defs));
    // fast_prefill / fast_prefill_images: fast_prefill_run refuses (route refused) before its frame is touched
    const size_t run = src.find("bool Engine::fast_prefill_run(");
    const size_t gate = src.find("if (P.fast_no_proof()) return finish(false, \"refused\", \"quarantined\"", run);
    const size_t frame = src.find("F.begin();", run);
    check(run != std::string::npos && gate != std::string::npos && frame != std::string::npos && gate < frame,
          "fast_prefill_run: the quarantine refusal comes before the frame is cleared");
}

// ---- (14) the serve's fixed-text exit (no allocation) and its place in the request loop
void serve_fixed_exit() {
    std::printf("-- 14. serve fixed-text quarantine exit\n");
    static_assert(noexcept(serve::fast_quarantine_exit_fixed(true, true, nullptr, nullptr)), "fixed exit is noexcept");
    static_assert(std::is_same<decltype(&serve::fast_quarantine_exit_fixed_err), serve::QuarantineExit>::value,
                  "the serve's hook is a plain noexcept function pointer");
    std::FILE* out = temp_stream();
    std::FILE* err = temp_stream();
    check(out && err, "temporary streams");
    if (!out || !err) return;
    check(serve::fast_quarantine_exit_fixed(false, true, out, err) == 0 && read_all(out).empty() && read_all(err).empty(),
          "not quarantined: 0, nothing written");
    g_fail_new = true;                                    // every allocation would fail: the exit needs none
    const long n0 = g_news.load();
    int code = -1;
    bool threw = false;
    try { code = serve::fast_quarantine_exit_fixed(true, true, out, err); } catch (...) { threw = true; }
    const long n1 = g_news.load();
    g_fail_new = false;
    check(!threw && code == serve::kServeQuarantineExitCode, "quarantined: exit code 3, nothing thrown");
    check(n1 == n0, "the fixed-text exit asks for no allocation (" + std::to_string(n1 - n0) + ")");
    check(read_all(out) == "ERR fast prefill: quarantined (no drain proof)\n" &&
              read_all(out) == serve::kServeQuarantineErrLine,
          "the fixed ERR line reached stdout before the exit");
    check(read_all(err).find("without a drain proof") != std::string::npos, "stderr names the reason");
    std::FILE* out2 = temp_stream();
    if (out2) {
        check(serve::fast_quarantine_exit_fixed(true, false, out2, nullptr) == 3 && read_all(out2).empty(),
              "no request being answered: no ERR line, still the exit code");
        std::fclose(out2);
    }
    std::fclose(out);
    std::fclose(err);

    // the serve: the request loop's catch blocks test the quarantine first (before building any message), the loop
    // ends before the next line, and the driver gets the fixed-text hook
    const std::string sv = source_text("src/glm/serve.cpp");
    check(!sv.empty(), "serve.cpp readable for the scan");
    const std::vector<std::string> L = lines_of(sv);
    // catch (const std::exception&): its first statement is the fixed exit, the message text comes after it
    // catch (...): the fixed exit, then the rethrow
    auto next_code = [&](size_t i) {
        for (++i; i < L.size(); ++i) if (!strip(L[i]).empty()) return i;
        return L.size();
    };
    int std_catch = 0, any_catch = 0;
    for (size_t i = 0; i < L.size(); ++i) {
        const std::string c = strip(L[i]);
        if (c != "} catch (const std::exception& e) {" && c != "} catch (...) {") continue;
        const size_t a = next_code(i), b = a < L.size() ? next_code(a) : L.size();
        if (a >= L.size() || b >= L.size()) continue;
        const bool exits = strip(L[a]) == "if (engine.fast_quarantined()) serve::fast_quarantine_exit_now(true);";
        if (exits && c != "} catch (...) {" && strip(L[b]) == "std::string message = e.what();") ++std_catch;
        if (exits && c == "} catch (...) {" && strip(L[b]) == "throw;") ++any_catch;
    }
    check(std_catch == 1 && any_catch == 1, "the request loop's catch (std::exception) and catch (...) start with the "
          "fixed exit, before the message: " + std::to_string(std_catch) + " / " + std::to_string(any_catch));
    check(sv.find("fast->set_on_quarantine(&serve::fast_quarantine_exit_fixed_err);") != std::string::npos,
          "the driver gets the fixed-text exit hook");
    const size_t loop = sv.find("        for (;;) {\n            // a quarantine that reached no ERR");
    const size_t next = sv.find("if (engine.fast_quarantined()) serve::fast_quarantine_exit_now(false);", loop);
    const size_t line = sv.find("Line line;", loop);
    check(loop != std::string::npos && next != std::string::npos && next < line,
          "the request loop checks the quarantine before taking the next line");
}

// ---- (15) an image call's positions / rows are the frame's own
void image_frame() {
    std::printf("-- 15. image rows held by the call frame\n");
    FastCallFrame F;
    std::vector<int32_t>* pos = new std::vector<int32_t>{3, 4, 9};
    std::vector<float>* rows = new std::vector<float>(size_t(3) * kFastImageWidth);
    for (size_t i = 0; i < rows->size(); ++i) (*rows)[i] = float(i % 97) * 0.5f;
    const std::vector<float> want = *rows;
    check(F.hold_image(pos->data(), pos->size(), rows->data(), rows->size()), "hold_image: copied");
    check(F.image_rows.positions == F.image_positions.data() && F.image_rows.rows == F.image_values.data(),
          "the DLL's header points at the frame's copies");
    check(F.image_rows.positions != pos->data() && F.image_rows.rows != rows->data(), "not at the caller's vectors");
    check(F.image_rows.count == 3 && F.image_rows.rows_bytes == uint64_t(3) * kFastImageWidth * sizeof(float),
          "the header's count and bytes");
    // the caller's request ends (its vectors freed, the memory reused) while a no-proof call's transfer may still run
    std::fill(pos->begin(), pos->end(), -1);
    std::fill(rows->begin(), rows->end(), -7.0f);
    delete pos;
    delete rows;
    const int32_t* hp = static_cast<const int32_t*>(F.image_rows.positions);
    const float* hr = static_cast<const float*>(F.image_rows.rows);
    bool same = hp[0] == 3 && hp[1] == 4 && hp[2] == 9;
    for (size_t i = 0; same && i < want.size(); ++i) same = hr[i] == want[i];
    check(same, "after the caller freed its vectors the frame still holds the same positions and rows");
    // a quarantined engine never calls begin / release_image again; a proven call releases the copies
    F.release_image();
    check(F.image_positions.capacity() == 0 && F.image_values.capacity() == 0 && F.image_rows.rows == nullptr,
          "release_image (proven calls): the copies' memory back, the header empty");
    const int32_t p1[1] = {0};
    std::vector<float> r1(kFastImageWidth, 1.0f);
    g_fail_new = true;
    bool ok = true, threw = false;
    try { ok = F.hold_image(p1, 1, r1.data(), r1.size()); } catch (...) { threw = true; }
    g_fail_new = false;
    check(!ok && !threw && F.image_rows.rows == nullptr && F.image_positions.empty() && F.image_values.empty(),
          "the copies cannot be allocated: false (the call is refused before the lend), nothing thrown, no header");
    const std::string src = source_text("src/glm/engine.cu");
    const size_t run = src.find("bool Engine::fast_prefill_run(");
    const size_t hold = src.find("F.hold_image(images->positions.data()", run);
    const size_t lend = src.find("P.fast_lend(", run);
    check(hold != std::string::npos && hold < lend, "fast_prefill_run copies the image into the frame before the lend");
    check(src.find("fast_image_rows_f32(images->", run) == std::string::npos, "no header over the caller's vectors");
}

// ---- (16) nothing allocates from the cut to the dispatch
struct CutOps {
    long at_cut = -1;
    bool el_update0(std::string&) { return true; }
    bool drain(std::string&) { return true; }
    void pf_clear() {}
    bool cut(uint64_t, std::string&) {
        at_cut = g_news.load();
        return true;
    }
};
bool region_allocates(const std::string& region, std::string& hit) {
    const char* tokens[] = {"std::function", "std::string", "to_string", "make_unique", "make_shared", " new ", "new (",
                            ".assign(", "push_back", "emplace", "reset_sequence", "finish(", "+ \"", "resize(", "reserve("};
    for (const std::string& line : lines_of(region)) {
        const std::string c = strip(line);
        for (const char* t : tokens)
            if (c.find(t) != std::string::npos) { hit = c; return true; }
    }
    return false;
}
void cut_to_dispatch() {
    std::printf("-- 16. no allocation between the cut and the dispatch\n");
    // the lend's sequence after a successful cut (fast_lend_sequence returns Lent)
    CutOps ops;
    FastLendInputs in;
    in.byte_cache = true;
    in.usable_open = in.usable_now = uint64_t(1) << 30;
    in.need = uint64_t(1) << 20;
    in.free_bytes = uint64_t(8) << 30;
    uint64_t keep = 0;
    std::string why;
    why.reserve(64);
    const FastLendStep step = fast_lend_sequence(ops, in, keep, why);
    const long after = g_news.load();
    check(step == FastLendStep::Lent && ops.at_cut >= 0, "the fake lend reaches the cut (" + why + ")");
    check(after == ops.at_cut, "fast_lend_sequence: nothing allocated after the cut");
    // the guard and the token between the cut and the dispatch
    struct GOps {
        bool give_back() noexcept { return true; }
        void quarantine() noexcept {}
    } gops;
    FastStageOwner owner;
    {
        FastStageLease lease(&owner);
        check(lease.acquire(), "the token taken at the cut");
        FastCallGuard<GOps> guard(gops);
        const long g0 = g_news.load();
        guard.lent();
        lease.enter_call();
        guard.dispatched();
        const long g1 = g_news.load();
        check(g1 == g0, "lent / enter_call / dispatched: no allocation");
        guard.proof(true);
        lease.note_proof(true);
        (void) lease.settle();
        guard.returned();
    }
    // the dispatch itself: the worker posts a pointer to the closures built before the lend
    {
        FastPrefillWorker worker;
        std::atomic<int> ran{0}, ticks{0};
        std::function<void()> job = [&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(12));
            ran.store(1);
        };
        std::function<void()> tick = [&] { ticks.fetch_add(1); };
        worker.call([] {});                               // the thread is up and has waited once
        const long w0 = g_news.load();
        worker.call(job, tick);
        const long w1 = g_news.load();
        check(ran.load() == 1, "the job ran on the worker");
        check(w1 == w0, "FastPrefillWorker::call with built closures: no allocation (" + std::to_string(w1 - w0) + ")");
    }
    // the engine: the closures come before the lend, and the marked region from the cut to the dispatch allocates
    // nothing; the lend's own tail after the cut neither
    const std::string src = source_text("src/glm/engine.cu");
    const size_t run = src.find("bool Engine::fast_prefill_run(");
    const size_t job = src.find("        job = [&] {", run);
    const size_t tick = src.find("        tick = [&] {", run);
    const size_t lend = src.find("step = P.fast_lend(", run);
    check(run != std::string::npos && job != std::string::npos && tick != std::string::npos && lend != std::string::npos &&
              job < lend && tick < lend,
          "fast_prefill_run builds both closures before the lend");
    const size_t b = src.find("// ---- FAST-CUT-TO-DISPATCH (begin)", run);
    const size_t e = src.find("// ---- FAST-CUT-TO-DISPATCH (end)", run);
    check(b != std::string::npos && e != std::string::npos && lend < b && b < e, "the marked region follows the lend");
    std::string hit;
    if (b != std::string::npos && e != std::string::npos) {
        const std::string region = src.substr(b, e - b);
        const bool allocates = region_allocates(region, hit);
        check(!allocates, "the region allocates nothing: '" + hit + "'");
        check(region.find("P.fast_worker->call(job, tick);") != std::string::npos, "the region ends with the dispatch");
    }
    const size_t fl = src.find("    FastLendStep fast_lend(int n, uint64_t need");
    const size_t t0 = src.find("if (step != FastLendStep::Lent) return step;", fl);
    const size_t t1 = src.find("return FastLendStep::Lent;", t0);
    check(fl != std::string::npos && t0 != std::string::npos && t1 != std::string::npos, "Impl::fast_lend's tail found");
    if (t0 != std::string::npos && t1 != std::string::npos) {
        hit.clear();
        const bool allocates = region_allocates(src.substr(t0, t1 - t0), hit);
        check(!allocates, "Impl::fast_lend after the cut allocates nothing: '" + hit + "'");
    }
    // between the lend's result and the region: only the not-lent exits (refused / failed: nothing was cut)
    const size_t lent = src.find("call_guard.lent();", run);
    if (lend != std::string::npos && lent != std::string::npos && b != std::string::npos) {
        const std::string mid = src.substr(lend, b - lend);
        int other = 0;
        for (const std::string& l : lines_of(mid)) {
            const std::string c = strip(l);
            if (c.empty() || c.rfind("step = P.fast_lend(", 0) == 0 || c == "}") continue;
            if (c.find("FastLendStep::Refused") != std::string::npos || c.find("FastLendStep::Failed") != std::string::npos)
                continue;
            if (c.rfind("} catch (const std::exception& e) {", 0) == 0 || c.find("lend_threw") != std::string::npos ||
                c.find("P.broken") != std::string::npos || c.find("P.needs_reset = true;") != std::string::npos)
                continue;
            ++other;
            hit = c;
        }
        check(other == 0, "after the lend only the refused / failed / threw exits precede the region: '" + hit + "'");
    }
}

// ---- (17) the planner that writes the program and the load-time digests in the WEIGHTS check
struct FakeSide {
    FastPackDigests d{};
    std::map<std::string, FastTensorOrigin> rows;
    FastTensorOrigin row(const std::string& n) const {
        auto it = rows.find(n);
        return it == rows.end() ? FastTensorOrigin{} : it->second;
    }
};
struct BindCount { int build = 0, bind = 0; };
bool bind_with(const std::vector<FastWeightSource>& src, const FakeSide* loaded, const FakeSide* planner,
               const FakeSide& pack, BindCount& c, std::string& why) {
    why.clear();
    return fast_weights_bind_proven(
        [&](FastPackDigests& out, std::string& w) {
            const bool ok = fast_weight_provenance_check(
                src, loaded ? &loaded->d : nullptr, [&](const std::string& n) { return loaded ? loaded->row(n) : FastTensorOrigin{}; },
                planner ? &planner->d : nullptr, [&](const std::string& n) { return planner->row(n); }, pack.d,
                [&](const std::string& n) { return pack.row(n); }, w);
            if (ok) out = planner->d;
            return ok;
        },
        [&](const FastPackDigests&, std::string&) { ++c.build; return true; },
        [&](std::string&) { ++c.bind; return true; }, why);
}
void planner_provenance() {
    std::printf("-- 17. WEIGHTS against the planner's table and the load-time digests\n");
    std::vector<std::vector<uint8_t>> mem;
    mem.reserve(16);
    const std::vector<FastWeightSource> src = sources(mem);
    FakeSide A;                                           // pack A: the model as loaded, the bound pack
    A.rows = {
        {"blk.0.attn_q.weight", origin_row(kFastGgmlQ6_K, {4096, 64, 1, 1}, 0, "/a/m-00001.gguf", 4096, 64 * 3360)},
        {"blk.0.ssm_beta.weight", origin_row(kFastGgmlQ8_0, {4096, 64, 1, 1}, 0, "/a/m-00001.gguf", 1 << 20, 4096 * 64 / 32 * 34)},
        {"blk.0.attn_norm.weight", origin_row(kFastGgmlF32, {4096, 1, 1, 1}, 1, "/a/m-00002.gguf", 0, 4096 * 4)},
        {"blk.3.attn_k_b.weight", origin_row(kFastGgmlQ8_0, {256, 512, 4, 1}, 1, "/a/m-00002.gguf", 65536, 512 * 4 * 272)},
        {"token_embd.weight", origin_row(kFastGgmlQ6_K, {4096, 32, 1, 1}, 0, "/a/m-00001.gguf", 1 << 24, 32 * 3360)},
    };
    for (size_t k = 0; k < 3; ++k) A.d[k][0] = uint8_t(0xA0 + k);
    FakeSide planA = A;                                   // the planner's table has no shard index
    for (auto& r : planA.rows) r.second.shard = -1;
    BindCount c;
    std::string why;
    check(bind_with(src, &A, &planA, A, c, why) && c.build == 1 && c.bind == 1,
          "A / A / A: proven, the table built and bound once (" + why + ")");
    // A / A / B: the model and the bound pack are A, the planner opened pack B (its own metadata and rows)
    FakeSide B = planA;
    for (size_t k = 0; k < 3; ++k) B.d[k][0] = uint8_t(0xB0 + k);
    for (auto& r : B.rows) r.second.shard_path = "/b/" + r.second.shard_name;
    c = BindCount{};
    check(!bind_with(src, &A, &B, A, c, why) && why == "planner_mismatch" && c.build == 0 && c.bind == 0,
          "A / A / B: planner_mismatch, no table, bind never called (" + why + ")");
    // the same metadata bytes copied to B (equal digests), the planner's rows resolve to B's shards
    FakeSide Bsame = B;
    Bsame.d = A.d;
    c = BindCount{};
    check(!bind_with(src, &A, &Bsame, A, c, why) && why == "planner_mismatch" && c.bind == 0,
          "A / A / B with A's metadata bytes: the rows point at B's shards, planner_mismatch, bind never called");
    {   // one planner row at another offset, everything else A
        FakeSide P = planA;
        P.rows["blk.3.attn_k_b.weight"].offset += 256;
        c = BindCount{};
        check(!bind_with(src, &A, &P, A, c, why) && why == "planner_mismatch" && c.bind == 0,
              "the planner's row at another offset: planner_mismatch");
        P = planA;
        P.rows.erase("token_embd.weight");
        c = BindCount{};
        check(!bind_with(src, &A, &P, A, c, why) && why == "planner_mismatch" && c.bind == 0,
              "a lent tensor the planner's table does not have: planner_mismatch");
    }
    // the same rows, the metadata replaced after the load (one byte of glm_experts.tsv): the bound pack hashed now
    FakeSide A2 = A;
    A2.d[2][31] ^= 0x5A;
    c = BindCount{};
    check(!bind_with(src, &A, &planA, A2, c, why) && why == "pack_mismatch" && c.build == 0 && c.bind == 0,
          "rows unchanged, metadata digest changed after the load: pack_mismatch, bind never called");
    FakeSide planA2 = planA;                              // the planner opened after the change
    planA2.d = A2.d;
    c = BindCount{};
    check(!bind_with(src, &A, &planA2, A2, c, why) && why == "planner_mismatch" && c.bind == 0,
          "rows unchanged, planner opened on the changed metadata: planner_mismatch (the model loaded the old one)");
    c = BindCount{};
    check(!bind_with(src, &A, nullptr, A, c, why) && why == "planner_unproven" && c.build == 0 && c.bind == 0,
          "a planner that shows no table: planner_unproven, WEIGHTS off");
    c = BindCount{};
    check(!bind_with(src, nullptr, &planA, A, c, why) && why == "pack_metadata" && c.bind == 0,
          "no load-time digests: pack_metadata");
    {   // the bound pack's rows still checked against the model's (as before)
        FakeSide P = A;
        P.rows["blk.0.attn_norm.weight"].shard_path = "/other/m-00002.gguf";
        c = BindCount{};
        check(!bind_with(src, &A, &planA, P, c, why) && why == "shard_mismatch" && c.bind == 0,
              "the bound pack's row in another shard file: shard_mismatch");
    }
    {   // a step that fails stops the order: the table, then bind
        c = BindCount{};
        why.clear();
        const bool ok = fast_weights_bind_proven([](FastPackDigests&, std::string&) { return true; },
                                                 [&](const FastPackDigests&, std::string& w) { ++c.build; w = "table"; return false; },
                                                 [&](std::string&) { ++c.bind; return true; }, why);
        check(!ok && why == "table" && c.build == 1 && c.bind == 0, "a table that cannot be built: bind never called");
    }
    // the planner interface: the default shows nothing; FastPlannerC2 shows its ModelTable
    struct Legacy final : FastPrefillPlanner {
        FastPrefillPassPlan plan(int, uint64_t) const override { return {}; }
        bool write_program(const std::string&, const FastPrefillPassPlan&, std::string&) const override { return false; }
    } legacy;
    FastPackDigests d{};
    check(!legacy.table_digests(d) && !legacy.table_row("token_embd.weight").found, "a legacy planner: no provenance");
    FastPlannerC2 unopened;
    check(!unopened.table_digests(d) && !unopened.table_row("token_embd.weight").found, "an unopened C2 planner: none");
    fastpf::ModelTable m;
    m.sha256_model_json = std::string(62, '0') + "a1";
    m.sha256_tensors_tsv = std::string(64, 'f');
    m.sha256_experts_tsv = "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789ABCDEF";
    fastpf::Tensor t;
    t.name = "blk.3.attn_k_b.weight";
    t.type = kFastGgmlQ8_0;
    t.ne[0] = 256; t.ne[1] = 512; t.ne[2] = 4; t.ne[3] = 1;
    t.offset = 65536;
    t.bytes = 512 * 4 * 272;
    t.shard = "m-00002.gguf";
    t.path = "/a/m-00002.gguf";
    m.tensors.push_back(t);
    check(fast_table_digests(m, d) && d[0][31] == 0xA1 && d[1][0] == 0xFF && d[2][0] == 0x01 && d[2][7] == 0xEF &&
              d[2][31] == 0xEF,
          "fast_table_digests: the table's three hex sha256 as raw digests");
    const FastTensorOrigin o = fast_table_row(m, "blk.3.attn_k_b.weight");
    FastTensorOrigin want = A.rows["blk.3.attn_k_b.weight"];
    check(o.found && fast_weight_planner_row_check(want, o, why), "fast_table_row: the table's T row as a FastTensorOrigin");
    check(!fast_table_row(m, "token_embd.weight").found, "fast_table_row: a name not in the table");
    m.sha256_experts_tsv.back() = 'g';
    check(!fast_table_digests(m, d), "a digest that is not 64 hex digits: no provenance");
    std::array<uint8_t, 32> raw{};
    check(!fast_sha256_from_hex(std::string(63, '0'), raw) && !fast_sha256_from_hex(std::string(65, '0'), raw),
          "fast_sha256_from_hex: only 64 digits");
    // the engine: the bind goes through the proven order, and the check gets the actual planner and the load digests
    const std::string eng = source_text("src/glm/engine.cu");
    const size_t fo = eng.find("    bool fast_weight_origins(const std::vector<FastWeightSource>& srcs, FastPackDigests& digests,");
    const size_t fe = eng.find("\n    }\n", fo);
    const std::string body = fo == std::string::npos ? std::string() : eng.substr(fo, fe - fo);
    check(body.find("opt.fast_prefill.planner.get()") != std::string::npos &&
              body.find("planner->table_digests(planner_d)") != std::string::npos &&
              body.find("planner->table_row(name)") != std::string::npos &&
              body.find("model->metadata_sha256[0]") != std::string::npos &&
              body.find("fast_weight_provenance_check(") != std::string::npos && body.find("same_dir") == std::string::npos,
          "fast_weight_origins checks the open's planner table and the model's load-time digests");
    check(eng.find("const bool ok = fast_weights_bind_proven(") != std::string::npos,
          "fast_v33_setup binds only through fast_weights_bind_proven");
    const std::string model_cpp = source_text("src/glm/model.cpp");
    check(model_cpp.find("metadata_sha256[0] = prefix_sha256(text.data(), text.size());") != std::string::npos &&
              model_cpp.find("metadata_sha256[1] = prefix_sha256(tensors_text.data(), tensors_text.size());") != std::string::npos &&
              model_cpp.find("metadata_sha256[2] = prefix_sha256(experts_text.data(), experts_text.size());") != std::string::npos &&
              model_cpp.find("tsv(tensors_text,") != std::string::npos && model_cpp.find("tsv(experts_text,") != std::string::npos,
          "Model::load hashes the same bytes it parses");
}

// ---- (18) the launcher-facing texts, the engine's kv_in_place device check, and the reopened manifest's digests
void launcher_texts_and_kv_device() {
    std::printf("-- 18. quarantine texts the launcher recognizes, kv_in_place device check, reopened digests\n");
    // the launcher (serve/server.py) reads an ERR text as "can no longer serve" and as "made so by the fast prefill" when
    // it starts with "fast prefill" (after an optional "glm engine: ") or says "unusable after an earlier ... (fast
    // prefill"; serve/tests runs the launcher's own expressions on these two constants
    const std::string fixed = serve::kServeQuarantineErrLine;
    check(fixed.rfind("ERR fast prefill", 0) == 0 && fixed.back() == '\n' && fixed.find('\n') == fixed.size() - 1,
          "the fixed ERR line: one line, its text starts with 'fast prefill'");
    const std::string gate = kFastQuarantinedError;
    check(gate.rfind("glm engine: unusable after an earlier ", 0) == 0 && gate.find("(fast prefill") != std::string::npos &&
              gate.find('\n') == std::string::npos && gate.find('\r') == std::string::npos,
          "the gate's text: the engine's 'unusable after an earlier ... (fast prefill' form, one line");

    // the pure decision: query, memory type, device
    check(fast_kv_in_place_device_ok(true, true, 0, 0) && fast_kv_in_place_device_ok(true, true, 2, 2),
          "device memory of the DLL's device: accepted");
    check(!fast_kv_in_place_device_ok(false, true, 0, 0), "a failed query: refused");
    check(!fast_kv_in_place_device_ok(true, false, 0, 0), "host / managed / unregistered memory: refused");
    check(!fast_kv_in_place_device_ok(true, true, 1, 0) && !fast_kv_in_place_device_ok(true, true, 0, 1),
          "device memory of another device: refused");
    check(!fast_kv_in_place_device_ok(true, true, -1, -1) && !fast_kv_in_place_device_ok(true, true, 0, -1),
          "no DLL device (-1): refused");
    static_assert(noexcept(fast_kv_in_place_device_ok(true, true, 0, 0)), "the device decision is noexcept");

    // the engine: push_layer checks both bases on the DLL's device, only on the kv_in_place branch, before a layer is
    // taken; a failed query's error is cleared; the refusal is its own reason (before anything is lent)
    const std::string src = source_text("src/glm/engine.cu");
    check(!src.empty(), "engine.cu readable for the scan");
    const size_t run = src.find("bool Engine::fast_prefill_run(");
    const size_t branch = src.find("    if (plan.kv_in_place) {\n", run);
    const size_t dev = src.find("        const int kv_dev = P.fast_dev;\n", branch);
    const size_t probe = src.find("        auto on_kv_device = [kv_dev](const void* p) -> bool {\n", branch);
    const size_t query = src.find("const cudaError_t e = cudaPointerGetAttributes(&a, p);", probe);
    const size_t clear = src.find("if (e != cudaSuccess) (void) cudaGetLastError();", probe);
    const size_t decide = src.find(
        "return fast_kv_in_place_device_ok(e == cudaSuccess, a.type == cudaMemoryTypeDevice, a.device, kv_dev);", probe);
    const size_t push = src.find("        auto push_layer = [&](int32_t layer_id, const DsaCache& c) -> bool {\n", branch);
    const size_t use = src.find("if (!on_kv_device(c.latent) || !on_kv_device(c.pooled)) {", push);
    const size_t take = src.find("kv_layers[idx++] = PrefixKvLayer{layer_id, int32_t(c.cap), c.latent, c.pooled};", push);
    const size_t reason = src.find("finish(false, \"refused\", \"kv_in_place_device\",", push);
    const size_t lend = src.find("fast_lend(", run);
    check(run != std::string::npos && branch != std::string::npos && dev != std::string::npos && probe != std::string::npos,
          "the device probe sits in fast_prefill_run's kv_in_place branch, on the DLL's device");
    check(query != std::string::npos && clear != std::string::npos && decide != std::string::npos && query < clear &&
              clear < decide && decide < push,
          "the probe: cudaPointerGetAttributes, a failed query's error cleared, the pure decision");
    check(use != std::string::npos && take != std::string::npos && use < take,
          "push_layer checks latent and pooled before it takes the layer");
    check(reason != std::string::npos && lend != std::string::npos && reason < lend && branch < lend,
          "a cache off the device refuses as kv_in_place_device, before the lend");
    size_t probes = 0;
    for (size_t at = src.find("cudaPointerGetAttributes(", run); at != std::string::npos && at < lend;
         at = src.find("cudaPointerGetAttributes(", at + 1))
        ++probes;
    check(probes == 1, "one pointer query in fast_prefill_run before the lend (the kv_in_place branch only)");

    // WEIGHTS: the reopened manifest's own load-time digests against the model's (no window between hash and reopen)
    const size_t fo = src.find("    bool fast_weight_origins(const std::vector<FastWeightSource>& srcs, FastPackDigests& digests,");
    const size_t fe = src.find("\n    }\n", fo);
    const std::string body = fo == std::string::npos ? std::string() : src.substr(fo, fe - fo);
    const size_t reopen = body.find("if (!pack.open(pack_dir, perr)) { why = \"pack_mismatch\"; return false; }");
    const size_t same = body.find("if (pack.metadata_sha256 != model->metadata_sha256) { why = \"pack_mismatch\"; return false; }");
    check(reopen != std::string::npos && same != std::string::npos && reopen < same,
          "fast_weight_origins compares the reopened manifest's digests with the load-time ones");
}

}  // namespace

int main() {
    abi_records_and_negotiation();
    owner_and_lease();
    copy_callback();
    stage_options_teardown();
    weight_table();
    reasons_and_env();
    kv_in_place_and_open_line();
    call_guard_and_teardown();
    preflight_and_lend();
    staging_sections();
    weight_origins();
    serve_quarantine_exit();
    quarantine_entries();
    serve_fixed_exit();
    image_frame();
    cut_to_dispatch();
    planner_provenance();
    launcher_texts_and_kv_device();
    std::printf("fast_v33_host_test: %d checks, %d failed\n", g_checks, g_fail);
    if (g_fail) return 1;
    std::printf("fast_v33_host_test: %d checks OK\n", g_checks);
    return 0;
}
