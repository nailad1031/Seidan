// GLMNEXT-26 W157-G0WARMFIX host test (no GPU, no model, no DLL): byte_warm with NextN (mtp_cached) entries alive.
//
// The fault (W154 / W156, docs/notes/g0multipass, w186-g0warmcheck-20261122): gamma0's
// fast_return calls Impl::byte_warm while NextN entries (key layer mtp_key = 45) are cached; the warm's Policy protected
// only the trunk's MoE layers, so the allocator evicted NextN entries and byte_warm dropped Result::evicted -> the
// slot_of[45][e] row kept the recycled index -> the next NextN forward read a trunk expert's bytes (NaN -> "token out
// of range").
//
// The allocator is the engine's own (src/glm/expert_alloc.cpp through strata_glm_expert_alloc).  The engine side is a
// host copy of engine.cu's Impl members, kept text-identical apart from the CUDA copy and the stats (W157 commit):
//   byte_admit      engine.cu "void byte_admit(const ExpertAllocator::Result& r)"   (pf flags included)
//   byte_warm       engine.cu "bool byte_warm(int32_t& warmed, std::string& err)"   (fix (a) + (b), warm_evicted)
//   mtp lookup      engine.cu "bool mtp_moe_cached(...)" the per-id loop             (insurance 1, mtp_stale)
//   lru_release     engine.cu "void lru_release(int32_t sl, uint64_t gen = 0)"       (bytes_on branch)
//   reset           engine.cu reset_sequence(true)'s slot_of loop                   (insurance 2)
//   fast_return     fast_lend_plan.hpp fast_return_sequence: restore (set_segment_usable + byte_admit), warm_next = 0, warm
//   el_update       engine.cu el_update's take-back / lend rules and the set (byte_admit)
// warm_fix plays STRATA_GLM_WARM_EVICT_FIX: 0 = c86deb43 (no (a), no (b), no insurance), 1 = the fix (the default).
// The sequence follows g0sm2 on_v2 (W156): open warm -> r64 lend/return -> decode 32 tokens (S + C elastic lent) ->
// r131 lend (24 C blocks stay lent) / return warm -> checks -> decode -> r262 -> checks.
// Checks: OFF arm has NextN slot_of rows that are not (45, e) READY and slot_of <-> allocator mismatches (> 0 in some
// cases: the fault reproduced); ON arm 0 everywhere and the warm evicts nothing; mtp off and open: OFF and ON identical
// (allocator inventory + slot_of); insurance 1 alone turns every stale hit into a miss (no wrong read); insurance 2
// alone clears every stale row at an invalidating reset; with a consistent state the insurances change nothing.
#include "strata/glm/expert_alloc.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using ExpertAllocator = strata::glm::ExpertAllocator;
namespace {
int g_checks = 0;
void require(bool ok, const std::string& why) {
    ++g_checks;
    if (!ok) throw std::runtime_error(why);
}
constexpr int kExperts = 288, kMtpKey = 45;
constexpr uint64_t MiB = 1ull << 20;
const uint64_t kUsable0 = 13415219200ull & ~255ull;       // g0sm2 segment 0 (W156)
const uint64_t kNeed64 = 10648632064ull, kNeed131 = 11545635328ull, kNeed262 = 13257329152ull;
const uint64_t kMtpBlob = 9109504;                        // 8.6875 MiB (NextN expert)

struct ElSeg { uint32_t seg; uint64_t bytes; int64_t begin; bool lent; };

struct Impl {
    ExpertAllocator ea;
    std::vector<std::vector<int32_t>> slot_of;
    std::vector<char> pf_flag;
    std::vector<int16_t> pf_evidx;
    std::vector<std::pair<int, int>> warm_rank;
    size_t warm_next = 0;
    int mtp_key = kMtpKey;
    bool mtp_cached = true, bytes_on = true;
    // W157
    bool warm_fix = true;
    bool ins1 = true, ins2 = true;                        // test-only split of warm_fix (the engine has one switch)
    uint64_t warm_evicted = 0, mtp_stale = 0;
    uint64_t wrong_reads = 0;                             // a hit whose entry is not (mtp_key, e) READY = the fault
    std::vector<ElSeg> el_scr, el_ctx;
    int blob_mode = 0;
    uint64_t blob(int il) const {
        if (blob_mode == 1) return uint64_t(8.68 * MiB) & ~255ull;
        return uint64_t((7.5 + 3.62 * ((il * 37) % 42) / 41.0) * MiB) & ~255ull;
    }
    void set_fix(bool on) { warm_fix = ins1 = ins2 = on; }

    // ---- engine.cu byte_admit (copy)
    void byte_admit(const ExpertAllocator::Result& r) {
        for (const auto& a : r.evicted) {
            int32_t& so = slot_of[(size_t) a.key.layer][(size_t) a.key.expert];
            if (so == (int32_t) a.handle.index) so = -1;
            if (a.handle.index < pf_flag.size()) { pf_flag[a.handle.index] = 0; pf_evidx[a.handle.index] = -1; }
        }
        for (const auto& v : r.reservations) {
            const auto h = v.allocation.handle;
            if (v.created) {
                if (h.index < pf_flag.size()) { pf_flag[h.index] = 0; pf_evidx[h.index] = -1; }
                ea.commit_ready(h);
                slot_of[(size_t) v.allocation.key.layer][(size_t) v.allocation.key.expert] = (int32_t) h.index;
            }
            ea.drop(h);
        }
    }
    // W239 build 5 Part 3 (STRATA_GLM_FAST_PREFILL_OPT bit 3): fast_return's byte_warm(.., async_copy = true) - the copies
    // on xs (when xs exists), one sync at the end.  The test records each async copy's destination range (segment,
    // offset, bytes) and can fail the n-th async copy or the final sync (BCK -> broken).
    bool async_warm = false, xs_present = true;
    struct Dst { uint32_t seg; uint64_t off, bytes; };
    std::vector<Dst> async_dst;                           // this warm call's async copies
    uint64_t async_copies = 0, async_syncs = 0, sync_copies = 0;
    int fail_async_at = -1;                               // the n-th async copy (0-based, per call) fails
    bool fail_sync = false, broken = false;
    // ---- engine.cu byte_warm (copy; the cudaMemcpy / cudaMemcpyAsync left out)
    bool byte_warm(int32_t& warmed, bool async_copy = false) {
        ExpertAllocator::Policy keep;
        for (int il = 3; il < 45; ++il) keep.protect_layers.push_back((int32_t) il);   // L[il].moe
        if (warm_fix && mtp_cached) keep.protect_layers.push_back(mtp_key);
        const bool use_async = async_copy && xs_present;
        int32_t warmed_async = 0;
        async_dst.clear();
        for (; warm_next < warm_rank.size(); ++warm_next) {
            const auto [il, e] = warm_rank[warm_next];
            if (slot_of[(size_t) il][(size_t) e] >= 0) continue;
            const auto r = ea.reserve({{il, e}, blob(il)}, keep);
            if (!r) break;
            warm_evicted += r.evicted.size();
            if (warm_fix) {
                for (const auto& a : r.evicted) {
                    int32_t& so = slot_of[(size_t) a.key.layer][(size_t) a.key.expert];
                    if (so == (int32_t) a.handle.index) so = -1;
                    if (a.handle.index < pf_flag.size()) { pf_flag[a.handle.index] = 0; pf_evidx[a.handle.index] = -1; }
                }
            }
            const auto h = r.reservations[0].allocation.handle;
            ea.commit_ready(h);
            ea.demote(h);
            ea.drop(h);
            slot_of[(size_t) il][(size_t) e] = (int32_t) h.index;
            if (use_async) {                              // BCK(cudaMemcpyAsync(slot_ptr(h), blob, bytes, H2D, xs))
                if (fail_async_at == int(async_dst.size())) { broken = true; return false; }
                const auto& rg = ea.entry(h.index).range;
                async_dst.push_back({rg.segment, rg.offset, blob(il)});
                ++warmed_async;
                ++async_copies;
            } else {
                ++sync_copies;                            // ECK(cudaMemcpy(...))
            }
            ++warmed;
        }
        if (warmed_async > 0) {                           // BCK(cudaStreamSynchronize(xs))
            ++async_syncs;
            if (fail_sync) { broken = true; return false; }
        }
        return true;
    }
    // ---- engine.cu mtp_moe_cached's per-id loop (copy; the copies and the kernel left out)
    bool mtp_lookup(int e) {
        ExpertAllocator::Policy keep;
        keep.mode = ExpertAllocator::Mode::lru;
        keep.protect_layers.push_back(mtp_key);
        int32_t sl = slot_of[(size_t) mtp_key][(size_t) e];
        if (sl >= 0 && ins1) {
            const auto& a = ea.entry((uint32_t) sl);
            if (a.state != ExpertAllocator::State::READY || a.retired || a.key.layer != mtp_key || a.key.expert != e) {
                ++mtp_stale;
                slot_of[(size_t) mtp_key][(size_t) e] = -1;
                sl = -1;
            }
        }
        if (sl >= 0) {
            const auto& a = ea.entry((uint32_t) sl);      // test only: what the kernel would read
            if (a.state != ExpertAllocator::State::READY || a.retired || a.key.layer != mtp_key || a.key.expert != e) ++wrong_reads;
            ea.touch(a.handle);                           // lru_touch's byte path
        } else {
            const auto r = ea.reserve({{mtp_key, e}, kMtpBlob}, keep);
            if (!r) return false;
            byte_admit(r);
            sl = (int32_t) r.reservations[0].allocation.handle.index;
            slot_of[(size_t) mtp_key][(size_t) e] = sl;
        }
        return true;
    }
    // ---- engine.cu lru_release, bytes_on branch (copy)
    void lru_release(int32_t sl, uint64_t gen) {
        const auto a = ea.entry((uint32_t) sl);
        if (a.state == ExpertAllocator::State::FREE || a.retired || a.key.layer < 0 || a.handle.generation != gen) return;
        int32_t& so = slot_of[(size_t) a.key.layer][(size_t) a.key.expert];
        if (so == sl) so = -1;
        ea.release(a.handle);
    }
    // ---- engine.cu reset_sequence(true)'s slot_of loop (copy; broken empty)
    void reset_invalidate() {
        for (auto& layer : slot_of) for (auto& slot : layer) if (slot >= 0) {
            const int32_t sl = slot; const uint64_t gen = ea.entry((uint32_t) sl).handle.generation;   // slot_ref
            lru_release(sl, gen);
            if (ins2 && bytes_on) slot = -1;
        }
        std::fill(pf_flag.begin(), pf_flag.end(), char(0));      // pf_clear
        std::fill(pf_evidx.begin(), pf_evidx.end(), (int16_t) -1);
    }
    // ---- a decode miss of the trunk (lru_take's byte path: set_policy(il) keeps the current layer)
    bool trunk_miss(int il, int e) {
        const int32_t sl = slot_of[(size_t) il][(size_t) e];
        if (sl >= 0) { ea.touch(ea.entry((uint32_t) sl).handle); return true; }
        ExpertAllocator::Policy p; p.protect_layers.push_back(il);
        const auto r = ea.reserve({{il, e}, blob(il)}, p);
        if (!r) return false;
        byte_admit(r);
        const auto ix = r.reservations[0].allocation.handle.index;
        if (ix >= pf_flag.size()) { pf_flag.resize(ix + 1, 0); pf_evidx.resize(ix + 1, -1); }   // pf_fit
        return true;
    }
    bool el_set(ElSeg& g, bool lend) {
        const auto r = ea.set_segment_usable(g.seg, lend ? g.bytes : 0);
        if (!r) return false;
        byte_admit(r); g.lent = lend; return true;
    }
    bool el_update(int64_t end, int mode, int64_t cur) {
        for (ElSeg& g : el_ctx) if (g.lent && g.begin < end + 64 && !el_set(g, false)) return false;
        if (mode == 0) for (ElSeg& g : el_scr) if (g.lent && !el_set(g, false)) return false;
        if (mode == 1) {
            for (ElSeg& g : el_scr) if (!g.lent && !el_set(g, true)) return false;
            for (ElSeg& g : el_ctx)
                if (!g.lent && g.begin >= std::max<int64_t>(end, cur + 2048) + 64 && !el_set(g, true)) return false;
        }
        return true;
    }
    // fast_lend (el_update(n, 0), pf_clear, cut) then fast_return_sequence (restore, warm_next = 0, warm)
    bool fast_prefill(int64_t n, uint64_t need) {
        if (!el_update(n, 0, 0)) return false;
        std::fill(pf_flag.begin(), pf_flag.end(), char(0));
        const uint64_t lend = (need + 255) & ~255ull;
        const uint64_t keep = lend >= kUsable0 ? 0 : (kUsable0 - lend) & ~255ull;
        { const auto r = ea.set_segment_usable(0, keep); if (!r) return false; byte_admit(r); }
        { const auto r = ea.set_segment_usable(0, kUsable0); if (!r) return false; byte_admit(r); }
        warm_next = 0;
        warm_evicted = 0;                                 // fast_prefill zeroes it before fast_return
        int32_t w = 0;
        return byte_warm(w, async_warm);                  // W239: async only from here (fast_return), never fill_cache
    }
    bool decode(int64_t cur, int tokens, int trunk_per_tok, std::mt19937& rng) {
        std::uniform_int_distribution<int> Ld(3, 44), E(0, kExperts - 1);
        for (int t = 0; t < tokens; ++t) {
            if (!el_update(cur + t + 1, 1, cur + t)) return false;
            for (int k = 0; k < trunk_per_tok; ++k) if (!trunk_miss(Ld(rng), E(rng))) return false;
            if (mtp_cached) for (int k = 0; k < 8; ++k) if (!mtp_lookup(E(rng) % 96)) return false;
        }
        return true;
    }
    int nextn_stale() const {
        if (!mtp_cached) return 0;
        int s = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int32_t sl = slot_of[(size_t) mtp_key][(size_t) e];
            if (sl < 0) continue;
            const auto& a = ea.entry((uint32_t) sl);
            s += !(a.key.layer == mtp_key && a.key.expert == e && a.state == ExpertAllocator::State::READY && !a.retired);
        }
        return s;
    }
    int mismatch() const {                                // slot_of <-> allocator, both directions
        int bad = 0;
        for (size_t il = 0; il < slot_of.size(); ++il)
            for (int e = 0; e < kExperts; ++e) {
                const int32_t sl = slot_of[il][(size_t) e];
                if (sl < 0) continue;
                const auto& a = ea.entry((uint32_t) sl);
                bad += !(a.key.layer == int32_t(il) && a.key.expert == e && a.state == ExpertAllocator::State::READY && !a.retired);
            }
        for (const auto& a : ea.allocations()) {
            if (a.state != ExpertAllocator::State::READY || a.retired) continue;
            bad += slot_of[(size_t) a.key.layer][(size_t) a.key.expert] != int32_t(a.handle.index);
        }
        return bad;
    }
    int live_rows() const {
        int n = 0;
        for (const auto& l : slot_of) for (int32_t s : l) n += s >= 0;
        return n;
    }
};

void setup(Impl& s, bool fix, bool mtp, bool elastic, unsigned seed, int blob_mode) {
    s.set_fix(fix); s.mtp_cached = mtp; s.blob_mode = blob_mode;
    s.slot_of.assign(mtp ? 46 : 45, std::vector<int32_t>(kExperts, -1));
    std::mt19937 rng(seed);
    for (int il = 3; il < 45; ++il) for (int e = 0; e < kExperts; ++e) s.warm_rank.push_back({il, e});
    std::shuffle(s.warm_rank.begin(), s.warm_rank.end(), rng);
    s.warm_rank.erase(s.warm_rank.begin(), s.warm_rank.begin() + 3660);   // the V100's part
    s.ea.add_segment(kUsable0);
    s.mtp_cached = false;                                 // fill_cache warms before open_mtp sets mtp_cached
    int32_t w = 0;
    s.byte_warm(w);
    s.mtp_cached = mtp;
    s.pf_flag.assign(4096, 0); s.pf_evidx.assign(4096, -1);
    if (elastic) {
        const uint64_t sb = (uint64_t(3.08 * 1024) * MiB / 37) & ~255ull;
        for (int i = 0; i < 37; ++i) { ElSeg g{s.ea.add_segment(sb), sb, -1, false}; s.ea.set_segment_usable(g.seg, 0); s.el_scr.push_back(g); }
        for (int c = 0; c < 12; ++c)
            for (int64_t b0 = 65536; b0 < 262144; b0 += 65536) {
                ElSeg g{s.ea.add_segment(64 * MiB), 64 * MiB, b0, false}; s.ea.set_segment_usable(g.seg, 0); s.el_ctx.push_back(g);
            }
    }
}

bool same_state(const Impl& a, const Impl& b) {
    if (a.slot_of != b.slot_of || a.pf_flag != b.pf_flag || a.pf_evidx != b.pf_evidx) return false;
    const auto x = a.ea.allocations(), y = b.ea.allocations();
    if (x.size() != y.size()) return false;
    for (size_t i = 0; i < x.size(); ++i)
        if (!(x[i].handle == y[i].handle) || !(x[i].key == y[i].key) || x[i].range.segment != y[i].range.segment ||
            x[i].range.offset != y[i].range.offset || x[i].state != y[i].state) return false;
    return true;
}

struct Out { int stale131 = 0, mis131 = 0, stale262 = 0, mis262 = 0; uint64_t ev131 = 0, wrong = 0, mtp_stale = 0; };

// g0sm2's order: r64 -> decode -> r131 (checks) -> decode -> r262 (checks)
Out run(Impl& s, unsigned seed, int tpt) {
    Out o;
    std::mt19937 rng(seed * 7919u + 13u);
    require(s.fast_prefill(65000, kNeed64), "r64");
    require(s.decode(65000, 32, tpt, rng), "r64 decode");
    require(s.fast_prefill(131000, kNeed131), "r131");
    o.ev131 = s.warm_evicted;
    o.stale131 = s.nextn_stale(); o.mis131 = s.mismatch();
    std::string err;
    require(s.ea.check_invariants(err), "invariants after r131: " + err);
    require(s.decode(131000, 32, tpt, rng), "r131 decode");
    require(s.fast_prefill(262104, kNeed262), "r262");
    o.stale262 = s.nextn_stale(); o.mis262 = s.mismatch();
    require(s.ea.check_invariants(err), "invariants after r262: " + err);
    o.wrong = s.wrong_reads; o.mtp_stale = s.mtp_stale;
    return o;
}
}  // namespace

int main() {
    try {
        int off_bad = 0, off_wrong = 0, cases = 0;
        std::printf("arm el tpt seed blob | r131: warm_evicted NextN_stale mismatch | r262: NextN_stale mismatch | wrong_reads mtp_stale\n");
        for (int blob_mode : {0, 1})
            for (bool elastic : {true, false})
                for (int tpt : {10, 20, 40})
                    for (unsigned seed = 1; seed <= 3; ++seed) {
                        ++cases;
                        Impl off, on;
                        setup(off, false, true, elastic, seed, blob_mode);
                        setup(on, true, true, elastic, seed, blob_mode);
                        const Out a = run(off, seed, tpt), b = run(on, seed, tpt);
                        std::printf("OFF %d %2d %u %d | %4llu %3d %3d | %3d %3d | %llu %llu\n", elastic, tpt, seed, blob_mode,
                                    (unsigned long long) a.ev131, a.stale131, a.mis131, a.stale262, a.mis262,
                                    (unsigned long long) a.wrong, (unsigned long long) a.mtp_stale);
                        std::printf("ON  %d %2d %u %d | %4llu %3d %3d | %3d %3d | %llu %llu\n", elastic, tpt, seed, blob_mode,
                                    (unsigned long long) b.ev131, b.stale131, b.mis131, b.stale262, b.mis262,
                                    (unsigned long long) b.wrong, (unsigned long long) b.mtp_stale);
                        off_bad += (a.stale131 + a.mis131 + a.stale262 + a.mis262) > 0;
                        off_wrong += a.wrong > 0;
                        require(a.mtp_stale == 0, "OFF: insurance 1 is off");
                        require(b.stale131 == 0 && b.mis131 == 0 && b.stale262 == 0 && b.mis262 == 0, "ON: slot_of consistent");
                        require(b.ev131 == 0, "ON: the return warm evicts nothing (fix (a))");
                        require(b.wrong == 0 && b.mtp_stale == 0, "ON: no stale NextN hit");
                    }
        std::printf("OFF (c86deb43) arm: stale / mismatch in %d of %d cases, a wrong NextN read in %d\n", off_bad, cases, off_wrong);
        require(off_bad > 0, "OFF reproduces the fault (stale NextN rows) in some case");
        require(off_wrong > 0, "OFF reproduces a wrong NextN read in some case");

        // mtp off (no NextN entries) and open only: OFF and ON identical
        int eq = 0, eqn = 0;
        for (unsigned seed = 1; seed <= 3; ++seed)
            for (bool elastic : {true, false}) {
                Impl a, b;
                setup(a, false, false, elastic, seed, 0); setup(b, true, false, elastic, seed, 0);
                (void) run(a, seed, 20); (void) run(b, seed, 20);
                ++eqn; eq += same_state(a, b);
                require(same_state(a, b), "mtp off: OFF == ON through r262");
                Impl c, d;
                setup(c, false, true, elastic, seed, 0); setup(d, true, true, elastic, seed, 0);
                ++eqn; eq += same_state(c, d);
                require(same_state(c, d), "open: OFF == ON");
                // a consistent state with NextN entries (r64 + decode, no warm after it): an invalidating reset and
                // more lookups give the same state with and without the insurances
                Impl e, f;
                setup(e, false, true, elastic, seed, 0); setup(f, false, true, elastic, seed, 0);
                f.ins1 = f.ins2 = true;
                std::mt19937 r1(seed), r2(seed);
                require(e.fast_prefill(65000, kNeed64) && f.fast_prefill(65000, kNeed64), "consistent r64");
                require(e.decode(65000, 32, 20, r1) && f.decode(65000, 32, 20, r2), "consistent decode");
                require(e.mismatch() == 0 && f.mismatch() == 0, "consistent before reset");
                ++eqn; eq += same_state(e, f);
                require(same_state(e, f) && f.mtp_stale == 0, "consistent: insurance 1 changes nothing");
                e.reset_invalidate(); f.reset_invalidate();
                ++eqn; eq += same_state(e, f);
                require(same_state(e, f), "consistent: insurance 2 changes nothing");
                require(f.live_rows() == 0 && f.ea.stats().live == 0, "reset releases everything");
            }
        std::printf("equality (allocator inventory + slot_of + pf flags): %d / %d\n", eq, eqn);

        // insurance 1 alone (warm without (a)/(b)): every stale hit becomes a miss, no wrong read
        // insurance 2 alone: an invalidating reset leaves no stale row (without it, stale rows survive)
        int caught = 0, cleared = 0, survived = 0;
        for (unsigned seed = 1; seed <= 3; ++seed)
            for (int tpt : {10, 20, 40}) {
                Impl s; setup(s, false, true, true, seed, 0);
                s.ins1 = true;
                const Out o = run(s, seed, tpt);
                require(o.wrong == 0, "insurance 1: no wrong NextN read");
                caught += o.mtp_stale > 0;
                Impl t, u;
                setup(t, false, true, true, seed, 0); setup(u, false, true, true, seed, 0);
                std::mt19937 r1(seed * 7919u + 13u), r2(seed * 7919u + 13u);
                require(t.fast_prefill(65000, kNeed64) && u.fast_prefill(65000, kNeed64), "ins2 r64");
                require(t.decode(65000, 32, tpt, r1) && u.decode(65000, 32, tpt, r2), "ins2 decode");
                require(t.fast_prefill(131000, kNeed131) && u.fast_prefill(131000, kNeed131), "ins2 r131");
                const int st = t.nextn_stale();
                u.ins2 = true;
                t.reset_invalidate(); u.reset_invalidate();
                require(u.live_rows() == 0, "insurance 2: no row after the reset");
                require(t.live_rows() == st, "without insurance 2 exactly the stale rows survive the reset");
                cleared += st > 0; survived += t.live_rows() > 0;
            }
        std::printf("insurance 1 caught stale hits in %d of 9; insurance 2 cleared stale rows in %d of 9 (survived without it: %d)\n",
                    caught, cleared, survived);
        require(caught > 0 && cleared > 0, "the insurances were exercised");

        // ---- W239 build 5 Part 3 bit 3: fast_return's async warm (W238 S6) beside the sync warm, same seeds
        int w239_cases = 0;
        uint64_t w239_async = 0;
        auto disjoint = [](std::vector<Impl::Dst> d) {
            std::sort(d.begin(), d.end(), [](const Impl::Dst& a, const Impl::Dst& b) { return a.seg != b.seg ? a.seg < b.seg : a.off < b.off; });
            for (size_t i = 1; i < d.size(); ++i)
                if (d[i].seg == d[i - 1].seg && d[i - 1].off + d[i - 1].bytes > d[i].off) return false;
            return true;
        };
        for (bool fix : {true, false})
            for (bool mtp : {true, false})
                for (bool elastic : {true, false})
                    for (unsigned seed : {1u, 2u})
                        for (int blob_mode : {0, 1}) {
                            Impl a, b;
                            setup(a, fix, mtp, elastic, seed, blob_mode);
                            setup(b, fix, mtp, elastic, seed, blob_mode);
                            b.async_warm = true;
                            require(same_state(a, b) && b.async_copies == 0, "W239: fill_cache's warm is sync in both (no async at open)");
                            std::mt19937 ra(seed * 7919u + 13u), rb(seed * 7919u + 13u);
                            const int64_t ns[3] = {65000, 131000, 262104};
                            const uint64_t need[3] = {kNeed64, kNeed131, kNeed262};
                            for (int k = 0; k < 3; ++k) {
                                const uint64_t sync_before = b.sync_copies, syncs_before = b.async_syncs;
                                require(a.fast_prefill(ns[k], need[k]) && b.fast_prefill(ns[k], need[k]), "W239: fast_prefill");
                                require(same_state(a, b), "W239: async warm leaves the same allocator / slot_of / pf state as the sync warm");
                                require(a.warm_evicted == b.warm_evicted && (!fix || b.warm_evicted == 0), "W239: warm_evicted unchanged (0 with the fix)");
                                require(b.sync_copies == sync_before, "W239: fast_return's warm made no sync copy when async");
                                require(b.async_syncs == syncs_before + (b.async_dst.empty() ? 0 : 1), "W239: one xs sync per warm with copies");
                                require(disjoint(b.async_dst), "W239: the async copies' destinations do not overlap");
                                w239_async += b.async_dst.size();
                                if (k < 2) {
                                    require(a.decode(ns[k], 32, 8, ra) && b.decode(ns[k], 32, 8, rb), "W239: decode");
                                    require(same_state(a, b), "W239: same state after decode");
                                }
                            }
                            require(a.mismatch() == b.mismatch() && a.nextn_stale() == b.nextn_stale(), "W239: same checks");
                            ++w239_cases;
                        }
        require(w239_async > 0, "W239: async copies were exercised");
        {   // no xs: the async request falls back to sync copies
            Impl a;
            setup(a, true, true, true, 1u, 0);
            a.async_warm = true;
            a.xs_present = false;
            const uint64_t sc = a.sync_copies;
            require(a.fast_prefill(65000, kNeed64) && a.async_copies == 0 && a.sync_copies > sc, "W239: xs == nullptr -> sync copies");
        }
        {   // a failed async copy / a failed final sync: false + broken (BCK)
            Impl a;
            setup(a, true, true, true, 1u, 0);
            a.async_warm = true;
            a.fail_async_at = 3;
            require(!a.fast_prefill(65000, kNeed64) && a.broken && a.async_dst.size() == 3, "W239: 4th async copy fails -> broken");
            Impl c;
            setup(c, true, true, true, 1u, 0);
            c.async_warm = true;
            c.fail_sync = true;
            require(!c.fast_prefill(65000, kNeed64) && c.broken && !c.async_dst.empty(), "W239: final xs sync fails -> broken");
        }
        std::printf("W239 async warm: %d twin cases, %llu async copies, destinations disjoint, state == sync warm, "
                    "warm_evicted 0 with the fix; xs absent -> sync; copy / sync failure -> broken\n", w239_cases,
                    (unsigned long long) w239_async);
    } catch (const std::exception& e) {
        std::printf("FAIL after %d checks: %s\n", g_checks, e.what());
        return 1;
    }
    std::printf("warm_evict_fix_test: %d checks OK\n", g_checks);
    return 0;
}
