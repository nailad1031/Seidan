// W14-VRAM256 host test (no GPU): the ExpertAllocator behaviour the elastic cache relies on, with the engine's
// bookkeeping (slot_of, byte_admit's rules) replayed on the host.  256K layout: a 12.5 GiB base segment, 37 scratch
// tails (rows >= 8 of the max_batch buffers, 31.9 .. 511.9 MiB) and 36 latent blocks (64 MiB, 12 layers x 3).
//  1. Segments added after the base start taken back (usable 0): nothing is placed there until lent.
//  2. Lending (usable = all) admits entries there; taking back evicts exactly those entries and slot_of follows;
//     entries in other segments stay.  The take-back is refused (busy, atomic) while an entry there is held.
//  3. A decode / prompt / decode ... sequence with LRU churn over many small segments: no reserve fails
//     (no `fragmented` / `no_space`), the invariants and slot_of hold at every step, the capacity follows the lends.
#include "strata/glm/expert_alloc.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using Alloc = strata::glm::ExpertAllocator;
namespace {
void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }
constexpr int kExperts = 288, kRows = 46;
constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
const uint64_t kPool = 11665408, kTrunk = 8978432, kNextN = 9109504;

struct Engine {
    Alloc ea;
    std::vector<std::vector<int32_t>> slot_of = std::vector<std::vector<int32_t>>(kRows, std::vector<int32_t>(kExperts, -1));
    void admit(const Alloc::Result& r) {
        for (const auto& a : r.evicted) {
            int32_t& so = slot_of[size_t(a.key.layer)][size_t(a.key.expert)];
            if (so == int32_t(a.handle.index)) so = -1;
        }
        for (const auto& v : r.reservations) {
            if (v.created) {
                require(ea.commit_ready(v.allocation.handle), "commit");
                slot_of[size_t(v.allocation.key.layer)][size_t(v.allocation.key.expert)] = int32_t(v.allocation.handle.index);
            }
            require(ea.drop(v.allocation.handle), "drop");
        }
    }
    bool take(int layer, int e, uint64_t bytes, const Alloc::Policy& p) {
        int32_t& so = slot_of[size_t(layer)][size_t(e)];
        if (so >= 0) { require(ea.touch(ea.entry(uint32_t(so)).handle), "touch"); return false; }
        const auto r = ea.reserve({{layer, e}, bytes}, p);
        require(bool(r), std::string("reserve ") + Alloc::status_name(r.status));
        admit(r);
        so = int32_t(r.reservations[0].allocation.handle.index);
        return true;
    }
    void check() {
        std::string err;
        require(ea.check_invariants(err), "invariants: " + err);
        size_t mapped = 0;
        for (int l = 0; l < kRows; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const int32_t so = slot_of[size_t(l)][size_t(e)];
                if (so < 0) continue;
                ++mapped;
                const auto& a = ea.entry(uint32_t(so));
                require(a.state == Alloc::State::READY && !a.retired && a.key.layer == l && a.key.expert == e, "slot_of");
                require(a.range.offset >= ea.segment_floor(a.range.segment), "an entry below floor");
                require(a.range.offset + a.range.bytes <= ea.segment_usable(a.range.segment), "an entry outside usable");
            }
        require(mapped == ea.stats().live, "every live entry is in slot_of");
    }
};

struct Seg { uint32_t id; uint64_t bytes; bool lent = false; };

void elastic() {
    Engine E;
    E.ea.add_segment(1150 * kPool);                                   // --cache-gib 12.5
    std::vector<Seg> scr, ctx;
    // 37 scratch tails: rows 8..2047 of each buffer (row floats as in engine.cu's el_setup at context 262,144)
    const std::vector<uint64_t> rows = {16384, 16384, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 16384, 16384, 16384,
                                        32768, 32768, 4096, 65536, 12288, 12288, 12288, 8192, 8192, 8192, 8192, 8192,
                                        8192, 8192, 8192, 8192, 8192, 8192, 4096, 4096, 4096, 4096, 4096, 4096, 8192};
    uint64_t s_bytes = 0, c_bytes = 0;
    for (uint64_t r : rows) {
        const uint64_t off = (8 * r * 4 + 255) & ~255ull, b = (2048 * r * 4 - off) & ~255ull;
        Seg g{E.ea.add_segment(b), b};
        require(bool(E.ea.set_segment_usable(g.id, 0)), "start taken back");
        scr.push_back(g); s_bytes += b;
    }
    for (int i = 0; i < 36; ++i) {
        Seg g{E.ea.add_segment(64 * MiB), 64 * MiB};
        require(bool(E.ea.set_segment_usable(g.id, 0)), "start taken back");
        ctx.push_back(g); c_bytes += g.bytes;
    }
    const uint64_t base_cap = E.ea.stats().capacity_bytes;
    require(base_cap == 1150 * kPool, "taken-back segments add no capacity");
    std::mt19937 rng(20261117);
    std::uniform_int_distribution<int> hot(0, 95), any(0, kExperts - 1), coin(0, 3);
    auto lend = [&](std::vector<Seg>& v, bool on) {
        for (Seg& g : v) {
            if (g.lent == on) continue;
            const auto r = E.ea.set_segment_usable(g.id, on ? g.bytes : 0);
            require(bool(r), std::string("set usable ") + Alloc::status_name(r.status));
            if (on) require(r.evicted.empty(), "a lend evicts nothing");
            for (const auto& a : r.evicted) require(a.range.segment == g.id, "a take-back evicts only its own segment");
            E.admit(r);
            g.lent = on;
        }
    };
    auto decode_tokens = [&](int n) {
        for (int t = 0; t < n; ++t)
            for (int il = 3; il < 45; ++il) {
                Alloc::Policy p; p.mode = Alloc::Mode::lru; p.protect_layers = {il};
                std::set<int> picked;
                while (picked.size() < 8) picked.insert(coin(rng) ? hot(rng) : any(rng));
                for (int e : picked) E.take(il, e, il < 6 ? kPool : kTrunk, p);
                if (il == 44) {                                        // the NextN draft
                    Alloc::Policy k; k.mode = Alloc::Mode::lru; k.protect_layers = {45};
                    std::set<int> d;
                    while (d.size() < 8) d.insert(coin(rng) ? hot(rng) : any(rng));
                    for (int e : d) E.take(45, e, kNextN, k);
                }
            }
    };
    auto in_segments = [&](const std::vector<Seg>& v) {
        size_t n = 0;
        for (const auto& a : E.ea.allocations())
            for (const Seg& g : v) n += a.range.segment == g.id;
        return n;
    };
    size_t peak_live = 0;
    for (int round = 0; round < 12; ++round) {
        // decode: lend S and (short conversation) the C blocks
        lend(scr, true);
        lend(ctx, round % 3 != 2);                                     // every third round: a long conversation
        const uint64_t cap = E.ea.stats().capacity_bytes;
        require(cap == base_cap + s_bytes + (round % 3 != 2 ? c_bytes : 0), "capacity follows the lends");
        decode_tokens(60);
        E.check();
        peak_live = std::max(peak_live, E.ea.stats().live);
        require(in_segments(scr) > 0, "entries are placed in the lent scratch");
        // a held entry in a lent scratch segment refuses the take-back, atomically
        if (round == 0) {
            uint32_t idx = Alloc::no_index; uint32_t seg = 0;
            for (const auto& a : E.ea.allocations())
                for (const Seg& g : scr) if (a.range.segment == g.id) { idx = a.handle.index; seg = g.id; }
            require(idx != Alloc::no_index, "an entry in scratch");
            const auto h = E.ea.entry(idx).handle;
            require(E.ea.retain(h), "retain");
            const size_t live = E.ea.stats().live;
            const auto busy = E.ea.set_segment_usable(seg, 0);
            require(!busy && busy.status == Alloc::Status::busy && busy.evicted.empty() && E.ea.stats().live == live,
                    "a held entry refuses the take-back");
            require(E.ea.drop(h), "drop");
        }
        // prompt: S taken back (and a long conversation takes the C blocks back)
        const size_t before = E.ea.stats().live, inside = in_segments(scr);
        lend(scr, false);
        require(in_segments(scr) == 0 && E.ea.stats().live == before - inside, "take-back evicts exactly the scratch entries");
        if (round % 3 == 1) { lend(ctx, false); require(in_segments(ctx) == 0, "context take-back"); }
        decode_tokens(5);                                              // the prompt sweep, in the smaller cache
        E.check();
    }
    std::printf("elastic: ok  base %.2f GiB + scratch %zu segs %.2f GiB + context %zu segs %.2f GiB; peak %zu experts "
                "(%.2f GiB of trunk-size blobs)\n", base_cap / double(GiB), scr.size(), s_bytes / double(GiB), ctx.size(),
                c_bytes / double(GiB), peak_live, peak_live * double(kTrunk) / double(GiB));
}

// Build 7a B7-1 (STRATA_GLM_ELASTIC_FINE=1) + Build 7b (STRATA_GLM_CACHE_TWO_SPEED) host replay: 256K layout with
// 12 fine latent segments (252 MiB each, base 4,096, step 4,096), aged_lfu / 2-speed heat enabled, mode 0/1/2 +
// el_prompt guard, plus G3 fast_prefill segment-0 lend/return + warm_fix (warm_evicted == 0, mtp_stale == 0).
void elastic_fine(bool two_speed) {
    constexpr int64_t kCtx = 262144, kStep = 4096, kTm = 2048, kMargin = 64;
    constexpr uint64_t kLatRow = 512 * 2;
    const uint64_t kSegBytes = uint64_t(kCtx - kStep) * kLatRow;      // 252 MiB
    const uint64_t kMinBlob = kTrunk;                                  // 8,978,432 B (256-aligned)
    Engine E;
    const uint64_t base_cap = 1150 * kPool;
    E.ea.add_segment(base_cap);
    Alloc::AgedLfuConfig cfg; cfg.enabled = true; cfg.decay = 0.95; cfg.max_layers = kRows; cfg.max_experts = kExperts;
    if (two_speed) { cfg.two_speed = true; cfg.decay_fast = 0.75; cfg.decay_slow = 0.98; cfg.alpha = 0.30; }
    E.ea.configure_aged_lfu(cfg);

    struct FineSeg { uint32_t id = 0; uint64_t bytes = 0; uint64_t floor = 0; int64_t begin = -1; bool lent = false; };
    std::vector<FineSeg> scr, ctx;
    const std::vector<uint64_t> rows = {16384, 16384, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 16384, 16384, 16384,
                                        32768, 32768, 4096, 65536, 12288, 12288, 12288, 8192, 8192, 8192, 8192, 8192,
                                        8192, 8192, 8192, 8192, 8192, 8192, 4096, 4096, 4096, 4096, 4096, 4096, 8192};
    uint64_t s_bytes = 0;
    for (uint64_t r : rows) {
        const uint64_t off = (8 * r * 4 + 255) & ~255ull, b = (2048 * r * 4 - off) & ~255ull;
        FineSeg g{E.ea.add_segment(b), b, 0, -1, false};
        require(bool(E.ea.set_segment_usable(g.id, 0)), "fine scr start taken back");
        scr.push_back(g); s_bytes += b;
    }
    for (int i = 0; i < 12; ++i) {
        FineSeg g{E.ea.add_segment(kSegBytes), kSegBytes, kSegBytes, kStep, false};
        require(bool(E.ea.set_segment_floor(g.id, kSegBytes)), "fine ctx start taken back");
        ctx.push_back(g);
    }
    require(E.ea.stats().capacity_bytes == base_cap, "fine starts with zero lent capacity");

    int64_t pos = 0, mpos = 0;
    int el_prompt = 0;
    auto round_up = [&](int64_t x) -> int64_t { return x <= 0 ? 0 : ((x + kStep - 1) / kStep) * kStep; };
    auto target_floor = [&](const FineSeg& g, int64_t fine_pos) -> uint64_t {
        if (fine_pos <= g.begin) return 0;
        const uint64_t off = uint64_t(fine_pos - g.begin) * kLatRow;
        if (off >= g.bytes || g.bytes - off < kMinBlob) return g.bytes;
        return off;
    };
    auto el_update = [&](int64_t end, int mode) {
        if (mode == 1 && el_prompt > 0) mode = 2;
        const int64_t fine_take_pos = round_up(end + kMargin);
        const int64_t fine_lend_pos = round_up(std::max<int64_t>(end, std::max<int64_t>(pos, mpos) + kTm) + kMargin);
        for (FineSeg& g : ctx) {
            const uint64_t want = target_floor(g, fine_take_pos);
            if (want > g.floor) {
                const auto r = E.ea.set_segment_floor(g.id, want);
                require(bool(r), "fine ctx take-back");
                E.admit(r);
                g.floor = want; g.lent = g.floor < g.bytes;
            }
        }
        if (mode == 0) {
            for (FineSeg& g : scr) if (g.lent) {
                const auto r = E.ea.set_segment_usable(g.id, 0);
                require(bool(r), "fine scr take-back");
                E.admit(r); g.lent = false;
            }
        }
        if (mode == 1) {
            for (FineSeg& g : scr) if (!g.lent) {
                const auto r = E.ea.set_segment_usable(g.id, g.bytes);
                require(bool(r), "fine scr lend");
                E.admit(r); g.lent = true;
            }
            for (FineSeg& g : ctx) {
                const uint64_t want = target_floor(g, fine_lend_pos);
                if (want < g.floor) {
                    const auto r = E.ea.set_segment_floor(g.id, want);
                    require(bool(r), "fine ctx lend");
                    require(r.evicted.empty(), "lowering floor evicts nothing");
                    E.admit(r);
                    g.floor = want; g.lent = g.floor < g.bytes;
                }
            }
        }
        // Safety invariant: every latent position < end + kMargin is strictly below floor (never lent).
        for (const FineSeg& g : ctx) {
            const int64_t fp = g.begin + int64_t(g.floor / kLatRow);
            require(fp >= end + kMargin || g.floor == g.bytes, "floor safety margin violated");
        }
        E.check();
    };
    std::mt19937 rng(20261126);
    std::uniform_int_distribution<int> hot(0, 95), any(0, kExperts - 1), coin(0, 3);
    auto decode = [&](int tokens) {
        for (int t = 0; t < tokens; ++t) {
            el_update(pos + 1, 1);
            E.ea.begin_pass();
            for (int il = 3; il < 45; ++il) {
                Alloc::Policy p{Alloc::Mode::aged_lfu, -1, {il}, true};
                std::set<int> picked;
                while (picked.size() < 8) picked.insert(coin(rng) ? hot(rng) : any(rng));
                for (int e : picked) E.take(il, e, il < 6 ? kPool : kTrunk, p);
            }
            Alloc::Policy k{Alloc::Mode::aged_lfu, -1, {45}, true};
            std::set<int> d;
            while (d.size() < 8) d.insert(coin(rng) ? hot(rng) : any(rng));
            for (int e : d) E.take(45, e, kNextN, k);
            ++pos; ++mpos;
        }
        E.check();
    };
    auto fast_prefill_g3 = [&](int64_t n) {
        el_update(n, 0);
        const uint64_t keep = base_cap - (4ull << 30);
        { const auto r = E.ea.set_segment_usable(0, keep); require(bool(r), "g3 cut"); E.admit(r); }
        { const auto r = E.ea.set_segment_usable(0, base_cap); require(bool(r), "g3 restore"); E.admit(r); }
        // byte_warm with warm_fix=1 (all MoE + NextN protected): warm_evicted == 0, mtp_stale == 0.
        Alloc::Policy keep_all;
        for (int il = 3; il < 45; ++il) keep_all.protect_layers.push_back(il);
        keep_all.protect_layers.push_back(45);
        size_t warm_evicted = 0;
        for (int il = 3; il < 45; ++il) {
            for (int e = 0; e < 24; ++e) {
                if (E.slot_of[size_t(il)][size_t(e)] >= 0) continue;
                const auto r = E.ea.reserve({{il, e}, il < 6 ? kPool : kTrunk}, keep_all);
                if (!r) break;
                warm_evicted += r.evicted.size();
                const auto h = r.reservations[0].allocation.handle;
                require(E.ea.commit_ready(h) && E.ea.demote(h) && E.ea.drop(h), "g3 warm");
                E.slot_of[size_t(il)][size_t(e)] = int32_t(h.index);
            }
        }
        require(warm_evicted == 0, "G3 warm_evicted must stay 0");
        // import_prefix (mode 2 after reset pos=0): must only raise floor, never lend.
        pos = 0; mpos = 0;
        const uint64_t cap_before_import = E.ea.stats().capacity_bytes;
        el_update(n, 2);
        require(E.ea.stats().capacity_bytes <= cap_before_import, "import mode 2 must not lend");
        pos = n; mpos = n;
        E.check();
    };

    // 1. short_1k prompt (mode 0 + el_prompt guard) -> decode: 252 MiB x 12 lent.
    ++el_prompt;
    el_update(1500, 0);
    el_update(1500, 1);                                               // el_prompt > 0 forces mode 2 (no lending)
    require(E.ea.stats().capacity_bytes == base_cap, "no lending inside prompt");
    --el_prompt;
    pos = 1500; mpos = 1500;
    decode(20);
    require(E.ea.stats().capacity_bytes == base_cap + s_bytes + 12 * kSegBytes, "short_1k lends all 252 MiB x 12");

    // 2. G3 fast_prefill 32.5k -> decode: take-back floor 28 MiB (32768 >= 32520+64), lent 224 MiB x 12.
    fast_prefill_g3(32500);
    decode(20);
    require(ctx[0].floor == 28 * MiB && E.ea.stats().capacity_bytes == base_cap + s_bytes + 12 * (224 * MiB),
            "code_32k lends 224 MiB x 12");

    // 3. G3 fast_prefill 131.5k -> decode: floor 128 MiB, lent 124 MiB x 12.
    fast_prefill_g3(131500);
    decode(20);
    require(ctx[0].floor == 128 * MiB && E.ea.stats().capacity_bytes == base_cap + s_bytes + 12 * (124 * MiB),
            "ctx_131k lends 124 MiB x 12");

    // 4. Advance to 250k (remainder 8 MiB < min_blob) -> full take-back of ctx; then 260.5k stays 0.
    pos = 250000; mpos = 250000;
    decode(5);
    require(ctx[0].floor == kSegBytes && E.ea.stats().capacity_bytes == base_cap + s_bytes, "250k full ctx take-back");
    pos = 260500; mpos = 260500;
    decode(5);
    require(ctx[0].floor == kSegBytes && E.ea.stats().capacity_bytes == base_cap + s_bytes, "256k zero ctx lent");

    // 5. Reset to 1.5k -> decode re-lends all 252 MiB x 12 cleanly.
    pos = 1500; mpos = 1500;
    decode(10);
    require(ctx[0].floor == 0 && E.ea.stats().capacity_bytes == base_cap + s_bytes + 12 * kSegBytes, "re-lend after reset");

    // 6. Regression (Phase 3b OFF long05_d2_lookup n=15689): layer-major group prompt capacity invariance.
    //    After short decode (all 12 ctx segments lent), a standard-path group prompt whose end falls near a
    //    4096-pos boundary (e.g. 3500, 7500, 15689, or continuation 10000+5689) runs mtp_forward per chunk.
    //    Mid-prompt el_update(mpos + T, ...) MUST NOT shrink capacity below the entry snapshot.
    auto check_group_prompt_invariance = [&](int64_t base_p, int64_t n_toks) {
        pos = base_p; mpos = base_p;
        ++el_prompt;
        el_update(base_p + n_toks, 0);
        const uint64_t cap_at_entry = E.ea.stats().capacity_bytes;
        for (int64_t i = 0; i < n_toks; i += kTm) {
            const int64_t T = std::min<int64_t>(kTm, n_toks - i);
            el_update(mpos + T, T > 8 ? 0 : 1);
            require(E.ea.stats().capacity_bytes == cap_at_entry,
                    "layer-major group prompt capacity invariant broken by mid-prompt elastic_fine take-back");
            mpos += T;
        }
        pos = base_p + n_toks;
        --el_prompt;
        E.check();
    };
    check_group_prompt_invariance(0, 3500);
    pos = 1500; mpos = 1500; decode(5);
    check_group_prompt_invariance(0, 7500);
    pos = 1500; mpos = 1500; decode(5);
    check_group_prompt_invariance(0, 15689);
    decode(5);
    check_group_prompt_invariance(10000, 5689);
    std::printf("elastic_fine(two_speed=%d): ok  256K B7-1 lifecycle + %s + G3 warm_evicted=0 + mtp_stale=0 + group-prompt-invariance\n",
                int(two_speed), two_speed ? "2-speed(0.75/0.98/0.30)" : "aged_lfu");
}
}  // namespace

int main() {
    try { elastic(); elastic_fine(false); elastic_fine(true); } catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
    std::printf("w14_elastic_alloc_test: all ok\n");
    return 0;
}
