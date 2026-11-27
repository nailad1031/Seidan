// Host only: no CUDA headers, libraries, contexts, model weights, arena file or DLL.
//
// GLMNEXT-26 gamma0 (W144-GAMMA0C1): engine.cu builds the fast prefill DLL's host view of the expert arena,
// LeaseExpert[46 * 288], with fast_view_build (include/strata/glm/fast_lend_plan.hpp) and checks it at open with
// fast_view_check_layer.  The DLL checks the same view per routed layer with borrow.h iq_plan before it copies any
// expert (borrow_iq.inc).  This test builds the view from a fake ExpertArena (layers 3..44, blob = gate + up + down, the
// release's types, V100-hosted "cold" experts stored last and left unpinned, a pin budget that leaves more unpinned) and
//   (1) runs iq_plan copied verbatim from the DLL source (below) on every layer: no throw, 864 copies a layer, each copy's
//       source = blob + off, destination = the role-major face offset, pageable = not pinned;
//   (2) checks the rows: 3..44 filled (host = blob, mapped = pinned ? host : nullptr, bytes, ty, off), 0..2 and 45 zero,
//       remote / K / M zero, every pageable expert fits the staging cell (largest blob rounded to 256 B);
//   (3) breaks one thing at a time - a role type, an offset, a missing host pointer, the byte count, the role bytes, the
//       layer number - and expects both iq_plan and fast_view_check_layer to refuse it; an unpinned expert is not refused;
//   (4) a random sweep of single-field mutations: fast_view_check_layer refuses exactly what iq_plan refuses;
//   (5) fast_view_build refuses a routed layer outside 3..44 and a layer the arena does not have.
#include "strata/glm/fast_lend_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::glm;

namespace dllcopy {
// Mirror of prefix_native.dll borrowed-workspace expert view ABI.
inline constexpr int kRouted = 288;
// Mirror of p2perf::Expert (trunk/perf/native.h): the decode runtime's host view of one expert.
// host = pinned arena (8,724, mapped != nullptr) or the existing pageable V100 copy (3,660, mapped == nullptr).
struct LeaseExpert {
    const uint8_t* host; const uint8_t* mapped; const uint8_t* remote; uint64_t bytes;
    int ty[3], K[3], M[3]; uint64_t off[3];
};
static_assert(sizeof(LeaseExpert) == 96, "p2perf::Expert mirror");
// IQ gather of one routed layer: decode backing is expert-major [gate|up|down]; the prefill face is
// role-major (288 slices per role, the frozen tensor order). Every role's type and slice are checked.
struct IQCopy { const uint8_t* src; uint64_t dst, bytes; int expert, role; bool pageable; };
inline std::vector<IQCopy> iq_plan(int L, const LeaseExpert* ex, const uint64_t role_bytes[3], const int role_type[3]) {
    if (L < 3 || L > 44) throw std::runtime_error("PREFIX_LEASE_IQ: routed main layer 3..44 only (NextN appends)");
    uint64_t slice[3], role_off[3];
    for (int r = 0; r < 3; ++r) {
        if (!role_bytes[r] || role_bytes[r] % kRouted) throw std::runtime_error("PREFIX_LEASE_IQ: role bytes");
        slice[r] = role_bytes[r] / kRouted;
    }
    role_off[0] = 0; role_off[1] = kRouted * slice[0]; role_off[2] = kRouted * (slice[0] + slice[1]);
    std::vector<IQCopy> out;
    out.reserve(size_t(kRouted) * 3);
    for (int e = 0; e < kRouted; ++e) {
        const LeaseExpert& d = ex[L * kRouted + e];
        if (!d.host) throw std::runtime_error("PREFIX_LEASE_IQ: expert without host backing");
        if (d.bytes != slice[0] + slice[1] + slice[2]) throw std::runtime_error("PREFIX_LEASE_IQ: expert bytes");
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            if (d.off[r] != at || d.ty[r] != role_type[r]) throw std::runtime_error("PREFIX_LEASE_IQ: role layout/type");
            at += slice[r];
        }
        for (int r = 0; r < 3; ++r) out.push_back(IQCopy{d.host + d.off[r], role_off[r] + uint64_t(e) * slice[r], slice[r], e, r, d.mapped == nullptr});
    }
    return out;
}
}  // namespace dllcopy

namespace {

long g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) throw std::runtime_error(what);
}

constexpr int kExperts = 288, kMain = 45;

/// arena.hpp ArenaLayer / ExpertArena, the parts fast_view_build reads (same member names).
struct FakeLayer {
    uint8_t* base = nullptr;
    uint64_t blob = 0, up_off = 0, down_off = 0;
    int gu_type = -1, d_type = -1;
    std::vector<uint16_t> index;
    int n_pinned = 0;
};
struct FakeArena {
    std::vector<FakeLayer> layers_;
    std::vector<std::vector<uint8_t>> storage;
    uint64_t gate_slice[kMain] = {}, up_slice[kMain] = {}, down_slice[kMain] = {};
    const FakeLayer& layer(int il) const { return layers_[size_t(il)]; }
    const uint8_t* blob(int il, int e) const {
        const FakeLayer& l = layers_[size_t(il)];
        return l.base + uint64_t(l.index[size_t(e)]) * l.blob;
    }
    bool pinned(int il, int e) const {
        const FakeLayer& l = layers_[size_t(il)];
        return l.index[size_t(e)] < l.n_pinned;
    }
    bool has(int il) const { return il < int(layers_.size()) && layers_[size_t(il)].base != nullptr; }
};

/// The release's shape in miniature: 42 MoE layers 3..44, IQ2_S (22) / IQ3_S (21) gate+up, IQ3_S / IQ4_XS (23) down,
/// slices scaled down 4096x (the checks compare relations, not sizes); cold experts (V100) stored last
/// (arena.cpp:75-84) and unpinned; a pin share below 1 leaves some hot ones unpinned too (arena.cpp:204-217).
FakeArena make_arena(std::mt19937& rng) {
    FakeArena A;
    A.layers_.resize(kMain);
    A.storage.resize(kMain);
    for (int il = 3; il <= 44; ++il) {
        FakeLayer& l = A.layers_[size_t(il)];
        const bool big = il < 6;                          // the first MoE layers have the larger blob (IQ3_S / IQ4_XS)
        A.gate_slice[il] = big ? 704 : 528;
        A.up_slice[il] = A.gate_slice[il];
        A.down_slice[il] = big ? 1440 : 1136;
        l.gu_type = big ? 21 : 22;
        l.d_type = big ? 23 : 21;
        l.up_off = A.gate_slice[il];                      // arena.cpp:69-71
        l.down_off = A.gate_slice[il] + A.up_slice[il];
        l.blob = l.down_off + A.down_slice[il];
        std::vector<char> cold(kExperts, 0);
        for (int e = 0; e < kExperts; ++e) cold[size_t(e)] = (rng() % 4) == 0;   // ~25% V100-hosted in this layer
        l.index.assign(kExperts, 0);
        uint16_t at = 0;
        for (int pass = 0; pass < 2; ++pass)
            for (int e = 0; e < kExperts; ++e)
                if (cold[size_t(e)] == pass) l.index[size_t(e)] = at++;
        int hot = 0;
        for (char c : cold) hot += c ? 0 : 1;
        l.n_pinned = (il % 5 == 0) ? hot * 3 / 4 : hot;  // some layers pin only a share of their hot experts
        A.storage[size_t(il)].assign(size_t(l.blob) * kExperts, uint8_t(il));
        l.base = A.storage[size_t(il)].data();
    }
    return A;
}

std::vector<int> moe_layers() {
    std::vector<int> v;
    for (int il = 3; il <= 44; ++il) v.push_back(il);
    return v;
}

void roles(const FakeArena& A, int il, uint64_t rb[3], int rt[3]) {
    rb[0] = A.gate_slice[il] * kExperts; rb[1] = A.up_slice[il] * kExperts; rb[2] = A.down_slice[il] * kExperts;
    rt[0] = A.layer(il).gu_type; rt[1] = A.layer(il).gu_type; rt[2] = A.layer(il).d_type;
}

std::vector<dllcopy::LeaseExpert> as_dll(const std::vector<LeaseExpert>& v) {
    std::vector<dllcopy::LeaseExpert> out(v.size());
    static_assert(sizeof(dllcopy::LeaseExpert) == sizeof(LeaseExpert), "same layout");
    std::memcpy(out.data(), v.data(), v.size() * sizeof(LeaseExpert));
    return out;
}

/// iq_plan (verbatim copy) on the view: the layer's 288 rows copied into the DLL's struct, at their own index.
bool dll_accepts(const std::vector<LeaseExpert>& view, int il, const uint64_t rb[3], const int rt[3], std::string& why) {
    static std::vector<dllcopy::LeaseExpert> buf(static_cast<size_t>(kFastViewExperts));
    if (il >= 0 && il < kFastViewLayers)
        std::memcpy(&buf[size_t(il) * kExperts], &view[size_t(il) * kExperts], size_t(kExperts) * sizeof(LeaseExpert));
    try { dllcopy::iq_plan(il, buf.data(), rb, rt); return true; }
    catch (const std::exception& e) { why = e.what(); return false; }
}
bool ours_accepts(const std::vector<LeaseExpert>& view, int il, const uint64_t rb[3], const int rt[3], std::string& why) {
    return fast_view_check_layer(il, view.data(), rb, rt, why);
}

void build_and_plan(const FakeArena& A, std::vector<LeaseExpert>& view) {
    std::string err;
    check(fast_view_build(A, moe_layers(), view, err), "build: " + err);
    check(view.size() == size_t(kFastViewExperts), "46 x 288 rows");
    uint64_t big = 0;
    for (int il = 3; il <= 44; ++il) big = std::max(big, A.layer(il).blob);
    const uint64_t staging = fast_align_up(big, 256);     // engine.cu fast_open's staging cell
    size_t pinned = 0, pageable = 0, want_pinned = 0;
    for (int il = 0; il < kFastViewLayers; ++il)
        for (int e = 0; e < kExperts; ++e) {
            const LeaseExpert& x = view[size_t(il) * kExperts + size_t(e)];
            check(x.remote == nullptr && x.K[0] == 0 && x.K[1] == 0 && x.K[2] == 0 && x.M[0] == 0 && x.M[1] == 0 &&
                  x.M[2] == 0, "remote / K / M are 0");
            if (il < 3 || il > 44) {
                check(!x.host && !x.mapped && x.bytes == 0 && x.off[1] == 0 && x.ty[0] == 0, "rows outside 3..44 are zero");
                continue;
            }
            const FakeLayer& l = A.layer(il);
            check(x.host == A.blob(il, e), "host = arena blob");
            check(x.mapped == (A.pinned(il, e) ? x.host : nullptr), "mapped = pinned ? host : nullptr");
            check(x.bytes == l.blob, "bytes = the layer's blob");
            check(x.ty[0] == l.gu_type && x.ty[1] == l.gu_type && x.ty[2] == l.d_type, "ty = {gu, gu, d}");
            check(x.off[0] == 0 && x.off[1] == l.up_off && x.off[2] == l.down_off, "off = {0, up_off, down_off}");
            if (x.mapped) ++pinned; else { ++pageable; check(x.bytes <= staging, "a pageable expert fits the staging cell"); }
            want_pinned += A.pinned(il, e) ? 1 : 0;
        }
    check(pinned == want_pinned && pageable > 0 && pinned > 0, "pinned and pageable experts both present");
    for (int il = 3; il <= 44; ++il) {
        uint64_t rb[3]; int rt[3];
        roles(A, il, rb, rt);
        const auto dv = as_dll(view);
        std::vector<dllcopy::IQCopy> plan;
        try { plan = dllcopy::iq_plan(il, dv.data(), rb, rt); }
        catch (const std::exception& e) { throw std::runtime_error("iq_plan refused layer " + std::to_string(il) + ": " + e.what()); }
        check(plan.size() == size_t(kExperts) * 3, "864 copies a layer");
        const uint64_t sl[3] = {rb[0] / kExperts, rb[1] / kExperts, rb[2] / kExperts};
        const uint64_t role_off[3] = {0, kExperts * sl[0], kExperts * (sl[0] + sl[1])};
        for (const auto& c : plan) {
            check(c.src == A.blob(il, c.expert) + view[size_t(il) * kExperts + size_t(c.expert)].off[c.role], "copy source");
            check(c.dst == role_off[c.role] + uint64_t(c.expert) * sl[c.role] && c.bytes == sl[c.role], "copy destination");
            check(c.pageable == !A.pinned(il, c.expert), "pageable = not pinned");
        }
        std::string why;
        check(ours_accepts(view, il, rb, rt, why), "fast_view_check_layer accepts layer " + std::to_string(il) + ": " + why);
    }
    std::printf("build_and_plan: 42 layers, %zu pinned + %zu pageable experts, iq_plan (verbatim) and "
                "fast_view_check_layer accept every layer\n", pinned, pageable);
}

void one_at_a_time(const FakeArena& A, const std::vector<LeaseExpert>& good) {
    struct M { const char* name; int il, e; void (*apply)(LeaseExpert&); };
    const M cases[] = {
        {"gate type", 7, 11, [](LeaseExpert& x) { x.ty[0] += 1; }},
        {"up type", 3, 0, [](LeaseExpert& x) { x.ty[1] = 23; }},
        {"down type", 44, 287, [](LeaseExpert& x) { x.ty[2] = 22; }},
        {"up offset +1", 20, 100, [](LeaseExpert& x) { x.off[1] += 1; }},
        {"down offset -256", 33, 5, [](LeaseExpert& x) { x.off[2] -= 256; }},
        {"gate offset", 12, 140, [](LeaseExpert& x) { x.off[0] = 16; }},
        {"host empty", 25, 77, [](LeaseExpert& x) { x.host = nullptr; }},
        {"host empty (unpinned too)", 15, 2, [](LeaseExpert& x) { x.host = nullptr; x.mapped = nullptr; }},
        {"bytes +1", 40, 250, [](LeaseExpert& x) { x.bytes += 1; }},
        {"bytes of another layer's blob", 4, 9, [](LeaseExpert& x) { x.bytes -= 512; }},
    };
    for (const M& m : cases) {
        std::vector<LeaseExpert> v = good;
        m.apply(v[size_t(m.il) * kExperts + size_t(m.e)]);
        uint64_t rb[3]; int rt[3];
        roles(A, m.il, rb, rt);
        std::string a, b;
        check(!dll_accepts(v, m.il, rb, rt, a), std::string("iq_plan refuses: ") + m.name);
        check(!ours_accepts(v, m.il, rb, rt, b), std::string("fast_view_check_layer refuses: ") + m.name);
        // the other layers are still fine
        const int other = m.il == 3 ? 4 : 3;
        roles(A, other, rb, rt);
        check(ours_accepts(v, other, rb, rt, b), std::string("an untouched layer still passes: ") + m.name);
    }
    // the role bytes (the program's T rows): not a multiple of 288, zero
    {
        uint64_t rb[3]; int rt[3];
        roles(A, 10, rb, rt);
        rb[1] += 1;
        std::string a, b;
        check(!dll_accepts(good, 10, rb, rt, a) && !ours_accepts(good, 10, rb, rt, b), "role bytes not a multiple of 288");
        roles(A, 10, rb, rt);
        rb[2] = 0;
        check(!dll_accepts(good, 10, rb, rt, a) && !ours_accepts(good, 10, rb, rt, b), "role bytes 0");
        roles(A, 10, rb, rt);
        rt[2] = rt[0];
        check(!dll_accepts(good, 10, rb, rt, a) && !ours_accepts(good, 10, rb, rt, b), "the program's role type differs");
    }
    // the layer number: only 3..44 (both test the range before they index ex[L * 288])
    for (int il : {0, 2, 45, 46}) {
        uint64_t rb[3]; int rt[3];
        roles(A, 3, rb, rt);
        std::string a, b;
        check(!dll_accepts(good, il, rb, rt, a) && !ours_accepts(good, il, rb, rt, b), "layer " + std::to_string(il) + " refused");
    }
    // an unpinned expert is legal (the DLL copies it through the staging cell)
    {
        std::vector<LeaseExpert> v = good;
        v[size_t(9) * kExperts + 1].mapped = nullptr;
        uint64_t rb[3]; int rt[3];
        roles(A, 9, rb, rt);
        std::string a, b;
        check(dll_accepts(v, 9, rb, rt, a) && ours_accepts(v, 9, rb, rt, b), "an unpinned expert is accepted");
    }
    std::printf("one_at_a_time: %zu mutations refused by both checks, role bytes / types / layer numbers too\n",
                sizeof(cases) / sizeof(cases[0]));
}

void random_sweep(const FakeArena& A, const std::vector<LeaseExpert>& good, std::mt19937& rng) {
    long refused = 0, accepted = 0;
    std::vector<LeaseExpert> v = good;                    // one row changed per round, restored after it
    for (int k = 0; k < 3000; ++k) {
        const int il = 3 + int(rng() % 42), e = int(rng() % kExperts);
        LeaseExpert& x = v[size_t(il) * kExperts + size_t(e)];
        const LeaseExpert saved = x;
        switch (rng() % 9) {
        case 0: x.ty[rng() % 3] += int(rng() % 3); break;          // + 0 keeps it valid
        case 1: x.off[rng() % 3] += uint64_t(rng() % 3); break;
        case 2: x.bytes += uint64_t(rng() % 2); break;
        case 3: if (rng() % 2) x.host = nullptr; break;
        case 4: x.mapped = (rng() % 2) ? nullptr : x.host; break; // never a refusal
        case 5: x.remote = x.host; x.K[0] = 7; x.M[2] = 9; break;  // not read by the DLL: never a refusal
        case 6: x.off[1] = x.off[2]; break;                         // swapped / collapsed offsets
        case 7: std::swap(x.ty[0], x.ty[2]); break;
        default: break;
        }
        uint64_t rb[3]; int rt[3];
        roles(A, il, rb, rt);
        std::string a, b;
        const bool dll = dll_accepts(v, il, rb, rt, a), ours = ours_accepts(v, il, rb, rt, b);
        if (dll != ours) throw std::runtime_error("sweep " + std::to_string(k) + ": iq_plan " + (dll ? "accepts" : "refuses") +
                                                  " but fast_view_check_layer " + (ours ? "accepts" : "refuses"));
        (dll ? accepted : refused)++;
        x = saved;
    }
    check(refused > 100 && accepted > 100, "the sweep reaches both answers");
    std::printf("random_sweep: 3000 single-field mutations, %ld refused and %ld accepted by both checks alike\n",
                refused, accepted);
}

void builder_refusals(const FakeArena& A) {
    std::vector<LeaseExpert> v;
    std::string err;
    std::vector<int> layers = moe_layers();
    layers.push_back(45);
    check(!fast_view_build(A, layers, v, err) && err.find("outside 3..44") != std::string::npos, "NextN is not a routed row");
    layers = moe_layers();
    layers.insert(layers.begin(), 2);
    check(!fast_view_build(A, layers, v, err), "layer 2 is not a routed row");
    FakeArena B = A;                                      // the arena without layer 30
    B.layers_[30].base = nullptr;
    check(!fast_view_build(B, moe_layers(), v, err) && err.find("no layer 30") != std::string::npos, "a missing arena layer");
    std::printf("builder_refusals: ok\n");
}

}  // namespace

int main() {
    try {
        std::mt19937 rng(20261122);
        const FakeArena A = make_arena(rng);
        std::vector<LeaseExpert> view;
        build_and_plan(A, view);
        one_at_a_time(A, view);
        random_sweep(A, view, rng);
        builder_refusals(A);
    } catch (const std::exception& e) {
        std::printf("FAIL after %ld checks: %s\n", g_checks, e.what());
        return 1;
    }
    std::printf("fast_view_test: %ld checks OK\n", g_checks);
    return 0;
}
