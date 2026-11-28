// Host only: no CUDA headers, libraries, contexts, model weights or arena.
//
// W46-G4CROSS (GLMNEXT-26) + 256K limit extension: engine.cu's prefill_impl chooses between the layer-major group
// prompt and the chunk-major loop with group_prefill_gate (prefill_gate.hpp).  This test runs the same function and checks
//   (1) the position boundary: pos + n <= 262144 (kLayerMajorPositionLimit) takes the group path, 262145 and beyond
//       fall to chunk-major, with no overflow for any int n or int64 pos; legacy prefill_layer_major keeps 131072
//       (kLegacyLayerMajorPositionLimit);
//   (2) every other term is the pre-W46 expression (copied below verbatim from 6e55d160 engine.cu:5878-5880), on a
//       grid of more than a million input combinations;
//   (3) the guard that prefill_layer_major_group keeps (!layer_major_position_fits) never refuses a prompt the gate
//       sends to it; historical pre-W46 (131072) refused (131072, 262144] with ERR, which now take Group, while
//       > 262144 fall cleanly to chunk-major.
#include "strata/glm/prefill_gate.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

using namespace strata::glm;

namespace {

long g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) throw std::runtime_error(what);
}

/// 6e55d160 engine.cu:5874 and 5878-5880, the pre-W46 admission (requested = the first parenthesis).
bool old_admission(const GroupPrefillGateInputs& g) {
    const int tail = g.n % g.Tm;
    return g.requested && g.layer_group > 0 && g.ring_or_lend && g.n > g.Tm && g.batch_prefetch_fits && g.lru_cache &&
           g.cpu_threads == 0 && g.Tm >= 64 && g.Tm >= g.bpf_t && g.Tm <= 2048 && (tail == 0 || tail > g.dec_t) &&
           !g.vision_sequence && !g.prompt_images;
}

/// 6e55d160 engine.cu:6140, the historical 131072 refusal model kept for before/after comparison.
bool group_guard_refuses(int64_t pos, int n) { return n < 1 || pos < 0 || pos > 131072 || n > 131072 - pos; }

/// The current refusal kept inside prefill_layer_major_group (G >= 1, ring and tokens assumed).
bool group_guard_refuses_256k(int64_t pos, int n) { return n < 1 || !layer_major_position_fits(pos, n); }

enum class Path { Group, Chunk, Error };

/// prefill_impl's dispatch before W46 (131072 limit; the --layer-major-prefill branch is OFF in the release args).
Path dispatch_before(const GroupPrefillGateInputs& g) {
    if (old_admission(g)) return group_guard_refuses(g.pos, g.n) ? Path::Error : Path::Group;
    return Path::Chunk;
}

/// prefill_impl's dispatch after the 256K extension.
Path dispatch_after(const GroupPrefillGateInputs& g) {
    if (group_prefill_gate(g) == GroupPrefillGate::Group) return group_guard_refuses_256k(g.pos, g.n) ? Path::Error : Path::Group;
    return Path::Chunk;
}

/// A text prompt the group path admits apart from the position (the 256K draft json: G4, Tm 512, ring).
GroupPrefillGateInputs admitted(int64_t pos, int n) {
    GroupPrefillGateInputs g;
    g.requested = true; g.layer_group = 4; g.ring_or_lend = true; g.n = n; g.Tm = 512; g.batch_prefetch_fits = true;
    g.lru_cache = true; g.cpu_threads = 0; g.bpf_t = 64; g.dec_t = 4; g.vision_sequence = false; g.prompt_images = false;
    g.pos = pos;
    return g;
}

const char* name(GroupPrefillGate g) {
    return g == GroupPrefillGate::Group ? "Group" : g == GroupPrefillGate::PastPositionLimit ? "PastPositionLimit" : "NotAdmitted";
}

void expect_gate(int64_t pos, int n, GroupPrefillGate want) {
    const GroupPrefillGate got = group_prefill_gate(admitted(pos, n));
    check(got == want, "gate pos=" + std::to_string(pos) + " n=" + std::to_string(n) + ": got " + name(got) +
                       ", want " + name(want));
}

void boundary() {
    // (1) the position tests themselves (256K group limit and 128K legacy host-residual limit)
    static_assert(kLayerMajorPositionLimit == 262144, "256K group layer-major limit");
    static_assert(kLegacyLayerMajorPositionLimit == 131072, "128K legacy layer-major limit");

    check(layer_major_position_fits(0, 131072), "fits(0,131072)");
    check(layer_major_position_fits(0, 262144), "fits(0,262144)");
    check(layer_major_position_fits(262144, 0), "fits(262144,0)");
    check(layer_major_position_fits(262143, 1), "fits(262143,1)");
    check(layer_major_position_fits(131072, 599), "fits(131072,599)");
    check(layer_major_position_fits(220000, 599), "fits(220000,599)");
    check(!layer_major_position_fits(262143, 2), "!fits(262143,2)");
    check(!layer_major_position_fits(262145, 0), "!fits(262145,0)");
    check(!layer_major_position_fits(0, 262145), "!fits(0,262145)");
    check(!layer_major_position_fits(-1, 1), "!fits(-1,1)");
    check(!layer_major_position_fits(0, -1), "!fits(0,-1)");
    check(!layer_major_position_fits(1, INT_MAX), "!fits(1,INT_MAX)");
    check(!layer_major_position_fits(INT64_MAX, INT_MAX), "!fits(INT64_MAX,INT_MAX)");
    check(!layer_major_position_fits(INT64_MAX, INT64_MAX), "!fits(INT64_MAX,INT64_MAX)");
    check(!layer_major_position_fits(INT64_MIN, INT64_MAX), "!fits(INT64_MIN,INT64_MAX)");
    check(!layer_major_position_fits(-262144, 524288), "!fits(-262144,524288)");

    // legacy host-residual prefill_layer_major stays bounded at 131072
    check(legacy_layer_major_position_fits(0, 131072), "legacy_fits(0,131072)");
    check(legacy_layer_major_position_fits(131072, 0), "legacy_fits(131072,0)");
    check(legacy_layer_major_position_fits(131071, 1), "legacy_fits(131071,1)");
    check(!legacy_layer_major_position_fits(131071, 2), "!legacy_fits(131071,2)");
    check(!legacy_layer_major_position_fits(131073, 0), "!legacy_fits(131073,0)");
    check(!legacy_layer_major_position_fits(0, 131073), "!legacy_fits(0,131073)");
    check(!legacy_layer_major_position_fits(131072, 599), "!legacy_fits(131072,599)");
    check(!legacy_layer_major_position_fits(-1, 1), "!legacy_fits(-1,1)");
    check(!legacy_layer_major_position_fits(0, -1), "!legacy_fits(0,-1)");
    check(!legacy_layer_major_position_fits(1, INT_MAX), "!legacy_fits(1,INT_MAX)");
    check(!legacy_layer_major_position_fits(INT64_MAX, INT64_MAX), "!legacy_fits(INT64_MAX,INT64_MAX)");

    // boundary cases through the whole gate (Tm = 512: tails are 0 or > 4 unless noted)
    expect_gate(131071 - 2048, 2048, GroupPrefillGate::Group);             // ends at 131071
    expect_gate(131072 - 2048, 2048, GroupPrefillGate::Group);             // ends at 131072
    expect_gate(131073 - 2048, 2048, GroupPrefillGate::Group);             // ends at 131073 (now Group)
    expect_gate(0, 131072, GroupPrefillGate::Group);
    expect_gate(0, 131072 + 512, GroupPrefillGate::Group);                 // 128K + 512 (now Group)
    expect_gate(131072, 2049, GroupPrefillGate::NotAdmitted);              // 2049 % 512 = 1 <= dec_t
    expect_gate(131072, 2053, GroupPrefillGate::Group);                    // tail 5, ends at 133125 <= 262144
    expect_gate(120000, 120000, GroupPrefillGate::Group);                  // 240000 <= 262144
    expect_gate(0, 262104, GroupPrefillGate::Group);                       // 256K prompt <= 262144
    expect_gate(0, 262144, GroupPrefillGate::Group);                       // exact 256K limit
    expect_gate(262143 - 2048, 2048, GroupPrefillGate::Group);             // ends at 262143
    expect_gate(262144 - 2048, 2048, GroupPrefillGate::Group);             // ends at 262144 exactly
    expect_gate(262145 - 2048, 2048, GroupPrefillGate::PastPositionLimit); // ends at 262145
    expect_gate(0, 262145, GroupPrefillGate::NotAdmitted);                 // 262145 % 512 = 1 <= dec_t
    expect_gate(0, 262144 + 5, GroupPrefillGate::PastPositionLimit);       // tail 5, ends at 262149
    expect_gate(0, 262144 + 512, GroupPrefillGate::PastPositionLimit);     // one prompt past 256K
    expect_gate(262144, 513, GroupPrefillGate::NotAdmitted);               // 513 % 512 = 1 <= dec_t
    expect_gate(262144, 517, GroupPrefillGate::PastPositionLimit);         // tail 5, starts at 256K
    expect_gate(200000, 100000, GroupPrefillGate::PastPositionLimit);      // ends at 300000 > 262144
    expect_gate(0, INT_MAX - 511, GroupPrefillGate::PastPositionLimit);    // int near max, tail 0
    expect_gate(1, INT_MAX - 511, GroupPrefillGate::PastPositionLimit);
    expect_gate(262144 - 1, INT_MAX - 511, GroupPrefillGate::PastPositionLimit);
    expect_gate(INT64_MAX, 1024, GroupPrefillGate::PastPositionLimit);
    expect_gate(-1, 1024, GroupPrefillGate::PastPositionLimit);            // prefill_impl refuses pos<0 before the gate

    // continuous sweep across the old 128K boundary: all Group after; before was ERR past 131072
    for (int end = 131072 - 600; end <= 131072 + 600; ++end) {
        const int n = 1024 + 7;                                            // tail 7 > kDecT, n > Tm
        const int64_t pos = int64_t(end) - n;
        expect_gate(pos, n, GroupPrefillGate::Group);
        check(dispatch_after(admitted(pos, n)) == Path::Group, "after: Group across 128K at end=" + std::to_string(end));
        const Path before = dispatch_before(admitted(pos, n));
        check(before == (end <= 131072 ? Path::Group : Path::Error), "before: ERR exactly past 131072, end=" + std::to_string(end));
    }

    // continuous sweep across the new 256K boundary: Group <= 262144, PastPositionLimit > 262144, never ERR
    for (int end = 262144 - 600; end <= 262144 + 600; ++end) {
        const int n = 1024 + 7;                                            // tail 7 > kDecT, n > Tm
        const int64_t pos = int64_t(end) - n;
        const GroupPrefillGate want = end <= 262144 ? GroupPrefillGate::Group : GroupPrefillGate::PastPositionLimit;
        expect_gate(pos, n, want);
        const Path after = dispatch_after(admitted(pos, n));
        check(after == (end <= 262144 ? Path::Group : Path::Chunk), "after: 256K boundary at end=" + std::to_string(end));
    }

    // (3) (131072, 262144] cases: before the change ERR (old 131072 model), after it Group (and legacy stays refused)
    const int64_t extended_256k[][2] = {
        {0, 262104}, {0, 262144}, {120000, 120000}, {131072, 2053},
        {131071, 1024}, {100000, 40000}, {150000, 599}, {220000, 599}, {261120, 1024}
    };
    for (const auto& c : extended_256k) {
        const GroupPrefillGateInputs g = admitted(c[0], int(c[1]));
        check(dispatch_before(g) == Path::Error, "before: (128K,256K] case is ERR pos=" + std::to_string(c[0]));
        check(dispatch_after(g) == Path::Group, "after: (128K,256K] case is Group pos=" + std::to_string(c[0]));
        check(!legacy_layer_major_position_fits(c[0], c[1]), "legacy keeps 128K limit pos=" + std::to_string(c[0]));
    }
    // > 262144 cases: before ERR, after chunk-major (PastPositionLimit)
    const int64_t past_256k[][2] = {
        {0, 262149}, {1, 262144}, {262144, 517}, {262143, 1024}, {200000, 100000}
    };
    for (const auto& c : past_256k) {
        const GroupPrefillGateInputs g = admitted(c[0], int(c[1]));
        check(group_prefill_gate(g) == GroupPrefillGate::PastPositionLimit, "past 256K is PastPositionLimit pos=" + std::to_string(c[0]));
        check(dispatch_before(g) == Path::Error, "before: >256K case is ERR pos=" + std::to_string(c[0]));
        check(dispatch_after(g) == Path::Chunk, "after: >256K case is chunk-major pos=" + std::to_string(c[0]));
    }
    // <= 131072 cases: invariant (Group before and after)
    const int64_t below[][2] = {{0, 131072}, {0, 120000}, {64000, 64000}, {130048, 1024}};
    for (const auto& c : below) {
        const GroupPrefillGateInputs g = admitted(c[0], int(c[1]));
        check(dispatch_before(g) == Path::Group && dispatch_after(g) == Path::Group,
              "below 128K both take the group path pos=" + std::to_string(c[0]));
    }

    // the other refusals stay as they were: tail 1..4, n <= Tm, an image, no ring (across 0, 128K, 200K, 256K)
    for (int64_t pos : {int64_t(0), int64_t(131072), int64_t(200000), int64_t(262144)}) {
        for (int t = 1; t <= 4; ++t) expect_gate(pos, 4096 + t, GroupPrefillGate::NotAdmitted);
        expect_gate(pos, 512, GroupPrefillGate::NotAdmitted);
        expect_gate(pos, 100, GroupPrefillGate::NotAdmitted);
        GroupPrefillGateInputs g = admitted(pos, 4096);
        g.prompt_images = true; check(group_prefill_gate(g) == GroupPrefillGate::NotAdmitted, "image prompt");
        g = admitted(pos, 4096); g.vision_sequence = true;
        check(group_prefill_gate(g) == GroupPrefillGate::NotAdmitted, "vision sequence");
        g = admitted(pos, 4096); g.ring_or_lend = false;
        check(group_prefill_gate(g) == GroupPrefillGate::NotAdmitted, "no ring");
        g = admitted(pos, 4096); g.requested = false;
        check(group_prefill_gate(g) == GroupPrefillGate::NotAdmitted, "not requested");
    }
}

void equivalence_table() {
    // (2) the full grid: wherever pos+n <= 262144, the gate matches old_admission; wherever pos+n > 262144, the old
    // expression's "yes" becomes PastPositionLimit (never Group); the old "no" stays NotAdmitted; wherever
    // pos+n <= 131072, dispatch_after equals dispatch_before.
    const int ns[] = {1, 4, 5, 63, 64, 65, 511, 512, 513, 516, 517, 1024, 2048, 2049, 2052, 2053, 4096, 4100, 4101,
                      131072, 131073, 200000, 262104, 262144, 262145, 300000};
    const int tms[] = {1, 32, 63, 64, 256, 512, 2048, 2049};
    const int bpfts[] = {0, 64, 512, 4096};
    const int64_t poss[] = {0, 1000, 129024, 131071, 131072, 131073, 200000, 262104, 262143, 262144, 262145, 300000};
    long rows = 0, group = 0, past = 0, not_admitted = 0;
    for (int req = 0; req < 2; ++req)
    for (int lg : {0, 4})
    for (int ring = 0; ring < 2; ++ring)
    for (int n : ns)
    for (int tm : tms)
    for (int bpf = 0; bpf < 2; ++bpf)
    for (int lru = 0; lru < 2; ++lru)
    for (int cpu : {0, 2})
    for (int bt : bpfts)
    for (int vis = 0; vis < 2; ++vis)
    for (int img = 0; img < 2; ++img)
    for (int64_t pos : poss) {
        GroupPrefillGateInputs g;
        g.requested = req; g.layer_group = lg; g.ring_or_lend = ring; g.n = n; g.Tm = tm; g.batch_prefetch_fits = bpf;
        g.lru_cache = lru; g.cpu_threads = cpu; g.bpf_t = bt; g.dec_t = 4; g.vision_sequence = vis; g.prompt_images = img;
        g.pos = pos;
        const bool old = old_admission(g);
        const bool fits = int64_t(pos) + int64_t(n) <= kLayerMajorPositionLimit;
        const bool fits_128k = int64_t(pos) + int64_t(n) <= kLegacyLayerMajorPositionLimit;
        const GroupPrefillGate got = group_prefill_gate(g);
        const GroupPrefillGate want = !old ? GroupPrefillGate::NotAdmitted
                                    : fits ? GroupPrefillGate::Group : GroupPrefillGate::PastPositionLimit;
        ++rows;
        if (got != want)
            throw std::runtime_error("table row " + std::to_string(rows) + " pos=" + std::to_string(pos) + " n=" +
                                     std::to_string(n) + " Tm=" + std::to_string(tm) + ": got " + name(got) +
                                     ", want " + name(want));
        if (got == GroupPrefillGate::Group && group_guard_refuses_256k(pos, n))
            throw std::runtime_error("the gate sent a prompt the group guard refuses, row " + std::to_string(rows));
        if (dispatch_after(g) == Path::Error)
            throw std::runtime_error("ERR after the change, row " + std::to_string(rows));
        if (fits_128k && dispatch_after(g) != dispatch_before(g))
            throw std::runtime_error("changed a prompt within 128K, row " + std::to_string(rows));
        (got == GroupPrefillGate::Group ? group : got == GroupPrefillGate::PastPositionLimit ? past : not_admitted)++;
    }
    check(rows > 1000000, "table size");
    check(group > 0 && past > 0 && not_admitted > 0, "table reaches all three outcomes");
    std::printf("table: %ld rows (Group %ld, PastPositionLimit %ld, NotAdmitted %ld), all equal to the pre-W46 "
                "expression where pos+n <= 262144 and invariant where pos+n <= 131072\n",
                rows, group, past, not_admitted);
}

}  // namespace

int main() {
    try {
        boundary();
        equivalence_table();
    } catch (const std::exception& e) {
        std::printf("FAIL after %ld checks: %s\n", g_checks, e.what());
        return 1;
    }
    std::printf("prefill_gate_test: %ld checks OK\n", g_checks);
    return 0;
}
