// GLMNEXT-26 W247 build 6b C3 host test (W244 S5): bridge_graph::pair_eligible's bounds and the
// STRATA_GLM_BRIDGE_GRAPH parse (mtp_async::parse_01).  No CUDA.
//   cl /nologo /EHsc /std:c++17 /W4 bridge_graph_plan_test.cpp && bridge_graph_plan_test.exe
#include "bridge_graph_plan.hpp"
#include "mtp_async_plan.hpp"

#include <cstdio>

namespace bg = strata::glm::bridge_graph;
namespace ma = strata::glm::mtp_async;
static int failures = 0, checks = 0;
// GLM-5.3-Flash: 45 trunk layers, L0..L2 dense, L3..L44 MoE; decode graphs for T = 1..3
constexpr int kLayers = 45, kDecT = 3;
constexpr bool moe(int il) { return il >= 3 && il < kLayers; }
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::printf("FAIL %s\n", what); ++failures; }
}

int main() {
    static_assert(bg::pair_eligible(true, 3, kLayers, true, true, 1, kDecT, false), "L3->L4 T=1");
    static_assert(!bg::pair_eligible(false, 3, kLayers, true, true, 1, kDecT, false), "OFF");

    for (int T = 0; T <= 5; ++T) {
        int n = 0, first = -1, last = -1;
        for (int il = -1; il <= kLayers; ++il) {
            const bool e = bg::pair_eligible(true, il, kLayers, moe(il), moe(il + 1), T, kDecT, false);
            if (e) { ++n; if (first < 0) first = il; last = il; }
            check(!bg::pair_eligible(false, il, kLayers, moe(il), moe(il + 1), T, kDecT, false), "OFF: never");
            check(!bg::pair_eligible(true, il, kLayers, moe(il), moe(il + 1), T, kDecT, true), "sweep: never");
        }
        char msg[96];
        const bool in_range = T >= 1 && T <= kDecT;
        std::snprintf(msg, sizeof msg, "T=%d: %d transitions (%d..%d)", T, n, first, last);
        check(in_range ? n == 41 && first == 3 && last == 43 : n == 0, msg);
        std::printf("%s %s\n", in_range ? (n == 41 ? "ok  " : "FAIL") : (n == 0 ? "ok  " : "FAIL"), msg);
    }
    // the edges one by one (T = 1)
    check(!bg::pair_eligible(true, 2, kLayers, false, true, 1, kDecT, false), "L2->L3 (dense -> MoE)");
    check(!bg::pair_eligible(true, 44, kLayers, true, false, 1, kDecT, false), "L44 -> head (next not MoE)");
    check(!bg::pair_eligible(true, 44, kLayers, true, true, 1, kDecT, false), "L44: il + 1 == n_layers");
    check(!bg::pair_eligible(true, -1, kLayers, true, true, 1, kDecT, false), "il = -1");
    check(!bg::pair_eligible(true, 10, kLayers, true, false, 1, kDecT, false), "next dense");
    check(!bg::pair_eligible(true, 10, kLayers, false, true, 1, kDecT, false), "cur dense");
    check(bg::pair_eligible(true, 43, kLayers, true, true, 3, kDecT, false), "L43->L44 T=3");
    check(!bg::pair_eligible(true, 43, kLayers, true, true, 4, kDecT, false), "T=4 (kDecT 3)");
    check(!bg::pair_eligible(true, 43, kLayers, true, true, 0, kDecT, false), "T=0");
    check(!bg::pair_eligible(true, 0, 1, true, true, 1, kDecT, false), "one layer");

    // STRATA_GLM_BRIDGE_GRAPH: "0" / "1" only (an empty value is "unset" at the call sites, parse_01 refuses it)
    check(ma::parse_01("0") == 0, "\"0\"");
    check(ma::parse_01("1") == 1, "\"1\"");
    const char* bad[] = {"", "2", "-1", "true", "yes", "01", "10", " 1", "1 ", "on"};
    for (const char* b : bad) {
        char msg[64];
        std::snprintf(msg, sizeof msg, "rejects \"%s\"", b);
        check(ma::parse_01(b) < 0, msg);
    }
    check(ma::parse_01(nullptr) < 0, "rejects null");

    std::printf("%s (%d checks, %d failures)\n", failures ? "FAILED" : "OK", checks, failures);
    return failures ? 1 : 0;
}
