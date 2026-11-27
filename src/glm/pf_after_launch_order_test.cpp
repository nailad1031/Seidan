// W219-B1 host test (CPU only): the issue order of moe_block's step 6 (the prefetch P) and step 7 (the experts E) as a
// model of CUDA's ordering rules.  Each layer is a list of (stream, op, reads, writes, event) in the host order of
// engine.cu's moe_block; a wait binds to the latest record of its event issued before it (cudaStreamWaitEvent), stream
// order chains a stream's ops, and a host synchronize (router_wait's cudaEventSynchronize, the prediction's
// cudaEventSynchronize(pr_done)) orders everything issued after it behind what it waited for.  For P->E (today) and
// E->P (pf_after_launch=1) the test builds happens-before over 3..6 consecutive layers of random placements and checks
// that every conflicting pair (same slot or buffer, at least one write) has the same relation in both: a before b,
// b before a, or concurrent.  A negative control moves E above step 5's s wait (the used prefetch copies) and must be
// caught.  Slots: a prefetched slot the next layer does not use is demoted at that layer's step 5 and may be the
// destination of a later layer's miss copy (the LRU tail), ordered only by step 5's xs wait on the last prefetch copy.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

enum Stream { S, XS, CS, PS, HOST, kStreams };
enum Kind { Work, Record, Wait, Sync };    // Sync: the host blocks until event `ev` (its latest record) completes

struct Op {
    std::string name;                      // unique: "L<il>:<what>"
    int stream = S;
    Kind kind = Work;
    std::string ev;                        // Record / Wait / Sync
    std::set<std::string> reads, writes;
};

struct Layer {                             // one decode MoE layer's placement (what moe_block decided on the host)
    int il = 0;
    std::vector<int> hits;                 // slots read
    std::vector<int> misses;               // slots written on xs then read
    std::vector<int> used_pf;              // prefetched slots (by the previous layer) read: s waits their pf_cev
    std::vector<int> pf_next;              // slots this layer's P writes for the next layer on cs
    int hf = 0;                            // hit_first 0 / 1 / 2
    bool graph = true;
    int prev_pf_issued = 0;                // pf_issued from the previous layer (xs waits its last pf_cev)
};

std::string slot(int s) { return "slot" + std::to_string(s); }

// moe_block's issue order for one layer; pf_late = pf_after_launch.  bad = the negative control.
void emit(const Layer& L, bool pf_late, bool bad, std::vector<Op>& ops) {
    const std::string p = "L" + std::to_string(L.il) + ":";
    auto add = [&](Op o) { o.name = p + o.name; ops.push_back(o); };
    // step 1: the next layer's router prediction on ps (after pr_go on s)
    add({"rec_pr_go", S, Record, "pr_go", {}, {}});
    add({"wait_pr_go", PS, Wait, "pr_go", {}, {}});
    add({"pred_gemv", PS, Work, "", {"xn"}, {"pred"}});
    add({"rec_pr_done", PS, Record, "pr_done", {}, {}});
    // step 2: router_wait - s up to here (the prefix graph: router, xn) has completed on the host
    add({"router", S, Work, "", {"x"}, {"xn", "ids"}});
    add({"rec_router_done", S, Record, "router_done", {}, {}});
    add({"sync_router", HOST, Sync, "router_done", {}, {}});
    // step 4: the demand copies on xs
    const int misses = (int) L.misses.size();
    std::vector<Op> step5, P, E;
    for (int k = 0; k < misses; ++k) {
        if (L.hf == 2 && k == misses - 1) add({"rec_x_ev_a", XS, Record, "x_ev_a", {}, {}});
        add({"miss" + std::to_string(k), XS, Work, "", {}, {slot(L.misses[(size_t) k])}});
    }
    if (misses) add({"rec_x_ev_copied", XS, Record, "x_ev", {}, {}});
    if (L.hf == 2 && misses == 0) add({"rec_x_ev_a0", XS, Record, "x_ev_a", {}, {}});
    // step 5: s waits the used prefetch copies, xs waits the previous layer's last prefetch copy
    if (!L.used_pf.empty()) step5.push_back({"wait_pf_used", S, Wait, "pf_cev_used", {}, {}});
    if (L.prev_pf_issued > 0) step5.push_back({"wait_pf_last", XS, Wait, "pf_cev_last", {}, {}});
    // step 6: P
    {                                                      // nl >= 0: P runs even when it issues no copy
        P.push_back({"rec_pf_go", XS, Record, "pf_go", {}, {}});
        P.push_back({"wait_pf_go", CS, Wait, "pf_go", {}, {}});
        P.push_back({"sync_pr_done", HOST, Sync, "pr_done", {}, {}});
        for (size_t k = 0; k < L.pf_next.size(); ++k) {
            P.push_back({"pf_copy" + std::to_string(k), CS, Work, "", {}, {slot(L.pf_next[k])}});
            // one event per (layer, k): the next layer's waits name it
            P.push_back({"rec_pf_cev" + std::to_string(k), CS, Record, "pf_cev_L" + std::to_string(L.il) + "_" + std::to_string(k), {}, {}});
        }
    }
    // step 7: E
    if (L.graph && misses == 0) E.push_back({"rec_x_ev_graph", XS, Record, "x_ev", {}, {}});
    E.push_back({"shared_expert", S, Work, "", {"xn"}, {"shared"}});
    std::set<std::string> h, a, all;
    for (int sl : L.hits) h.insert(slot(sl));
    for (int sl : L.used_pf) h.insert(slot(sl));
    for (int sl : L.misses) all.insert(slot(sl));
    const bool wait_x = misses > 0 || L.graph;
    if (L.hf == 0) {
        std::set<std::string> r = h;
        r.insert(all.begin(), all.end());
        if (wait_x) E.push_back({"wait_x_ev", S, Wait, "x_ev", {}, {}});
        E.push_back({"grouped", S, Work, "", r, {"parts"}});
    } else {
        E.push_back({"grouped_H", S, Work, "", h, {"parts"}});
        std::set<std::string> A, B;
        for (int k = 0; k < misses; ++k)
            (L.hf == 2 && k == misses - 1 ? B : A).insert(slot(L.misses[(size_t) k]));
        if (wait_x) E.push_back({"wait_x_ev_A", S, Wait, L.hf == 2 ? "x_ev_a" : "x_ev", {}, {}});
        E.push_back({"grouped_A", S, Work, "", A, {"parts"}});
        if (L.hf == 2) {
            if (wait_x) E.push_back({"wait_x_ev_B", S, Wait, "x_ev", {}, {}});
            E.push_back({"grouped_B", S, Work, "", B, {"parts"}});
        }
    }
    // step 8 (V100 wait, return rows) is host only; the finish graph on s
    std::vector<Op> tail{{"finish", S, Work, "", {"parts", "shared"}, {"x"}}};
    auto put = [&](std::vector<Op>& v) { for (Op& o : v) add(o); };
    if (bad) { put(E); put(step5); put(P); }               // negative control: E above step 5's s wait
    else {
        put(step5);
        if (pf_late) { put(E); put(P); } else { put(P); put(E); }
    }
    put(tail);
}

// happens-before over the ops in host order
struct Hb {
    std::vector<Op> ops;
    std::vector<std::vector<bool>> before;    // before[a][b]: a happens before b
    std::map<std::string, size_t> at;

    explicit Hb(std::vector<Op> v) : ops(std::move(v)) {
        const size_t n = ops.size();
        before.assign(n, std::vector<bool>(n, false));
        std::vector<long> last_on(kStreams, -1);
        std::map<std::string, long> last_rec;
        std::vector<long> host_floor;                       // ops the host has observed complete (by sync)
        for (size_t i = 0; i < n; ++i) {
            Op& o = ops[i];
            at[o.name] = i;
            std::vector<size_t> pred;
            if (!host_floor.empty()) pred.push_back((size_t) host_floor.back());   // issued after a host sync (the
                                                                                    // latest one follows every earlier)
            if (o.stream != HOST && last_on[(size_t) o.stream] >= 0) pred.push_back((size_t) last_on[(size_t) o.stream]);
            if (o.kind == Wait || o.kind == Sync) {
                auto it = last_rec.find(o.ev);
                if (it != last_rec.end()) pred.push_back((size_t) it->second);
            }
            for (size_t q : pred) {
                before[q][i] = true;
                for (size_t r = 0; r < i; ++r) if (before[r][q]) before[r][i] = true;
            }
            if (o.kind == Record) last_rec[o.ev] = (long) i;
            if (o.stream != HOST) last_on[(size_t) o.stream] = (long) i;
            if (o.kind == Sync) host_floor.push_back((long) i);
        }
    }
    int rel(const std::string& a, const std::string& b) const {
        const size_t i = at.at(a), j = at.at(b);
        return before[i][j] ? 1 : before[j][i] ? -1 : 0;
    }
};

// conflicting pairs of work ops: same resource, at least one write
std::vector<std::pair<std::string, std::string>> conflicts(const std::vector<Op>& ops) {
    std::vector<std::pair<std::string, std::string>> r;
    for (size_t i = 0; i < ops.size(); ++i)
        for (size_t j = i + 1; j < ops.size(); ++j) {
            const Op &a = ops[i], &b = ops[j];
            if (a.kind != Work || b.kind != Work) continue;
            bool c = false;
            for (const auto& w : a.writes) c = c || b.reads.count(w) || b.writes.count(w);
            for (const auto& w : b.writes) c = c || a.reads.count(w);
            if (c) r.push_back({std::min(a.name, b.name), std::max(a.name, b.name)});
        }
    return r;
}

// random consecutive layers with consistent slots: a layer's used prefetch slots are the previous layer's pf_next;
// an unused prefetched slot is demoted and may be the next miss copy's destination (the LRU tail)
std::vector<Layer> scenario(std::mt19937& rng, int n_layers) {
    std::vector<Layer> v;
    int next_slot = 0;
    std::vector<int> prev_pf, avail;                            // avail: demoted at an earlier layer's step 5
    for (int il = 0; il < n_layers; ++il) {
        Layer L;
        L.il = il;
        L.hf = (int) (rng() % 3);
        L.graph = rng() % 4 != 0;
        L.prev_pf_issued = (int) prev_pf.size();
        std::vector<int> demoted;
        for (int sl : prev_pf) (rng() % 2 ? L.used_pf : demoted).push_back(sl);
        const int nh = (int) (rng() % 5), nm = (int) (rng() % 4);
        for (int k = 0; k < nh; ++k) L.hits.push_back(next_slot++);
        for (int k = 0; k < nm; ++k) {
            if (!avail.empty() && rng() % 2) { L.misses.push_back(avail.back()); avail.pop_back(); }
            else L.misses.push_back(next_slot++);
        }
        const int npf = (int) (rng() % 2);                      // --prefetch-budget 1 (R5)
        L.pf_next.clear();
        for (int k = 0; k < npf; ++k) L.pf_next.push_back(next_slot++);
        prev_pf = L.pf_next;
        avail.insert(avail.end(), demoted.begin(), demoted.end());
        v.push_back(L);
    }
    return v;
}

std::vector<Op> build(const std::vector<Layer>& layers, bool pf_late, int bad_layer) {
    std::vector<Op> ops;
    for (size_t i = 0; i < layers.size(); ++i) {
        std::vector<Op> one;
        emit(layers[i], pf_late, (int) i == bad_layer, one);
        // the waits on the previous layer's prefetch events name that layer's events
        for (Op& o : one) {
            if (o.ev == "pf_cev_used" || o.ev == "pf_cev_last")
                o.ev = i ? "pf_cev_L" + std::to_string(layers[i - 1].il) + "_0" : "none";
        }
        ops.insert(ops.end(), one.begin(), one.end());
    }
    return ops;
}

}  // namespace

int main(int argc, char** argv) {
    const int trials = argc > 1 ? std::atoi(argv[1]) : 20000;
    std::mt19937 rng(20261125u);
    long pairs = 0, ordered = 0, concurrent = 0;
    int fail = 0, caught = 0, bad_trials = 0;
    for (int t = 0; t < trials; ++t) {
        const auto layers = scenario(rng, 3 + (int) (rng() % 4));
        const Hb a(build(layers, false, -1)), b(build(layers, true, -1));
        for (const auto& [x, y] : conflicts(a.ops)) {
            ++pairs;
            const int ra = a.rel(x, y), rb = b.rel(x, y);
            (ra ? ordered : concurrent) += 1;
            if (ra != rb && fail++ < 10) std::printf("FAIL trial %d: %s vs %s: P->E %d, E->P %d\n", t, x.c_str(), y.c_str(), ra, rb);
        }
        if (conflicts(a.ops).size() != conflicts(b.ops).size()) { if (fail++ < 10) std::printf("FAIL trial %d: pair sets\n", t); }
        // negative control: a layer that reads a slot the previous layer prefetched
        for (size_t i = 1; i < layers.size(); ++i) {
            if (layers[i].used_pf.empty()) continue;
            ++bad_trials;
            const Hb c(build(layers, false, (int) i));
            bool diff = false;
            for (const auto& [x, y] : conflicts(a.ops)) diff = diff || a.rel(x, y) != c.rel(x, y);
            caught += diff;
            break;
        }
    }
    std::printf("trials=%d conflicting pairs=%ld (ordered %ld, concurrent %ld) mismatches=%d\n", trials, pairs, ordered,
                concurrent, fail);
    std::printf("negative control (E above step 5's s wait on the used prefetch copy): %d of %d caught\n",
                caught, bad_trials);
    const bool ok = fail == 0 && bad_trials > 0 && caught == bad_trials;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
