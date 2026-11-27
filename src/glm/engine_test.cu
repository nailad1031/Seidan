// src/glm/engine_test.cu - the whole decode path against the CPU oracle's tokens and logits.
//
//   strata-glm-engine-test <pack dir> <oracle dump dir> [expert slots]
//
// Feeds the oracle's prompt one token at a time, then (teacher forcing) the oracle's own next tokens, and after
// every position that the oracle scored compares: the argmax token, and the logits of the oracle's top 8.
// The oracle's tokens.tsv: "prompt\t<ids>" then "<step>\t<chosen>\t<id:logit> x 8".
#include "strata/glm/engine.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace strata::glm;
using namespace strata::glm::test;

/// STRATA_GLM_MTP_DEPTH2=<min p2 percent>: the MTP tests with depth-2 drafting (three-token verifies)
static void depth2_from_env(EngineOptions& opt) {
    if (const char* d2 = std::getenv("STRATA_GLM_MTP_DEPTH2")) {
        opt.mtp_depth2 = true;
        opt.mtp_min_p2 = (float) std::atoi(d2) / 100.0f;
    }
}

int graph_reset_error(const Model& model, EngineOptions opt, const std::vector<int32_t>& prompt) {
    if (prompt.size() < 16) { std::fprintf(stderr, "reset-error test requires 16 prompt tokens\n"); return 2; }
    opt.context = 256; opt.max_batch = 16; opt.mtp = false; opt.expert_slots = 16;
    for (int config = 0; config < 4; ++config) {
        opt.graphs = (config & 1) != 0; opt.router_doorbell = (config & 2) != 0;
        Engine eng;
        std::string err;
        std::vector<float> warm, after;
        StepStats st;
        if (!eng.open(model, opt, err) || !eng.step(prompt[0], warm, &st, err)) {
            std::fprintf(stderr, "reset-error warm: %s\n", err.c_str()); return 2;
        }
        // Failure after a MoE layer's attention hc_post has swapped R/Rn. reset must preserve the current
        // orientation and update previously captured residual bindings before their next replay.
        if (eng.forward(prompt.data(), 16, after, &st, err) ||
            err.find("expert_slots is smaller than one prompt chunk's experts") == std::string::npos) {
            std::fprintf(stderr, "reset-error: expected disk-pool capacity error, got %s\n", err.c_str()); return 1;
        }
        eng.reset();
        err.clear();
        if (!eng.step(prompt[0], after, &st, err)) { std::fprintf(stderr, "reset-error: %s\n", err.c_str()); return 2; }
        if (after.size() != warm.size() || std::memcmp(after.data(), warm.data(), warm.size() * sizeof(float))) {
            std::fprintf(stderr, "reset-error: full-logit DIFF config %d\n", config); return 1;
        }
        std::printf("reset-error config %d: full logits identical after mid-layer failure + reset; %d recaptures, %d updates\n",
                    config, st.graph_captures, st.graph_updates);
    }
    std::printf("graph reset-error: PASS (R/Rn exec updates and doorbell resynchronization)\n");
    return 0;
}

// Sequential engines: compare every bit of the full logits, emitted tokens, positions and MTP decisions. The
// workload crosses DSA pool boundaries, uses T=2 without a snapshot after verifies, and reuses captures after reset.
// Task O-3 / O-7: T=2 (MTP verify) graphs exist; a 128-token pass then fails inside a MoE layer (192 slots are fewer
// than its experts), after attention swapped R/Rn.  The failed engine must refuse passes until reset(); after reset the
// rebuilt graphs (fresh execs) replay the same request - MTP rejects roll back through update_kda on the rebuilt
// exec's nodes - with full logits and tokens identical to the first run, and to graphs off.
int graph_reset_error_mtp(const Model& model, EngineOptions opt, const std::vector<int32_t>& prompt) {
    opt.context = 512; opt.max_batch = 128; opt.mtp = true; opt.mtp_min_p = 0.7f; opt.expert_slots = 192;
    depth2_from_env(opt);
    std::vector<int32_t> big(128);                        // 128 distinct-ish tokens: well over 192 experts per layer
    for (int i = 0; i < 128; ++i) big[i] = (prompt[i % prompt.size()] + 7919 * i) % 150000;
    struct Run { std::vector<float> logits; std::vector<int32_t> tokens; int drafted = 0, accepted = 0, skipped = 0; };
    std::vector<Run> reference;
    for (int config = 0; config < 3; ++config) {          // graphs / doorbell 00, 10, 11 (Codex W: the default)
        opt.graphs = config != 0;
        opt.router_doorbell = config == 2;
        Engine eng;
        std::string err;
        if (!eng.open(model, opt, err)) { std::fprintf(stderr, "reset-error-mtp open: %s\n", err.c_str()); return 2; }
        StepStats st;
        int captures = 0, updates = 0;
        auto request = [&](Run& r) {
            std::vector<float> logits;
            std::vector<int32_t> em;
            if (!eng.prefill(prompt.data(), (int) prompt.size(), logits, &st, err)) return false;
            r.logits.insert(r.logits.end(), logits.begin(), logits.end());
            int32_t tok = (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
            for (int round = 0; round < 40; ++round) {
                em.clear();
                if (!eng.step_mtp(tok, em, &st, err, &logits)) return false;
                captures += st.graph_captures; updates += st.graph_updates;
                r.logits.insert(r.logits.end(), logits.begin(), logits.end());
                r.tokens.insert(r.tokens.end(), em.begin(), em.end());
                tok = em.back();
            }
            r.drafted = st.drafted; r.accepted = st.accepted; r.skipped = st.skipped;
            return true;
        };
        Run first, second;
        eng.reset();
        if (!request(first)) { std::fprintf(stderr, "reset-error-mtp first: %s\n", err.c_str()); return 2; }
        std::vector<float> scratch;
        if (eng.forward(big.data(), 128, scratch, &st, err) ||
            err.find("expert_slots is smaller than one prompt chunk's experts") == std::string::npos) {
            std::fprintf(stderr, "reset-error-mtp: expected the slot capacity error, got '%s'\n", err.c_str()); return 1;
        }
        err.clear();
        int32_t one = prompt[0];
        std::vector<int32_t> em;
        if (eng.step(one, scratch, &st, err) || err.find("reset() first") == std::string::npos ||
            eng.step_mtp(one, em, &st, err, &scratch) || err.find("reset() first") == std::string::npos) {
            std::fprintf(stderr, "reset-error-mtp: a pass before reset() was not refused ('%s')\n", err.c_str());
            return 1;
        }
        err.clear();
        eng.reset();
        captures = updates = 0;
        if (!request(second)) { std::fprintf(stderr, "reset-error-mtp second: %s\n", err.c_str()); return 2; }
        if (second.tokens != first.tokens || second.drafted != first.drafted || second.accepted != first.accepted ||
            second.logits.size() != first.logits.size() ||
            std::memcmp(second.logits.data(), first.logits.data(), first.logits.size() * sizeof(float))) {
            std::fprintf(stderr, "reset-error-mtp: DIFF after failure + reset, config %d\n", config); return 1;
        }
        if (config == 0) reference.push_back(first);
        else if (first.tokens != reference[0].tokens ||
                 std::memcmp(first.logits.data(), reference[0].logits.data(), first.logits.size() * sizeof(float))) {
            std::fprintf(stderr, "reset-error-mtp: graphs on != off\n"); return 1;
        }
        std::printf("reset-error-mtp config %d (graphs %d, doorbell %d): refused before reset; replay identical (%zu "
                    "tokens, verified %d accepted %d rejected %d skipped %d); after reset %d captures, %d updates\n",
                    config, (int) opt.graphs, (int) opt.router_doorbell, first.tokens.size(), first.drafted, first.accepted,
                    first.drafted - first.accepted, first.skipped, captures, updates);
        if (first.drafted == first.accepted) std::printf("  (no MTP reject in this run: rollback not exercised)\n");
    }
    std::printf("graph reset-error-mtp: PASS (graphs / doorbell 00 10 11; T=2 graphs rebuilt after a failed pass; "
                "refused until reset)\n");
    return 0;
}

int graph_parity(const Model& model, EngineOptions opt, const std::vector<int32_t>& prompt) {
    struct Observation { int64_t pos; std::vector<int32_t> tokens; std::vector<float> logits; int drafted, accepted, skipped; };
    std::vector<Observation> oracle;
    opt.context = 256; opt.max_batch = 16; opt.mtp = true; opt.mtp_min_p = 0.7f;
    depth2_from_env(opt);
    for (int config = 0; config < 4; ++config) {
        opt.graphs = (config & 1) != 0; opt.router_doorbell = (config & 2) != 0;
        Engine eng;
        std::string err;
        if (!eng.open(model, opt, err)) { std::fprintf(stderr, "graph parity open: %s\n", err.c_str()); return 2; }
        size_t index = 0;
        int updates = 0, captures = 0;
        StepStats st;
        std::vector<float> logits;
        std::vector<int32_t> em;
        auto check = [&] {
            Observation o{eng.position(), em, logits, st.drafted, st.accepted, st.skipped};
            updates += st.graph_updates; captures += st.graph_captures;
            if (config == 0) oracle.push_back(o);
            else {
                const auto& a = oracle.at(index);
                if (o.pos != a.pos || o.tokens != a.tokens || o.drafted != a.drafted || o.accepted != a.accepted ||
                    o.skipped != a.skipped || o.logits.size() != a.logits.size() ||
                    std::memcmp(o.logits.data(), a.logits.data(), o.logits.size() * sizeof(float))) {
                    std::fprintf(stderr, "graph parity DIFF config %d observation %zu pos %lld\n", config, index,
                                 (long long) o.pos);
                    return false;
                }
            }
            ++index;
            return true;
        };
        for (int request = 0; request < 2; ++request) {
            eng.reset();
            em.clear();
            if (!eng.prefill(prompt.data(), (int) prompt.size(), logits, &st, err) || !check()) return 1;
            int32_t tok = (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
            for (int round = 0; round < 48; ++round) {
                if (!eng.step_mtp(tok, em, &st, err, &logits)) {
                    std::fprintf(stderr, "graph parity request %d round %d: %s\n", request, round, err.c_str()); return 2;
                }
                if (!check()) return 1;
                tok = em.back();
                if (round == 12 || round == 30) {
                    // The caller supplies a short new prompt suffix: T=2 graphs must disable side-state writes.
                    const int32_t suffix[2] = {tok, 198};
                    em.clear();
                    if (!eng.forward(suffix, 2, logits, &st, err) || !check()) return 1;
                    tok = (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
                }
            }
            std::printf("graph parity config %d request %d: verified %d accepted %d rejected %d skipped %d; depth 2: %d "
                        "three-token verifies, %d kept all three\n", config, request, st.drafted, st.accepted,
                        st.drafted - st.accepted, st.skipped, st.drafted2, st.accepted2);
        }
        std::printf("graph parity config %d: %zu full-logit observations identical, %d captures, %d updates\n", config,
                    index, captures, updates);
    }
    std::printf("graph parity: PASS (graphs / doorbell 00, 10, 01, 11; reset + second request)\n");
    return 0;
}

int main(int argc, char** argv) {
    no_error_dialogs();
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) { std::fprintf(stderr, "usage: %s <pack dir> <oracle dump dir> [expert slots]\n", argv[0]); return 2; }
    Model model;
    std::string err;
    if (!model.open(argv[1], err)) { std::fprintf(stderr, "model: %s\n", err.c_str()); return 2; }

    // the oracle's prompt and per-step top 8
    std::vector<int32_t> prompt;
    std::vector<int32_t> chosen;
    std::vector<std::vector<std::pair<int32_t, float>>> top;
    {
        std::ifstream f(std::string(argv[2]) + "/tokens.tsv");
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            std::string a;
            std::getline(ss, a, '\t');
            if (a == "prompt") {
                std::string t;
                while (std::getline(ss, t, '\t')) prompt.push_back(std::stoi(t));
                continue;
            }
            std::string c, rest;
            std::getline(ss, c, '\t');
            std::getline(ss, rest, '\t');
            chosen.push_back(std::stoi(c));
            std::vector<std::pair<int32_t, float>> v;
            std::stringstream rs(rest);
            std::string kv;
            while (rs >> kv) {
                const size_t colon = kv.find(':');
                v.push_back({std::stoi(kv.substr(0, colon)), std::stof(kv.substr(colon + 1))});
            }
            top.push_back(v);
        }
    }
    std::printf("prompt %zu tokens, oracle steps %zu\n", prompt.size(), chosen.size());

    EngineOptions opt;
    opt.context = 256;
    // Test-only selection, independent of production defaults and decode kernels.
    if (const char* c=std::getenv("S7B_TEST_CONTRACT")) {
        opt.prefill_expert_mmq=true;opt.prefill_expert_mmq_contract=std::atoi(c);
    }
    // S5 GPU-only regression jobs can exercise the existing real Engine graph,
    // rollback and failure/reset workloads with an admitted small raw ring.
    if (const char* raw = std::getenv("STRATA_GLM_TEST_RAW_CAPACITY")) opt.dsa_raw_capacity = std::stoll(raw);
    if (argc > 3) opt.expert_slots = std::atoi(argv[3]);
    if (argc > 4) opt.max_batch = std::atoi(argv[4]);   // > 1: the prompt as batched passes of this many tokens
    if (argc > 5 && std::strcmp(argv[5], "--graph-parity") == 0) return graph_parity(model, opt, prompt);
    if (argc > 5 && std::strcmp(argv[5], "--graph-reset-error") == 0) return graph_reset_error(model, opt, prompt);
    if (argc > 5 && std::strcmp(argv[5], "--graph-reset-error-mtp") == 0) return graph_reset_error_mtp(model, opt, prompt);
    if (argc > 5) opt.graphs = std::atoi(argv[5]) != 0;
    if (argc > 6) opt.router_doorbell = std::atoi(argv[6]) != 0;
    std::ofstream dump;
    if (const char* path = std::getenv("STRATA_GLM_TEST_LOGITS")) dump.open(path, std::ios::binary);
    Engine eng;
    if (!eng.open(model, opt, err)) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 2; }
    std::printf("engine open\n");

    std::vector<float> logits;
    StepStats st;
    int match = 0;
    double worst_logit = 0;
    std::vector<int32_t> feed = prompt;
    for (size_t s = 0; s + 1 < chosen.size(); ++s) feed.push_back(chosen[s]);   // teacher forcing
    size_t start = 0;
    if (opt.max_batch > 1) {                   // the prompt as one or more batched passes (prefill)
        if (!eng.prefill(prompt.data(), (int) prompt.size(), logits, &st, err)) {
            std::fprintf(stderr, "prefill: %s\n", err.c_str());
            return 2;
        }
        std::printf("  prefill: %zu tokens in chunks of %d, %.0f ms, %d expert loads\n", prompt.size(), opt.max_batch, st.ms,
                    st.expert_loads);
        start = prompt.size() - 1;             // the loop below scores position prompt.size() - 1 without stepping it
    }
    for (size_t i = start; i < feed.size(); ++i) {
        if (!(opt.max_batch > 1 && i == start) && !eng.step(feed[i], logits, &st, err)) {
            std::fprintf(stderr, "step %zu: %s\n", i, err.c_str());
            return 2;
        }
        if (i + 1 < prompt.size()) {
            std::printf("  pos %3zu: %.0f ms, %d expert loads\n", i, st.ms, st.expert_loads);
            continue;
        }
        const size_t s = i + 1 - prompt.size();                            // the oracle step this position scores
        if (dump.is_open()) dump.write((const char*) logits.data(), (std::streamsize) logits.size() * sizeof(float));
        const int32_t mine = (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
        match += mine == chosen[s];
        double dl = 0;
        for (auto& [id, lg] : top[s]) dl = std::max(dl, (double) std::fabs(logits[(size_t) id] - lg));
        worst_logit = std::max(worst_logit, dl);
        std::printf("  pos %3zu (oracle step %zu): argmax %d, oracle %d %s | max |dlogit| over the oracle's top 8 = %.3f"
                    " | %.0f ms, %d expert loads\n",
                    i, s, mine, chosen[s], mine == chosen[s] ? "OK" : "DIFF", dl, st.ms, st.expert_loads);
        std::printf("      top-5 mine:");
        std::vector<int> ids(logits.size());
        for (size_t k = 0; k < ids.size(); ++k) ids[k] = (int) k;
        std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        for (int k = 0; k < 5; ++k) std::printf(" %d:%.2f", ids[k], logits[(size_t) ids[k]]);
        std::printf("\n      top-5 oracle:");
        for (int k = 0; k < 5; ++k) std::printf(" %d:%.2f", top[s][k].first, top[s][k].second);
        std::printf("\n");
    }
    const bool ok = match == (int) chosen.size();
    std::printf("argmax identical at %d/%zu scored positions, worst |dlogit| %.3f\n%s\n", match, chosen.size(), worst_logit,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
