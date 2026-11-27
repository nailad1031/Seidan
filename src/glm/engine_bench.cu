// src/glm/engine_bench.cu - decode speed of the arena + VRAM-cache + DMA path, with a correctness check.
//
//   strata-glm-engine-bench <pack dir> <oracle dump dir> <vram cache GiB> <profile.bin> <generated tokens>
//
// Creates the 5090's context before anything is pinned (design/findings_2gpu_pinned.md), loads every trunk expert
// into the pinned arena (~102 GiB of RAM), fills the VRAM cache from the profile, runs the oracle's prompt one token
// at a time, then generates greedily.  Prints per-token time, cache hits / DMA copies, tokens per second over the
// generated tokens, and whether the first generated tokens equal the oracle's.
#include "strata/glm/arena.hpp"
#include "strata/glm/engine.hpp"
#include "strata/glm/v100_tier.hpp"
#include "test_util.hpp"

#include <cuda_profiler_api.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>

using namespace strata::glm;
using namespace strata::glm::test;

namespace {

/// Device-wide VRAM in use (every process), GiB; the current device is kept.
double vram_used_gib(int device) {
    int cur = 0;
    cudaGetDevice(&cur);
    size_t fr = 0, tot = 0;
    if (cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&fr, &tot) != cudaSuccess) { cudaGetLastError(); fr = tot = 0; }
    cudaSetDevice(cur);
    return (tot - fr) / 1073741824.0;
}

/// This process's peak working set and peak committed memory, GiB.
void ram_peak_gib(double& working_set, double& commit) {
    working_set = commit = 0;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        working_set = pmc.PeakWorkingSetSize / 1073741824.0;
        commit = pmc.PeakPagefileUsage / 1073741824.0;
    }
#endif
}

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[(size_t) std::min<double>(v.size() - 1, std::ceil(q * v.size()) - 1)];
}

}  // namespace

int main(int argc, char** argv) {
    no_error_dialogs();
    // kernels load at startup, not inside the first prompt (lazy loading put ~0.15 s into the first TTFT - Task P #3);
    // an explicit CUDA_MODULE_LOADING wins
    if (!std::getenv("CUDA_MODULE_LOADING")) _putenv_s("CUDA_MODULE_LOADING", "EAGER");
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s <pack> <oracle dir> <vram cache GiB> <profile> <generated tokens> "
                             "[configs threads:pcie_share[:s],...] [V100 experts] [prefetch] [max_batch] [mtp] [min_p] "
                             "[graphs 0/1] [router_doorbell 0/1]\n",
                     argv[0]);
        return 2;
    }
    const double cache_gib = std::atof(argv[3]);
    const int n_gen = std::atoi(argv[5]);
    int v100_experts = argc > 7 ? std::atoi(argv[7]) : 0;           // -1: as many as fit on the V100
    const int prefetch_default = argc > 8 ? std::atoi(argv[8]) : 0;          // next-layer experts to prefetch (0 = off)
    const int max_batch = argc > 9 ? std::atoi(argv[9]) : 1;         // > 1: the prompt as batched passes
    const bool use_mtp = argc > 10 && std::atoi(argv[10]) != 0;      // self-speculative decoding with the NextN block
    const float mtp_min_p = argc > 11 ? (float) std::atof(argv[11]) : 0.0f;   // ... verifying drafts with p >= this
    std::string err;
    EngineOptions opt;
    auto env_int = [&](const char* name, int lo, int hi, int def) {
        const char* value = std::getenv(name);
        if (!value) return def;
        char* end = nullptr;
        const long v = std::strtol(value, &end, 10);
        if (!*value || *end || v < lo || v > hi) {
            throw std::invalid_argument(std::string(name) + " is outside its allowed range");
        }
        return (int)v;
    };
    try {
        opt.context=env_int("STRATA_GLM_CONTEXT",4,131072,4096);
        opt.layer_major_prefill=env_int("STRATA_GLM_LAYER_MAJOR_PREFILL",0,1,0)!=0;
        opt.layer_major_overlap=env_int("STRATA_GLM_LAYER_MAJOR_OVERLAP",0,1,0)!=0;
        opt.mtp_prompt_cache_only=env_int("STRATA_GLM_MTP_CACHE_ONLY",0,1,0)!=0;
        opt.mtp_last_row_ffn=env_int("STRATA_GLM_MTP_LAST_ROW_FFN",0,1,0)!=0;
        opt.prompt_trace=env_int("STRATA_GLM_PROMPT_TRACE",0,1,0)!=0;
        opt.mla_head_exact_batch=env_int("STRATA_GLM_MLA_HEAD_EXACT_BATCH",0,1,int(opt.mla_head_exact_batch))!=0;
        opt.bf16_gemv_exact_batch=env_int("STRATA_GLM_BF16_GEMV_EXACT_BATCH",0,1,int(opt.bf16_gemv_exact_batch))!=0;
        opt.mla_head_batch=env_int("STRATA_GLM_MLA_HEAD_BATCH",0,1,0)!=0;
        if(opt.mla_head_batch && opt.mla_head_exact_batch)throw std::invalid_argument("MLA batch options are mutually exclusive");
        opt.kda_value_split=env_int("STRATA_GLM_KDA_VALUE_SPLIT",0,1,0)!=0;
        if(std::getenv("STRATA_GLM_STAGE_BUFS"))env_int("STRATA_GLM_STAGE_BUFS",2,96,3); // engine resolves env, not an explicit CLI option
        opt.prompt_host_budget=(uint64_t)env_int("STRATA_GLM_PROMPT_HOST_MIB",64,8192,1024)<<20;
        if (opt.context%4 || n_gen<1 || !std::isfinite(cache_gib) || cache_gib<=0 || cache_gib>1024 ||
            max_batch<1 || v100_experts< -1 || prefetch_default<0 || prefetch_default>288 ||
            !std::isfinite(mtp_min_p) || mtp_min_p<0 || mtp_min_p>1) {
            throw std::invalid_argument("invalid benchmark controls");
        }
        // Bound this experimental benchmark to the single GPU-only LRU configuration, before CUDA/arena loading.
        if(opt.layer_major_overlap && (!opt.layer_major_prefill || use_mtp || v100_experts!=0 ||
           prefetch_default!=0 || max_batch<64 || max_batch>2048 || opt.mtp_prompt_cache_only ||
           opt.mla_head_batch || opt.mla_head_exact_batch || opt.bf16_gemv_exact_batch || opt.kda_value_split || opt.mtp_last_row_ffn || (argc>6 && std::string(argv[6])!="0:0") ||
           std::getenv("STRATA_GLM_NO_BATCH_PREFETCH") || std::getenv("STRATA_GLM_NO_STAGING")))
            throw std::invalid_argument("overlap requires B1, config0:0, batch64..2048, MTP/V100/CPU/prefetch/other candidates OFF and staging");
    } catch(const std::exception& e) {
        std::fprintf(stderr,"benchmark options: %s\n",e.what()); return 2;
    }
    std::printf("prompt options: context=%lld layer_major=%d mtp_cache_only=%d trace=%d stage_buffers=%d host_budget_mib=%llu\n",
        (long long)opt.context,int(opt.layer_major_prefill),int(opt.mtp_prompt_cache_only),int(opt.prompt_trace),
        std::getenv("STRATA_GLM_STAGE_BUFS") ? std::clamp(std::atoi(std::getenv("STRATA_GLM_STAGE_BUFS")),2,96) : 3,(unsigned long long)(opt.prompt_host_budget>>20));
    std::printf("prompt options: layer_major_overlap=%d\n",int(opt.layer_major_overlap));
    Model model;
    if (!model.open(argv[1], err)) { std::fprintf(stderr, "model: %s\n", err.c_str()); return 2; }
    std::vector<int32_t> prompt, oracle;
    std::vector<std::vector<std::pair<int32_t, float>>> oracle_top;   // the oracle's top 8 (id, logit) per step
    {
        std::ifstream f(std::string(argv[2]) + "/tokens.tsv");
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            std::string a, t, rest;
            std::getline(ss, a, '\t');
            if (a == "prompt") { while (std::getline(ss, t, '\t')) prompt.push_back(std::stoi(t)); continue; }
            std::getline(ss, t, '\t');
            oracle.push_back(std::stoi(t));
            std::getline(ss, rest, '\t');
            std::stringstream rs(rest);
            std::vector<std::pair<int32_t, float>> v;
            std::string kv;
            while (rs >> kv) v.push_back({std::stoi(kv.substr(0, kv.find(':'))), std::stof(kv.substr(kv.find(':') + 1))});
            oracle_top.push_back(v);
        }
    }

    if (opt.context>model.hparams.context_length || prompt.empty() ||
        prompt.size()+(size_t)n_gen+1>(size_t)opt.context ||
        std::any_of(prompt.begin(),prompt.end(),[&](int32_t t){return t<0 || t>=model.hparams.vocab_size;})) {
        std::fprintf(stderr,"benchmark options: invalid prompt/output/context geometry\n"); return 2;
    }

    {   // the primary (sm_120+) GPU by capability, not by number: with the V100 visible it may not be device 0
        int n = 0;
        GLM_CK(cudaGetDeviceCount(&n));
        for (int d = 0; d < n; ++d) {
            cudaDeviceProp p{};
            GLM_CK(cudaGetDeviceProperties(&p, d));
            if (p.major >= 12) { GLM_CK(cudaSetDevice(d)); break; }
        }
    }
    print_device();
    GLM_CK(cudaFree(nullptr));                         // this GPU's context exists before anything is pinned
    if (v100_experts != 0) {                           // and so does the V100's (design/findings_2gpu_pinned.md)
        const int vd = V100Tier::preflight();
        std::printf("V100 tier: device %d prepared before pinning\n", vd);
        int d = 0;
        for (int i = 0, n = 0; cudaGetDeviceCount(&n) == cudaSuccess && i < n; ++i) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, i) == cudaSuccess && p.major >= 12) d = i;
        }
        GLM_CK(cudaSetDevice(d));
    }

    // how many of the rank's head fit on the V100 now (free memory minus STRATA_GLM_V100_MARGIN_MIB)
    bool fit_v100 = false;
    auto v100_fit = [&](const std::vector<std::pair<int, int>>& rank) {
        const int n = v100_fit_experts(model, rank);
        std::printf("V100 tier: %d experts fit (%.0f MiB left free of %.0f MiB)\n", n,
                    V100Tier::margin_bytes() / 1048576.0, V100Tier::free_bytes() / 1048576.0);
        return n;
    };
    ExpertArena arena;
    // the V100's experts are never copied over PCIe: store them last in the arena and pin the rest first
    std::vector<std::pair<int, int>> cold;
    if(opt.rank_combine) {opt.rank_snapshot=resolve_expert_rank(model,argv[4],err);if(!err.empty())return 2;}
    if (v100_experts != 0) {
        const auto rank = opt.rank_combine ? opt.rank_snapshot->global : rank_experts(model, argv[4], err);
        if (!err.empty()) { std::fprintf(stderr, "profile: %s\n", err.c_str()); return 2; }
        if (v100_experts < 0) {                       // fill the V100: free memory minus the margin, in rank order
            fit_v100 = true;
            v100_experts = v100_fit(rank);
        }
        cold.assign(rank.begin(), rank.begin() + std::min<size_t>((size_t) v100_experts, rank.size()));
    }
    if (!arena.open(model, 8, true, err, v100_experts > 0 ? &cold : nullptr)) {
        std::fprintf(stderr, "arena: %s\n", err.c_str());
        return 2;
    }
    if (fit_v100) {               // registering the pinned arena maps it into the V100's context too: count again
        const auto rank = opt.rank_combine ? opt.rank_snapshot->global : rank_experts(model, argv[4], err);
        v100_experts = std::min(v100_experts, v100_fit(rank));
    }
    std::printf("prompt options: mla_head_exact_batch=%d bf16_gemv_exact_batch=%d\n",int(opt.mla_head_exact_batch),int(opt.bf16_gemv_exact_batch));
    std::printf("prompt options: mla_head_batch=%d\n",int(opt.mla_head_batch));
    std::printf("prompt options: kda_value_split=%d\n",int(opt.kda_value_split));
    std::printf("prompt options: mtp_last_row_ffn=%d\n",int(opt.mtp_last_row_ffn));
    std::printf("prompt options: dsa_scores_compact=%d\n",int(opt.dsa_scores_compact));
    opt.arena = &arena;
    opt.vram_expert_bytes = (uint64_t) (cache_gib * 1073741824.0);
    // the 5090 filled like serve's default (STRATA_GLM_5090_FILL_MIB=-1: the fixed cache only)
    opt.vram_fill_mib = std::getenv("STRATA_GLM_5090_FILL_MIB") ? std::atoi(std::getenv("STRATA_GLM_5090_FILL_MIB")) : 1024;
    // the cache as byte ranges of each expert's size like serve's default (STRATA_GLM_BYTE_CACHE=0: slots; knob
    // cache_layout=0/1 for paired A/Bs)
    opt.byte_cache_explicit=std::getenv("STRATA_GLM_BYTE_CACHE")!=nullptr;
    opt.graphs_explicit=argc>12 || std::getenv("STRATA_GLM_GRAPHS")!=nullptr;
    opt.router_doorbell_explicit=argc>13 || std::getenv("STRATA_GLM_ROUTER_DOORBELL")!=nullptr;
    opt.byte_cache = !std::getenv("STRATA_GLM_BYTE_CACHE") || std::atoi(std::getenv("STRATA_GLM_BYTE_CACHE")) != 0;
    opt.profile = argv[4];
    if (argc > 12) opt.graphs = std::atoi(argv[12]) != 0;
    if (argc > 13) opt.router_doorbell = std::atoi(argv[13]) != 0;
    // configurations "cpu_threads:dma_share[:s][:pK[/B]],..." (s = the static cache; default LRU with misses over
    // PCIe admitted; pK/B = prefetch from the next layer's top K, at most B copies per layer, default argv[8]) - each
    // gets a fresh engine over the same arena
    struct Config { int threads; float share; bool lru; int pf; int pfb; };
    std::vector<Config> configs;
    {
        std::stringstream ss(argc > 6 ? argv[6] : "0:0");
        std::string c;
        while (std::getline(ss, c, ',')) {
            std::stringstream cs(c);
            std::string a, b, m;
            std::getline(cs, a, ':');
            std::getline(cs, b, ':');
            Config cfg{std::stoi(a), b.empty() ? 0.0f : std::stof(b), true, prefetch_default, 0};
            while (std::getline(cs, m, ':')) {
                if (m == "s") cfg.lru = false;
                else if (!m.empty() && m[0] == 'p') {
                    cfg.pf = std::atoi(m.c_str() + 1);
                    const size_t sl = m.find('/');
                    if (sl != std::string::npos) cfg.pfb = std::atoi(m.c_str() + sl + 1);
                }
            }
            configs.push_back(cfg);
        }
    }
    std::vector<std::string> summary;
    for (auto [threads, share, lru, pf, pf_budget] : configs) {
    const int prefetch = pf;
    opt.cpu_threads = threads;
    opt.dma_share = share;
    opt.lru_cache = lru;
    opt.v100_experts = v100_experts;
    opt.prefetch = prefetch;
    opt.prefetch_budget = pf_budget;
    opt.max_batch = max_batch;
    opt.mtp = use_mtp;
    opt.mtp_min_p = mtp_min_p;
    // depth-2 drafting like serve's default (p2 0.8); STRATA_GLM_MTP_DEPTH2=<min p2 percent>, 0: off
    opt.mtp_depth2 = true;
    if (const char* d2 = std::getenv("STRATA_GLM_MTP_DEPTH2")) {
        opt.mtp_depth2 = std::atoi(d2) > 0;
        opt.mtp_min_p2 = (float) std::atoi(d2) / 100.0f;
    }
    const float pcie = threads == 0 ? 1.0f : share;
    std::printf("\n=== config: %d CPU threads, %.0f%% of misses over PCIe, %s cache, prefetch top %d / %d, graphs %d, doorbell %d ===\n",
                threads, pcie * 100.0f, lru ? "LRU" : "static", prefetch, pf_budget, opt.graphs, opt.router_doorbell);
    Engine eng;
    if (!eng.open(model, opt, err)) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 2; }
    std::printf("batch prefetch: T >= %d sweeps a layer's experts\n", eng.batch_prefetch_t());
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    std::printf("engine open: %.1f GiB VRAM free of %.1f\n", fr / 1073741824.0, tot / 1073741824.0);
    int primary = 0;
    cudaGetDevice(&primary);
    const int v100_dev = v100_experts > 0 ? V100Tier::find_device() : -1;
    double vram_peak = vram_used_gib(primary), vram_v100 = v100_dev >= 0 ? vram_used_gib(v100_dev) : 0;

    std::vector<float> logits;
    StepStats st;
    auto argmax = [&]() { return (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin()); };
    const auto tp = std::chrono::steady_clock::now();
    int p_hits = 0, p_loads = 0;
    uint64_t p_h2d = 0, p_d2h = 0;
    const bool prof_prompt = std::getenv("GLM_PROFILE_PROMPT") != nullptr;   // nsys capture: the prompt instead
    // page faults and the working set across the prompt: a trimmed pageable arena makes the staging copies fault
    PROCESS_MEMORY_COUNTERS pf0{};
    GetProcessMemoryInfo(GetCurrentProcess(), &pf0, sizeof pf0);
    if (prof_prompt) cudaProfilerStart();
    if (max_batch > 1) {
        if (!eng.prefill(prompt.data(), (int) prompt.size(), logits, &st, err)) { std::fprintf(stderr, "prefill: %s\n", err.c_str()); return 2; }
        p_hits += st.expert_hits; p_loads += st.expert_loads;
        p_h2d += st.h2d_bytes; p_d2h += st.d2h_bytes;
    } else {
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (!eng.step(prompt[i], logits, &st, err)) { std::fprintf(stderr, "prompt %zu: %s\n", i, err.c_str()); return 2; }
            p_hits += st.expert_hits; p_loads += st.expert_loads;
            p_h2d += st.h2d_bytes; p_d2h += st.d2h_bytes;
        }
    }
    const double prompt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
    if (prof_prompt) cudaProfilerStop();
    std::printf("prompt: %zu tokens in %.2f s (%.1f tok/s, %s), hit rate %.3f\n", prompt.size(), prompt_s,
                prompt.size() / prompt_s, max_batch > 1 ? "batched" : "one at a time",
                p_hits / (double) std::max(1, p_hits + p_loads));
    {
        PROCESS_MEMORY_COUNTERS pf1{};
        GetProcessMemoryInfo(GetCurrentProcess(), &pf1, sizeof pf1);
        std::printf("prompt page faults: %lu (%.2f GiB of 4 KiB pages); working set %.1f -> %.1f GiB\n",
                    pf1.PageFaultCount - pf0.PageFaultCount, (pf1.PageFaultCount - pf0.PageFaultCount) * 4096.0 / (1ull << 30),
                    pf0.WorkingSetSize / double(1ull << 30), pf1.WorkingSetSize / double(1ull << 30));
    }

    const std::vector<float> prompt_logits = logits;  // the A/B reps below must reproduce them bitwise
    int32_t tok = argmax();
    int same = 0, compared = 0;
    double gen_ms = 0;
    int g_hits = 0, g_loads = 0, g_cpu = 0;
    double g_cpu_ms = 0, g_sync_ms = 0, g_v100_ms = 0;
    int g_v100 = 0, g_pf = 0, g_pf_used = 0;
    std::vector<double> itl;                          // step i makes token i + 2 (token 1 came from the prompt)
    std::vector<double> tpot;                         // MTP: a round's time shared by its tokens (itl: arrival gaps)
    uint64_t g_h2d = 0, g_d2h = 0, g_v100_b = 0;      // over the steady steps (i > 0)
    std::printf("generated:");
    double worst_dlogit = 0;
    int steady_tokens = n_gen - 1, mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0, mtp_skipped = 0;
    int mtp_drafted2 = 0, mtp_accepted2 = 0;
    double mtp_draft_ms = 0, mtp_verify_ms = 0;
    int graph_launches = 0, graph_captures = 0, graph_updates = 0, doorbell_fallbacks = 0;
    int profile_emitted = 0;
    std::vector<int32_t> answer;                      // the MTP run's tokens (GLM_DECODE_AB compares against them)
    auto graph_stats = [&] {
        graph_launches += st.graph_launches; graph_captures += st.graph_captures;
        graph_updates += st.graph_updates; doorbell_fallbacks += st.doorbell_fallbacks;
    };
    if (use_mtp) {                                    // rounds of draft + 2-token verify; each emits 1 or 2 tokens
        std::vector<int32_t> em;
        int produced = 1;                             // the first token came from the prompt's logits
        answer.assign(1, tok);
        std::printf(" %d", tok);
        auto check = [&](int idx, int32_t t) {        // token idx of the answer vs the oracle's (no logits here)
            if (idx >= (int) oracle.size()) return;
            ++compared;
            if (same + 1 == compared && t == oracle[(size_t) idx]) ++same;
        };
        check(0, tok);
        steady_tokens = 0;
        while (produced < n_gen) {
            if (mtp_rounds == 5 && !prof_prompt) cudaProfilerStart();   // nsys: the steady MTP rounds
            const auto tr = std::chrono::steady_clock::now();
            if (!eng.step_mtp(tok, em, &st, err)) { std::fprintf(stderr, "\nmtp round %d: %s\n", mtp_rounds, err.c_str()); return 2; }
            graph_stats();
            if (mtp_rounds >= 5 && !prof_prompt) profile_emitted += (int) em.size();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
            const int k = std::min((int) em.size(), n_gen - produced);
            for (int j = 0; j < k; ++j) {             // arrival: the round's tokens come together
                std::printf(" %d", em[(size_t) j]);
                answer.push_back(em[(size_t) j]);
                check(produced + j, em[(size_t) j]);
                itl.push_back(j == 0 ? ms : 0.0);
                tpot.push_back(ms / k);
            }
            if (mtp_rounds > 0) {                     // the first round still warms caches: skip it
                gen_ms += ms;
                steady_tokens += k;
                mtp_draft_ms += st.draft_ms;
                mtp_verify_ms += st.ms;
                g_h2d += st.h2d_bytes; g_d2h += st.d2h_bytes; g_v100_b += st.v100_bytes;
                g_cpu_ms += st.cpu_ms; g_sync_ms += st.sync_ms; g_v100_ms += st.v100_wait_ms;
            }
            g_hits += st.expert_hits; g_loads += st.expert_loads; g_cpu += st.expert_cpu; g_v100 += st.expert_v100;
            g_pf += st.prefetched; g_pf_used += st.prefetch_used;
            produced += k;
            tok = em.back();
            ++mtp_rounds;
        }
        if (!prof_prompt) cudaProfilerStop();
        mtp_drafted = st.drafted;
        mtp_accepted = st.accepted;
        mtp_skipped = st.skipped;
        mtp_drafted2 = st.drafted2;
        mtp_accepted2 = st.accepted2;
    }
    for (int i = 0; i < n_gen && !use_mtp; ++i) {
        if (i < (int) oracle.size()) {
            ++compared;
            same += tok == oracle[(size_t) i];
            // `logits` scored this position; the oracle's step i scored it too (as long as the tokens so far agree)
            if (same == compared)
                for (auto& [id, lg] : oracle_top[(size_t) i])
                    worst_dlogit = std::max(worst_dlogit, (double) std::fabs(logits[(size_t) id] - lg));
        }
        std::printf(" %d", tok);
        if (i == 8 && !prof_prompt) cudaProfilerStart();              // nsys --capture-range=cudaProfilerApi: the steady decode only
        if (i == n_gen - 1 && !prof_prompt) cudaProfilerStop();
        if (!eng.step(tok, logits, &st, err)) { std::fprintf(stderr, "\ngen %d: %s\n", i, err.c_str()); return 2; }
        graph_stats();
        if (i >= 8 && i < n_gen - 1 && !prof_prompt) ++profile_emitted;
        if (i > 0) gen_ms += st.ms;                    // the first generated step still warms caches: skip it
        if (i < n_gen - 1) itl.push_back(st.ms);        // the last step's token is not part of the answer
        if (i > 0) { g_h2d += st.h2d_bytes; g_d2h += st.d2h_bytes; g_v100_b += st.v100_bytes; }
        g_hits += st.expert_hits; g_loads += st.expert_loads; g_cpu += st.expert_cpu;
        if (i > 0) { g_cpu_ms += st.cpu_ms; g_sync_ms += st.sync_ms; g_v100_ms += st.v100_wait_ms; }
        g_v100 += st.expert_v100;
        g_pf += st.prefetched; g_pf_used += st.prefetch_used;
        tok = argmax();
    }
    std::printf("\n");
    if (!prof_prompt) std::printf("profiler decode range: %d engine-emitted tokens (before answer truncation)\n", profile_emitted);
    std::printf("decode graphs: %d launches, %d captures, %d node/exec updates; router doorbell: %d bounded-poll fallbacks\n",
                graph_launches, graph_captures, graph_updates, doorbell_fallbacks);
    const double tps = steady_tokens / (gen_ms / 1000.0);
    if (use_mtp)
        std::printf("mtp (min p %.2f): %d rounds, %d skipped, %d verified, %d accepted (%.1f%%), %.2f tokens per round; "
                    "per round %.1f ms = draft %.1f + verify %.1f + rest\n", mtp_min_p, mtp_rounds, mtp_skipped,
                    mtp_drafted, mtp_accepted,
                    100.0 * mtp_accepted / std::max(1, mtp_drafted), (n_gen - 1) / (double) std::max(1, mtp_rounds),
                    gen_ms / std::max(1, mtp_rounds - 1), mtp_draft_ms / std::max(1, mtp_rounds - 1),
                    mtp_verify_ms / std::max(1, mtp_rounds - 1));
    if (use_mtp && opt.mtp_depth2)
        std::printf("mtp depth 2 (min p2 %.2f): %d three-token verifies, %d kept all three (%.1f%%)\n", opt.mtp_min_p2,
                    mtp_drafted2, mtp_accepted2, 100.0 * mtp_accepted2 / std::max(1, mtp_drafted2));
    const int g_all = std::max(1, g_hits + g_loads + g_cpu + g_v100);
    std::printf("decode: %.2f tok/s over %d tokens (%.1f ms/token); per token: %.1f 5090-cache hits, %.1f V100, "
                "%.1f DMA copies, %.1f CPU experts (%.1f ms in the CPU pool, %.1f ms waiting for the 5090, "
                "%.1f ms for the V100)\n",
                tps, steady_tokens, gen_ms / std::max(1, steady_tokens), g_hits / (double) n_gen, g_v100 / (double) n_gen,
                g_loads / (double) n_gen, g_cpu / (double) n_gen, g_cpu_ms / std::max(1, steady_tokens), g_sync_ms / std::max(1, steady_tokens),
                g_v100_ms / std::max(1, steady_tokens));
    if (prefetch > 0)
        std::printf("prefetch: %.1f experts per token copied ahead, %.1f of them used (%.0f%%)\n", g_pf / (double) n_gen,
                    g_pf_used / (double) n_gen, 100.0 * g_pf_used / std::max(1, g_pf));
    std::printf("first %d generated tokens equal to the oracle's: %d/%d, worst |dlogit| over the oracle's top 8 "
                "while the tokens agreed: %.3f\n", compared, same, compared, worst_dlogit);
    vram_peak = std::max(vram_peak, vram_used_gib(primary));
    if (v100_dev >= 0) vram_v100 = std::max(vram_v100, vram_used_gib(v100_dev));
    double ram_ws = 0, ram_commit = 0;
    ram_peak_gib(ram_ws, ram_commit);
    double itl_sum = 0;
    for (double x : itl) itl_sum += x;
    const double ttft_s = prompt_s;                   // the first answer token is the prompt's argmax
    const double e2e_s = ttft_s + itl_sum / 1000.0;
    const int steady = std::max(1, steady_tokens);
    std::printf("--- metrics (answer of %d tokens after a %zu-token prompt; engine load time not included) ---\n",
                n_gen, prompt.size());
    std::printf("TTFT            %8.2f s\n", ttft_s);
    std::printf("Prefill         %8.1f tok/s\n", prompt.size() / prompt_s);
    std::printf("Decode          %8.2f tok/s (steady, token 3 on); %.2f tok/s over the whole answer\n", tps,
                itl.size() / (itl_sum / 1000.0));
    std::printf("TPOT / ITL      mean %.1f ms, p50 %.1f, p90 %.1f, p99 %.1f, max %.1f%s\n", itl_sum / std::max<size_t>(1, itl.size()),
                pct(itl, 0.50), pct(itl, 0.90), pct(itl, 0.99), pct(itl, 1.0),
                use_mtp ? " (arrival gaps: a round's 2nd token arrives with its 1st)" : "");
    if (use_mtp)
        std::printf("TPOT amortized  p50 %.1f ms, p90 %.1f, p99 %.1f (a round's time / its tokens)\n", pct(tpot, 0.50),
                    pct(tpot, 0.90), pct(tpot, 0.99));
    std::printf("E2E latency     %8.2f s (TTFT + %d inter-token gaps)\n", e2e_s, (int) itl.size());
    std::printf("VRAM peak       %8.1f GiB on the 5090 (device-wide)%s", vram_peak, v100_dev >= 0 ? "" : "\n");
    if (v100_dev >= 0) std::printf(", %.1f GiB on the V100\n", vram_v100);
    std::printf("RAM peak        %8.1f GiB working set, %.1f GiB committed (this process)\n", ram_ws, ram_commit);
    std::printf("PCIe prompt     %8.2f GiB host->5090 (%.2f GB/s), %.3f GiB 5090->host\n", p_h2d / 1073741824.0,
                p_h2d / 1e9 / prompt_s, p_d2h / 1073741824.0);
    std::printf("PCIe decode     %8.1f MB/token host->5090 (%.1f GB/s), %.2f MB/token 5090->host, %.2f MB/token host<->V100 "
                "(%.2f GB/s)\n", g_h2d / 1e6 / steady, g_h2d / 1e6 / gen_ms, g_d2h / 1e6 / steady, g_v100_b / 1e6 / steady,
                g_v100_b / 1e6 / gen_ms);
    char line[512];
    std::snprintf(line, sizeof line,
                  "%-6s pf %2d/%d, V100 %4d, cpu %2d, PCIe %3.0f%%: TTFT %.2f s, prefill %.1f tok/s, decode %6.2f tok/s (%6.1f ms/token, p99 %.1f), E2E %.2f s, H2D %.0f MB/token, GPU-held %.3f (V100 %.3f), CPU pool %5.1f ms, V100 wait %4.1f ms, oracle %d/%d",
                  lru ? "LRU" : "static", prefetch, pf_budget, v100_experts, threads, pcie * 100.0f, ttft_s, prompt.size() / prompt_s,
                  tps, gen_ms / std::max(1, steady_tokens), pct(itl, 0.99), e2e_s, g_h2d / 1e6 / steady,
                  (g_hits + g_v100) / (double) g_all, g_v100 / (double) g_all, g_cpu_ms / std::max(1, steady_tokens),
                  g_v100_ms / std::max(1, steady_tokens), same, compared);
    summary.push_back(line);
    // Paired A/Bs inside one process (process-to-process TTFT drifts by +-0.4 s; reps within one by +-0.1-0.2 s):
    //   GLM_PROMPT_REPS=N [GLM_PROMPT_AB="sw1,sw2|-|knob=v"]: the prompt N - 1 more times after reset() (the cache as
    //     the answer left it), cycling through the engine switch / knob sets ("-": the defaults)
    //   GLM_DECODE_AB="..." [GLM_DECODE_REPS=N]: prompt + the whole answer (MTP) again per set, its decode time and
    //     whether its tokens equal the main run's
    auto parse_cfgs = [](const char* ab) {
        std::vector<std::string> cfgs;
        if (!ab) return cfgs;
        std::string a = ab;
        for (size_t p0 = 0;;) {
            const size_t p1 = a.find('|', p0);
            cfgs.push_back(a.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0));
            if (p1 == std::string::npos) break;
            p0 = p1 + 1;
        }
        return cfgs;
    };
    auto apply_cfg = [&](const std::string& c) {
        const char* known[] = {"mtp_full_rows", "ids_copy", "mtp_depth1", "packet_memcpy", "draft_cpu", "v100_rows_old",
                               "router_plain", "v100_x_f32", "mtp_all_ffn", "kda_regstate", "kda_legacy",
                               "rms_batchload", "dsa_lean", "dsa_scores_compact", "dsa_partial_v2"};
        for (const char* n : known) eng.set_switch(n, false);
        eng.set_knob("defaults", 0);
        for (size_t p0 = 0; c != "-" && p0 < c.size();) {
            size_t p1 = c.find(',', p0);
            if (p1 == std::string::npos) p1 = c.size();
            const std::string tok = c.substr(p0, p1 - p0);
            const size_t eq = tok.find('=');                   // name=value: a knob, else a switch
            const bool ok = eq == std::string::npos ? eng.set_switch(tok, true)
                                                    : eng.set_knob(tok.substr(0, eq), std::atoi(tok.c_str() + eq + 1));
            if (!ok) {
                std::fprintf(stderr, "unknown switch / knob %s\n", tok.c_str());
                return false;
            }
            p0 = p1 + 1;
        }
        return true;
    };
    auto report = [](const char* what, const std::vector<std::string>& cfgs, const std::vector<std::vector<double>>& by,
                     const char* unit) {
        for (size_t c = 0; c < cfgs.size(); ++c) {
            std::vector<double> v = by[c];
            std::sort(v.begin(), v.end());
            double mean = 0;
            for (double x : v) mean += x / (double) std::max<size_t>(1, v.size());
            std::printf("%s A/B [%s]:", what, cfgs[c].c_str());
            for (double x : by[c]) std::printf(" %.3f", x);
            std::printf("; median %.3f, mean %.3f %s\n", v.empty() ? 0.0 : v[v.size() / 2], mean, unit);
        }
    };
    if (const char* reps_env = std::getenv("GLM_PROMPT_REPS"); reps_env && max_batch > 1) {
        const std::vector<std::string> cfgs = parse_cfgs(std::getenv("GLM_PROMPT_AB"));
        std::vector<std::vector<double>> by_cfg(cfgs.size());
        std::vector<double> reps{prompt_s};
        int logit_diffs = 0;
        for (int k = 1; k < std::atoi(reps_env); ++k) {
            if (!cfgs.empty() && !apply_cfg(cfgs[(size_t) (k - 1) % cfgs.size()])) return 2;
            eng.reset();
            const auto tr = std::chrono::steady_clock::now();
            if (!eng.prefill(prompt.data(), (int) prompt.size(), logits, &st, err)) {
                std::fprintf(stderr, "prompt rep %d: %s\n", k, err.c_str());
                return 2;
            }
            reps.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - tr).count());
            if (!cfgs.empty()) by_cfg[(size_t) (k - 1) % cfgs.size()].push_back(reps.back());
            if (logits.size() != prompt_logits.size() ||
                std::memcmp(logits.data(), prompt_logits.data(), logits.size() * sizeof(float)))
                ++logit_diffs;
        }
        std::printf("prompt reps: %d of %d differ from the first prompt's logits (bitwise)\n", logit_diffs,
                    std::atoi(reps_env) - 1);
        report("prompt", cfgs, by_cfg, "s");
        std::vector<double> sorted = reps;
        std::sort(sorted.begin(), sorted.end());
        std::printf("prompt reps (s):");
        for (double r : reps) std::printf(" %.3f", r);
        std::printf("; median %.3f, later reps median %.3f\n", sorted[sorted.size() / 2],
                    reps.size() > 1 ? [&] { std::vector<double> l(reps.begin() + 1, reps.end());
                                            std::sort(l.begin(), l.end()); return l[l.size() / 2]; }() : reps[0]);
    }
    if (const char* ab = std::getenv("GLM_DECODE_AB"); ab && use_mtp && max_batch > 1) {
        const std::vector<std::string> cfgs = parse_cfgs(ab);
        const int n_reps = std::getenv("GLM_DECODE_REPS") ? std::atoi(std::getenv("GLM_DECODE_REPS")) : 2 * (int) cfgs.size();
        std::vector<std::vector<double>> by_cfg(cfgs.size());
        int differ = 0;
        for (int k = 0; k < n_reps; ++k) {
            if (!apply_cfg(cfgs[(size_t) k % cfgs.size()])) return 2;
            eng.reset();
            if (!eng.prefill(prompt.data(), (int) prompt.size(), logits, &st, err)) {
                std::fprintf(stderr, "decode rep %d prompt: %s\n", k, err.c_str());
                return 2;
            }
            std::vector<int32_t> toks{argmax()}, em;
            const auto td = std::chrono::steady_clock::now();
            while ((int) toks.size() < n_gen) {
                if (!eng.step_mtp(toks.back(), em, &st, err)) {
                    std::fprintf(stderr, "decode rep %d: %s\n", k, err.c_str());
                    return 2;
                }
                for (int32_t t : em) if ((int) toks.size() < n_gen) toks.push_back(t);
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
            by_cfg[(size_t) k % cfgs.size()].push_back((n_gen - 1) / sec);
            if (toks != answer) ++differ;
        }
        report("decode", cfgs, by_cfg, "tok/s");
        std::printf("decode A/B: %d of %d reps' tokens differ from the main run\n", differ, n_reps);
    }
    }
    std::printf("\n=== summary (VRAM cache %.1f GiB) ===\n", cache_gib);
    for (auto& s : summary) std::printf("%s\n", s.c_str());
    return 0;
}
