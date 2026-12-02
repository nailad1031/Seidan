// Resident GLM engine. stdout is exclusively the Strata line protocol; logs go to stderr.
#include "strata/glm/arena.hpp"
#include "sparsion_env.hpp"
#include "strata/glm/engine.hpp"
#include "strata/glm/kv_quant.hpp"                        // KV cache quantization: kvq::parse / name (header only)
#include "strata/glm/prefix_cache.hpp"                    // GLMNEXT-32 Phase 1: multi-slot host-RAM prefix cache (opt-in)
#include "strata/glm/prefix_pin_planner.hpp"              // GLMNEXT-32 Phase 2: shared-prefix auto-pin (opt-in, header only)
#include "prefix_cache_report.hpp"                        // GLMNEXT-32 Phase 2: the stdout lines (header only)
#include "strata/glm/expert_alloc.hpp"                    // Build 7b: TwoSpeedConfig / parse_two_speed_env (header only)
#include "strata/glm/token_pf_plan.hpp"                   // Build 7c B7-3: token_pf::Config / parse_env (header only)
#include "strata/glm/kda_graph_plan.hpp"                  // Opt-in KDA pointer-state-keyed decode graphs (header only)
#include "strata/glm/v100_tier.hpp"
#include "serve_protocol.hpp"
#include "mtp_async_plan.hpp"                            // W234: the env value parsers (header only)
#include "strata/glm/copy_pool.hpp"                     // W239 build 5 Part 2: parse_copy_threads (header only)
#include "serve_fast_prefill.hpp"                         // GLMNEXT-26 gamma0 C3 (opt-in; nothing runs without the flag)
#include "fast_serve_cli.hpp"                             // GLMNEXT-83 WP5a: the --fast-prefill-* command line (header only)
#include "strata/glm/fast_prefill_adapter.hpp"
#include "vision_input.hpp"
#include "strata/glm/prompt_trace.hpp"
#include "coldstart.hpp"                                  // GLMNEXT-87: SEIDAN_COLD_OVERLAP and INFO startup_ms (header only)
#include <cuda_runtime.h>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#include <windows.h>
#else
#include <cerrno>
#include <unistd.h>
#endif

using namespace strata::glm;
namespace {
struct Options : serve::FastServeCli {                  // GLMNEXT-83 WP5a: the fp_* fields live in FastServeCli
    std::string pack, profile;
    int gpu = -1;                                         // -1: auto primary GPU (highest CC >= 7.0, then VRAM)
    double cache_gib = 12;
    int fill_mib = 1024;                                  // the expert cache grows into the 5090's VRAM left (-1: off)
    bool byte_cache = true;                               // byte ranges of each expert's size: paired decode +5%
    bool byte_cache_explicit=false, graphs_explicit=false, doorbell_explicit=false;
    int short_suffix = 16;                                // a prompt suffix up to this long: 3-token decode passes (0: off)
    bool rank_combine = EngineOptions{}.rank_combine;
    bool mtp = true;
    bool prompt_end_reuse = false;
    double prefix_cache_ram_gib = -1.0;                   // GLMNEXT-32 Phase 1: 0..128 GiB (-1: env SEIDAN_PREFIX_CACHE_RAM_GIB or 0 = OFF)
    // GLMNEXT-32 Phase 2 (opt-in, all default OFF / unchanged): -1 / empty = omitted (the env, then the default)
    int prefix_cache_auto_pin = -1, prefix_cache_report = -1, prefix_cache_evict = -1;   // evict: 0 lru / 1 lineage
    std::string pin_gib;                                  // --prefix-cache-pin-gib auto|X
    int pin_max = -1, pin_min_tokens = -1, pin_max_suffix = -1, pin_align = -1, pin_snap_window = -1, pin_first = -1,
        pin_first_min_suffix = -1, pin_history = -1, pin_probation = -1, pin_half_life = -1;
    std::vector<int32_t> pin_boundary;                    // --prefix-cache-pin-boundary-ids (empty: the eog ids)
    std::string pin_cli_flag;                             // the first --prefix-cache-pin-* on the command line
    bool auto_pin = false, cache_report = false, evict_lineage = false;   // resolved by options()
    int prefix_cache_kv_native = -1;                      // --prefix-cache-kv-native 0|1 (-1: env, else 1)
    bool kv_native = true;                                // resolved by options(); effective only with q8 / q4
    uint64_t pin_budget = 0;                              // P in bytes (auto-pin only)
    bool mtp_sampling = true;
    bool image_mtp = false;                               // GLMNEXT-52: MTP for image requests (opt-in)
    bool image_prefix_reuse = false;                      // W27-IMGPREFIX2: prefix reuse for image requests (opt-in)
    bool graphs = true, doorbell = EngineOptions{}.router_doorbell;   // graphs: bitwise equal and ~+10% decode
    float mtp_min_p = 0.5f;                               // paired decode A/B 2026-10-02: 0.5 beat 0.6 by 1.2-1.7%
    bool mtp_depth2 = true;                               // paired decode A/B 2026-10-02: +2.0-2.4% with p2 0.8
    float mtp_min_p2 = 0.8f;
    // decode prefetch: the next layer's top 8 predicted, at most one copy a layer (paired decode +4.5% with the byte
    // cache, 2026-10-02; --prefetch 0: off)
    int v100 = -1, context = 4096, batch = 2048, prefetch = 8, budget = 1, threads = 0;
    int dsa_raw_capacity = 0;
    bool mtp_expert_cache = false;                        // W8-VRAM opt-in: NextN experts in the shared cache
    int mtp_moe_rows = 0;                                 // W8-VRAM opt-in: 0 = 1152 rows per mtp_moe call
    bool prompt_ring_lend = false;                        // W8-VRAM opt-in: the G ring lent from the cache per prompt
    bool elastic_cache = false;                           // W14-VRAM256 opt-in: idle scratch / context tails lent to the cache
    int kv_cache_quant = -1;                              // KV quant: -1 omitted (env STRATA_GLM_KV_CACHE_QUANT, else fp16)
    bool layer_major = false, layer_major_overlap = false, prompt_trace = false, mtp_cache_only = false, mtp_last_row_ffn = false, mla_head_batch = false, kda_value_split = false;
    int prefill_group = -1;                               // B-1 stage 1: G prompt chunks per layer-major group
    int prefill_auto = 0;                                 // uncached text tokens; 0 preserves manual/default dispatch
                                                          // (-1: omitted, retain Engine/env settings)
    bool mla_head_exact_batch = EngineOptions{}.mla_head_exact_batch, bf16_gemv_exact_batch = EngineOptions{}.bf16_gemv_exact_batch;
    bool dsa_scores_compact = EngineOptions{}.dsa_scores_compact;   // default ON: STRATA_GLM_DSA_SCORES_COMPACT=0 or --dsa-scores-compact 0 disables
    int prompt_host_mib = 1024, stage_buffers = 0, min_free_vram_mib = 0;
    int batch_prefetch_t = 0;                             // 0: env STRATA_GLM_BATCH_PREFETCH_T or the default 128
    int prefill_dense_mmq = -1; // omitted: preserve Engine/environment default ON
    bool prefill_expert_mmq = false;
    int prefill_expert_mmq_contract = 0;
    int ids_doorbell = -1, ids_spin_us = -1; // omitted: retain Engine/env settings
    int hit_first = -1; // GLM53FLASH-125 decode hit-first 0|1|2; omitted: env STRATA_GLM_HIT_FIRST or 0
    // W219 (opt-in, all default OFF / unchanged): -1 = omitted (the env / Engine default applies)
    int pf_after_launch = -1;                             // B1: env STRATA_GLM_PF_AFTER_LAUNCH, else 0
    int doorbell_us = -1;                                 // B2a: 0..2000; env STRATA_GLM_DOORBELL_US, else 200
    int sched_spin = -1;                                  // B2b: env STRATA_GLM_5090_SCHED_SPIN=1, else 0
    int dsa_select_split = -1, dsa_select_chunk = -1;     // A1: env STRATA_GLM_DSA_SELECT_SPLIT / _CHUNK (8192)
    // GLMNEXT-26 W226 (opt-in, default OFF / unchanged): -1 = omitted (the env / Engine default applies)
    int cache_policy = -1;                                // D: 0 lru / 1 aged_lfu; env STRATA_GLM_CACHE_POLICY, else lru
    int mtp_async_h2d = -1;                               // C1-a: env STRATA_GLM_MTP_ASYNC_H2D, else 0
    // GLMNEXT-26 W229 build 3 (opt-in, default OFF / unchanged): -1 = omitted (the env / default applies)
    int dsa_scores_reg = -1;                              // A2: env STRATA_GLM_DSA_SCORES_REG, else 0
    int decode_summary = -1;                              // W215 Part B: env STRATA_GLM_DECODE_SUMMARY, else 0 (stderr)
    // GLMNEXT-26 W234 build 4 (opt-in, default OFF / unchanged): -1 = omitted (the env / default applies)
    int mtp_draft_graph = -1;                             // C1-b: env STRATA_GLM_MTP_DRAFT_GRAPH, else 0
    int aged_reset_new_prompt = -1;                       // Part 3a: env STRATA_GLM_AGED_RESET_NEW_PROMPT, else 0
    int dsa_partial_v2 = -1, dsa_partial_v2_heads = 0, dsa_partial_v2_min_t = 0; // omitted: retain Engine/env settings (H4/min_t1)
    // GLMNEXT-26 gamma0 C3 (opt-in): the fast prefill DLL - fp_dll, fp_sha256, ..., fp_any, fp_route are
    // serve::FastServeCli's (fast_serve_cli.hpp, GLMNEXT-83 WP5a). fp_dll empty = OFF (no other --fast-prefill-* accepted).
    bool fast_finite_swar = false;                        // W245 build 6a C1: STRATA_GLM_FAST_FINITE_SWAR=1 (sink only)
};
// W219: environment helpers (host only)
bool env_set(const char* name) { const char* v = sparsion::getenv_prefixed(name); return v && *v; }
bool env_is_one(const char* name) { const char* v = sparsion::getenv_prefixed(name); return v && std::strcmp(v, "1") == 0; }
const char* env_or(const char* name, const char* fallback) { const char* v = sparsion::getenv_prefixed(name); return v && *v ? v : fallback; }
void set_env(const char* name, const char* value) {
    sparsion::set_env_prefixed(name, value);
}
// GLMNEXT-32 Phase 2: --prefix-cache-evict / SEIDAN_PREFIX_CACHE_EVICT
int parse_prefix_cache_evict(const std::string& v, const std::string& shown) {
    if (v == "lru") return 0;
    if (v == "lineage") return 1;
    throw std::invalid_argument(shown + " must be lru or lineage");
}
// GLMNEXT-32 Phase 2: one --prefix-cache-pin-<key> (CLI) or SEIDAN_PREFIX_CACHE_PIN_<KEY> (env) value.  The bounds that
// depend on --context (min-tokens, max-suffix, snap-window) are checked once every option is known.
void prefix_pin_option(Options& o, const std::string& key, const std::string& value, const std::string& shown) {
    auto num = [&](long long lo, long long hi, const char* range) {
        return int(parse_prefix_pin_int(value, lo, hi, shown + " must be an integer in " + range));
    };
    if (key == "gib") { bool is_auto = false; (void)parse_prefix_cache_pin_gib(value, is_auto); o.pin_gib = value; }
    else if (key == "max") o.pin_max = num(1, 64, "1..64");
    else if (key == "min-tokens") o.pin_min_tokens = num(256, INT32_MAX, "256..context");
    else if (key == "max-suffix") o.pin_max_suffix = num(0, INT32_MAX, "0..context");
    else if (key == "align") {
        o.pin_align = num(64, 65536, "64..65536");
        if (o.pin_align % 64) throw std::invalid_argument(shown + " must be a multiple of 64 in 64..65536");
    }
    else if (key == "snap-window") o.pin_snap_window = num(0, INT32_MAX, "0..context");
    else if (key == "first") o.pin_first = num(0, 1, "0..1");
    else if (key == "first-min-suffix") o.pin_first_min_suffix = num(1, 4096, "1..4096");
    else if (key == "history") o.pin_history = num(1, 256, "1..256");
    else if (key == "probation") o.pin_probation = num(1, 1024, "1..1024");
    else if (key == "half-life") o.pin_half_life = num(1, 4096, "1..4096");
    else if (key == "boundary-ids") o.pin_boundary = parse_prefix_pin_boundary_ids(value);
    else throw std::invalid_argument("unknown option " + shown);
}
Options options(int argc, char** argv) {
    Options o;
    // GLMNEXT-83 WP5a: with --fast-prefill-optional 1 a refused --fast-prefill-* command line prints E2 (stage=cli) on
    // stderr before the "strata-glm-serve: ..." line and exit 2 (optional 0 / not given: R6's stderr exactly)
    const bool fp_optional_requested = serve::fast_cli_optional_requested(argc, argv);
    const serve::FastCliPrint fp_diag = [](const std::string& s) { std::fprintf(stderr, "%s\n", s.c_str()); };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve") continue; // StrataEngine always prepends this.
        if (a == "--version") {
            std::printf("seidan-serve %s (multi-arch, base a7baa0d5)\n", STRATA_VERSION);
            std::exit(0); // CPU-only identity check, before model open or any CUDA call.
        }
        if (a == "--help" || a == "-h") {
            std::fprintf(stderr,"--prompt-end-reuse 0|1: save one text prompt boundary in pinned host memory (default OFF). GEN 0 supports prefill-only diagnostics.\n");
            std::fprintf(stderr,"--prefix-cache-ram-gib X: opt-in multi-slot host-RAM prefix cache budget in GiB, 0..128 (default 0 = OFF; env SEIDAN_PREFIX_CACHE_RAM_GIB).\n");
            std::fprintf(stderr,"--prefix-cache-auto-pin 0|1: opt-in shared-prefix auto-pin in the RAM prefix cache (default 0; needs --prefix-cache-ram-gib > 0; env SEIDAN_PREFIX_CACHE_AUTO_PIN). "
                                "--prefix-cache-pin-gib auto|X (auto = min(T/4, 8 GiB)) --prefix-cache-pin-max 1..64 (4) --prefix-cache-pin-min-tokens 256..context (2048) "
                                "--prefix-cache-pin-max-suffix 0..context (4096) --prefix-cache-pin-align 64..65536, multiple of 64 (64) --prefix-cache-pin-snap-window 0..context (8192) "
                                "--prefix-cache-pin-first 0|1 (1) --prefix-cache-pin-first-min-suffix 1..4096 (32) --prefix-cache-pin-history 1..256 (16) "
                                "--prefix-cache-pin-probation 1..1024 (8) --prefix-cache-pin-half-life 1..4096 (32) --prefix-cache-pin-boundary-ids a,b (eog ids); "
                                "every --prefix-cache-pin-* requires --prefix-cache-auto-pin 1 (env SEIDAN_PREFIX_CACHE_PIN_*, read only with auto-pin 1).\n");
            std::fprintf(stderr,"--prefix-cache-kv-native 0|1: with --kv-cache-quant q8|q4, the RAM prefix cache keeps the latent rows as stored (q8 544 / q4 288 B/row, bit-exact restore; 0: F16 rows re-quantized on restore). Default 1; no effect with fp16; env SEIDAN_PREFIX_CACHE_KV_NATIVE.\n");
            std::fprintf(stderr,"--prefix-cache-report 0|1: the prefix cache keys at the end of DONE and one INFO line before READY (default: the auto-pin value; needs --prefix-cache-ram-gib > 0; env SEIDAN_PREFIX_CACHE_REPORT). "
                                "--prefix-cache-evict lru|lineage: the turn entries' eviction order (default lru; env SEIDAN_PREFIX_CACHE_EVICT). "
                                "With auto-pin 1 the line protocol also takes PCACHE CLEAR all|pins|turns between requests.\n");
            std::fprintf(stderr,"--elastic-cache 0|1: opt-in, idle prompt scratch (rows >= 8) and the latent blocks beyond the conversation lent to the expert cache at decode, taken back before use (default 0).\n");
            std::fprintf(stderr,"--mtp-expert-cache 0|1: opt-in, the NextN routed experts in the shared byte cache instead of 2.44 GiB resident (default 0). --mtp-moe-rows N: rows per NextN MoE call, 1..1152 (0 = 1152, default). --prompt-ring-lend 0|1: opt-in, the group prompt's residual ring borrowed from the expert cache per long prompt (default 0).\n");
            std::fprintf(stderr,"--kv-cache-quant fp16|q8|q4: opt-in MLA latent KV cache quantization (q8: int8 + F16 scale per 32, 544 B/row; q4: 4-bit + F16 scale per 32, 288 B/row; fp16 1024 B/row, default; env SEIDAN_KV_CACHE_QUANT / STRATA_GLM_KV_CACHE_QUANT). Key / gate / pooled stay F16; the RAM prefix cache keeps q8 / q4 rows native (--prefix-cache-kv-native), a prefix image file is always F16.\n");
            std::fprintf(stderr,"--image-mtp 0|1: opt-in MTP for image requests (NextN rows at image positions take the image embedding; requires --mtp 1; default OFF).\n");
            std::fprintf(stderr,"--image-prefix-reuse 0|1: opt-in prefix / prompt-end reuse for image requests when the token ids and the SHA-256 of every injected image row span in the reused prefix are equal (default OFF).\n");
            std::fprintf(stderr,"--prefill-auto N: opt-in G4 + expert MMQ contract0 for >=N new text tokens after prefix reuse; 0=OFF (default). Requires manual group/MMQ/layer-major OFF.\n");
            std::fprintf(stderr,"%s",serve::fast_cli_help());
            std::fprintf(stderr, "seidan-serve --pack DIR [--profile FILE] [--cache-gib 12] [--v100-experts -1 (fill secondary V100; 0 for single GPU)] "
                                 "[--rank-combine 0|1 (default 1)] [--context 4096] [--max-batch 2048] [--mtp 1] [--mtp-sampling 1] [--mtp-min-p 0.5] [--mtp-depth2 1] [--mtp-min-p2 0.8] [--prefetch 8] [--prefetch-budget 1] "
                                 "[--cpu-threads 0] [--graphs 1] [--router-doorbell 1] [--prefill-dense-mmq 0|1 (default ON on sm_120; auto-OFF on non-sm_120)] [--prefill-expert-mmq 0|1 (opt-in on sm_120; auto-OFF on non-sm_120)] [--prefill-expert-mmq-contract 0|1] [--batch-prefetch-t N (chunk size that triggers all-expert prefetch; 0: env or default 128)] [--ids-doorbell 0|1] [--ids-spin-us N] [--hit-first 0|1|2 (decode hit-first; default 0, omitted: env STRATA_GLM_HIT_FIRST)] [--fill-5090 1024 (MiB left; -1 off)] [--byte-cache 1] [--short-suffix 16 (0 off)] [--layer-major-prefill 0] [--prefill-group 0..8 (omitted: env STRATA_GLM_PREFILL_GROUP)] [--layer-major-overlap 0] [--prompt-host-budget-mib 1024] [--prompt-trace 0] [--mtp-cache-only 0] [--mtp-last-row-ffn 0] [--stage-buffers N (1..8, explicit)] [--mla-head-batch 0] [--mla-head-exact-batch 0|1] [--bf16-gemv-exact-batch 0|1] [--dsa-scores-compact 0|1] [--dsa-raw-capacity N (0: OFF; positive multiple of 4)] [--dsa-partial-v2 0|1] [--dsa-partial-v2-heads 1|2|4] [--dsa-partial-v2-min-t N (1..2048; default 1, omitted: env/default)] [--kda-value-split 0] [--min-free-vram-mib 0] [--pf-after-launch 0|1] [--doorbell-us 0..2000 (200)] [--sched-spin 0|1] [--dsa-select-split 0|1] [--dsa-select-chunk 4096|8192 (8192)] [--cache-policy lru|aged_lfu (lru; env STRATA_GLM_CACHE_POLICY, decay STRATA_GLM_CACHE_DECAY 0.50..0.999, 0.90)] [--mtp-async-h2d 0|1 (0; env STRATA_GLM_MTP_ASYNC_H2D)] [--dsa-scores-reg 0|1 (0; env STRATA_GLM_DSA_SCORES_REG)] [--decode-summary 0|1 (0; env STRATA_GLM_DECODE_SUMMARY; stderr only)] [--mtp-draft-graph 0|1 (0; env STRATA_GLM_MTP_DRAFT_GRAPH; needs --graphs 1, the mtp expert cache and --mtp-async-h2d 1)] [--aged-reset-new-prompt 0|1 (0; env STRATA_GLM_AGED_RESET_NEW_PROMPT; with --cache-policy aged_lfu)]\n");
            std::exit(0);
        }
        if (++i == argc) {
            if (fp_optional_requested && a.rfind("--fast-prefill-", 0) == 0) fp_diag(serve::fast_cli_e2_line());   // E2
            throw std::invalid_argument("missing value for " + a);
        }
        const std::string value = argv[i];
        if (a == "--pack") o.pack = value;
        else if (a == "--gpu") o.gpu = serve::bounded_int(value, -1, 64);
        else if (a == "--rank-combine") o.rank_combine = serve::bounded_int(value,0,1)!=0;
        else if (a == "--profile") o.profile = value;
        else if (a == "--cache-gib") o.cache_gib = serve::number(value);
        else if (a == "--v100-experts") o.v100 = serve::bounded_int(value, -1, INT32_MAX);   // -1: as many as fit
        else if (a == "--context") o.context = serve::bounded_int(value, 4, INT32_MAX);
        else if (a == "--max-batch") o.batch = serve::bounded_int(value, 1, INT32_MAX);
        else if (a == "--dsa-raw-capacity") o.dsa_raw_capacity = serve::bounded_int(value, 0, INT32_MAX);
        else if (a == "--mtp") o.mtp = serve::bounded_int(value, 0, 1) != 0;
        else if (a == "--mtp-expert-cache") o.mtp_expert_cache = serve::bounded_int(value, 0, 1) != 0;
        else if (a == "--mtp-moe-rows") o.mtp_moe_rows = serve::bounded_int(value, 0, 1152);
        else if (a == "--prompt-ring-lend") o.prompt_ring_lend = serve::bounded_int(value, 0, 1) != 0;
        else if (a == "--elastic-cache") o.elastic_cache = serve::bounded_int(value, 0, 1) != 0;
        else if (a == "--kv-cache-quant") {              // KV quant (opt-in): fp16 (default) | q8 | q4
            int m = 0;
            if (!strata::glm::kvq::parse(value.c_str(), m)) throw std::invalid_argument("--kv-cache-quant must be fp16, q8 or q4");
            o.kv_cache_quant = m;
        }
        else if (a == "--prompt-end-reuse") o.prompt_end_reuse=serve::bounded_int(value,0,1)!=0;
        else if (a == "--prefix-cache-ram-gib") o.prefix_cache_ram_gib = parse_prefix_cache_ram_gib(value);
        else if (a == "--prefix-cache-auto-pin") o.prefix_cache_auto_pin = serve::bounded_int(value, 0, 1);   // GLMNEXT-32 P2
        else if (a == "--prefix-cache-report") o.prefix_cache_report = serve::bounded_int(value, 0, 1);
        else if (a == "--prefix-cache-kv-native") o.prefix_cache_kv_native = parse_prefix_cache_kv_native(value, a);
        else if (a == "--prefix-cache-evict") o.prefix_cache_evict = parse_prefix_cache_evict(value, "--prefix-cache-evict");
        else if (a.rfind("--prefix-cache-pin-", 0) == 0) {
            if (o.pin_cli_flag.empty()) o.pin_cli_flag = a;
            prefix_pin_option(o, a.substr(19), value, a);
        }
        else if (a == "--image-mtp") o.image_mtp=serve::bounded_int(value,0,1)!=0;
        else if (a == "--image-prefix-reuse") o.image_prefix_reuse=serve::bounded_int(value,0,1)!=0;
        else if (a == "--mtp-sampling") o.mtp_sampling=serve::bounded_int(value,0,1)!=0;
        else if (a == "--mtp-cache-only") o.mtp_cache_only=serve::bounded_int(value,0,1)!=0;
        else if (a == "--mtp-last-row-ffn") o.mtp_last_row_ffn=serve::bounded_int(value,0,1)!=0;
        else if (a == "--min-free-vram-mib") o.min_free_vram_mib=serve::bounded_int(value,0,32768);
        else if (a == "--mla-head-batch") o.mla_head_batch=serve::bounded_int(value,0,1)!=0;
        else if (a == "--mla-head-exact-batch") o.mla_head_exact_batch=serve::bounded_int(value,0,1)!=0;
        else if (a == "--bf16-gemv-exact-batch") o.bf16_gemv_exact_batch=serve::bounded_int(value,0,1)!=0;
        else if (a == "--dsa-scores-compact") o.dsa_scores_compact=serve::bounded_int(value,0,1)!=0;
        else if (a == "--dsa-partial-v2") o.dsa_partial_v2=serve::bounded_int(value,0,1);
        else if (a == "--dsa-partial-v2-min-t") o.dsa_partial_v2_min_t=serve::bounded_int(value,1,2048);
        else if (a == "--dsa-partial-v2-heads") {
            o.dsa_partial_v2_heads=serve::bounded_int(value,1,4);
            if(o.dsa_partial_v2_heads==3)throw std::invalid_argument("--dsa-partial-v2-heads must be 1, 2 or 4");
        }
        else if (a == "--kda-value-split") o.kda_value_split=serve::bounded_int(value,0,1)!=0;
        else if (a == "--stage-buffers") o.stage_buffers=serve::bounded_int(value,1,8);
        else if (a == "--batch-prefetch-t") o.batch_prefetch_t=serve::bounded_int(value,0,INT32_MAX);
        else if (a == "--prompt-trace") o.prompt_trace=serve::bounded_int(value,0,1)!=0;
        else if (a == "--layer-major-prefill") o.layer_major = serve::bounded_int(value,0,1)!=0;
        else if (a == "--prefill-group") o.prefill_group = serve::bounded_int(value,0,8);
        else if (a == "--prefill-auto") o.prefill_auto = serve::bounded_int(value,0,INT32_MAX);
        else if (a == "--layer-major-overlap") o.layer_major_overlap=serve::bounded_int(value,0,1)!=0;
        else if (a == "--prompt-host-budget-mib") o.prompt_host_mib = serve::bounded_int(value,64,8192);
        else if (a == "--mtp-min-p") o.mtp_min_p = (float) serve::number(value);
        else if (a == "--mtp-depth2") o.mtp_depth2 = serve::bounded_int(value, 0, 1) != 0;
        else if (a == "--mtp-min-p2") o.mtp_min_p2 = (float) serve::number(value);
        else if (a == "--graphs") {o.graphs=serve::bounded_int(value,0,1)!=0;o.graphs_explicit=true;}
        else if (a == "--router-doorbell") {o.doorbell=serve::bounded_int(value,0,1)!=0;o.doorbell_explicit=true;}
        else if (a == "--prefill-dense-mmq") o.prefill_dense_mmq=serve::bounded_int(value,0,1);
        else if (a == "--prefill-expert-mmq") o.prefill_expert_mmq=serve::bounded_int(value,0,1)!=0;
        else if (a == "--prefill-expert-mmq-contract") o.prefill_expert_mmq_contract=serve::bounded_int(value,0,1);
        else if (a == "--ids-doorbell") o.ids_doorbell=serve::bounded_int(value,0,1);
        else if (a == "--ids-spin-us") o.ids_spin_us=serve::bounded_int(value,0,600000000);
        else if (a == "--hit-first") o.hit_first=serve::bounded_int(value,0,2);
        else if (a == "--pf-after-launch") o.pf_after_launch=serve::bounded_int(value,0,1);
        else if (a == "--doorbell-us") o.doorbell_us=serve::bounded_int(value,0,2000);
        else if (a == "--sched-spin") o.sched_spin=serve::bounded_int(value,0,1);
        else if (a == "--dsa-select-split") o.dsa_select_split=serve::bounded_int(value,0,1);
        else if (a == "--dsa-select-chunk") {
            o.dsa_select_chunk=serve::bounded_int(value,4096,8192);
            if(o.dsa_select_chunk!=4096 && o.dsa_select_chunk!=8192)throw std::invalid_argument("--dsa-select-chunk must be 4096 or 8192");
        }
        else if (a == "--cache-policy") {                // W226 D
            if (value == "lru") o.cache_policy = 0;
            else if (value == "aged_lfu") o.cache_policy = 1;
            else throw std::invalid_argument("--cache-policy must be lru or aged_lfu");
        }
        else if (a == "--mtp-async-h2d") o.mtp_async_h2d = serve::bounded_int(value, 0, 1);   // W226 C1-a
        else if (a == "--dsa-scores-reg") o.dsa_scores_reg = serve::bounded_int(value, 0, 1);   // W229 A2
        else if (a == "--decode-summary") o.decode_summary = serve::bounded_int(value, 0, 1);   // W229 W215 Part B
        else if (a == "--mtp-draft-graph") o.mtp_draft_graph = serve::bounded_int(value, 0, 1);   // W234 C1-b
        else if (a == "--aged-reset-new-prompt") o.aged_reset_new_prompt = serve::bounded_int(value, 0, 1);   // W234 3a
        else if (a == "--prefetch") o.prefetch = serve::bounded_int(value, 0, 288);
        else if (a == "--prefetch-budget") o.budget = serve::bounded_int(value, 0, 288);
        else if (a == "--cpu-threads") o.threads = serve::bounded_int(value, 0, INT32_MAX);
        else if (a == "--fill-5090") o.fill_mib = serve::bounded_int(value, -1, INT32_MAX);
        else if (a == "--short-suffix") o.short_suffix = serve::bounded_int(value, 0, INT32_MAX);
        else if (a == "--byte-cache") {o.byte_cache=serve::bounded_int(value,0,1)!=0;o.byte_cache_explicit=true;}
        else if (a.rfind("--fast-prefill-", 0) == 0)      // GLMNEXT-26 gamma0 C3 (opt-in); GLMNEXT-83 WP5a: fast_serve_cli.hpp
            serve::fast_cli_checked(fp_optional_requested, fp_diag, [&] { serve::fast_cli_option(o, a, value); });
        else throw std::invalid_argument("unknown option " + a);
    }
    // GLMNEXT-26 gamma0 C3: no silent OFF, no partial ON (every new GLMNEXT-83 flag too: none without --fast-prefill-dll)
    // GLMNEXT-85 Option A: the vision prefix switch's environment value (the command line wins) and its precondition
    if (o.fp_any) serve::fast_cli_checked(fp_optional_requested, fp_diag, [&] {
        serve::fast_cli_vision_env(o, sparsion::getenv_prefixed("STRATA_GLM_FAST_PREFILL_VISION_PREFIX"));
        // GLMNEXT-85 Option B1: the whole-image-prompt switch's environment value (the command line wins)
        serve::fast_cli_vision_full_env(o, sparsion::getenv_prefixed("STRATA_GLM_FAST_PREFILL_VISION_FULL"));
        serve::fast_cli_resolve(o);
        serve::fast_cli_vision_check(o, o.image_prefix_reuse);
    });
    // W226: the environment's values are checked here too, before any CUDA call (the engine checks them again at open)
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_CACHE_POLICY"); v && *v && std::strcmp(v, "lru") != 0 && std::strcmp(v, "aged_lfu") != 0)
        throw std::invalid_argument("STRATA_GLM_CACHE_POLICY must be lru or aged_lfu");
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_CACHE_DECAY"); v && *v) {
        char* end = nullptr;
        const double d = std::strtod(v, &end);
        if (!end || *end || !std::isfinite(d) || d < 0.50 || d > 0.999)
            throw std::invalid_argument("STRATA_GLM_CACHE_DECAY must be a number in [0.50, 0.999]");
    }
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_MTP_ASYNC_H2D"); v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0)
        throw std::invalid_argument("STRATA_GLM_MTP_ASYNC_H2D must be 0 or 1");
    // W229: the same before any CUDA call (an explicit option wins over the environment, as in the engine)
    if (o.dsa_scores_reg < 0)
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DSA_SCORES_REG"); v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0)
            throw std::invalid_argument("STRATA_GLM_DSA_SCORES_REG must be 0 or 1");
    if (o.decode_summary < 0) {
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_DECODE_SUMMARY"); v && *v) {
            if (std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0)
                throw std::invalid_argument("STRATA_GLM_DECODE_SUMMARY must be 0 or 1");
            o.decode_summary = v[0] == '1';
        } else o.decode_summary = 0;
    }
    // W234 C1-b: the same before any CUDA call (an explicit option wins over STRATA_GLM_MTP_DRAFT_GRAPH, as in the
    // engine); the diagnostics' values are checked always (the engine does the same at open)
    if (o.mtp_draft_graph < 0)
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_MTP_DRAFT_GRAPH"); v && *v && mtp_async::parse_01(v) < 0)
            throw std::invalid_argument("STRATA_GLM_MTP_DRAFT_GRAPH must be 0 or 1");
    for (const char* name : {"STRATA_GLM_MTP_PICK_DOORBELL", "STRATA_GLM_MTP_SKIP_SYNC", "STRATA_GLM_MTP_EMBD_PIN"})
        if (const char* v = sparsion::getenv_prefixed(name); v && *v && mtp_async::parse_01(v) < 0)
            throw std::invalid_argument(std::string(name) + " must be 0 or 1");
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_MTP_PICK_US"); v && *v && mtp_async::parse_pick_us(v) < 0)
        throw std::invalid_argument("STRATA_GLM_MTP_PICK_US must be in 0..50000");
    if (o.aged_reset_new_prompt < 0)                      // W234 Part 3a: as STRATA_GLM_MTP_DRAFT_GRAPH
        if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_AGED_RESET_NEW_PROMPT"); v && *v && mtp_async::parse_01(v) < 0)
            throw std::invalid_argument("STRATA_GLM_AGED_RESET_NEW_PROMPT must be 0 or 1");
    // W234 Part 2: STRATA_GLM_V100_GRAPH=0|1 (V100Tier::open checks it again before allocating; the engine fails then)
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_V100_GRAPH"); v && *v && mtp_async::parse_01(v) < 0)
        throw std::invalid_argument("STRATA_GLM_V100_GRAPH must be 0 or 1");
    // W239 build 5 Part 2 (opt-in): the staging copy pool (the engine checks the same at open)
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_COPY_THREADS"); v && *v && parse_copy_threads(v) < 0)
        throw std::invalid_argument("STRATA_GLM_COPY_THREADS must be in 1..16");
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_COPY_NT"); v && *v && mtp_async::parse_01(v) < 0)
        throw std::invalid_argument("STRATA_GLM_COPY_NT must be 0 or 1");
    // W239 build 5 Part 1 (opt-in): moe_batch's demand staging (the engine checks the same at open)
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_MOE_BATCH_STAGE"); v && *v && mtp_async::parse_01(v) < 0)
        throw std::invalid_argument("STRATA_GLM_MOE_BATCH_STAGE must be 0 or 1");
    // W239 build 5 Part 3 (opt-in): the fast prefill's engine-side steps (the engine checks the same at open)
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_FAST_PREFILL_OPT"); v && *v && mtp_async::parse_01(v) < 0)
        throw std::invalid_argument("STRATA_GLM_FAST_PREFILL_OPT must be 0 or 1");
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_FAST_PREFILL_OPT_MASK"); v && *v && parse_fast_opt_mask(v) < 0)
        throw std::invalid_argument("STRATA_GLM_FAST_PREFILL_OPT_MASK must be in 0..15");
    if (const char* v = sparsion::getenv_prefixed("STRATA_GLM_FAST_PREFILL_POOL_MAX_MB"); v && *v && parse_fast_pool_max_mb(v) < 0)
        throw std::invalid_argument("STRATA_GLM_FAST_PREFILL_POOL_MAX_MB must be in 0..16777216 (0: no limit)");
    // W245 build 6a C1 (opt-in): the fast prefill sink's SWAR finiteness check (the engine checks the same at open)
    if (const char* v = env_or("STRATA_GLM_FAST_FINITE_SWAR", nullptr)) {   // set and not empty
        const int b = mtp_async::parse_01(v);
        if (b < 0) throw std::invalid_argument("STRATA_GLM_FAST_FINITE_SWAR must be 0 or 1");
        o.fast_finite_swar = b == 1;
    }
    // W247 build 6b C3 (opt-in): the MoE bridge decode graphs (the engine checks the same at open and logs it when ON)
    if (const char* v = env_or("STRATA_GLM_BRIDGE_GRAPH", nullptr); v && mtp_async::parse_01(v) < 0)   // set, not empty
        throw std::invalid_argument("STRATA_GLM_BRIDGE_GRAPH must be 0 or 1");
    // Opt-in KDA pointer-state-keyed decode graphs (default OFF; Engine::open checks the same value)
    {
        bool kda_keyed_req = false;
        if (!kda_graph::parse_kda_graph_keyed_env(
                sparsion::getenv_prefixed("STRATA_GLM_KDA_GRAPH_KEYED"), kda_keyed_req))
            throw std::invalid_argument("STRATA_GLM_KDA_GRAPH_KEYED must be 0 or 1");
    }
    // Build 7a B7-1 (opt-in, default OFF): fine-grained latent floor lending (the engine checks the same at open)
    // KV cache quantization (opt-in, default fp16): a bad env value refuses startup before any CUDA call
    if (const char* v = env_or("STRATA_GLM_KV_CACHE_QUANT", nullptr); v && *v) {
        int m = 0;
        if (!strata::glm::kvq::parse(v, m)) throw std::invalid_argument("STRATA_GLM_KV_CACHE_QUANT must be fp16, q8 or q4");
    }
    if (const char* v = env_or("STRATA_GLM_ELASTIC_FINE", nullptr); v && mtp_async::parse_01(v) < 0)   // set, not empty
        throw std::invalid_argument("STRATA_GLM_ELASTIC_FINE must be 0 or 1");
    // Build 7b (opt-in, default OFF): 2-speed decaying heat for aged_lfu (checked before any CUDA call)
    if (const char* v = env_or("STRATA_GLM_CACHE_TWO_SPEED", nullptr)) {
        TwoSpeedConfig ts;
        std::string ts_err;
        if (!parse_two_speed_env(v, ts, ts_err)) throw std::invalid_argument(ts_err);
        if (ts.enabled) {
            int eff_policy = o.cache_policy;
            if (eff_policy < 0) {
                const char* pv = sparsion::getenv_prefixed("STRATA_GLM_CACHE_POLICY");
                eff_policy = (pv && std::strcmp(pv, "aged_lfu") == 0) ? 1 : 0;
            }
            if (eff_policy != 1)
                throw std::invalid_argument("STRATA_GLM_CACHE_TWO_SPEED requires --cache-policy aged_lfu (or STRATA_GLM_CACHE_POLICY=aged_lfu)");
            if (!o.byte_cache)
                throw std::invalid_argument("STRATA_GLM_CACHE_TWO_SPEED requires --cache-policy aged_lfu with --byte-cache 1");
        }
    }
    // Build 7c B7-3 (opt-in, default OFF): token->expert prefetch (checked before any CUDA call)
    if (const char* v = env_or("STRATA_GLM_TOKEN_PF", nullptr)) {
        token_pf::Config tpf;
        std::string tpf_err;
        if (!token_pf::parse_env(v, tpf, tpf_err)) throw std::invalid_argument(tpf_err);
        if (tpf.enabled && !o.byte_cache)
            throw std::invalid_argument("STRATA_GLM_TOKEN_PF requires --byte-cache 1");
    }
    // GLMNEXT-32 Phase 1: --prefix-cache-ram-gib (CLI wins over env SEIDAN_PREFIX_CACHE_RAM_GIB; default 0 = OFF)
    if (o.prefix_cache_ram_gib < 0.0) {
        if (const char* v = env_or("STRATA_GLM_PREFIX_CACHE_RAM_GIB", nullptr))
            o.prefix_cache_ram_gib = parse_prefix_cache_ram_gib(v);
        else
            o.prefix_cache_ram_gib = 0.0;
    }
    // GLMNEXT-32 Phase 2 (opt-in): auto-pin / report / evict (CLI > SEIDAN_ > SPARSION_ > STRATA_GLM_).  A CLI value
    // that cannot work refuses startup; an inherited env value that cannot work (ram 0) is ignored with a WARN line.
    {
        const bool ram_on = o.prefix_cache_ram_gib > 0.0;
        auto env01 = [](const char* name, const char* shown) -> int {
            const char* v = env_or(name, nullptr);
            if (!v) return -1;
            if (std::strcmp(v, "0") == 0) return 0;
            if (std::strcmp(v, "1") == 0) return 1;
            throw std::invalid_argument(std::string(shown) + " must be 0 or 1");
        };
        if (o.prefix_cache_auto_pin == 1 && !ram_on)
            throw std::invalid_argument("--prefix-cache-auto-pin 1 requires --prefix-cache-ram-gib > 0");
        int ap = o.prefix_cache_auto_pin;
        if (ap < 0) {
            ap = env01("STRATA_GLM_PREFIX_CACHE_AUTO_PIN", "SEIDAN_PREFIX_CACHE_AUTO_PIN");
            if (ap == 1 && !ram_on) {
                std::fprintf(stderr, "WARN prefix_cache_auto_pin ignored reason=ram_gib_0\n");
                ap = 0;
            }
        }
        o.auto_pin = ap == 1;
        if (!o.auto_pin && !o.pin_cli_flag.empty())
            throw std::invalid_argument(o.pin_cli_flag + " requires --prefix-cache-auto-pin 1");
        if (o.prefix_cache_report == 1 && !ram_on)
            throw std::invalid_argument("--prefix-cache-report 1 requires --prefix-cache-ram-gib > 0");
        int rp = o.prefix_cache_report;
        if (rp < 0) {
            rp = env01("STRATA_GLM_PREFIX_CACHE_REPORT", "SEIDAN_PREFIX_CACHE_REPORT");
            if (rp == 1 && !ram_on) {
                std::fprintf(stderr, "WARN prefix_cache_report ignored reason=ram_gib_0\n");
                rp = 0;
            }
            if (rp < 0) rp = o.auto_pin ? 1 : 0;
        }
        o.cache_report = rp == 1;
        if (o.prefix_cache_evict == 1 && !ram_on)
            throw std::invalid_argument("--prefix-cache-evict lineage requires --prefix-cache-ram-gib > 0");
        if (o.prefix_cache_evict < 0)
            if (const char* v = env_or("STRATA_GLM_PREFIX_CACHE_EVICT", nullptr))
                o.prefix_cache_evict = parse_prefix_cache_evict(v, "SEIDAN_PREFIX_CACHE_EVICT");
        o.evict_lineage = ram_on && o.prefix_cache_evict == 1;
        {   // CLI > env SEIDAN_PREFIX_CACHE_KV_NATIVE > 1, only for an effective q8 / q4 KV cache mode (Engine::open's
            // rule: --kv-cache-quant, else env SEIDAN_KV_CACHE_QUANT, else fp16).  fp16: the env is not read (no effect,
            // never a startup failure); an invalid KV mode env is left to Engine::open to refuse.
            int kv_mode = strata::glm::kvq::kFp16;
            std::string kv_err;
            if (!strata::glm::kvq::resolve(o.kv_cache_quant >= 0 ? o.kv_cache_quant : strata::glm::kvq::kFp16,
                                           o.kv_cache_quant >= 0, sparsion::getenv_prefixed("STRATA_GLM_KV_CACHE_QUANT"),
                                           kv_mode, kv_err))
                kv_mode = strata::glm::kvq::kFp16;
            const char* kv_native_env = (kv_mode != strata::glm::kvq::kFp16 && o.prefix_cache_kv_native < 0)
                                            ? env_or("STRATA_GLM_PREFIX_CACHE_KV_NATIVE", nullptr)
                                            : nullptr;
            o.kv_native = resolve_prefix_cache_kv_native(o.prefix_cache_kv_native, kv_native_env, kv_mode);
        }
        if (o.auto_pin) {
            // the env's pin values only with auto-pin 1 (an inherited env never breaks a startup without it)
            static const std::pair<const char*, const char*> kPinEnv[] = {
                {"gib", "STRATA_GLM_PREFIX_CACHE_PIN_GIB"}, {"max", "STRATA_GLM_PREFIX_CACHE_PIN_MAX"},
                {"min-tokens", "STRATA_GLM_PREFIX_CACHE_PIN_MIN_TOKENS"}, {"max-suffix", "STRATA_GLM_PREFIX_CACHE_PIN_MAX_SUFFIX"},
                {"align", "STRATA_GLM_PREFIX_CACHE_PIN_ALIGN"}, {"snap-window", "STRATA_GLM_PREFIX_CACHE_PIN_SNAP_WINDOW"},
                {"first", "STRATA_GLM_PREFIX_CACHE_PIN_FIRST"}, {"first-min-suffix", "STRATA_GLM_PREFIX_CACHE_PIN_FIRST_MIN_SUFFIX"},
                {"history", "STRATA_GLM_PREFIX_CACHE_PIN_HISTORY"}, {"probation", "STRATA_GLM_PREFIX_CACHE_PIN_PROBATION"},
                {"half-life", "STRATA_GLM_PREFIX_CACHE_PIN_HALF_LIFE"}};
            auto unset = [&o](const std::string& k) {
                if (k == "gib") return o.pin_gib.empty();
                if (k == "max") return o.pin_max < 0;
                if (k == "min-tokens") return o.pin_min_tokens < 0;
                if (k == "max-suffix") return o.pin_max_suffix < 0;
                if (k == "align") return o.pin_align < 0;
                if (k == "snap-window") return o.pin_snap_window < 0;
                if (k == "first") return o.pin_first < 0;
                if (k == "first-min-suffix") return o.pin_first_min_suffix < 0;
                if (k == "history") return o.pin_history < 0;
                if (k == "probation") return o.pin_probation < 0;
                return o.pin_half_life < 0;
            };
            for (const auto& kv : kPinEnv) {
                if (!unset(kv.first)) continue;
                if (const char* v = env_or(kv.second, nullptr))
                    prefix_pin_option(o, kv.first, v, std::string("SEIDAN_") + (kv.second + 11));
            }
            if (o.pin_max < 0) o.pin_max = 4;
            // min-tokens / max-suffix / snap-window: an explicit value above --context is refused, a default is
            // clamped to it (resolve_prefix_pin_context_bounds)
            resolve_prefix_pin_context_bounds(o.context, o.pin_min_tokens, o.pin_max_suffix, o.pin_snap_window);
            if (o.pin_align < 0) o.pin_align = 64;
            if (o.pin_first < 0) o.pin_first = 1;
            if (o.pin_first_min_suffix < 0) o.pin_first_min_suffix = 32;
            if (o.pin_history < 0) o.pin_history = 16;
            if (o.pin_probation < 0) o.pin_probation = 8;
            if (o.pin_half_life < 0) o.pin_half_life = 32;
            bool is_auto = true;
            const double pin_gib = o.pin_gib.empty() ? 0.0 : parse_prefix_cache_pin_gib(o.pin_gib, is_auto);
            o.pin_budget = prefix_pin_budget_bytes(o.prefix_cache_ram_gib, is_auto, pin_gib);
            if (o.pin_budget == 0) throw std::invalid_argument("--prefix-cache-auto-pin 1: the pinned budget is 0");
        }
    }
    if (o.pack.empty() || o.cache_gib <= 0 || o.cache_gib > 1024 || o.context % 4)
        throw std::invalid_argument("--pack required; cache GiB > 0; context must be a multiple of 4");
    if(o.image_mtp && !o.mtp)throw std::invalid_argument("--image-mtp 1 requires --mtp 1");
    if(o.mla_head_batch && o.mla_head_exact_batch)throw std::invalid_argument("mla_head_batch and mla_head_exact_batch are mutually exclusive");
    if(o.prefill_auto>0 && (o.prefill_group>0 || (o.prefill_group<0 && EngineOptions{}.prefill_group!=0) ||
        o.prefill_expert_mmq || o.prefill_expert_mmq_contract!=0 || o.layer_major || o.layer_major_overlap))
        throw std::invalid_argument("--prefill-auto requires manual group/MMQ/layer-major options OFF (including group environment)");
    if(o.prefill_auto>0 && o.short_suffix>=o.prefill_auto)
        throw std::invalid_argument("--prefill-auto must exceed --short-suffix");
    if(o.layer_major_overlap && (!o.layer_major || o.mtp || o.v100!=0 || o.threads!=0 || o.prefetch!=0 ||
       o.mtp_cache_only || o.mtp_last_row_ffn || o.mla_head_batch || o.mla_head_exact_batch || o.bf16_gemv_exact_batch || o.kda_value_split || o.dsa_scores_compact || o.batch<64 || o.batch>2048 ||
       sparsion::getenv_prefixed("STRATA_GLM_NO_BATCH_PREFETCH") || sparsion::getenv_prefixed("STRATA_GLM_NO_STAGING")))
        throw std::invalid_argument("--layer-major-overlap requires B1, batch64..2048, MTP/V100/CPU/prefetch/other candidates OFF and staging");
    if(o.prefill_group>0 && o.layer_major)
        std::fprintf(stderr,"strata-glm-serve: --prefill-group with --layer-major-prefill: the group path is tried "
                            "first and the older host-residual port only sees the prompts it refuses\n");
    return o;
}
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Line {
    std::string text;
    std::shared_ptr<std::atomic<bool>> stop;
};
struct Inbox {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Line> lines;
    bool eof = false;
};
// Descriptor reads avoid holding stdin's stdio lock during exit. The detached reader owns
// its shared inbox (no stack references), so QUIT can safely leave it blocked on an open pipe.
void read_input(const std::shared_ptr<Inbox>& box) {
    std::string buf;
    auto current = std::make_shared<std::atomic<bool>>(false);
    auto line = [&](std::string text) {
        if (!text.empty() && text.back() == '\r') text.pop_back();
        if (text == "STOP") { current->store(true); return; }
        if (text == "QUIT") current->store(true);
        if (text.rfind("GEN ", 0) == 0) current = std::make_shared<std::atomic<bool>>(false);
        std::lock_guard<std::mutex> lock(box->mutex);
        box->lines.push_back({std::move(text), current});
        box->changed.notify_one();
    };
    char chunk[4096];
    for (;;) {
#ifdef _WIN32
        const int n = _read(0, chunk, sizeof chunk);
#else
        const auto n = ::read(0, chunk, sizeof chunk);
        if (n < 0 && errno == EINTR) continue;
#endif
        if (n <= 0) break;
        buf.append(chunk, size_t(n));
        for (;;) {
            const auto end = buf.find('\n');
            if (end == std::string::npos) break;
            line(buf.substr(0, end));
            buf.erase(0, end + 1);
        }
    }
    if (!buf.empty()) line(std::move(buf));
    // Pipe closure cancels an active request. Queued requests also carry this flag.
    current->store(true);
    std::lock_guard<std::mutex> lock(box->mutex);
    box->eof = true;
    box->changed.notify_one();
}
}

int main(int argc, char** argv) {
    const auto main_start = std::chrono::steady_clock::now();   // W229: proc_health uptime_s (opt-in output only)
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    _setmode(0, _O_BINARY);
    // kernels load at startup, not inside the first prompt (lazy loading put ~0.15 s into the first TTFT - Task P #3);
    // an explicit CUDA_MODULE_LOADING wins
    if (!std::getenv("CUDA_MODULE_LOADING")) _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#endif
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        const auto o = options(argc, argv);
        // GLMNEXT-87 (default OFF): parsed before any CUDA call; a value other than 0 / 1 refuses startup
        const bool cold_overlap = coldstart::overlap_enabled();
        const bool cold_double_stage = coldstart::double_stage_enabled(cold_overlap);
        auto ms_since = [](std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        };
        // stderr preserves the legacy OFF stdout protocol while exposing both switch states.
        std::fprintf(stderr,"INFO mtp_sampling_requested=%d mtp_sampling_active=%d reason=%s\n",
                     int(o.mtp_sampling),int(o.mtp && o.mtp_sampling),
                     !o.mtp_sampling?"switch_off":o.mtp?"enabled":"mtp_disabled");
        int count = 0, primary = -1;
        cuda_check(cudaGetDeviceCount(&count));
        if (o.gpu >= 0) {
            if (o.gpu >= count) throw std::invalid_argument("--gpu index out of range");
            cudaDeviceProp p{};
            cuda_check(cudaGetDeviceProperties(&p, o.gpu));
            if (p.major < 7) throw std::runtime_error("selected primary GPU requires compute capability >= 7.0");
            primary = o.gpu;
        } else {
            int best_major = -1, best_minor = -1;
            size_t best_mem = 0;
            for (int d = 0; d < count; ++d) {
                cudaDeviceProp p{};
                cuda_check(cudaGetDeviceProperties(&p, d));
                if (p.major < 7) continue;
                if (p.major > best_major ||
                    (p.major == best_major && p.minor > best_minor) ||
                    (p.major == best_major && p.minor == best_minor && p.totalGlobalMem > best_mem)) {
                    best_major = p.major;
                    best_minor = p.minor;
                    best_mem = p.totalGlobalMem;
                    primary = d;
                }
            }
        }
        if (primary < 0) throw std::runtime_error("no primary GPU with compute capability >= 7.0");
        cudaDeviceProp primary_prop{};
        cuda_check(cudaGetDeviceProperties(&primary_prop, primary));
        std::fprintf(stderr, "INFO primary_gpu=%d name=\"%s\" cc=%d.%d vram_mib=%zu\n",
                     primary, primary_prop.name, primary_prop.major, primary_prop.minor,
                     size_t(primary_prop.totalGlobalMem >> 20));
        cuda_check(cudaSetDevice(primary));
        // W219-B2b (opt-in): the primary GPU's context with cudaDeviceScheduleSpin, set before the context exists
        const bool sched_spin = o.sched_spin >= 0 ? o.sched_spin != 0 : env_is_one("STRATA_GLM_5090_SCHED_SPIN");
        if (sched_spin) cuda_check(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        cuda_check(cudaFree(nullptr));             // primary context FIRST, before portable pinned memory.
        if (sched_spin) {
            unsigned flags = 0;
            cuda_check(cudaGetDeviceFlags(&flags));
            std::fprintf(stderr, "INFO sched_spin=1 sched_flags=0x%x\n", flags);
        }
        // W219-A1: the engine reads the split select at open (its scratch); the CLI wins over the environment
        if (o.dsa_select_split >= 0) set_env("STRATA_GLM_DSA_SELECT_SPLIT", o.dsa_select_split ? "1" : "0");
        if (o.dsa_select_chunk > 0) set_env("STRATA_GLM_DSA_SELECT_CHUNK", std::to_string(o.dsa_select_chunk).c_str());
        if (o.v100) {
            const int v100_dev = V100Tier::preflight(-1, primary);
            if (v100_dev < 0) throw std::runtime_error("V100 preflight failed");
            std::fprintf(stderr, "INFO v100_secondary_gpu=%d\n", v100_dev);
            cuda_check(cudaSetDevice(primary));    // preflight may select V100; restore the primary.
        }
        std::string err;
        Model model;
        if (!model.open(o.pack, err)) throw std::runtime_error("model: " + err);
        if (o.context > model.hparams.context_length) throw std::invalid_argument("context exceeds model limit");
        // GLMNEXT-32 Phase 2 (M4): the snap boundary tokens against the vocabulary, before READY
        std::vector<int32_t> pin_boundary;
        if (o.auto_pin) {
            if (!o.pin_boundary.empty()) {
                if (!prefix_pin_boundary_ids_in_vocab(o.pin_boundary, model.hparams.vocab_size))
                    throw std::invalid_argument("--prefix-cache-pin-boundary-ids: a token id is outside the vocabulary");
                pin_boundary = o.pin_boundary;
            } else {
                for (int64_t id : model.tokenizer.eog_ids)
                    if (id >= 0 && id < model.hparams.vocab_size && id <= INT32_MAX) pin_boundary.push_back(int32_t(id));
            }
            if (pin_boundary.empty())
                std::fprintf(stderr, "INFO prefix_cache_pin boundary=none snap=off reason=no_eog_ids (align only)\n");
        }
        const auto snapshot=o.rank_combine?resolve_expert_rank(model,o.profile,err):nullptr;
        if (o.rank_combine && !snapshot) throw std::runtime_error("profile: " + err);
        const auto rank = o.rank_combine ? snapshot->global : rank_experts(model, o.profile, err);
        if (!err.empty()) throw std::runtime_error("profile: " + err);
        int v100 = o.v100 < 0 ? v100_fit_experts(model, rank, primary) : o.v100;   // -1: fill the secondary V100 (free - margin)
        if (size_t(v100) > rank.size()) throw std::invalid_argument("V100 experts exceed trunk experts");
        std::vector<std::pair<int, int>> cold(rank.begin(), rank.begin() + v100);
        coldstart::StartupMs startup_ms;                  // GLMNEXT-87 Phase 0 (always measured, one stderr line)
        startup_ms.overlap = cold_overlap;
        startup_ms.init = ms_since(main_start);
        ExpertArena arena;
        std::shared_ptr<V100Tier> v100_pre;               // GLMNEXT-87: the tier opened ahead of the engine (overlap only)
        struct CancelReadOnThrow {                        // unwinding: wake the V100 loader before its tier is joined
            ExpertArena& a; bool armed;
            ~CancelReadOnThrow() { if (armed) a.cancel("arena: startup failed"); }
        } cancel_read{arena, false};
        if (!cold_overlap) {
            if (!arena.open(model, 8, true, err, v100 ? &cold : nullptr)) throw std::runtime_error("arena: " + err);
            if (o.v100 < 0 && v100 > 0) {               // registering the arena maps it into the V100 too: count again
                const int again = v100_fit_experts(model, rank, primary);
                if (again < v100) v100 = again;
            }
        } else {
            // Cold overlap: reserve -> pin -> read (8 threads, background) -> count again -> the V100's allocations
            // and its loader (layer by layer behind the read) -> the read's end -> Engine::open, which joins the loader
            // before its last synchronize.  The pin completes before the readers start: registering pages while a
            // reader writes them can lose written bytes (pin_hot refuses to run during a read).  The pin counts do
            // not depend on the bytes, so the ranges are the same; the V100 count and selection are as above.
            if (!arena.reserve(model, err, v100 ? &cold : nullptr)) throw std::runtime_error("arena: " + err);
            arena.pin_hot();
            if (!arena.start_read(model, 8, err)) throw std::runtime_error("arena: " + err);
            cancel_read.armed = true;
            if (o.v100 < 0 && v100 > 0) {               // registering the arena maps it into the V100 too: count again
                const int again = v100_fit_experts(model, rank, primary);
                if (again < v100) v100 = again;
            }
            if (v100 > 0) {
                const V100Tier::Selection sel(rank.begin(), rank.begin() + v100);   // fill_cache's rank[0 .. N)
                std::vector<V100Tier::Format> fmts((size_t) model.hparams.main_block_count);
                for (int il = 0; il < (int) fmts.size(); ++il)
                    if (model.layers[(size_t) il].moe) fmts[(size_t) il] = V100Tier::format(model, il);
                v100_pre = std::make_shared<V100Tier>();
                v100_pre->open_async(V100Tier::find_device(primary), sel, arena, fmts, cold_double_stage ? 2 : 1);
            }
            if (!arena.wait_read(err)) throw std::runtime_error("arena: " + err);
            cancel_read.armed = false;                    // the read is complete: nothing left to cancel
            std::fprintf(stderr, "INFO cold_overlap=1 v100_double_stage=%d v100_experts=%d\n", int(cold_double_stage), v100);
        }
        startup_ms.arena_read = arena.load_seconds() * 1000;
        startup_ms.pin_hot = arena.pin_seconds() * 1000;
        EngineOptions opt;
        opt.device = primary;
        opt.context = o.context;
        opt.dsa_raw_capacity = o.dsa_raw_capacity;
        opt.arena = &arena;
        opt.vram_expert_bytes = uint64_t(o.cache_gib * 1073741824.0);
        opt.vram_fill_mib = o.fill_mib;
        opt.byte_cache=o.byte_cache;opt.byte_cache_explicit=o.byte_cache_explicit;
        opt.graphs_explicit=o.graphs_explicit;opt.router_doorbell_explicit=o.doorbell_explicit;
        opt.profile = o.profile;
        opt.rank_combine=o.rank_combine;opt.rank_snapshot=snapshot;
        opt.v100_experts = v100;
        opt.v100_tier = v100_pre;                          // GLMNEXT-87: null unless the cold overlap opened it
        opt.cpu_threads = o.threads;
        opt.max_batch = o.batch;
        opt.mtp = o.mtp;                           // greedy requests decode with self-speculation (NextN)
        opt.mtp_min_p = o.mtp_min_p;
        opt.mtp_depth2 = o.mtp_depth2;                     // three-token verifies when the second draft is likely
        opt.mtp_min_p2 = o.mtp_min_p2;
        opt.mtp_expert_cache = o.mtp_expert_cache;        // W8-VRAM opt-in (default OFF)
        opt.mtp_moe_rows = o.mtp_moe_rows;                 // W8-VRAM opt-in (0: 1152, OFF)
        opt.prompt_ring_lend = o.prompt_ring_lend;         // W8-VRAM opt-in (default OFF)
        opt.elastic_cache = o.elastic_cache;               // W14-VRAM256 opt-in (default OFF)
        if (o.kv_cache_quant >= 0) { opt.kv_cache_quant = o.kv_cache_quant; opt.kv_cache_quant_explicit = true; }   // KV quant
        if (o.cache_policy >= 0) {                         // W226 D (omitted: the env / lru)
            opt.cache_policy = o.cache_policy ? EngineOptions::CachePolicy::aged_lfu : EngineOptions::CachePolicy::lru;
            opt.cache_policy_explicit = true;
        }
        if (o.mtp_async_h2d >= 0) { opt.mtp_async_h2d = o.mtp_async_h2d != 0; opt.mtp_async_h2d_explicit = true; }   // W226 C1-a
        if (o.dsa_scores_reg >= 0) { opt.dsa_scores_reg = o.dsa_scores_reg != 0; opt.dsa_scores_reg_explicit = true; }   // W229 A2
        if (o.mtp_draft_graph >= 0) { opt.mtp_draft_graph = o.mtp_draft_graph != 0; opt.mtp_draft_graph_explicit = true; }   // W234 C1-b
        if (o.aged_reset_new_prompt >= 0) {               // W234 Part 3a
            opt.aged_reset_new_prompt = o.aged_reset_new_prompt != 0; opt.aged_reset_new_prompt_explicit = true;
        }
        for (int64_t id : model.tokenizer.eog_ids) opt.stop_tokens.push_back((int32_t) id);
        opt.graphs = o.graphs;
        opt.router_doorbell = o.doorbell;
        opt.prefetch = o.prefetch;
        opt.prefetch_budget = o.budget;
        opt.layer_major_prefill = o.layer_major;
        if(o.prefill_group>=0)opt.prefill_group=o.prefill_group;   // omitted: Engine/env default (STRATA_GLM_PREFILL_GROUP)
        opt.prefill_auto=o.prefill_auto;
        opt.layer_major_overlap = o.layer_major_overlap;
        opt.prompt_trace = o.prompt_trace;
        if (o.prefill_dense_mmq >= 0) opt.prefill_dense_mmq = (o.prefill_dense_mmq != 0);
        opt.prefill_expert_mmq=o.prefill_expert_mmq;
        opt.prefill_expert_mmq_contract=o.prefill_expert_mmq_contract;
        if(o.stage_buffers)opt.stage_buffers=o.stage_buffers;
        if(o.batch_prefetch_t)opt.batch_prefetch_t=o.batch_prefetch_t;
        opt.mla_head_batch = o.mla_head_batch;
        opt.mla_head_exact_batch=o.mla_head_exact_batch;opt.bf16_gemv_exact_batch=o.bf16_gemv_exact_batch;
        opt.dsa_scores_compact=o.dsa_scores_compact;
        opt.kda_value_split = o.kda_value_split;
        opt.mtp_last_row_ffn = o.mtp_last_row_ffn;
        opt.mtp_prompt_cache_only = o.mtp_cache_only;
        opt.mtp_images = o.image_mtp;              // GLMNEXT-52: OFF unless --image-mtp 1
        opt.image_prefix_reuse = o.image_prefix_reuse;   // W27: OFF unless --image-prefix-reuse 1
        opt.prompt_host_budget = uint64_t(o.prompt_host_mib)<<20;
        // GLMNEXT-26 gamma0 C3: a DLL that cannot be used refuses startup.  GLMNEXT-83 WP5a: with --fast-prefill-optional 1
        // a planner that cannot take the pack is a soft OFF (E1 on stderr, opt.fast_prefill left at its default = OFF)
        bool fp_planner_skipped = false;
        FastPrefillStatus fp_planner_status;
        const serve::FastCliPrint fp_diag = [](const std::string& s) { std::fprintf(stderr, "%s\n", s.c_str()); };
        std::shared_ptr<FastPlannerC2> planner;
        if (!o.fp_dll.empty()) {
            planner = std::make_shared<FastPlannerC2>();
            fp_planner_skipped = !serve::fast_cli_planner_open(o, [&](std::string& e) { return planner->open(o.pack, o.fp_faces, e); },
                                                               fp_planner_status, fp_diag);
            if (fp_planner_skipped) planner.reset();     // soft OFF: nothing of the fast prefill is kept
        }
        if (!o.fp_dll.empty() && !fp_planner_skipped) {
            FastPrefillOptions& f = opt.fast_prefill;
            f.dll_path = o.fp_dll;
            f.dll_sha256 = o.fp_sha256;
            f.api = o.fp_api;
            f.permit = o.fp_permit;
            if (!o.fp_owner.empty()) f.owner = o.fp_owner;
            if (o.fp_reserve_mib > 0) f.physical_reserve = uint64_t(o.fp_reserve_mib) << 20;
            f.faces = o.fp_faces;
            f.workspaces = o.fp_workspaces;
            if (o.fp_deadline_s > 0) f.deadline_s = o.fp_deadline_s;
            f.report_dir = o.fp_report_dir;
            f.optional = o.fp_optional == 1;             // GLMNEXT-83 WP2 / WP5a (default false: R6)
            f.max_passes = o.fp_route.max_passes;        // Phase 1/2A/2B: pass budget for tiered layout selection
            planner->set_max_passes(o.fp_route.max_passes);
            f.planner = planner;
            fastpf::ConvertOptions fco = fast_convert_options(o.fp_api, false);
            fco.fast_finite_swar = o.fast_finite_swar;   // W245 build 6a C1 (default false: the scalar check)
            if (o.fast_finite_swar)                      // W244 S1: logged here, where it takes effect (both sinks)
                std::fprintf(stderr, "strata-glm-serve: Build6 fast_finite_swar=1 (64-bit SWAR finiteness check in the fast prefill sink)\n");
            f.make_sink = fast_sink_factory_c2(fco);
            // W239 build 5 Part 3: used by the engine only with STRATA_GLM_FAST_PREFILL_OPT(_MASK) bit 0 (default OFF)
            f.make_sink_pooled = fast_sink_factory_c2_pooled(fco);
            // R7.4 Phase 2C: kv_in_place sinks (used by engine only when DLL has v3/img_v2 + fp16 KV + NextN + env ON)
            fastpf::ConvertOptions fco_kvip = fast_convert_options(o.fp_api, true);
            fco_kvip.fast_finite_swar = o.fast_finite_swar;
            f.make_sink_kv_in_place = fast_sink_factory_c2(fco_kvip);
            f.make_sink_kv_in_place_pooled = fast_sink_factory_c2_pooled(fco_kvip);
        }
        Engine engine;
        if (!engine.open(model, opt, err)) throw std::runtime_error("engine: " + err);
        if (planner && engine.fast_prefill_on()) {
            planner->set_has_chunk_iq(engine.fast_prefill_has_chunk_iq());
            planner->set_has_kv_in_place(engine.fast_prefill_has_kv_in_place());
        }
        opt.v100_tier.reset();                             // GLMNEXT-87: the engine owns the tier from here
        v100_pre.reset();
        // open succeeded but the DLL is not on: never run without it (R6), unless --fast-prefill-optional 1 skipped it
        // (the planner above, or Engine::fast_prefill_status().skipped): then no hook and O2 before READY
        const serve::FastStartup fp_startup = serve::fast_cli_after_open(o, fp_planner_skipped, fp_planner_status,
                                                                         engine.fast_prefill_on(), engine.fast_prefill_status());
        if (o.ids_doorbell >= 0 && !engine.set_switch("ids_doorbell", o.ids_doorbell != 0))
            throw std::runtime_error("engine: cannot set ids_doorbell");
        if (o.dsa_partial_v2_heads > 0 && !engine.set_knob("dsa_partial_v2_heads", o.dsa_partial_v2_heads))
            throw std::runtime_error("engine: cannot set dsa_partial_v2_heads");
        if (o.dsa_partial_v2_min_t > 0 && !engine.set_knob("dsa_partial_v2_min_t", o.dsa_partial_v2_min_t))
            throw std::runtime_error("engine: cannot set dsa_partial_v2_min_t");
        if (o.dsa_partial_v2 >= 0 && !engine.set_switch("dsa_partial_v2", o.dsa_partial_v2 != 0))
            throw std::runtime_error("engine: cannot set dsa_partial_v2");
        if (o.ids_spin_us >= 0 && !engine.set_knob("ids_spin_us", o.ids_spin_us))
            throw std::runtime_error("engine: cannot set ids_spin_us");
        if (o.hit_first >= 0 && !engine.set_knob("hit_first", o.hit_first))   // fails when open found no grp_scratch room
            throw std::runtime_error("engine: cannot set hit_first");
        if (o.pf_after_launch >= 0 && !engine.set_knob("pf_after_launch", o.pf_after_launch))   // W219-B1
            throw std::runtime_error("engine: cannot set pf_after_launch");
        if (o.doorbell_us >= 0 && !engine.set_knob("doorbell_us", o.doorbell_us))               // W219-B2a
            throw std::runtime_error("engine: cannot set doorbell_us");
        if (o.pf_after_launch >= 0 || o.doorbell_us >= 0 || o.sched_spin >= 0 || o.dsa_select_split >= 0 || o.dsa_select_chunk > 0 ||
            env_set("STRATA_GLM_PF_AFTER_LAUNCH") || env_set("STRATA_GLM_DOORBELL_US") || env_set("STRATA_GLM_5090_SCHED_SPIN") ||
            env_set("STRATA_GLM_DSA_SELECT_SPLIT") || env_set("STRATA_GLM_DSA_SELECT_CHUNK")) {
            const std::string pf = o.pf_after_launch >= 0 ? std::to_string(o.pf_after_launch) : env_or("STRATA_GLM_PF_AFTER_LAUNCH", "0");
            const std::string db = o.doorbell_us >= 0 ? std::to_string(o.doorbell_us) : env_or("STRATA_GLM_DOORBELL_US", "200");
            std::fprintf(stderr, "INFO w219 pf_after_launch=%s doorbell_us=%s sched_spin=%d dsa_select_split=%s dsa_select_chunk=%s\n",
                         pf.c_str(), db.c_str(), int(sched_spin), env_or("STRATA_GLM_DSA_SELECT_SPLIT", "0"),
                         env_or("STRATA_GLM_DSA_SELECT_CHUNK", "8192"));
        }
        const bool prompt_end_active=o.prompt_end_reuse && engine.prepare_prompt_end(err);
        if(o.prompt_end_reuse && !prompt_end_active)
            std::printf("INFO prompt_end_reuse=0 prompt_snapshot_error=%s reason=snapshot_startup_unavailable\n",engine.prompt_end_error());
        auto check_vram=[&]() {
            if(!o.min_free_vram_mib)return; // standalone default preserves prior CUDA-call sequence
            size_t free_bytes=0,total_bytes=0;cuda_check(cudaMemGetInfo(&free_bytes,&total_bytes));
            const uint64_t required=(uint64_t(o.min_free_vram_mib)+256)<<20;
            if(free_bytes<required)throw std::runtime_error("primary GPU free memory below configured minimum plus256MiB headroom");
        };
        check_vram(); // all engine allocations completed; startup failure releases this process's engine
        std::printf("INFO min_free_vram_mib=%d startup_headroom_mib=%d\n",o.min_free_vram_mib,o.min_free_vram_mib?256:0);
        std::printf("INFO engine=glm-5.3-flash-%s context=%d max_batch=%d expert_cache_mib=%llu v100_experts=%d "
                    "cpu_threads=%d prefetch=%d prefetch_budget=%d arena_mib=%llu pinned_mib=%llu device=%d graphs=%d router_doorbell=%d\n",
                    STRATA_VERSION, o.context, o.batch, (unsigned long long)(opt.vram_expert_bytes >> 20), v100,
                    o.threads, o.prefetch, o.budget, (unsigned long long)(arena.bytes() >> 20),
                    (unsigned long long)(arena.pinned_bytes() >> 20), primary, o.graphs, o.doorbell);
        if (const auto resolved=engine.rank_snapshot()) {
            std::printf("INFO rank_combine=%d profile_sha256=%s pack_metadata_sha256=%s resolved_rank_version=%s rank_N=%d rank_N_l=",
                int(engine.rank_combine()),resolved->profile_hash.c_str(),resolved->metadata_hash.c_str(),RankSnapshot::version,v100);
            const auto n=engine.rank_hosted();
            for(size_t i=0;i<n.size();++i)std::printf("%s%d",i?",":"",n[i]);std::printf("\n");
        } else std::printf("INFO rank_combine=0\n");
        auto box = std::make_shared<Inbox>();
        std::thread(read_input, box).detach();
        std::printf("INFO mla_head_exact_batch=%d\nINFO bf16_gemv_exact_batch=%d\n",int(o.mla_head_exact_batch),int(o.bf16_gemv_exact_batch));
        std::printf("INFO dsa_scores_compact=%d\n",int(o.dsa_scores_compact));
        std::printf("INFO dsa_partial_v2=%d\nINFO dsa_partial_v2_heads=%d\nINFO dsa_partial_v2_min_t=%d\n",
                    int(engine.dsa_partial_v2()),engine.dsa_partial_v2_heads(),engine.dsa_partial_v2_min_t());
        std::printf("INFO mla_head_batch=%d\n",int(o.mla_head_batch));
        std::printf("INFO kda_value_split=%d\n",int(o.kda_value_split));
        std::printf("INFO hit_first=%d\n",engine.hit_first());
        if (engine.cache_policy() == 1)                    // W226: only when active (OFF stdout unchanged)
            std::printf("INFO cache_policy=aged_lfu decay=%.3f\n", engine.cache_decay());
        if (engine.mtp_async_h2d())                        // W226 C1-a: only when active
            std::printf("INFO mtp_async_h2d=1\n");
        if (engine.dsa_scores_reg())                       // W229 A2: only when active, stderr (stdout unchanged)
            std::fprintf(stderr, "INFO dsa_scores_reg=1\n");
        if (engine.mtp_draft_graph())                      // W234 C1-b: only when active, stderr (stdout unchanged)
            std::fprintf(stderr, "INFO mtp_draft_graph=1\n");
        if (engine.aged_reset_new_prompt())                // W234 Part 3a: only when active, stderr (stdout unchanged)
            std::fprintf(stderr, "INFO aged_reset_new_prompt=1\n");
        std::printf("INFO prefill_expert_mmq=%d prefill_expert_mmq_contract=%d prefill_expert_output_changes=%d\n",
            int(engine.prefill_expert_mmq()), engine.prefill_expert_mmq_contract(),
            int(engine.prefill_expert_output_changes()));
        std::printf("INFO mtp_last_row_ffn=%d\n",int(o.mtp_last_row_ffn));
        if(o.mtp_expert_cache || o.mtp_moe_rows || o.prompt_ring_lend)   // W8-VRAM: only when an opt-in is given (OFF stdout unchanged)
            std::printf("INFO w8_vram mtp_expert_cache=%d mtp_moe_rows=%d prompt_ring_lend=%d\n",int(o.mtp_expert_cache),
                        o.mtp_moe_rows,int(o.prompt_ring_lend));
        if(o.elastic_cache)                        // W14-VRAM256: only when the opt-in is given (OFF stdout unchanged)
            std::printf("INFO w14_elastic_cache=1\n");
        if (engine.kv_cache_quant() != 0)          // KV quant: only when active, stderr (fp16 stdout/stderr unchanged)
            std::fprintf(stderr, "INFO kv_cache_quant=%s latent_row_bytes=%lld saved_bytes=%llu\n",
                         strata::glm::kvq::name(engine.kv_cache_quant()), (long long) engine.kv_latent_row_bytes(),
                         (unsigned long long) engine.kv_quant_saved_bytes());
        if (engine.elastic_fine())                 // Build 7a B7-1: only when active, stderr (OFF stdout/stderr unchanged)
            std::fprintf(stderr, "INFO elastic_fine=1\n");
        if (engine.cache_two_speed())              // Build 7b: only when active, stderr (OFF stdout/stderr unchanged)
            std::fprintf(stderr, "INFO two_speed_heat=1 d_fast=%.4f d_slow=%.4f alpha=%.4f\n",
                         engine.cache_decay_fast(), engine.cache_decay_slow(), engine.cache_alpha());
        if (engine.token_pf())                     // Build 7c B7-3: only when active, stderr (OFF stdout/stderr unchanged)
            std::fprintf(stderr, "INFO token_pf=1 layers=%d..%d budget=%d\n",
                         token_pf::kFirstLayer, token_pf::kFirstLayer + engine.token_pf_layers() - 1, engine.token_pf_budget());
        std::printf("INFO layer_major_overlap=%d\n",int(o.layer_major_overlap));
        if(o.prefill_auto==0 && (o.prefill_group>0 || engine.prefill_group()>0)) {
            // the engine halves G when the residual ring does not fit; report what is actually in use
            std::printf("INFO prefill_group_requested=%d layer_group=%d\n",o.prefill_group,engine.prefill_group());
        }
        if(o.prefill_auto>0)std::printf("INFO prefill_auto=%d reserved_layer_group=%d contract=0\n",o.prefill_auto,engine.prefill_group());
        std::printf("INFO mtp_prompt_cache_only=%d stage_buffers=%d\n",int(o.mtp_cache_only),engine.staging_buffers());
        std::printf("INFO stage_buffers_source=%s\n",o.stage_buffers?"explicit":sparsion::getenv_prefixed("STRATA_GLM_STAGE_BUFS")?"environment":"default");
        std::printf("INFO batch_prefetch_t=%d source=%s\n",engine.batch_prefetch_t(),
                    o.batch_prefetch_t?"explicit":sparsion::getenv_prefixed("STRATA_GLM_BATCH_PREFETCH_T")?"environment":"default");
        std::printf("INFO nvtx_available=%d prompt_trace=%d\n",STRATA_GLM_HAS_NVTX,int(o.prompt_trace));
        std::printf("INFO vision_input=GPI1 image_mtp=%d layer_major_prefill=%d prompt_host_budget_mib=%d\n",int(o.image_mtp),int(o.layer_major),o.prompt_host_mib);
        if(prompt_end_active)std::printf("INFO prompt_end_reuse=1 prompt_snapshot_storage=pinned_host_resident prompt_snapshot_slots=1\n");
        if(o.image_prefix_reuse)std::printf("INFO image_prefix_reuse=1 image_identity=sha256_injected_rows prompt_end_reuse=%d\n",int(prompt_end_active));
        // GLMNEXT-26 gamma0 C3: only with the opt-in (OFF stdout unchanged).  GLMNEXT-83 WP5a: ON = R6's line (+ O1 with
        // --fast-prefill-optional 1 only); skipped = O2 (INFO fast_prefill=0 fast_prefill_optional=1 fast_prefill_off_*)
        if(fp_startup.mode!=serve::FastStartupMode::Off)
            std::printf("%s\n",serve::fast_cli_startup_line(o,fp_startup).c_str());
        // GLMNEXT-85 Option B1 (--fast-prefill-vision-full 1 with the DLL on only): can the engine take an image prompt
        // through the DLL's _img_v1 entry (ready=0: every image request falls back, reason says why)
        if(fp_startup.hook() && o.fp_route.vision_full) {
            std::string why;
            const bool ready=engine.fast_prefill_images_ready(&why);
            std::printf("INFO fast_prefill_vision_full ready=%d reason=%s image_mtp=%d vision_prefix=%d\n",int(ready),
                        why.empty()?"-":why.c_str(),int(o.image_mtp),int(o.fp_route.vision_prefix));
        }
        // GLMNEXT-26 W229 (W215 Part B, --decode-summary 1 / STRATA_GLM_DECODE_SUMMARY=1 only): one stderr line per
        // request ("INFO decode_summary") and "INFO proc_health" at startup, after a cancel and every 10th request.
        // OFF: no call below runs (no cudaMemGetInfo, no handle count, no output).  The free VRAM is read only at the
        // request boundaries (outside prompt_ms / decode_ms); a failed read is cleared and reported as -1.
        const bool decode_summary = o.decode_summary > 0;
        auto free_vram_mib=[]() -> double {
            size_t f=0,t=0;
            if(cudaMemGetInfo(&f,&t)!=cudaSuccess){(void)cudaGetLastError();return -1.0;}
            return double(f)/1048576.0;
        };
        auto proc_handles=[]() -> int64_t {
#ifdef _WIN32
            DWORD h=0;
            return GetProcessHandleCount(GetCurrentProcess(),&h) ? int64_t(h) : -1;
#else
            return -1;
#endif
        };
        uint64_t req_seq=0,cum_cancels=0;
        int64_t startup_handles=-1;
        double vram_min_mib=-1.0;
        auto note_min=[&](double mib){if(mib>=0 && (vram_min_mib<0 || mib<vram_min_mib))vram_min_mib=mib;};
        auto print_proc_health=[&](const char* trigger,double free_mib,uint64_t fast_cancels) {
            const int64_t h=proc_handles();
            std::fprintf(stderr,"INFO proc_health trigger=%s req_seq=%llu cum_cancels=%llu cum_fast_cancels=%llu proc_handles=%lld "
                         "proc_handles_delta=%lld uptime_s=%lld free_vram_mib=%.1f vram_min_mib=%.1f\n",trigger,
                         (unsigned long long)req_seq,(unsigned long long)cum_cancels,(unsigned long long)fast_cancels,(long long)h,
                         (long long)(h>=0 && startup_handles>=0 ? h-startup_handles : 0),
                         (long long)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now()-main_start).count(),
                         free_mib,vram_min_mib);
        };
        if(decode_summary) {
            startup_handles=proc_handles();
            const double f=free_vram_mib();
            note_min(f);
            print_proc_health("startup",f,0);
        }
        {   // GLMNEXT-87 Phase 0: the startup's stages (stderr; stdout unchanged)
            const EngineStartupTimes et = engine.startup_times();
            startup_ms.v100_alloc = et.v100_alloc_s * 1000;
            startup_ms.v100_load = et.v100_load_s * 1000;
            startup_ms.v100_h2d = et.v100_h2d_s * 1000;
            startup_ms.dense = et.dense_s * 1000;
            startup_ms.warm = et.warm_s * 1000;
            startup_ms.nextn = et.nextn_s * 1000;
            startup_ms.fast_open = et.fast_open_s * 1000;
            startup_ms.total = ms_since(main_start);
            std::fprintf(stderr, "%s\n", coldstart::format_startup_ms(startup_ms).c_str());
        }
        if (o.auto_pin || o.cache_report) {               // GLMNEXT-32 Phase 2: before READY (server.py reads INFO until it)
            serve::PrefixCacheStartup pcs;
            pcs.auto_pin = o.auto_pin;
            pcs.report = o.cache_report;
            pcs.lineage = o.evict_lineage;
            pcs.budget_bytes = static_cast<uint64_t>(o.prefix_cache_ram_gib * 1073741824.0);
            pcs.pin_budget_bytes = o.pin_budget;
            pcs.pin_max = o.pin_max;
            pcs.pin_min_tokens = o.pin_min_tokens;
            pcs.pin_first = o.pin_first;
            pcs.pin_align = o.pin_align;
            std::printf("%s\n", serve::prefix_cache_startup_line(pcs).c_str());
        }
        std::printf("READY %d stop\n", o.context);
        serve::Sequence<Engine, StepStats>::MtpStep mtp_step;
        if (o.mtp)
            mtp_step = [&engine](int32_t token, std::vector<int32_t>& emitted, std::vector<float>& logits, StepStats& st,
                                 std::string& err, int max_emit) {
                return engine.step_mtp(token, emitted, &st, err, &logits, max_emit);
            };
        using Seq=serve::Sequence<Engine,StepStats>;
        // W27 (--image-prefix-reuse 1): the rows hashed for the reuse decision are the rows prefilled - one load per
        // request, kept here for that request only (cleared before and after every request).
        struct LoadedImages { bool valid=false; std::string path; std::vector<int32_t> ids; ImageEmbeddings images; } loaded;
        Seq::PromptStep prompt=[&](const serve::Request& req,size_t begin,std::vector<float>& logits,StepStats& st,
                                  std::string& err,const std::atomic<bool>& stop,const std::function<void(size_t,size_t)>& progress) {
            const int n=int(req.ids.size()-begin);
            if(req.vision_path.empty())return engine.prefill(req.ids.data()+begin,n,logits,&st,err,&stop,progress);
            if(!o.image_prefix_reuse) {
                auto images=serve::load_image_input(req.vision_path,req.ids,uint64_t(o.context));
                return engine.prefill_images(req.ids.data(),int(req.ids.size()),images,logits,&st,err,&stop,progress);
            }
            if(!loaded.valid || loaded.path!=req.vision_path || loaded.ids!=req.ids) {
                loaded.valid=false;
                loaded.images=serve::load_image_input(req.vision_path,req.ids,uint64_t(o.context));
                loaded.path=req.vision_path;loaded.ids=req.ids;loaded.valid=true;
            }
            const auto& all=loaded.images;
            if(begin==0)return engine.prefill_images(req.ids.data(),int(req.ids.size()),all,logits,&st,err,&stop,progress);
            const auto suffix=serve::image_suffix(all,begin,4096);   // absolute positions >= begin and their rows
            return engine.prefill_images_from(req.ids.data()+begin,n,int64_t(begin),suffix,logits,&st,err,&stop,progress);
        };
        Seq sequence(engine, o.context, o.batch, model.tokenizer.eog_ids, mtp_step,prompt);
        sequence.image_mtp=o.image_mtp;
        if(o.image_prefix_reuse) {
            sequence.image_prefix_reuse=true;
            sequence.image_spans_of=[&](const serve::Request& req) {
                loaded.valid=false;
                loaded.images=serve::load_image_input(req.vision_path,req.ids,uint64_t(o.context));
                loaded.path=req.vision_path;loaded.ids=req.ids;loaded.valid=true;
                if(loaded.images.rows.size()!=loaded.images.positions.size()*size_t(4096))
                    throw std::invalid_argument("invalid image embedding shape");
                // W93 (case 1b): the same digests as serve::image_spans, the spans hashed on up to 8 threads
                return serve::image_spans_parallel(loaded.images.positions,loaded.images.rows.data(),4096,
                    (std::min)(8u,(std::max)(1u,std::thread::hardware_concurrency()/2)));
            };
        }
        if(prompt_end_active) {
            sequence.prompt_snapshot_save=[&](std::string& err){return engine.save_prompt_end(err);};
            sequence.prompt_snapshot_restore=[&](std::string& err){return engine.restore_prompt_end(err);};
            sequence.prompt_snapshot_clear=[&]{engine.clear_prompt_end();};
            sequence.prompt_snapshot_size=[&]{return engine.prompt_end_bytes();};
            sequence.prompt_snapshot_error=[&]{return engine.prompt_end_error();};
            sequence.prompt_snapshot_fatal=[&]{return engine.prompt_end_failure_fatal();};
        }
        // GLMNEXT-32 Phase 1 (--prefix-cache-ram-gib > 0; default 0 = OFF -> zero allocations, zero hooks, zero logs)
        const uint64_t prefix_cache_budget = o.prefix_cache_ram_gib > 0.0
            ? static_cast<uint64_t>(o.prefix_cache_ram_gib * 1073741824.0)
            : 0ull;
        PrefixCacheConfig prefix_cache_cfg;              // GLMNEXT-32 Phase 2: with auto-pin 0 and lru = PrefixCache(budget)
        prefix_cache_cfg.budget_bytes = prefix_cache_budget;
        prefix_cache_cfg.lineage_evict = o.evict_lineage;
        // one latent format for the cache, the export and the estimate (fp16 engine: always 0 = F16, a no-op)
        prefix_cache_cfg.kv_quant = prefix_cache_kv_quant(o.kv_native, engine.kv_cache_quant());
        const bool pc_native = prefix_cache_cfg.kv_quant != 0;
        const PrefixExportOptions pc_export_opt{pc_native};
        if (o.auto_pin) {
            prefix_cache_cfg.pin_budget_bytes = o.pin_budget;
            prefix_cache_cfg.pin_max = size_t(o.pin_max);
            prefix_cache_cfg.probation = uint32_t(o.pin_probation);
            prefix_cache_cfg.half_life = uint32_t(o.pin_half_life);
            prefix_cache_cfg.block_hash = true;
        }
        PrefixCache prefix_cache(prefix_cache_cfg);
        const bool prefix_cache_active = prefix_cache.enabled();
        // GLMNEXT-32 Phase 2 (auto-pin only): the planner, the request clock of the pin scores (requests observed so far;
        // the current request is pin_req_seq + 1), the request ids for note_restored, and the export size estimate
        const bool pin_on = prefix_cache_active && o.auto_pin;
        PrefixPinPlannerConfig pin_planner_cfg;
        if (pin_on) {
            pin_planner_cfg.min_tokens = size_t(o.pin_min_tokens);
            pin_planner_cfg.min_gain = size_t(o.pin_min_tokens);
            pin_planner_cfg.align = size_t(o.pin_align);
            pin_planner_cfg.snap_window = size_t(o.pin_snap_window);
            pin_planner_cfg.history = size_t(o.pin_history);
            pin_planner_cfg.pin_first = o.pin_first == 1;
            pin_planner_cfg.first_min_suffix = size_t(o.pin_first_min_suffix);
            pin_planner_cfg.boundary_ids = pin_boundary;
        }
        PrefixPinPlanner pin_planner(pin_planner_cfg);
        uint64_t pin_req_seq = 0;
        const std::vector<int32_t>* pin_req_ids = nullptr;
        int64_t kda_layers = 0, mla_caches = 0;
        for (const auto& l : model.layers) {
            if (l.attention == LayerKind::Attention::KDA) { if (!l.nextn) ++kda_layers; }
            else ++mla_caches;
        }
        const PrefixExportShape pin_export_shape = prefix_export_shape(kda_layers, mla_caches, model.hparams.vocab_size,
                                                                       model.hparams.embedding_length,
                                                                       prefix_cache_latent_row_bytes(prefix_cache_cfg.kv_quant));
        auto pc_log = [&prefix_cache](const char* event, const std::string& extra, size_t len, double ms) {
            std::fprintf(stderr, "%s\n", PrefixCache::format_event_line(event, extra, prefix_cache.used_bytes(),
                                                                       prefix_cache.slots(), len, ms).c_str());
        };
        auto pc_log_demoted = [&prefix_cache, &pc_log](const std::vector<uint64_t>& ids, const char* why) {
            for (uint64_t id : ids) {
                const PrefixCacheEntry* e = prefix_cache.find_by_id(id);
                char ex[96];
                std::snprintf(ex, sizeof ex, "id=%llu class=turn reason=%s", (unsigned long long) id, why);
                pc_log("pin_demote", ex, e ? e->ids.size() : 0, 0.0);
            }
        };
        auto pc_log_evicted = [&pc_log](const std::vector<PrefixCacheEviction>& evs) {
            for (const auto& ev : evs) {
                char ex[128];
                std::snprintf(ex, sizeof ex, "id=%llu precision=%s entry_mib=%.1f", (unsigned long long) ev.id,
                              prefix_precision_name(ev.precision), double(ev.bytes) / 1048576.0);
                pc_log("evict", ex, ev.len, 0.0);
            }
        };
        // auto-pin: reserve -> export -> commit (the peak stays inside the budget); cancel on any failure
        auto pc_export_into = [&prefix_cache, &engine, &pc_log, &pc_log_demoted, &pc_log_evicted, &pin_req_seq,
                               &pin_export_shape, pc_export_opt](const std::vector<int32_t>& ids, const std::vector<float>& lg,
                                                  std::vector<PrefixImageSpan> cspans, PrefixPrecision prec,
                                                  PrefixEntryClass cls, PrefixPinOrigin origin, std::string& err) -> bool {
            const auto t0 = serve::Clock::now();
            const uint64_t now = pin_req_seq + 1;
            const char* cname = prefix_entry_class_name(cls);
            PrefixReservation rv = prefix_cache.reserve(prefix_expected_bytes(int64_t(ids.size()), pin_export_shape), cls, origin, now);
            pc_log_evicted(rv.evicted);
            pc_log_demoted(rv.demoted, "admit");
            if (rv.status != PrefixCachePutStatus::Stored) {
                char ex[128];
                std::snprintf(ex, sizeof ex, "class=%s reason=%s reserve_mib=%.1f", cname,
                              prefix_cache_put_status_name(rv.status), double(rv.bytes) / 1048576.0);
                pc_log(rv.status == PrefixCachePutStatus::SkippedPinFull ? "pin_full" :
                       rv.status == PrefixCachePutStatus::SkippedNoRoom ? "no_room" : "skip", ex, ids.size(), serve::elapsed(t0));
                return false;
            }
            {
                char ex[96];
                std::snprintf(ex, sizeof ex, "class=%s reserve_mib=%.1f", cname, double(rv.bytes) / 1048576.0);
                pc_log("reserve", ex, ids.size(), 0.0);
            }
            try {
                PrefixImage img;
                if (!engine.export_prefix(img, err, pc_export_opt)) {
                    prefix_cache.cancel(rv);
                    char ex[64];
                    std::snprintf(ex, sizeof ex, "class=%s reason=export_failed", cname);
                    pc_log("reserve_cancel", ex, ids.size(), serve::elapsed(t0));
                    return false;
                }
                img.set("tokens_sha256", prefix_tokens_sha256(ids.data(), ids.size()));
                img.set("precision", prefix_precision_name(prec));
                const auto res = prefix_cache.commit(rv, ids, std::move(cspans), lg, std::move(img), prec, now);
                const double ms = serve::elapsed(t0);
                pc_log_evicted(res.evicted);
                pc_log_demoted(res.demoted, "admit");
                if (res.overrun_bytes) {
                    char ex[96];
                    std::snprintf(ex, sizeof ex, "class=%s extra_mib=%.1f", cname, double(res.overrun_bytes) / 1048576.0);
                    pc_log("reserve_settle", ex, ids.size(), 0.0);
                }
                if (res.status == PrefixCachePutStatus::Stored || res.status == PrefixCachePutStatus::UpgradedExact) {
                    char ex[160];
                    std::snprintf(ex, sizeof ex, "id=%llu class=%s precision=%s entry_mib=%.1f", (unsigned long long) res.id,
                                  cname, prefix_precision_name(prec), double(res.entry_bytes) / 1048576.0);
                    pc_log(cls == PrefixEntryClass::Pinned ? "pin_save" : "save", ex, ids.size(), ms);
                    return true;
                }
                if (res.status == PrefixCachePutStatus::AlreadyPresent) {
                    const PrefixCacheEntry* e = prefix_cache.find_by_id(res.id);
                    return cls == PrefixEntryClass::Turn || (e && e->cls == PrefixEntryClass::Pinned);
                }
                char ex[128];
                std::snprintf(ex, sizeof ex, "class=%s reason=%s entry_mib=%.1f", cname,
                              prefix_cache_put_status_name(res.status), double(res.entry_bytes) / 1048576.0);
                pc_log(res.status == PrefixCachePutStatus::SkippedPinFull ? "pin_full" :
                       res.status == PrefixCachePutStatus::SkippedNoRoom ? "no_room" : "skip", ex, ids.size(), ms);
                return false;
            } catch (...) {                               // bad_alloc in the export / the copies: the reservation goes
                prefix_cache.cancel(rv);
                throw;
            }
        };
        if (prefix_cache_active) {
            char init_extra[128];
            std::snprintf(init_extra, sizeof init_extra, "budget_gib=%.2f budget_mib=%.1f",
                          o.prefix_cache_ram_gib, double(prefix_cache_budget) / 1048576.0);
            std::fprintf(stderr, "%s\n",
                         PrefixCache::format_event_line("init", init_extra, 0, 0, 0, 0.0).c_str());
            if (pc_native)                                // only when native is in effect (fp16: no line)
                std::fprintf(stderr, "INFO prefix_cache_kv=%s native=1 latent_row_bytes=%lld\n",
                             strata::glm::kvq::name(prefix_cache_cfg.kv_quant),
                             (long long) prefix_cache_latent_row_bytes(prefix_cache_cfg.kv_quant));
            sequence.scoped_image_prefix_reuse = true;
            // Value-captured helpers (never capture block-local lambdas by reference).
            static const auto to_cache_spans = [](const std::vector<serve::ImageSpan>& in) {
                std::vector<PrefixImageSpan> out;
                out.reserve(in.size());
                for (const auto& s : in) out.push_back(PrefixImageSpan{s.begin, s.count, s.digest});
                return out;
            };
            static const auto from_cache_spans = [](const std::vector<PrefixImageSpan>& in) {
                std::vector<serve::ImageSpan> out;
                out.reserve(in.size());
                for (const auto& s : in) out.push_back(serve::ImageSpan{s.begin, s.count, s.digest});
                return out;
            };
            sequence.prefix_cache_lookup = [&prefix_cache, &pin_req_ids, pin_on](const std::vector<int32_t>& ids,
                                                           const std::vector<serve::ImageSpan>& cur_spans,
                                                           size_t min_len) -> Seq::PrefixCacheHit {
                if (pin_on) pin_req_ids = &ids;          // GLMNEXT-32 Phase 2: note_restored on a successful restore
                const auto t0 = serve::Clock::now();
                const auto m = prefix_cache.best_match(ids, to_cache_spans(cur_spans), true, min_len);
                const double ms = serve::elapsed(t0);
                Seq::PrefixCacheHit out;
                if (!m.hit) {
                    char ex[64];
                    std::snprintf(ex, sizeof ex, "resident_reused=%zu", min_len);
                    std::fprintf(stderr, "%s\n",
                                 PrefixCache::format_event_line("miss", ex, prefix_cache.used_bytes(),
                                                                prefix_cache.slots(), ids.size(), ms).c_str());
                    return out;
                }
                out.hit = true;
                out.id = m.id;
                out.len = m.matched_len;
                out.approximate = (m.precision != PrefixPrecision::Exact);
                out.pinned = m.entry && m.entry->cls == PrefixEntryClass::Pinned;
                return out;
            };
            sequence.prefix_cache_restore = [&prefix_cache, &engine, &pin_req_ids, &pin_req_seq, &pc_log, &pc_log_demoted,
                                             pin_on](uint64_t entry_id,
                                                                     std::vector<int32_t>& out_ids,
                                                                     std::vector<float>& out_logits,
                                                                     std::vector<serve::ImageSpan>& out_spans,
                                                                     bool& out_approx,
                                                                     std::string& rerr) -> bool {
                const auto t0 = serve::Clock::now();
                const PrefixCacheEntry* e = prefix_cache.find_by_id(entry_id);
                if (!e) {
                    rerr = "prefix cache entry missing";
                    std::fprintf(stderr, "%s\n",
                                 PrefixCache::format_event_line("skip", "reason=entry_missing", prefix_cache.used_bytes(),
                                                                prefix_cache.slots(), 0, serve::elapsed(t0)).c_str());
                    return false;
                }
                if (!engine.import_prefix(e->image, rerr)) {
                    std::fprintf(stderr, "%s\n",
                                 PrefixCache::format_event_line("skip", "reason=import_failed", prefix_cache.used_bytes(),
                                                                prefix_cache.slots(), e->ids.size(), serve::elapsed(t0)).c_str());
                    return false;
                }
                out_ids = e->ids;
                out_logits = e->logits;
                out_spans = from_cache_spans(e->image_spans);
                out_approx = (e->precision != PrefixPrecision::Exact);
                const double ms = serve::elapsed(t0);
                char ex[128];
                std::snprintf(ex, sizeof ex, "id=%llu precision=%s",
                              (unsigned long long)e->id, prefix_precision_name(e->precision));
                std::fprintf(stderr, "%s\n",
                             PrefixCache::format_event_line("hit", ex, prefix_cache.used_bytes(),
                                                            prefix_cache.slots(), e->ids.size(), ms).c_str());
                if (pin_on && pin_req_ids) {             // GLMNEXT-32 Phase 2 (X3): count the restore, not the lookup
                    const bool was_pin = e->cls == PrefixEntryClass::Pinned;
                    const size_t len = e->ids.size();
                    std::vector<uint64_t> demoted;
                    const int k = prefix_cache.note_restored(entry_id, *pin_req_ids, pin_req_seq + 1, &demoted);
                    pc_log_demoted(demoted, "admit");
                    char px[96];
                    std::snprintf(px, sizeof px, "id=%llu class=%s", (unsigned long long) entry_id, was_pin ? "pin" : "turn");
                    if (k == 1) pc_log("pin_hit", px, len, 0.0);
                    else if (k == 2) pc_log("pin_promote", std::string(px) + " reason=distinct_suffix", len, 0.0);
                }
                return true;
            };
            sequence.prefix_cache_save = [&prefix_cache, &engine, &pc_export_into, pin_on, pc_export_opt](const std::vector<int32_t>& ids,
                                                                  const std::vector<float>& lg,
                                                                  const std::vector<serve::ImageSpan>& spans,
                                                                  bool approx,
                                                                  std::string& serr) -> bool {
                const auto t0 = serve::Clock::now();
                const PrefixPrecision prec = approx ? PrefixPrecision::FastPrefillApprox : PrefixPrecision::Exact;
                auto cspans = to_cache_spans(spans);
                if (prefix_cache.contains_equivalent(ids, cspans, prec, true)) return false;
                if (pin_on)                               // GLMNEXT-32 Phase 2: reserve -> export -> commit (B2-4)
                    return pc_export_into(ids, lg, std::move(cspans), prec, PrefixEntryClass::Turn, PrefixPinOrigin::None, serr);
                PrefixImage img;
                if (!engine.export_prefix(img, serr, pc_export_opt)) {
                    std::fprintf(stderr, "%s\n",
                                 PrefixCache::format_event_line("skip", "reason=export_failed", prefix_cache.used_bytes(),
                                                                prefix_cache.slots(), ids.size(), serve::elapsed(t0)).c_str());
                    return false;
                }
                img.set("tokens_sha256", prefix_tokens_sha256(ids.data(), ids.size()));
                img.set("precision", prefix_precision_name(prec));
                const auto put_res = prefix_cache.put(ids, std::move(cspans), lg, std::move(img), prec);
                const double ms = serve::elapsed(t0);
                for (const auto& ev : put_res.evicted) {
                    char ex[128];
                    std::snprintf(ex, sizeof ex, "id=%llu precision=%s entry_mib=%.1f",
                                  (unsigned long long)ev.id, prefix_precision_name(ev.precision),
                                  double(ev.bytes) / 1048576.0);
                    std::fprintf(stderr, "%s\n",
                                 PrefixCache::format_event_line("evict", ex, prefix_cache.used_bytes(),
                                                                prefix_cache.slots(), ev.len, 0.0).c_str());
                }
                if (put_res.status == PrefixCachePutStatus::Stored || put_res.status == PrefixCachePutStatus::UpgradedExact) {
                    char ex[160];
                    std::snprintf(ex, sizeof ex, "id=%llu precision=%s entry_mib=%.1f",
                                  (unsigned long long)put_res.id, prefix_precision_name(prec),
                                  double(put_res.entry_bytes) / 1048576.0);
                    std::fprintf(stderr, "%s\n",
                                 PrefixCache::format_event_line("save", ex, prefix_cache.used_bytes(),
                                                                prefix_cache.slots(), ids.size(), ms).c_str());
                    return true;
                }
                if (put_res.status == PrefixCachePutStatus::SkippedOversized) {
                    char ex[128];
                    std::snprintf(ex, sizeof ex, "reason=oversized entry_mib=%.1f", double(put_res.entry_bytes) / 1048576.0);
                    std::fprintf(stderr, "%s\n",
                                 PrefixCache::format_event_line("skip", ex, prefix_cache.used_bytes(),
                                                                prefix_cache.slots(), ids.size(), ms).c_str());
                }
                return false;
            };
            if (pin_on) {                                 // GLMNEXT-32 Phase 2: the auto-pin hooks
                sequence.pin_max_suffix = size_t(o.pin_max_suffix);
                sequence.prefix_pin_plan = [&prefix_cache, &pin_planner, &pin_req_seq, &pin_export_shape, &o](
                        const serve::Request& req, const std::vector<serve::ImageSpan>& spans, bool spans_ok,
                        size_t reused) -> Seq::PrefixPinDecision {
                    Seq::PrefixPinDecision d;
                    size_t first_image = req.ids.size();
                    bool image_ok = true;
                    if (!req.vision_path.empty()) {       // X1: only a verified image request with prefix_images_from
                        image_ok = o.image_prefix_reuse && spans_ok && !spans.empty() && spans.front().begin >= 0;
                        if (image_ok) first_image = size_t(spans.front().begin);
                    }
                    const auto cspans = to_cache_spans(spans);
                    const size_t covered = image_ok ? prefix_cache.longest_pinned_prefix(req.ids, cspans) : 0;
                    const PinPlan p = pin_planner.plan(req.ids, first_image, image_ok, reused, covered);
                    d.split = p.B;
                    d.promote_end = p.promote_end;
                    d.origin = uint8_t(p.origin);
                    d.reason = p.reason;
                    if (p.B > 0) {                        // B2-1: admission (demotions allowed) - nothing changed here
                        const uint64_t need = prefix_reserve_bytes(prefix_expected_bytes(int64_t(p.B), pin_export_shape),
                                                                   prefix_cache.config());
                        const PrefixPinAdmission adm = prefix_cache.can_admit_pin(need, p.origin, pin_req_seq + 1);
                        if (!adm.ok) { d.split = 0; d.reason = adm.reason; }
                    }
                    return d;
                };
                sequence.prefix_pin_save = [&prefix_cache, &pc_export_into, &pc_log, &pc_log_demoted, &pin_req_seq](
                        const std::vector<int32_t>& pre, const std::vector<float>& lg, bool approx, uint8_t origin,
                        std::string& err) -> bool {
                    const PrefixPrecision prec = approx ? PrefixPrecision::FastPrefillApprox : PrefixPrecision::Exact;
                    const PrefixPinOrigin org = PrefixPinOrigin(origin);
                    if (const PrefixCacheEntry* e = prefix_cache.find_equivalent(pre)) {   // (e)(ii): no export
                        if (e->cls == PrefixEntryClass::Pinned) return true;
                        if (e->precision == PrefixPrecision::Exact || prec == PrefixPrecision::FastPrefillApprox) {
                            const uint64_t id = e->id;
                            const size_t len = e->ids.size();
                            std::vector<uint64_t> demoted;
                            const bool ok = prefix_cache.promote_to_pin(id, org, pin_req_seq + 1, &demoted);
                            pc_log_demoted(demoted, "admit");
                            char ex[96];
                            std::snprintf(ex, sizeof ex, "id=%llu class=pin reason=%s", (unsigned long long) id,
                                          ok ? "equivalent_turn" : "pin_full");
                            pc_log(ok ? "pin_promote" : "pin_full", ex, len, 0.0);
                            return ok;
                        }
                    }
                    return pc_export_into(pre, lg, {}, prec, PrefixEntryClass::Pinned, org, err);
                };
                sequence.prefix_pin_promote = [&prefix_cache, &pc_log, &pc_log_demoted, &pin_req_seq](
                        const std::vector<int32_t>& ids, uint8_t origin) -> bool {
                    const PrefixCacheEntry* e = prefix_cache.find_equivalent(ids);
                    if (!e || e->cls == PrefixEntryClass::Pinned) return false;
                    const uint64_t id = e->id;
                    std::vector<uint64_t> demoted;
                    const bool ok = prefix_cache.promote_to_pin(id, PrefixPinOrigin(origin), pin_req_seq + 1, &demoted);
                    pc_log_demoted(demoted, "admit");
                    char ex[96];
                    std::snprintf(ex, sizeof ex, "id=%llu class=pin reason=%s", (unsigned long long) id, ok ? "prompt_end" : "pin_full");
                    pc_log(ok ? "pin_promote" : "pin_full", ex, ids.size(), 0.0);
                    return ok;
                };
                sequence.prefix_pin_observe = [&prefix_cache, &pin_planner, &pin_req_seq, &pin_req_ids, &pc_log_demoted, &o](
                        const serve::Request& req, const serve::Result&, const std::vector<serve::ImageSpan>& spans,
                        bool spans_ok) {
                    size_t len = req.ids.size();
                    if (!req.vision_path.empty())         // M6: an image request up to its first image, if verified
                        len = o.image_prefix_reuse && spans_ok && !spans.empty() && spans.front().begin > 0
                                  ? size_t(spans.front().begin) : 0;
                    pin_planner.observe(req.ids, len);
                    ++pin_req_seq;
                    pc_log_demoted(prefix_cache.tick_request(pin_req_seq), "probation");
                    pin_req_ids = nullptr;
                };
            }
        }
        // W8-GPUSAMP (opt-in, default OFF): STRATA_GLM_TRUNK_PICK=1 keeps the MTP verify rows on the device (the
        // decisions are those of the full rows). Not with the logits digest / byte diagnostics (they read every row).
        bool trunk_pick=false;
        if(const char* tp=sparsion::getenv_prefixed("STRATA_GLM_TRUNK_PICK"); tp && *tp && std::atoi(tp)!=0) {
            const char* reason="on";
            if(!o.mtp)reason="mtp_off";
            else if(serve::logits_digest().enabled || serve::logits_digest().bytes)reason="logits_diagnostics";
            else if(!engine.enable_trunk_pick(err))throw std::runtime_error("engine: trunk pick: "+err);
            else trunk_pick=true;
            std::fprintf(stderr,"INFO trunk_pick_requested=1 trunk_pick_active=%d reason=%s\n",int(trunk_pick),reason);
        }
        if(trunk_pick)sequence.mtp_last_logits=[&](std::vector<float>& logits) {
            std::string err;
            if(!engine.fetch_last_logits(logits,err))throw std::runtime_error(err);
        };
        if (o.mtp && o.mtp_sampling) {
            sequence.sampling_mtp=[&](int32_t token,std::vector<int32_t>& em,std::vector<float>& logits,StepStats& st,
                                     std::string& err,int max_emit,const serve::Sampling& p,uint64_t& counter) {
                Engine::MtpSampler sampler=[&](const int32_t* drafts,int count,const std::vector<float>& rows,
                                               std::vector<int32_t>& emitted) {
                    return serve::verify_sampling(drafts,count,rows,p,counter,model.tokenizer.eog_ids,emitted);
                };
                if(trunk_pick) {
                    Engine::MtpTopSampler top=[&](const int32_t* drafts,int count,const Engine::VerifierTopRow* rows,
                                                  int k,int vocab,std::vector<int32_t>& emitted) {
                        if(count<0 || count>2)throw std::runtime_error("invalid verifier rows");
                        serve::TopRow tr[3];
                        for(int i=0;i<=count;++i)tr[i]={rows[i].ids,rows[i].vals};
                        return serve::verify_sampling_top(drafts,count,tr,size_t(k),size_t(vocab),p,counter,
                                                          model.tokenizer.eog_ids,emitted);
                    };
                    return engine.step_mtp_sampling(token,em,sampler,top,&st,err,&logits,max_emit);
                }
                return engine.step_mtp_sampling(token,em,sampler,&st,err,&logits,max_emit);
            };
        }
        // B-1 stage 1: the group path lives inside Engine::prefill, so a text prompt must reach prompt_step (a long
        // one; short suffixes stay on the 3-token decode passes - Sequence::run decides by todo > short_max).
        // engine.prefill_group() is the effective G: with no ring the conventional chunk path is used either way.
        sequence.text_prompt_callback=o.layer_major || engine.prefill_group()>0;
        if(o.prefill_auto>0)sequence.text_prompt_policy=[&](const serve::Request& req,size_t reused,bool approximate) {
            const size_t todo=req.ids.size()-reused;
            const auto route=engine.prefill_auto_decision(todo,!req.vision_path.empty());
            const bool inherited_on_prefix=reused>0 && approximate;
            std::printf("INFO prefill_auto_route=%s new_tokens=%zu reused=%zu prefill_tokens=%zu threshold=%d layer_group=%d expert_mmq=%d reason=%s inherited_on_prefix=%d sequence_on_prefix=%d\n",
                route.enabled?"g4_s7b":"g0",todo,reused,todo,o.prefill_auto,route.enabled?4:0,
                int(route.enabled),route.reason,int(inherited_on_prefix),int(inherited_on_prefix || route.enabled));
            return serve::TextPromptRoute{route.enabled,route.enabled};
        };
        sequence.short_max=o.short_suffix;
        // GLMNEXT-26 gamma0 C3 (--fast-prefill-dll only): Sequence's two hooks stay empty without it
        // (GLMNEXT-83 WP5a: and only when the DLL is on - a soft OFF with --fast-prefill-optional 1 binds nothing)
        std::unique_ptr<serve::FastPromptDriver<Engine,StepStats>> fast;
        bool tried_fast=false;                     // GLMNEXT-83 WP5a: this request called fast->run (observe_current)
        if(fp_startup.hook()) {
            fast=std::make_unique<serve::FastPromptDriver<Engine,StepStats>>(engine,o.fp_route,
                [](const std::string& s){std::printf("%s\n",s.c_str());});
            // a call without a drain proof: its ERR, both streams flushed, std::_Exit - the request's buffers, the
            // engine and the expert arena are never freed while a DLL worker may still use them
            fast->set_on_broken([&engine](const std::string& m) {
                if (const int code = serve::fast_quarantine_exit_code(engine.fast_quarantined(), &m, stdout, stderr))
                    std::_Exit(code);
            });
            // an exception (std::bad_alloc included) from the fast call or the reporting after it while quarantined:
            // a fixed ERR line and std::_Exit, nothing allocated
            fast->set_on_quarantine(&serve::fast_quarantine_exit_fixed_err);
            sequence.fast_prompt_decide=[&](const serve::Request& req,size_t begin) {
                return fast->decide(req.ids,begin,!req.vision_path.empty());
            };
            sequence.fast_prompt=[&](const serve::Request& req,std::vector<float>& lg,StepStats& st,std::string& e,
                                     const std::atomic<bool>& stop,const std::function<void(size_t,size_t)>& progress) {
                tried_fast=true;
                return fast->run(req.ids,lg,st,e,stop,progress);
            };
            // GLMNEXT-85 Option A (--fast-prefill-vision-prefix 1; fast_cli_vision_check made sure image_prefix_reuse
            // is on, so the prompt step continues with prefill_images_from): an image request's text prefix
            if(o.fp_route.vision_prefix) {
                sequence.fast_vision_decide=[&](const serve::Request& req,size_t begin,size_t split) {
                    return fast->decide_vision(req.ids,begin,split);
                };
                sequence.fast_vision_prompt=[&](const serve::Request& req,size_t split,std::vector<float>& lg,StepStats& st,
                                                std::string& e,const std::atomic<bool>& stop,
                                                const std::function<void(size_t,size_t)>& progress) {
                    tried_fast=true;                       // observe_current skips this request (mixed timing)
                    return fast->run_vision(req.ids,split,lg,st,e,stop,progress);
                };
            }
            // GLMNEXT-32 Phase 2 (auto-pin): the text prefix [0, B) through the DLL (decide already answered for [0, N)),
            // and Option A at split_eff = B; observe_current skips these requests (tried_fast)
            if(pin_on) {
                sequence.pin_fast_min=size_t((std::max)(0,o.fp_route.min_tokens));
                sequence.fast_prompt_prefix=[&](const serve::Request& req,size_t B,std::vector<float>& lg,StepStats& st,std::string& e,
                                                const std::atomic<bool>& stop,const std::function<void(size_t,size_t)>& progress) {
                    tried_fast=true;
                    return fast->run_prefix(req.ids,B,lg,st,e,stop,progress);
                };
                if(o.fp_route.vision_prefix) {
                    sequence.fast_vision_pin_decide=[&](const serve::Request& req,size_t begin,size_t split) {
                        return fast->decide_vision(req.ids,begin,split,true);
                    };
                    sequence.fast_vision_pin_prompt=[&](const serve::Request& req,size_t split,std::vector<float>& lg,StepStats& st,
                                                        std::string& e,const std::atomic<bool>& stop,
                                                        const std::function<void(size_t,size_t)>& progress) {
                        tried_fast=true;
                        return fast->run_vision(req.ids,split,lg,st,e,stop,progress,true);
                    };
                }
            }
            // GLMNEXT-85 Option B1 (--fast-prefill-vision-full 1): the whole image prompt through the DLL's _img_v1 entry.
            // The rows are the request's GPI1 rows, read once into `loaded` (the same rows image_spans_of hashed with
            // --image-prefix-reuse 1); unreadable rows: decide answers 0 (images_unreadable) and the current path reports
            // the error as before.  A refusal (4) falls through to Option A when it is on.
            if(o.fp_route.vision_full) {
                sequence.fast_vision_full_decide=[&](const serve::Request& req,size_t begin) {
                    bool rows_ok=true;
                    try {
                        if(!loaded.valid || loaded.path!=req.vision_path || loaded.ids!=req.ids) {
                            loaded.valid=false;
                            loaded.images=serve::load_image_input(req.vision_path,req.ids,uint64_t(o.context));
                            loaded.path=req.vision_path;loaded.ids=req.ids;loaded.valid=true;
                        }
                    } catch(const std::exception&) {rows_ok=false;}
                    return fast->decide_vision_full(req.ids,begin,rows_ok);
                };
                sequence.fast_vision_full_prompt=[&](const serve::Request& req,std::vector<float>& lg,StepStats& st,std::string& e,
                                                     const std::atomic<bool>& stop,const std::function<void(size_t,size_t)>& progress) {
                    if(!loaded.valid || loaded.path!=req.vision_path || loaded.ids!=req.ids)return 4;   // nothing changed
                    tried_fast=true;                       // observe_current skips this request
                    return fast->run_vision_full(req.ids,loaded.images,lg,st,e,stop,progress);
                };
            }
        }
        // GLMNEXT-26 W7: STRATA_GLM_HIT_SPLIT=1 adds one INFO line before DONE (default: no new output)
        const bool hit_split=[]{const char* v=sparsion::getenv_prefixed("STRATA_GLM_HIT_SPLIT");return v && std::atoi(v)!=0;}();
        for (;;) {
            // a quarantine that reached no ERR (a request answered on another path, a continue): end before the next line
            if (engine.fast_quarantined()) serve::fast_quarantine_exit_now(false);
            Line line;
            {
                std::unique_lock<std::mutex> lock(box->mutex);
                box->changed.wait(lock, [&] { return !box->lines.empty() || box->eof; });
                if (box->lines.empty()) break;
                line = std::move(box->lines.front());
                box->lines.pop_front();
            }
            if (line.text == "QUIT") break;
            pin_req_ids = nullptr;
            // GLMNEXT-32 Phase 2 (M3): PCACHE CLEAR all|pins|turns between requests, only with auto-pin (otherwise the
            // line reaches serve::parse and answers ERR expected GEN, as before)
            if (pin_on && line.text.rfind("PCACHE ", 0) == 0) {
                std::istringstream in(line.text);
                std::string w0, w1, scope_word, extra;
                in >> w0 >> w1 >> scope_word;
                PrefixClearScope scope = PrefixClearScope::All;
                if (w1 != "CLEAR" || !parse_prefix_clear_scope(scope_word, scope) || (in >> extra)) {
                    std::printf("ERR prefix_cache_clear bad_scope\n");
                    continue;
                }
                prefix_cache.clear(scope);
                if (scope == PrefixClearScope::All) pin_planner.clear();
                const auto st = prefix_cache.stats();
                pc_log("clear", std::string("scope=") + prefix_clear_scope_name(scope), 0, 0.0);
                std::printf("%s\n", serve::prefix_cache_cleared_line(scope, st).c_str());
                continue;
            }
            try {
                const auto req = serve::parse(line.text, int(model.hparams.vocab_size), prompt_end_active || prefix_cache_active);
                check_vram(); // reject before any request cache/sequence mutation
                serve::logits_digest().reset();
                loaded=LoadedImages{};
                const double free_before=decode_summary ? free_vram_mib() : 0.0;   // W229 (opt-in only)
                tried_fast=false;
                auto r = sequence.run(req, *line.stop,
                    [](size_t read, size_t total) { std::printf("PP %zu %zu\n", read, total); },
                    [](int32_t token) { std::printf("T %d\n", token); serve::logits_digest().token(token); });
                if(fast && o.fp_route.calib) {             // GLMNEXT-83 WP5a: the current path's speed (calib 1 only)
                    const serve::FastCurrentObs x=serve::fast_cli_current_obs(req.ids.size(),r.reused,r.prompt_ms,
                        r.prompt_snapshot_save_ms+r.prefix_cache_save_ms+r.prefix_pin_save_ms,   // GLMNEXT-32 (B1-5)
                        r.prompt_snapshot_restore_ms+r.prefix_cache_restore_ms);
                    fast->observe_current(x.todo,x.prefill_only_ms,!req.vision_path.empty(),tried_fast,r.finish=="cancel");
                }
                loaded=LoadedImages{};
                if(o.prompt_end_reuse && !prompt_end_active)r.prompt_snapshot_error=engine.prompt_end_error();
                if(o.image_prefix_reuse)std::printf("INFO image_prefix_reuse reused=%zu prompt_reuse_reason=%s image_spans=%zu image_reused_spans=%zu image_id=%s image_hash_ms=%.3f\n",
                    r.reused,r.prompt_reuse_reason.c_str(),r.image_spans,r.image_reused_spans,r.image_id.c_str(),r.image_hash_ms);
                if(o.prompt_end_reuse)std::printf("INFO prompt_end_reuse=%d reused=%zu prompt_snapshot_used=%d prompt_reuse_reason=%s prompt_snapshot_saved=%d prompt_snapshot_bytes=%llu save_ms=%.3f restore_ms=%.3f prompt_snapshot_error=%s\n",
                    int(prompt_end_active),r.reused,int(r.prompt_snapshot_used),r.prompt_reuse_reason.c_str(),int(r.prompt_snapshot_saved),
                    (unsigned long long)r.prompt_snapshot_bytes,r.prompt_snapshot_save_ms,r.prompt_snapshot_restore_ms,r.prompt_snapshot_error.c_str());
                if (serve::logits_digest().enabled)
                    std::fprintf(stderr, "logits_digest fnv1a64=%016llx rows=%llu tokens=%llu\n",
                                 (unsigned long long) serve::logits_digest().hash,
                                 (unsigned long long) serve::logits_digest().rows,
                                 (unsigned long long) serve::logits_digest().tokens);
                if(hit_split)std::printf("INFO expert_split hit_5090=%llu hit_v100=%llu loads=%llu cpu=%llu hits=%llu lookups=%llu generated=%d vision=%d\n",
                    (unsigned long long)r.x_hits,(unsigned long long)r.x_v100,(unsigned long long)r.x_loads,(unsigned long long)r.x_cpu,
                    (unsigned long long)r.hits,(unsigned long long)r.lookups,r.generated,int(!req.vision_path.empty()));
                if(decode_summary) {                       // W229 (W215 Part B): stderr only, before DONE
                    const double free_after=free_vram_mib();
                    note_min(free_before);note_min(free_after);
                    if(fast && fast->min_free_call())note_min(double(fast->min_free_call())/1048576.0);
                    ++req_seq;
                    if(r.finish=="cancel")++cum_cancels;
                    std::fprintf(stderr,"INFO decode_summary gen=%d decode_ms=%.1f tok_s=%.2f rounds=%llu tok_per_round=%.3f "
                                 "mtp_acc_t1=%llu mtp_acc_t2=%llu mtp_acc_t3=%llu exp_hit=%llu exp_v100=%llu exp_miss=%llu "
                                 "nextn_miss=%llu free_vram_before_mib=%.1f free_vram_after_mib=%.1f kv_len=%lld finish=%s\n",
                                 r.generated,r.decode_ms,r.decode_ms>0 ? 1000.0*r.generated/r.decode_ms : 0.0,
                                 (unsigned long long)r.decode_passes,
                                 r.decode_passes ? double(r.generated)/double(r.decode_passes) : 0.0,
                                 (unsigned long long)r.mtp_acc_t1,(unsigned long long)r.mtp_acc_t2,(unsigned long long)r.mtp_acc_t3,
                                 (unsigned long long)(r.x_hits-r.prompt_x_hits),(unsigned long long)(r.x_v100-r.prompt_x_v100),
                                 (unsigned long long)((r.x_loads-r.prompt_x_loads)+(r.x_cpu-r.prompt_x_cpu)),
                                 (unsigned long long)r.nextn_miss,free_before,free_after,(long long)r.kv_len,r.finish.c_str());
                    if(r.finish=="cancel" || req_seq%10==0)
                        print_proc_health(r.finish=="cancel" ? "cancel" : "periodic",free_after,fast ? fast->cancels() : 0);
                }
                if(req.vision_path.empty()) {
                    std::printf("DONE %d %zu %.1f %.1f %s 0 0 %zu %llu %llu",r.generated,req.ids.size(),
                        r.prompt_ms,r.decode_ms,r.finish.c_str(),r.reused,
                        (unsigned long long)r.hits,(unsigned long long)r.lookups);
                } else std::printf("DONE %d %zu %.1f %.1f %s %llu %llu %zu %llu %llu", r.generated, req.ids.size(),
                            r.prompt_ms, r.decode_ms, r.finish.c_str(),
                            (unsigned long long)r.mtp_accepted, (unsigned long long)r.mtp_offered, r.reused,
                            (unsigned long long)r.hits, (unsigned long long)r.lookups);
                if(!req.vision_path.empty() && r.transfer_counts_available) {
                    std::printf(" h2d_bytes=%llu d2h_bytes=%llu v100_bytes=%llu prompt_h2d_bytes=%llu prompt_d2h_bytes=%llu prompt_v100_bytes=%llu",
                        (unsigned long long)r.h2d_bytes,(unsigned long long)r.d2h_bytes,(unsigned long long)r.v100_bytes,
                        (unsigned long long)r.prompt_h2d_bytes,(unsigned long long)r.prompt_d2h_bytes,(unsigned long long)r.prompt_v100_bytes);
                }
                if(o.mtp_sampling) std::printf(" mtp_sampling=%d mtp_accepted=%llu mtp_offered=%llu decode_passes=%llu",
                    int(r.mtp_sampling_used),
                    (unsigned long long)r.mtp_accepted,(unsigned long long)r.mtp_offered,(unsigned long long)r.decode_passes);
                if(o.prompt_end_reuse)std::printf(" prompt_snapshot_used=%d prompt_snapshot_saved=%d prompt_snapshot_bytes=%llu prompt_reuse_reason=%s prompt_snapshot_save_us=%llu prompt_snapshot_restore_us=%llu prompt_snapshot_error=%s",
                    int(r.prompt_snapshot_used),int(r.prompt_snapshot_saved),(unsigned long long)r.prompt_snapshot_bytes,r.prompt_reuse_reason.c_str(),
                    (unsigned long long)(r.prompt_snapshot_save_ms*1000),(unsigned long long)(r.prompt_snapshot_restore_ms*1000),r.prompt_snapshot_error.c_str());
                if(o.image_prefix_reuse)std::printf(" prompt_reuse_image_spans=%zu prompt_reuse_image_reused_spans=%zu prompt_reuse_image_id=%s prompt_reuse_image_hash_us=%llu",
                    r.image_spans,r.image_reused_spans,r.image_id.c_str(),(unsigned long long)(r.image_hash_ms*1000));
                if(o.cache_report && prefix_cache_active)  // GLMNEXT-32 Phase 2 (--prefix-cache-report 1 only)
                    std::fputs(serve::prefix_cache_done_keys(r,prefix_cache.stats()).c_str(),stdout);
                std::putchar('\n');
            } catch (const std::exception& e) {
                // quarantined: the fixed ERR and std::_Exit first - building the message below may itself throw
                if (engine.fast_quarantined()) serve::fast_quarantine_exit_now(true);
                std::string message = e.what();
                std::replace(message.begin(), message.end(), '\n', ' ');
                std::replace(message.begin(), message.end(), '\r', ' ');
                std::printf("ERR %s\n", message.c_str());
            } catch (...) {
                if (engine.fast_quarantined()) serve::fast_quarantine_exit_now(true);
                throw;
            }
        }
        // the same end for a quarantine that reached no request's ERR above (no ~Engine / ~ExpertArena after it)
        if (const int code = serve::fast_quarantine_exit_code(engine.fast_quarantined(), nullptr, stdout, stderr))
            std::_Exit(code);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seidan-serve: %s\n", e.what());
        return 2;
    }
}
