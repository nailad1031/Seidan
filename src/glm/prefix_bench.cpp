// src/glm/prefix_bench.cpp - GLMNEXT-1 W7-P0PREP: the P0 arms on one engine (the production engine's source + the
// opt-in Engine::import_prefix / export_prefix).  A separate tool: serve, engine-bench and engine-test are unchanged.
//
//   strata-glm-prefix-bench <serve options...> --prompt-ids FILE.i32 --out DIR [--case NAME] [--arms N,I,I,N]
//       [--import-prefix FILE.p0img] [--export-prefix FILE.p0img] [--teacher FILE.i32] [--teacher-len 128]
//       [--dump-logits 1] [--gen 256]
//
// serve options (same names / defaults as strata-glm-serve): --pack --profile --cache-gib --v100-experts --context
//   --max-batch --mtp --mtp-min-p --mtp-depth2 --mtp-min-p2 --prefetch --prefetch-budget --cpu-threads --fill-5090
//   --byte-cache --graphs --router-doorbell --prefill-group --rank-combine, and (W18, the W8-VRAM opt-ins, as serve)
//   --mtp-expert-cache --mtp-moe-rows --prompt-ring-lend --dsa-raw-capacity; --prompt-end-reuse / --serve are accepted
//   and ignored (the bench always prepares the one prompt-end slot).
//
// One process = one prompt.  Every arm starts from engine.reset():
//   N  prefill(ids) on this engine (the production path, e.g. the G4 group prefill)      [the reference]
//   I  import_prefix(--import-prefix) - the layer-major state; its logits pick the first token
// then, per arm: save_prompt_end -> (first N only) export_prefix -> greedy generation of --gen tokens (MTP rounds
// when --mtp 1, else step) -> restore_prompt_end -> teacher forcing: K = --teacher-len rows of full-vocabulary logits,
// row 0 = the boundary logits, row i = after feeding teacher[0, i) (98_deploy_path.md 5.1-3).  Without --teacher the
// teacher is the FIRST arm's own greedy answer (so put an N arm first); it is written to DIR/teacher.i32.
// Output (DIR, created; nothing is overwritten): report.jsonl (one line per arm), logits-<k>-<arm>.f32 [K][154880],
// gen-<k>-<arm>.i32, export.p0img copy when --export-prefix is inside DIR, stderr = the engine's log.
// A failed arm is reported (ok=false) and the next arm still runs after reset() (one failure does not stop the rest).
#include "strata/glm/arena.hpp"
#include "strata/glm/engine.hpp"
#include "strata/glm/prefix_image.hpp"
#include "strata/glm/v100_tier.hpp"
#include "serve_protocol.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

using namespace strata::glm;
namespace fs = std::filesystem;

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) out.push_back(x);
    return out;
}

struct Options {
    std::string pack, profile = "/path/to/glm53-ud-profile.bin";
    double cache_gib = 12;
    int fill_mib = 1024, v100 = -1, context = 4096, batch = 2048, prefetch = 8, budget = 1, threads = 0, prefill_group = -1;
    bool byte_cache = true, byte_cache_explicit = false, graphs = true, graphs_explicit = false;
    bool doorbell = EngineOptions{}.router_doorbell, doorbell_explicit = false, rank_combine = EngineOptions{}.rank_combine;
    bool mtp = true, mtp_depth2 = true;
    float mtp_min_p = 0.5f, mtp_min_p2 = 0.8f;
    bool mtp_expert_cache = false, prompt_ring_lend = false;   // W18: the W8-VRAM opt-ins (serve's defaults: OFF)
    int mtp_moe_rows = 0, dsa_raw_capacity = 0;
    // bench
    std::string prompt_ids, out, case_name = "case", arms = "N,I,I,N", import_path, export_path, teacher;
    int teacher_len = 128, gen = 256;
    bool dump_logits = true;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve") continue;
        if (++i == argc) throw std::invalid_argument("missing value for " + a);
        const std::string v = argv[i];
        using serve::bounded_int; using serve::number;
        if (a == "--pack") o.pack = v;
        else if (a == "--profile") o.profile = v;
        else if (a == "--cache-gib") o.cache_gib = number(v);
        else if (a == "--v100-experts") o.v100 = bounded_int(v, -1, INT32_MAX);
        else if (a == "--context") o.context = bounded_int(v, 4, INT32_MAX);
        else if (a == "--max-batch") o.batch = bounded_int(v, 1, INT32_MAX);
        else if (a == "--mtp") o.mtp = bounded_int(v, 0, 1) != 0;
        else if (a == "--mtp-min-p") o.mtp_min_p = (float) number(v);
        else if (a == "--mtp-depth2") o.mtp_depth2 = bounded_int(v, 0, 1) != 0;
        else if (a == "--mtp-min-p2") o.mtp_min_p2 = (float) number(v);
        else if (a == "--prefetch") o.prefetch = bounded_int(v, 0, 288);
        else if (a == "--prefetch-budget") o.budget = bounded_int(v, 0, 288);
        else if (a == "--cpu-threads") o.threads = bounded_int(v, 0, INT32_MAX);
        else if (a == "--fill-5090") o.fill_mib = bounded_int(v, -1, INT32_MAX);
        else if (a == "--byte-cache") { o.byte_cache = bounded_int(v, 0, 1) != 0; o.byte_cache_explicit = true; }
        else if (a == "--graphs") { o.graphs = bounded_int(v, 0, 1) != 0; o.graphs_explicit = true; }
        else if (a == "--router-doorbell") { o.doorbell = bounded_int(v, 0, 1) != 0; o.doorbell_explicit = true; }
        else if (a == "--prefill-group") o.prefill_group = bounded_int(v, 0, 8);
        else if (a == "--rank-combine") o.rank_combine = bounded_int(v, 0, 1) != 0;
        else if (a == "--mtp-expert-cache") o.mtp_expert_cache = bounded_int(v, 0, 1) != 0;   // W18 (as serve.cpp)
        else if (a == "--mtp-moe-rows") o.mtp_moe_rows = bounded_int(v, 0, 1152);
        else if (a == "--prompt-ring-lend") o.prompt_ring_lend = bounded_int(v, 0, 1) != 0;
        else if (a == "--dsa-raw-capacity") o.dsa_raw_capacity = bounded_int(v, 0, INT32_MAX);
        else if (a == "--prompt-end-reuse") (void) bounded_int(v, 0, 1);
        else if (a == "--prompt-ids") o.prompt_ids = v;
        else if (a == "--out") o.out = v;
        else if (a == "--case") o.case_name = v;
        else if (a == "--arms") o.arms = v;
        else if (a == "--import-prefix") o.import_path = v;
        else if (a == "--export-prefix") o.export_path = v;
        else if (a == "--teacher") o.teacher = v;
        else if (a == "--teacher-len") o.teacher_len = bounded_int(v, 1, 4096);
        else if (a == "--dump-logits") o.dump_logits = bounded_int(v, 0, 1) != 0;
        else if (a == "--gen") o.gen = bounded_int(v, 1, 1 << 20);
        else throw std::invalid_argument("unknown option " + a);
    }
    if (o.pack.empty() || o.prompt_ids.empty() || o.out.empty() || o.context % 4 || o.cache_gib <= 0)
        throw std::invalid_argument("--pack, --prompt-ids and --out are required; context a multiple of 4");
    for (const auto& arm : split_csv(o.arms))
        if (arm != "N" && arm != "I") throw std::invalid_argument("--arms: N or I only");
    if (o.arms.find('I') != std::string::npos && o.import_path.empty()) throw std::invalid_argument("an I arm needs --import-prefix");
    return o;
}

std::vector<int32_t> read_i32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.empty() || b.size() % 4) throw std::runtime_error(path + ": not int32 LE");
    std::vector<int32_t> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
}
void write_new(const fs::path& p, const void* data, size_t bytes) {
    if (fs::exists(p)) throw std::runtime_error("refusing to overwrite " + p.string());
    std::ofstream f(p, std::ios::binary);
    if (!f.write(static_cast<const char*>(data), std::streamsize(bytes))) throw std::runtime_error("write failed " + p.string());
}
std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) { if (c == '"' || c == '\\') o += '\\'; if (c == '\n' || c == '\r') { o += ' '; continue; } o += c; }
    return o + "\"";
}
int32_t argmax(const std::vector<float>& v) { return int32_t(std::max_element(v.begin(), v.end()) - v.begin()); }
void no_error_dialogs() {
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif
}
}  // namespace

int main(int argc, char** argv) {
    no_error_dialogs();
    if (!std::getenv("CUDA_MODULE_LOADING")) _putenv_s("CUDA_MODULE_LOADING", "EAGER");
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Options o;
    try { o = parse(argc, argv); } catch (const std::exception& e) { std::fprintf(stderr, "prefix-bench options: %s\n", e.what()); return 2; }
    try {
        const fs::path out(o.out);
        if (fs::exists(out)) throw std::runtime_error("--out exists: " + o.out);
        fs::create_directories(out);
        const auto ids = read_i32(o.prompt_ids);
        const std::string ids_sha = prefix_tokens_sha256(ids.data(), ids.size());
        std::vector<int32_t> teacher = o.teacher.empty() ? std::vector<int32_t>() : read_i32(o.teacher);
        std::printf("INFO prefix-bench %s case=%s prompt=%zu tokens sha256=%s arms=%s gen=%d teacher_len=%d\n",
                    STRATA_VERSION, o.case_name.c_str(), ids.size(), ids_sha.c_str(), o.arms.c_str(), o.gen, o.teacher_len);

        // ---- open exactly like strata-glm-serve's main() ----
        int count = 0, primary = -1;
        if (cudaGetDeviceCount(&count) != cudaSuccess) throw std::runtime_error("cudaGetDeviceCount");
        for (int d = 0; d < count; ++d) { cudaDeviceProp p{}; cudaGetDeviceProperties(&p, d); if (p.major >= 12) { primary = d; break; } }
        if (primary < 0) throw std::runtime_error("no primary GPU with compute capability >= 12");
        cudaSetDevice(primary); cudaFree(nullptr);
        if (o.v100) { if (V100Tier::preflight() < 0) throw std::runtime_error("V100 preflight failed"); cudaSetDevice(primary); }
        std::string err;
        Model model;
        if (!model.open(o.pack, err)) throw std::runtime_error("model: " + err);
        if (o.context > model.hparams.context_length) throw std::invalid_argument("context exceeds model limit");
        if (ids.size() + size_t(o.gen) + size_t(o.teacher_len) + 8 > size_t(o.context)) throw std::invalid_argument("context too small");
        for (int32_t t : ids) if (t < 0 || t >= model.hparams.vocab_size) throw std::invalid_argument("prompt id out of range");
        const auto snapshot = o.rank_combine ? resolve_expert_rank(model, o.profile, err) : nullptr;
        if (o.rank_combine && !snapshot) throw std::runtime_error("profile: " + err);
        const auto rank = o.rank_combine ? snapshot->global : rank_experts(model, o.profile, err);
        if (!err.empty()) throw std::runtime_error("profile: " + err);
        int v100 = o.v100 < 0 ? v100_fit_experts(model, rank) : o.v100;
        if (size_t(v100) > rank.size()) throw std::invalid_argument("V100 experts exceed trunk experts");
        std::vector<std::pair<int, int>> cold(rank.begin(), rank.begin() + v100);
        ExpertArena arena;
        const auto t_open = Clock::now();
        if (!arena.open(model, 8, true, err, v100 ? &cold : nullptr)) throw std::runtime_error("arena: " + err);
        if (o.v100 < 0 && v100 > 0) { const int again = v100_fit_experts(model, rank); if (again < v100) v100 = again; }
        EngineOptions opt;
        opt.device = primary; opt.context = o.context; opt.arena = &arena;
        opt.vram_expert_bytes = uint64_t(o.cache_gib * 1073741824.0); opt.vram_fill_mib = o.fill_mib;
        opt.byte_cache = o.byte_cache; opt.byte_cache_explicit = o.byte_cache_explicit;
        opt.graphs_explicit = o.graphs_explicit; opt.router_doorbell_explicit = o.doorbell_explicit;
        opt.profile = o.profile; opt.rank_combine = o.rank_combine; opt.rank_snapshot = snapshot;
        opt.mtp_expert_cache = o.mtp_expert_cache; opt.mtp_moe_rows = o.mtp_moe_rows;   // W18: as serve.cpp
        opt.prompt_ring_lend = o.prompt_ring_lend; opt.dsa_raw_capacity = o.dsa_raw_capacity;
        opt.v100_experts = v100; opt.cpu_threads = o.threads; opt.max_batch = o.batch;
        opt.mtp = o.mtp; opt.mtp_min_p = o.mtp_min_p; opt.mtp_depth2 = o.mtp_depth2; opt.mtp_min_p2 = o.mtp_min_p2;
        for (int64_t id : model.tokenizer.eog_ids) opt.stop_tokens.push_back((int32_t) id);
        opt.graphs = o.graphs; opt.router_doorbell = o.doorbell; opt.prefetch = o.prefetch; opt.prefetch_budget = o.budget;
        if (o.prefill_group >= 0) opt.prefill_group = o.prefill_group;
        Engine eng;
        if (!eng.open(model, opt, err)) throw std::runtime_error("engine: " + err);
        const bool slot = eng.prepare_prompt_end(err);
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        std::printf("INFO engine open %.1f s: context=%d v100_experts=%d cache_gib=%.2f fill=%d mtp=%d prefill_group=%d "
                    "prompt_end_slot=%d vram_free_gib=%.2f\n", ms_since(t_open) / 1e3, o.context, v100, o.cache_gib,
                    o.fill_mib, int(o.mtp), eng.prefill_group(), int(slot), fr / 1073741824.0);

        PrefixImage imported;
        double import_read_ms = 0;
        if (!o.import_path.empty()) {
            const auto t = Clock::now();
            if (!prefix_image_read(o.import_path, imported, err)) throw std::runtime_error(err);
            import_read_ms = ms_since(t);
            if (imported.get("tokens_sha256") != ids_sha) throw std::runtime_error("import image is not of this prompt (tokens_sha256)");
            if (imported.get("position") != std::to_string(ids.size())) throw std::runtime_error("import image position != prompt length");
            if (!imported.find("logits")) throw std::runtime_error("import image has no logits");
            std::printf("INFO import image %s read+verified in %.1f ms (%zu arrays, producer=%s)\n", o.import_path.c_str(),
                        import_read_ms, imported.arrays.size(), imported.get("producer").c_str());
        }

        std::ofstream report(out / "report.jsonl", std::ios::app);
        bool exported = false;
        int k = 0;
        for (const auto& arm : split_csv(o.arms)) {
            ++k;
            std::ostringstream js;
            js << "{\"case\":" << json_str(o.case_name) << ",\"arm\":\"" << arm << "\",\"rep\":" << k;
            bool ok = false;
            std::string why;
            try {
                eng.reset();
                StepStats st{};
                std::vector<float> logits0;
                const auto t_setup = Clock::now();
                double apply_ms = 0;
                if (arm == "N") {
                    if (!eng.prefill(ids.data(), int(ids.size()), logits0, &st, err)) throw std::runtime_error("prefill: " + err);
                } else {
                    const auto t = Clock::now();
                    if (!eng.import_prefix(imported, err)) throw std::runtime_error("import: " + err);
                    apply_ms = ms_since(t);
                    const PrefixArray* lg = imported.find("logits");
                    logits0.resize(lg->data.size() / 4);
                    std::memcpy(logits0.data(), lg->data.data(), lg->data.size());
                }
                const double setup_ms = ms_since(t_setup);
                if (eng.position() != int64_t(ids.size())) throw std::runtime_error("position after setup != prompt length");
                js << ",\"setup_ms\":" << setup_ms << ",\"import_read_ms\":" << (arm == "I" ? import_read_ms : 0.0)
                   << ",\"import_apply_ms\":" << apply_ms;
                const bool saved = slot && eng.save_prompt_end(err);
                if (arm == "N" && !exported && !o.export_path.empty()) {
                    PrefixImage ex;
                    const auto t = Clock::now();
                    if (!eng.export_prefix(ex, err)) throw std::runtime_error("export: " + err);
                    ex.set("tokens_sha256", ids_sha);
                    ex.set("case", o.case_name);
                    if (!prefix_image_write(o.export_path, ex, err)) throw std::runtime_error(err);
                    exported = true;
                    js << ",\"export_ms\":" << ms_since(t) << ",\"export\":" << json_str(o.export_path);
                }
                // greedy generation
                std::vector<int32_t> gen{argmax(logits0)}, em;
                std::vector<double> round_ms;
                std::vector<int> round_tok;
                int drafted = 0, accepted = 0;
                double steady_ms = 0; int steady_tokens = 0;
                std::vector<float> lg;
                while (int(gen.size()) < o.gen) {
                    const auto tr = Clock::now();
                    if (o.mtp) {
                        if (!eng.step_mtp(gen.back(), em, &st, err)) throw std::runtime_error("step_mtp: " + err);
                    } else {
                        if (!eng.step(gen.back(), lg, &st, err)) throw std::runtime_error("step: " + err);
                        em.assign(1, argmax(lg));
                    }
                    const double ms = ms_since(tr);
                    const int take = std::min<int>(int(em.size()), o.gen - int(gen.size()));
                    gen.insert(gen.end(), em.begin(), em.begin() + take);
                    if (!round_ms.empty()) { steady_ms += ms; steady_tokens += take; }   // the first round warms caches
                    round_ms.push_back(ms);
                    round_tok.push_back(take);
                    if (o.mtp) { drafted = st.drafted; accepted = st.accepted; }
                }
                const double tok_s = steady_ms > 0 ? steady_tokens / (steady_ms / 1e3) : 0;
                // the expert cache an import inherits differs from the one a prefill leaves: also the rounds after 32
                double late_ms = 0; int late_tokens = 0;
                for (size_t r = 32; r < round_ms.size(); ++r) { late_ms += round_ms[r]; late_tokens += round_tok[r]; }
                const double tok_s_late = late_ms > 0 ? late_tokens / (late_ms / 1e3) : 0;
                const std::string gen_sha = prefix_tokens_sha256(gen.data(), gen.size());
                write_new(out / ("gen-" + std::to_string(k) + "-" + arm + ".i32"), gen.data(), gen.size() * 4);
                js << ",\"first_token\":" << gen[0] << ",\"gen_tokens\":" << gen.size() << ",\"gen_sha256\":\"" << gen_sha
                   << "\",\"rounds\":" << round_ms.size() << ",\"decode_tok_s\":" << tok_s << ",\"steady_tokens\":" << steady_tokens
                   << ",\"decode_tok_s_after32\":" << tok_s_late << ",\"round_ms\":[";
                for (size_t r = 0; r < round_ms.size(); ++r) js << (r ? "," : "") << round_ms[r];
                js << "]"
                   << ",\"mtp_drafted\":" << drafted << ",\"mtp_accepted\":" << accepted
                   << ",\"mtp_acceptance\":" << (drafted ? double(accepted) / drafted : 0.0);
                if (teacher.empty()) {
                    teacher.assign(gen.begin(), gen.begin() + std::min<size_t>(gen.size(), size_t(o.teacher_len)));
                    write_new(out / "teacher.i32", teacher.data(), teacher.size() * 4);
                    js << ",\"teacher_from\":\"this arm\"";
                }
                // back to the boundary for teacher forcing
                bool restored = saved && eng.restore_prompt_end(err);
                if (!restored) {
                    eng.reset();
                    if (arm == "N") { if (!eng.prefill(ids.data(), int(ids.size()), lg, &st, err)) throw std::runtime_error("re-prefill: " + err); }
                    else if (!eng.import_prefix(imported, err)) throw std::runtime_error("re-import: " + err);
                }
                js << ",\"boundary_restore\":\"" << (restored ? "prompt_end" : "redo") << "\"";
                const int K = std::min<int>(o.teacher_len, int(teacher.size()));
                std::vector<float> rows(logits0);
                for (int i = 0; i + 1 < K; ++i) {
                    if (!eng.step(teacher[size_t(i)], lg, &st, err)) throw std::runtime_error("teacher step: " + err);
                    rows.insert(rows.end(), lg.begin(), lg.end());
                }
                const std::string rows_sha = prefix_sha256(rows.data(), rows.size() * 4);
                if (o.dump_logits) {
                    const fs::path lp = out / ("logits-" + std::to_string(k) + "-" + arm + ".f32");
                    write_new(lp, rows.data(), rows.size() * 4);
                    js << ",\"logits\":" << json_str(lp.string());
                }
                js << ",\"teacher_rows\":" << K << ",\"logits_sha256\":\"" << rows_sha << "\"";
                ok = true;
            } catch (const std::exception& e) {
                why = e.what();
                std::fprintf(stderr, "arm %d %s failed: %s\n", k, arm.c_str(), why.c_str());
            }
            js << ",\"ok\":" << (ok ? "true" : "false");
            if (!ok) js << ",\"error\":" << json_str(why);
            js << "}";
            report << js.str() << "\n"; report.flush();
            std::printf("ARM %s\n", js.str().c_str());
        }
        eng.reset();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "prefix-bench: %s\n", e.what());
        return 2;
    }
}
