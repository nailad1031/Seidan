// src/glm/fast_prefill_plan_test.cpp - host test of include/strata/glm/fast_prefill_plan.hpp (GLMNEXT-26 C2, W145).
// No GPU, no CUDA, no model open.  Reads tests/fast_prefill/vectors and, when given, the w143 lmte64 programs and a
// pack's three metadata files (never a GGUF shard).  Writes only into --tmp (one small model.tsv per case).
//
//   cl /nologo /std:c++17 /EHsc /O2 /utf-8 /W4 /I include src/glm/fast_prefill_plan_test.cpp
//   fast_prefill_plan_test [--vectors tests/fast_prefill/vectors] [--golden DIR] [--cases a,b,c] [--pack DIR] [--tmp DIR]
//     --golden  <golden-dir> (read only): p/<case>/e1/program/{program.json,model.tsv}
//     --cases   default x01_64k_back_lookup,x02_48k_front_sum_rare,x03_32k_front_twohop
//     --pack    the T rows' pack.  The golden programs' pack (program.json "pack", the poc1c pack) -> the whole model.tsv
//               must be the same bytes; another pack -> the T rows' path column is compared by file name (W134 section 7)
//
// 1. layout.py / plan2_calc.py numbers (tests/fast_prefill/make_vectors.py): v1 and v2 passes and lend at segment 0 of
//    --cache-gib 12.5 (PLAN2: 1 x 32,768 / 1 x 65,536 / 2 x 65,536 / 4 x 65,536, 7.548 / 9.957 / 10.754 / 12.347 GiB;
//    v1 5 and 820 passes), three region tables, the < 64-token fallback and its refusal.
// 2. refusals of options / arguments, the v2 program head (no iq1 row, A row 32 MiB), newline modes, ProgramWriter.
// 3. the tiny pack: load_model_table + render == program.py prepare()'s model.tsv bytes (full trunk and a subset);
//    build_model_table refuses what program.py metadata() refuses.
// 4. --golden: passes and layout == program.json, R / A / L rows == model.tsv; with --pack the T rows too.
#include "strata/glm/fast_prefill_plan.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::glm;
using namespace strata::glm::fastpf;

namespace {
int failures = 0, skips = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
void skip(const std::string& what) {
    std::printf("skip %s\n", what.c_str());
    ++skips;
}
bool slurp(const std::string& path, std::string& out) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) return false;
    std::ostringstream s;
    s << f.rdbuf();
    out = s.str();
    return !f.bad();
}
template <class F> bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}
template <class F> std::string throw_text(F f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return std::string();
}
std::string replace_once(const std::string& s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    if (at == std::string::npos) return std::string();          // the test then fails on the empty text
    std::string r = s;
    r.replace(at, from.size(), to);
    return r;
}
std::vector<std::string> lines_of(const std::string& text) {   // '\n' separated, a trailing '\r' dropped
    std::vector<std::string> v;
    size_t p = 0;
    while (p < text.size()) {
        const size_t e = text.find('\n', p);
        std::string l = text.substr(p, e == std::string::npos ? std::string::npos : e - p);
        if (!l.empty() && l.back() == '\r') l.pop_back();
        v.push_back(l);
        p = e == std::string::npos ? text.size() : e + 1;
    }
    return v;
}
std::string norm_path(std::string s) {                         // Windows path identity: '\\' == '/', case-insensitive
    for (auto& c : s) {
        if (c == '\\') c = '/';
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    while (!s.empty() && s.back() == '/') s.pop_back();
    return s;
}
std::string with_t_path_basename(const std::string& line) {    // a T row's last column -> its file name
    if (line.compare(0, 2, "T\t") != 0) return line;
    const size_t tab = line.rfind('\t');
    const size_t slash = line.find_last_of("/\\");
    if (slash == std::string::npos || slash < tab) return line;
    return line.substr(0, tab + 1) + line.substr(slash + 1);
}
uint64_t cap_from_gib(double gib) { return uint64_t(gib * double(kGiB)); }   // layout.py: int(borrow_gib * GIB)

struct PlanRow {
    int64_t n;
    size_t v1_count;
    int v1_first, v1_last;
    uint64_t v1_need, v1_arena;
    size_t v2_count;
    int v2_first, v2_last;
    uint64_t v2_need, v2_arena;
};
// make_vectors.py plan_vectors(): cap 13,415,219,200 B (1150 slots x 11,665,408 B), iq 3,359,637,504 B
const PlanRow kPlanRows[] = {
    {32768, 1, 32768, 32768, 12554781184ull, 11749474816ull, 1, 32768, 32768, 8104624640ull, 8071070208ull},
    {65536, 2, 39296, 26240, 13412612608ull, 12607306240ull, 1, 65536, 65536, 10690937344ull, 10657382912ull},
    {131072, 5, 26304, 25856, 13412441600ull, 12607135232ull, 2, 65536, 65536, 11546575360ull, 11513020928ull},
    {262144, 820, 320, 64, 13412099584ull, 12606793216ull, 4, 65536, 65536, 13257851392ull, 13224296960ull},
};
const double kPlan2LendGiB[] = {7.548, 9.957, 10.754, 12.347};   // PLAN2 / plan2_calc_out.txt lines 55-58
const uint64_t kCap = 13415219200ull;
const uint64_t kIq = 3359637504ull;

struct Reg {
    const char* name;
    uint64_t offset, bytes;
};
const Reg kV2Regions65536[] = {   // v2, tokens 65536, context 262144: arena 13224296960, ext 33554432, peak 13257851392
    {"residual", 0ull, 2147483648ull}, {"x", 2147483648ull, 536870912ull}, {"embedding", 2684354560ull, 536870912ull},
    {"y", 3221225472ull, 1073741824ull}, {"coeff", 4294967296ull, 5243392ull}, {"route", 4300210688ull, 16842752ull},
    {"iq0", 4317053440ull, 3359637504ull}, {"moe_weights", 7676690944ull, 806354944ull}, {"weights", 8483045888ull, 335544320ull},
    {"raw", 8818590208ull, 83886080ull}, {"scratch", 8902476288ull, 738197504ull}, {"meta", 9640673792ull, 8388608ull},
    {"states", 9649062400ull, 152633344ull}, {"kv", 9801695744ull, 3422601216ull}};
const Reg kV2Regions32768[] = {   // v2, tokens 32768, context 32768: arena 8071070208, ext 33554432, peak 8104624640
    {"residual", 0ull, 1073741824ull}, {"x", 1073741824ull, 268435456ull}, {"embedding", 1342177280ull, 268435456ull},
    {"y", 1610612736ull, 536870912ull}, {"coeff", 2147483648ull, 2621952ull}, {"route", 2150105600ull, 8454144ull},
    {"iq0", 2158559744ull, 3359637504ull}, {"moe_weights", 5518197248ull, 806354944ull}, {"weights", 6324552192ull, 335544320ull},
    {"raw", 6660096512ull, 83886080ull}, {"scratch", 6743982592ull, 738197504ull}, {"meta", 7482180096ull, 8388608ull},
    {"states", 7490568704ull, 152633344ull}, {"kv", 7643202048ull, 427868160ull}};
const Reg kV1Regions62791[] = {   // v1, tokens 62791, context 62792 (= w143 x01): arena 14119143424, peak 14924449792
    {"residual", 0ull, 2057535488ull}, {"x", 2057535488ull, 514383872ull}, {"embedding", 2571919360ull, 514383872ull},
    {"y", 3086303232ull, 1028767744ull}, {"coeff", 4115070976ull, 5024000ull}, {"route", 4120094976ull, 16140032ull},
    {"iq0", 4136235008ull, 3359637504ull}, {"iq1", 7495872512ull, 3359637504ull}, {"moe_weights", 10855510016ull, 806354944ull},
    {"weights", 11661864960ull, 402653184ull}, {"raw", 12064518144ull, 134217728ull}, {"scratch", 12198735872ull, 939524096ull},
    {"meta", 13138259968ull, 8388608ull}, {"states", 13146648576ull, 152633344ull}, {"kv", 13299281920ull, 819861504ull}};

template <size_t N> bool same_regions(const DeviceLayout& lay, const Reg (&want)[N]) {
    if (lay.regions.size() != N) return false;
    for (size_t i = 0; i < N; ++i)
        if (lay.regions[i].name != want[i].name || lay.regions[i].offset != want[i].offset || lay.regions[i].bytes != want[i].bytes)
            return false;
    return true;
}
std::string passes_text(const std::vector<int>& p) {
    std::string s = std::to_string(p.size()) + " x " + (p.empty() ? std::string("-") : std::to_string(p.front()));
    if (p.size() > 1) s += " (last " + std::to_string(p.back()) + ")";
    return s;
}

// ------------------------------------------------------------------------------------------------- 1. vectors
void section_vectors() {
    std::printf("-- 1. layout.py / plan2_calc.py vectors (cap %llu B, iq %llu B)\n", (unsigned long long)kCap, (unsigned long long)kIq);
    const auto layers = standard_layers();
    const auto v1 = layout_options_v1(), v2 = layout_options_v2();
    for (size_t i = 0; i < sizeof kPlanRows / sizeof kPlanRows[0]; ++i) {
        const PlanRow& r = kPlanRows[i];
        const int64_t context = int64_t(align_up(uint64_t(r.n), 4));
        const auto p1 = resident_passes(r.n, kCap, kIq, layers, v1);
        const auto l1 = device_layout(*std::max_element(p1.begin(), p1.end()), context, kIq, layers, v1);
        check(p1.size() == r.v1_count && p1.front() == r.v1_first && p1.back() == r.v1_last && l1.reserved_peak_bytes == r.v1_need &&
                  l1.arena_bytes == r.v1_arena,
              "v1 " + std::to_string(r.n) + ": " + passes_text(p1) + ", need " + std::to_string(l1.reserved_peak_bytes) + " (layout.py)");
        const auto p2 = resident_passes(r.n, kCap, kIq, layers, v2);
        const auto l2 = device_layout(*std::max_element(p2.begin(), p2.end()), context, kIq, layers, v2);
        char gib[32];
        std::snprintf(gib, sizeof gib, "%.3f", double(l2.reserved_peak_bytes) / double(kGiB));
        char want[32];
        std::snprintf(want, sizeof want, "%.3f", kPlan2LendGiB[i]);
        check(p2.size() == r.v2_count && p2.front() == r.v2_first && p2.back() == r.v2_last && l2.reserved_peak_bytes == r.v2_need &&
                  l2.arena_bytes == r.v2_arena && std::string(gib) == want,
              "v2 " + std::to_string(r.n) + ": " + passes_text(p2) + ", lend " + gib + " GiB (plan2_calc " + want + ")");
    }
    {
        const auto l = device_layout(65536, 262144, kIq, layers, v2);
        check(same_regions(l, kV2Regions65536) && l.arena_bytes == 13224296960ull && l.external_plan_bytes == 33554432ull &&
                  l.reserved_peak_bytes == 13257851392ull && !l.find("iq1"),
              "v2 regions 65536 / 262144 (no iq1, 704/320/80 MiB, 32 MiB plan)");
    }
    {
        const auto l = device_layout(32768, 32768, kIq, layers, v2);
        check(same_regions(l, kV2Regions32768) && l.arena_bytes == 8071070208ull && l.reserved_peak_bytes == 8104624640ull,
              "v2 regions 32768 / 32768");
    }
    {
        const auto l = device_layout(62791, 62792, kIq, layers);
        check(same_regions(l, kV1Regions62791) && l.arena_bytes == 14119143424ull && l.external_plan_bytes == 805306368ull &&
                  l.reserved_peak_bytes == 14924449792ull && l.tile == 1024 && l.row_window == 16384,
              "v1 regions 62791 / 62792 (= w143 x01 program.json)");
    }
    {
        const auto p = resident_passes(100, 9972211456ull, kIq, layers);
        check(p == std::vector<int>({37, 37, 26}), "fallback below 64 tokens: 100 tokens -> 37, 37, 26");
        const std::string e = throw_text([&] { resident_passes(100, 9969840127ull, kIq, layers); });
        check(e == "resident fixed allocations + one token exceed borrowed VRAM", "one token does not fit -> refused (" + e + ")");
    }
}

// ------------------------------------------------------------------------------------------------- 2. refusals
void section_refusals() {
    std::printf("-- 2. refusals, program head, newline, ProgramWriter\n");
    const auto layers = standard_layers();
    check(throws([&] { device_layout(0, 4, kIq, layers); }), "device_layout: 0 tokens");
    check(throws([&] { device_layout(65537, 65540, kIq, layers); }), "device_layout: 65,537 tokens");
    check(throws([&] { device_layout(10, 8, kIq, layers); }), "device_layout: context < tokens");
    check(throws([&] { device_layout(10, 14, kIq, layers); }), "device_layout: context % 4");
    check(throws([&] { device_layout(10, 12, 0, layers); }), "device_layout: iq_bytes 0");
    LayoutOptions o;
    o.faces = 3;
    check(throws([&] { device_layout(10, 12, kIq, layers, o); }), "options: faces 3");
    o = LayoutOptions{};
    o.plan_bytes = 16 * kMiB;
    check(throws([&] { device_layout(10, 12, kIq, layers, o); }), "options: plan_bytes 16 MiB");
    o = LayoutOptions{};
    o.row_window = 0;
    check(throws([&] { device_layout(10, 12, kIq, layers, o); }), "options: row_window 0");
    o = LayoutOptions{};
    o.tile = 1025;
    check(throws([&] { device_layout(10, 12, kIq, layers, o); }), "options: tile 1025");
    o = LayoutOptions{};
    o.scratch = 0;
    check(throws([&] { device_layout(10, 12, kIq, layers, o); }), "options: scratch 0");
    check(throws([&] { resident_passes(0, kCap, kIq, layers); }), "resident_passes: 0 tokens");
    check(throws([&] { check_selected({}); }) && throws([&] { check_selected({1, 0}); }) && throws([&] { check_selected({0, 45}); }) &&
              throws([&] { check_selected({3, 3}); }) && !throws([&] { check_selected({0, 7, 44}); }),
          "selected layers: empty / unsorted / 45 / repeated refused");
    {   // the v2 head: iq1 row absent, A row with one 32 MiB workspace; v1 keeps iq1 and 24 x 32 MiB
        const auto l2 = device_layout(65536, 262144, kIq, layers, layout_options_v2());
        const auto h2 = model_head_rows(l2, layers, all_main_layers());
        bool iq1 = false;
        for (const auto& s : h2) iq1 = iq1 || s.compare(0, 6, "R\tiq1\t") == 0;
        check(!iq1 && h2.size() == 1 + 14 + 1 + 45 && h2[15] == "A\t13224296960\t33554432\t1024\t16384" && h2[0] == "PI_PREFILL_MODEL_V2" &&
                  h2[16] == "L\t0\t1\t1" && h2[19] == "L\t3\t0\t0" && h2[60] == "L\t44\t1\t0",
              "v2 head: 14 R rows (no iq1), A 13224296960 33554432 1024 16384, L rows");
        const auto l1 = device_layout(62791, 62792, kIq, layers);
        const auto h1 = model_head_rows(l1, layers, all_main_layers());
        check(h1.size() == 1 + 15 + 1 + 45 && h1[8] == "R\tiq1\t7495872512\t3359637504" && h1[16] == "A\t14119143424\t805306368\t1024\t16384",
              "v1 head: iq1 row, A 14119143424 805306368 1024 16384");
    }
#ifdef _WIN32
    check(std::string(newline_chars(Newline::python_text)) == "\r\n", "python_text newline on Windows = CRLF (Path.write_text)");
#else
    check(std::string(newline_chars(Newline::python_text)) == "\n", "python_text newline elsewhere = LF");
#endif
    check(std::string(newline_chars(Newline::lf)) == "\n" && std::string(newline_chars(Newline::crlf)) == "\r\n", "lf / crlf newline");
    {
        ProgramWriter none;
        const auto r = none.plan(100, kCap);
        check(!r.ok && !r.err.empty() && !none.ready(), "ProgramWriter without a table: plan refused (" + r.err + ")");
        std::string err;
        check(!none.write_program("unused.tsv", r, err), "ProgramWriter: a refused plan is not written");
    }
}

// ------------------------------------------------------------------------------------------------- 3. tiny pack
void section_tiny(const std::string& vectors, const std::string& tmp) {
    std::printf("-- 3. tiny pack (%s)\n", vectors.c_str());
    ModelTable t;
    std::string err;
    const bool loaded = load_model_table(vectors + "/tinypack", t, err);
    check(loaded, "load_model_table(tinypack) " + err);
    if (!loaded) return;
    check(t.iq_bytes == 13000 && t.layers.size() == 45 && t.tensors.size() == 18, "iq_bytes 13000 (L11 4000+4000+5000; L45 not counted), 45 layers, 18 tensors");
    check(t.tensors.size() == 18 && t.tensors[3].name == "blk.0.attn_norm.weight" && t.tensors[3].offset == 7 &&
              t.tensors[3].path == "D:/AI/\xE3\x83\xA2\xE3\x83\x87\xE3\x83\xAB/tiny/tiny-00002-of-00002.gguf",
          "a repeated name keeps its first slot with the last row's values (dict); \\u escapes -> UTF-8 path");
    int k1 = 0, k2 = 0;
    for (const auto& x : t.tensors) {
        if (x.kind == 1) ++k1;
        if (x.kind == 2) ++k2;
    }
    check(k1 == 5 && k2 == 1 && tensor_kind("blk.3.ffn_gate_exps.weight") == 0 && tensor_kind("blk.45.nextn.eh_proj.weight") == 1,
          "kind(): 5 control (1), 1 router (2)");
    check(t.sha256_model_json.size() == 64 && t.sha256_tensors_tsv.size() == 64 && t.sha256_experts_tsv.size() == 64, "pack header sha256 x 3");

    const ProgramWriter w(t, layout_options_v1());
    const auto plan = w.plan(100, cap_from_gib(15.0));
    check(plan.ok && plan.passes == std::vector<int>({100}) && plan.arena_bytes == 2451806208ull && plan.plan_bytes == 805306368ull &&
              plan.need_bytes == 2451806208ull + 805306368ull,
          "plan(100 tokens, 15 GiB): 1 x 100, arena 2451806208 (program.json)");
    std::string want;
    check(slurp(vectors + "/tinypack_program/model.tsv", want), "read tinypack_program/model.tsv (program.py prepare)");
    const std::string got = plan.ok ? render_model_tsv(t, plan.layout, all_main_layers()) : std::string();
    check(!want.empty() && got == want, "full trunk: render == program.py model.tsv bytes (" + std::to_string(got.size()) + " / " +
                                            std::to_string(want.size()) + " B, python_text newline)");
    std::string pj;
    if (slurp(vectors + "/tinypack_program/program.json", pj)) {
        bool same = false;
        try {
            const auto j = json::parse(pj);
            const auto& ps = j.at("passes").items;
            same = ps.size() == 1 && json::as_int64(ps[0]) == 100 &&
                   uint64_t(json::as_int64(j.at("layout").at("arena_bytes"))) == plan.arena_bytes &&
                   json::as_string(j.at("pack_header_sha256").at("glm_tensors.tsv")) == t.sha256_tensors_tsv &&
                   json::as_string(j.at("pack_header_sha256").at("glm_model.json")) == t.sha256_model_json &&
                   json::as_string(j.at("pack_header_sha256").at("glm_experts.tsv")) == t.sha256_experts_tsv;
        } catch (const std::exception&) { same = false; }
        check(same, "program.json: passes, arena, pack header sha256 x 3");
    } else {
        check(false, "read tinypack_program/program.json");
    }
    {   // a layer subset (program.py selected=): the layout counts only the selected layers, blk.45 rows stay
        const std::vector<int> sel = {0, 1, 2, 3, 7, 11, 44};
        const auto layers = select_layers(t.layers, sel);
        const auto passes = resident_passes(100, cap_from_gib(15.0), t.iq_bytes, layers);
        const auto lay = device_layout(*std::max_element(passes.begin(), passes.end()), 100, t.iq_bytes, layers);
        std::string want_sel;
        check(slurp(vectors + "/tinypack_program_sel/model.tsv", want_sel), "read tinypack_program_sel/model.tsv");
        const std::string got_sel = render_model_tsv(t, lay, sel);
        check(passes == std::vector<int>({100}) && lay.arena_bytes == 2316226560ull && !want_sel.empty() && got_sel == want_sel,
              "selected 0,1,2,3,7,11,44: render == program.py model.tsv bytes");
    }
    if (!tmp.empty() && plan.ok) {
        const std::string path = tmp + "/fast_prefill_plan_test_tiny.model.tsv";
        std::string e2, back;
        check(w.write_program(path, plan, e2) && slurp(path, back) && back == want, "write_program -> file == program.py bytes (" + path + ")");
    } else {
        skip("write_program file check (no --tmp)");
    }
    {   // refusals: program.py metadata()'s messages
        std::string mj, tt, ex;
        const bool ok = slurp(vectors + "/tinypack/glm_model.json", mj) && slurp(vectors + "/tinypack/glm_tensors.tsv", tt) &&
                        slurp(vectors + "/tinypack/glm_experts.tsv", ex);
        check(ok, "read the tiny pack files");
        auto refusal = [&](const std::string& m, const std::string& ts) {
            if (m.empty() || ts.empty()) return std::string("(edit target not found)");
            return throw_text([&] { build_model_table("tiny", m, ts, ex); });
        };
        check(throw_text([&] { build_model_table("tiny", mj, tt, ex); }).empty(), "build_model_table: the tiny pack itself is accepted");
        struct Case { const char* label; std::string model, tsv; const char* want; };
        const Case cases[] = {
            {"expert_count 256", replace_once(mj, "\"expert_count\": 288", "\"expert_count\": 256"), tt,
             "unsupported fixed kernel dimension: expert_count"},
            {"main_block_count 44", replace_once(mj, "\"main_block_count\": 45", "\"main_block_count\": 44"), tt,
             "unsupported full model dimensions"},
            {"kda_gate_lower_bound -4", replace_once(mj, "\"kda_gate_lower_bound\": -5.0", "\"kda_gate_lower_bound\": -4.0"), tt,
             "unsupported model hyperparameter: kda_gate_lower_bound"},
            {"33 KDA layers", replace_once(mj, "\"attention_head_count_kv\": [\n   0,", "\"attention_head_count_kv\": [\n   2,"), tt,
             "34 KDA / 11 MLA required"},
            {"unknown shard", mj, replace_once(tt, "tiny-00001-of-00002.gguf\t38432", "tiny-00009-of-00002.gguf\t38432"),
             "glm_tensors.tsv: unknown shard tiny-00009-of-00002.gguf"},
            {"bad integer", mj, replace_once(tt, "\t38432\t", "\t38x32\t"), "invalid integer: '38x32'"},
            {"tab in a shard path", replace_once(mj, "tiny\\\\tiny-00001", "tiny\\\\ti\\tny-00001"), tt, "invalid tensor path"},
        };
        for (const auto& c : cases) {
            const std::string e = refusal(c.model, c.tsv);
            check(e == c.want, std::string("refused: ") + c.label + " -> " + e);
        }
        check(!refusal(replace_once(mj, "\"version\": 1,", "\"version\": 1, \"version\": 1,"), tt).empty(), "refused: duplicate JSON key");
        check(!refusal(mj, replace_once(tt, "output.weight", "\"output.weight\"")).empty(), "refused: csv-quoted TSV cell");
        check(!refusal(mj, replace_once(tt, "\t2\r\ntoken_embd", "\t2\tx\r\ntoken_embd")).empty(), "refused: a TSV row with an extra cell");
    }
}

// ------------------------------------------------------------------------------------------------- 4. golden
void section_golden(const std::string& golden, const std::vector<std::string>& cases, const std::string& pack, const std::string& tmp) {
    std::printf("-- 4. golden programs (%s)\n", golden.c_str());
    ModelTable table;
    bool have_table = false;
    if (!pack.empty()) {
        std::string err;
        have_table = load_model_table(pack, table, err);
        check(have_table, "load_model_table(" + pack + ") " + err + (have_table ? " iq_bytes " + std::to_string(table.iq_bytes) : std::string()));
    } else {
        skip("T rows (no --pack)");
    }
    for (const auto& c : cases) {
        const std::string dir = golden + "/p/" + c + "/e1/program";
        std::string pj, tsv;
        if (!slurp(dir + "/program.json", pj) || !slurp(dir + "/model.tsv", tsv)) { check(false, c + ": read program.json / model.tsv"); continue; }
        try {
            const auto j = json::parse(pj);
            const int64_t n = json::as_int64(j.at("source_fixture").at("tokens"));
            const double gib = json::as_double(j.at("borrow_gib"));
            const uint64_t cap = cap_from_gib(gib);
            std::vector<int> want_passes;
            for (const auto& v : j.at("passes").items) want_passes.push_back(int(json::as_int64(v)));
            const auto& jl = j.at("layout");
            check(json::as_string(j.at("model_sha256")) == prefix_sha256(tsv.data(), tsv.size()), c + ": model.tsv sha256 == program.json model_sha256");
            // the layer table and the IQ face: from the pack, else from the golden's own L rows and iq0 region
            const auto lines = lines_of(tsv);
            std::vector<Layer> layers;
            for (const auto& l : lines)
                if (l.compare(0, 2, "L\t") == 0) {
                    const auto f = detail::split(l, '\t');
                    if (f.size() == 4) layers.push_back(Layer{int(detail::py_int(f[1])), f[2] == "1", f[3] == "1"});
                }
            uint64_t iq = uint64_t(json::as_int64(jl.at("regions").at("iq0").at("bytes")));
            if (have_table) {
                bool same_layers = table.layers.size() == layers.size();
                for (size_t i = 0; same_layers && i < layers.size(); ++i)
                    same_layers = table.layers[i].index == layers[i].index && table.layers[i].kda == layers[i].kda && table.layers[i].dense == layers[i].dense;
                check(same_layers && align_up(table.iq_bytes) == iq, c + ": pack layers == L rows, align(iq_bytes) == iq0 region (" +
                                                                         std::to_string(table.iq_bytes) + ")");
                layers = table.layers;
                iq = table.iq_bytes;
            }
            const auto passes = resident_passes(n, cap, iq, layers);
            check(passes == want_passes, c + ": passes " + passes_text(passes) + " == program.json (n " + std::to_string(n) + ", borrow_gib " +
                                             std::to_string(gib) + ")");
            const auto lay = device_layout(*std::max_element(passes.begin(), passes.end()), int64_t(align_up(uint64_t(n), 4)), iq, layers);
            bool same = lay.tokens == json::as_int64(jl.at("tokens")) && lay.context == json::as_int64(jl.at("context")) &&
                        lay.arena_bytes == uint64_t(json::as_int64(jl.at("arena_bytes"))) &&
                        lay.external_plan_bytes == uint64_t(json::as_int64(jl.at("external_plan_bytes"))) &&
                        lay.reserved_peak_bytes == uint64_t(json::as_int64(jl.at("reserved_peak_bytes"))) &&
                        lay.tile == json::as_int64(jl.at("tile")) && lay.row_window == json::as_int64(jl.at("row_window")) &&
                        lay.regions.size() == jl.at("regions").fields.size();
            for (const auto& r : lay.regions) {
                const auto* g = jl.at("regions").find(r.name);
                same = same && g && uint64_t(json::as_int64(g->at("offset"))) == r.offset && uint64_t(json::as_int64(g->at("bytes"))) == r.bytes;
            }
            check(same, c + ": layout (15 regions, arena " + std::to_string(lay.arena_bytes) + ", peak " + std::to_string(lay.reserved_peak_bytes) +
                            ") == program.json");
            const auto head = model_head_rows(lay, layers, all_main_layers());
            bool head_same = lines.size() > head.size();
            for (size_t i = 0; head_same && i < head.size(); ++i) head_same = lines[i] == head[i];
            size_t crlf = 0, lf = 0;
            for (size_t i = 0; i < tsv.size(); ++i)
                if (tsv[i] == '\n') {
                    ++lf;
                    if (i && tsv[i - 1] == '\r') ++crlf;
                }
            check(head_same, c + ": magic + R + A + L rows (" + std::to_string(head.size()) + " lines) == model.tsv; golden newline " +
                                 (crlf == lf ? "CRLF" : crlf ? "mixed" : "LF") + " x " + std::to_string(lf));
            if (!have_table) continue;
            const std::string mine = render_model_tsv(table, lay, all_main_layers());
            const bool same_pack = norm_path(json::as_string(j.at("pack"))) == norm_path(pack);
            if (same_pack) {
                check(mine == tsv, c + ": whole model.tsv == golden bytes (the golden's pack; " + std::to_string(mine.size()) + " B)");
                const auto& hs = j.at("pack_header_sha256");
                check(json::as_string(hs.at("glm_model.json")) == table.sha256_model_json &&
                          json::as_string(hs.at("glm_tensors.tsv")) == table.sha256_tensors_tsv &&
                          json::as_string(hs.at("glm_experts.tsv")) == table.sha256_experts_tsv,
                      c + ": pack header sha256 x 3 == program.json");
            } else {
                const auto a = lines_of(mine);
                bool norm_same = a.size() == lines.size();
                size_t path_diff = 0;
                for (size_t i = 0; norm_same && i < a.size(); ++i) {
                    norm_same = with_t_path_basename(a[i]) == with_t_path_basename(lines[i]);
                    if (a[i] != lines[i]) ++path_diff;
                }
                check(norm_same, c + ": model.tsv == golden with the T path column compared by file name (another pack: " +
                                     std::to_string(path_diff) + " rows differ only in the directory)");
            }
            if (!tmp.empty()) {
                const std::string path = tmp + "/fast_prefill_plan_test_" + c + ".model.tsv";
                std::string err, back;
                check(write_model_tsv(path, table, lay, all_main_layers(), err) && slurp(path, back) && back == mine, c + ": write_model_tsv -> " + path);
            }
        } catch (const std::exception& e) {
            check(false, c + ": exception " + e.what());
        }
    }
    std::printf("  section 4 done\n");
}

// ------------------------------------------------------------------------------------------------- 5. Phase 1 + 2A/2B
void section_lowmem_and_chunk_iq(const std::string& vectors, const std::string& tmp) {
    std::printf("-- 5. Phase 1 + 2A/2B tiered low-memory & chunk-IQ planner\n");
    const auto layers = standard_layers();
    const uint64_t kIqQ2 = 2831155200ull;       // real UD-IQ2_XXS pack L11 max (288 * 9,830,400)
    const uint64_t kIqQ3 = 3359637504ull;       // real UD-IQ3_XXS pack L11 max (288 * 11,665,408)
    const uint64_t kCap32 = kCap;               // 13.415 GB (32GB RTX 5090 --cache-gib 12.5)
    const uint64_t kCap24 = 6442450944ull;      // 6.442 GB (6.00 GiB, 24GB GPU)
    const uint64_t kCap16 = cap_from_gib(3.9);  // 4.188 GB (3.90 GiB, 16GB GPU --cache-gib 3.9)

    // Helper: make a ModelTable with exact real-pack iq_bytes
    auto make_table = [&](uint64_t iq_bytes) {
        ModelTable t;
        t.pack = "synthetic";
        t.layers = layers;
        t.iq_bytes = iq_bytes;
        return t;
    };
    const ProgramWriter wq2(make_table(kIqQ2), layout_options_v2());
    const ProgramWriter wq3(make_table(kIqQ3), layout_options_v2());

    // 5.1. 32GB (13.42 GB) keeps Tier 0 (v2_default) 100% unchanged for both Q2 and Q3 up to 256K
    for (int64_t n : {int64_t(16384), int64_t(32768), int64_t(65536), int64_t(131072), int64_t(262144)}) {
        const auto r2 = wq2.plan_tiered(n, kCap32, true, 8, 0);
        const auto r3 = wq3.plan_tiered(n, kCap32, true, 8, 0);
        const auto legacy3 = wq3.plan(n, kCap32, layout_options_v2());
        check(r2.ok && r2.tier == "v2_default" && r2.iq_chunk == 0 && r2.layout.tile == 1024 && r2.layout.row_window == 16384,
              "32GB Q2 " + std::to_string(n) + " keeps Tier 0 (v2_default, iq_chunk=0)");
        check(r3.ok && r3.tier == "v2_default" && r3.iq_chunk == 0 && r3.arena_bytes == legacy3.arena_bytes &&
                  r3.passes == legacy3.passes,
              "32GB Q3 " + std::to_string(n) + " keeps Tier 0 bit-exact with legacy v2");
    }

    // 5.2. 24GB (6.44 GB) 100K & 128K: Tier 1 works on old DLLs, Tier 2 brings passes down to 3-5
    {
        // 100K Q2 without chunk_iq: Tier 0 would be 50 passes; Tier 1a (lowmem_v2_mid) fits in 12 passes,
        // Tier 1b (lowmem_v2_min) fits in 10 passes!
        const auto r100_old12 = wq2.plan_tiered(100800, kCap24, false, 12, 0);
        check(r100_old12.ok && r100_old12.iq_chunk == 0 && r100_old12.tier == "lowmem_v2_mid" && r100_old12.passes.size() == 12,
              "24GB Q2 100K (old DLL, max_passes=12): Tier 1a lowmem_v2_mid, 12 passes (down from 50)");
        const auto r100_old10 = wq2.plan_tiered(100800, kCap24, false, 10, 0);
        check(r100_old10.ok && r100_old10.iq_chunk == 0 && r100_old10.tier == "lowmem_v2_min" && r100_old10.passes.size() == 10,
              "24GB Q2 100K (old DLL, max_passes=10): Tier 1b lowmem_v2_min, 10 passes (down from 50)");
        const auto r100_old8 = wq2.plan_tiered(100800, kCap24, false, 8, 0);
        check(r100_old8.ok && r100_old8.iq_chunk == 0 && r100_old8.tier == "lowmem_v2_min" && r100_old8.passes.size() == 10,
              "24GB Q2 100K (old DLL, max_passes=8): best-over-passes still picks 10-pass Tier 1b (not 50)");
        // 100K & 128K Q2 with chunk_iq: Tier 2 succeeds within max_passes=8.  With a chunk-IQ DLL the auto rule takes
        // the fewest passes among the fitting tiers (ties keep tier order), so chunk_iq_c8 (moe_weights halved, a wider
        // pass) wins over chunk_iq_c16 here; the forced c16 plan is checked alongside to pin why.
        const auto r100_new = wq2.plan_tiered(100800, kCap24, true, 8, 0);
        const auto r100_c16 = wq2.plan_tiered(100800, kCap24, true, 8, 16);
        check(r100_new.ok && r100_new.iq_chunk == 8 && r100_new.tier == "chunk_iq_c8" && r100_new.passes.size() == 2 &&
                  r100_c16.ok && r100_c16.passes.size() == 3 && r100_new.need_bytes <= kCap24,
              "24GB Q2 100K (chunk_iq DLL): chunk_iq_c8, " + std::to_string(r100_new.passes.size()) +
                  " passes (forced c16: " + std::to_string(r100_c16.passes.size()) + ")");
        const auto r128_new = wq2.plan_tiered(131072, kCap24, true, 8, 0);
        const auto r128_c16 = wq2.plan_tiered(131072, kCap24, true, 8, 16);
        check(r128_new.ok && r128_new.iq_chunk == 8 && r128_new.tier == "chunk_iq_c8" && r128_new.passes.size() == 3 &&
                  r128_c16.ok && r128_c16.passes.size() == 4 && r128_new.need_bytes <= kCap24,
              "24GB Q2 128K (chunk_iq DLL): chunk_iq_c8, " + std::to_string(r128_new.passes.size()) +
                  " passes (forced c16: " + std::to_string(r128_c16.passes.size()) + ")");
        // 128K Q2 without chunk_iq: Tier 0 cannot fit at all, Tier 1 (lowmem_v2_min) fits!
        const auto r128_t0 = wq2.plan(131072, kCap24, layout_options_v2());
        const auto r128_t1 = wq2.plan_tiered(131072, kCap24, false, 8, 0);
        check(!r128_t0.ok && r128_t1.ok && r128_t1.iq_chunk == 0 && r128_t1.tier == "lowmem_v2_min",
              "24GB Q2 128K (old DLL): Tier 0 refused -> Tier 1 lowmem_v2_min fits");
    }

    // 5.3. 16GB (4.18 GB / --cache-gib 3.9): 16K / 32K / 128K succeed with Tier 2 (chunk_iq), refuse safely without chunk_iq
    for (const auto& pack_case : std::vector<std::pair<const char*, const ProgramWriter*>>{{"Q2", &wq2}, {"Q3", &wq3}}) {
        const char* tag = pack_case.first;
        const ProgramWriter& w = *pack_case.second;
        const auto r16 = w.plan_tiered(16384, kCap16, true, 8, 0);
        const auto r32 = w.plan_tiered(32768, kCap16, true, 8, 0);
        const auto r128 = w.plan_tiered(131072, kCap16, true, 8, 0);
        check(r16.ok && r16.iq_chunk == 16 && r16.tier == "chunk_iq_c16" && r16.passes.size() == 1 && r16.need_bytes <= kCap16,
              std::string("16GB ") + tag + " 16K: chunk_iq_c16, 1 pass, need " + std::to_string(r16.need_bytes));
        // 32K: chunk_iq_c16 needs 2 passes, chunk_iq_c8 fits in 1, so the fewest-passes rule takes c8.
        const auto r32_c16 = w.plan_tiered(32768, kCap16, true, 8, 16);
        check(r32.ok && r32.iq_chunk == 8 && r32.tier == "chunk_iq_c8" && r32.passes.size() == 1 && r32.need_bytes <= kCap16 &&
                  r32_c16.ok && r32_c16.passes.size() == 2,
              std::string("16GB ") + tag + " 32K: chunk_iq_c8, 1 pass (forced c16: 2), need " + std::to_string(r32.need_bytes));
        check(r128.ok && r128.iq_chunk == 8 && r128.tier == "chunk_iq_c8" && r128.passes.size() == 8 && r128.need_bytes <= kCap16,
              std::string("16GB ") + tag + " 128K: chunk_iq_c8, 8 passes, need " + std::to_string(r128.need_bytes));
        // Check moe_weights halved for C=8
        const Region* mw16 = r16.layout.find("moe_weights");
        const Region* mw8 = r128.layout.find("moe_weights");
        check(mw16 && mw8 && mw16->bytes == 806354944ull && mw8->bytes == 403177472ull,
              std::string("16GB ") + tag + " moe_weights: C=16 806354944 B, C=8 403177472 B");
        // Without chunk_iq (old DLL): safely refused, never emits iq_chunk
        for (int64_t n : {int64_t(16384), int64_t(32768), int64_t(131072)}) {
            const auto old = w.plan_tiered(n, kCap16, false, 8, 0);
            check(!old.ok && old.iq_chunk == 0,
                  std::string("16GB ") + tag + " " + std::to_string(n) + " (old DLL): refused safely without chunk_iq");
        }
    }

    // 5.4. SEIDAN_FASTPF_FORCE_CHUNK_IQ parsing & override behavior
    check(parse_force_chunk_iq(nullptr) == 0 && parse_force_chunk_iq("") == 0 && parse_force_chunk_iq("0") == 0 &&
              parse_force_chunk_iq("16") == 16 && parse_force_chunk_iq("8") == 8 &&
              parse_force_chunk_iq("32") == -1 && parse_force_chunk_iq("abc") == -1,
          "parse_force_chunk_iq valid & invalid values");
    {
        const auto f16 = wq2.plan_tiered(16384, kCap32, true, 8, 16);
        const auto f8 = wq2.plan_tiered(16384, kCap32, true, 8, 8);
        const auto f16_old = wq2.plan_tiered(16384, kCap32, false, 8, 16);
        const auto fbad = wq2.plan_tiered(16384, kCap32, true, 8, -1);
        check(f16.ok && f16.iq_chunk == 16 && f16.tier == "chunk_iq_c16" && f16.passes.size() == 1,
              "32GB 16K FORCE_CHUNK_IQ=16 -> chunk_iq_c16 (1 pass)");
        check(f8.ok && f8.iq_chunk == 8 && f8.tier == "chunk_iq_c8" && f8.passes.size() == 1,
              "32GB 16K FORCE_CHUNK_IQ=8 -> chunk_iq_c8 (1 pass)");
        check(!f16_old.ok && f16_old.err.find("chunk_iq_unsupported") != std::string::npos,
              "FORCE_CHUNK_IQ=16 on old DLL -> refused (chunk_iq_unsupported)");
        check(!fbad.ok && fbad.err.find("SEIDAN_FASTPF_FORCE_CHUNK_IQ") != std::string::npos,
              "invalid FORCE_CHUNK_IQ -> refused");
    }

    // 5.5. model.tsv C row emission & img_v1 + chunk_iq compatibility
    {
        const auto r0 = wq2.plan_tiered(16384, kCap32, true, 8, 0);
        const auto r16 = wq2.plan_tiered(16384, kCap16, true, 8, 0);
        const auto r8 = wq2.plan_tiered(131072, kCap16, true, 8, 0);
        const auto h0 = model_head_rows(r0.layout, layers, all_main_layers());
        const auto h16 = model_head_rows(r16.layout, layers, all_main_layers());
        const auto h8 = model_head_rows(r8.layout, layers, all_main_layers());
        auto has_row = [](const std::vector<std::string>& rows, const std::string& row) {
            return std::find(rows.begin(), rows.end(), row) != rows.end();
        };
        auto has_prefix = [](const std::vector<std::string>& rows, const std::string& pfx) {
            for (const auto& s : rows) if (s.compare(0, pfx.size(), pfx) == 0) return true;
            return false;
        };
        check(!has_prefix(h0, "C\t") && !has_prefix(h0, "R\tiq1\t"), "Tier 0 head has NO C row and NO iq1 row");
        check(has_row(h16, "C\t16\t2") && !has_prefix(h16, "R\tiq1\t"), "chunk_iq_c16 head emits C\\t16\\t2 and no iq1");
        check(has_row(h8, "C\t8\t2") && !has_prefix(h8, "R\tiq1\t"), "chunk_iq_c8 head emits C\\t8\\t2 and no iq1");
        // img_v1 stages at most tile image rows (F32 = 16 KiB/row) + packed token rows (<= Q8_0 4352 B/row) in `raw`
        for (const auto* lay : {&r0.layout, &r16.layout, &r8.layout}) {
            const Region* raw = lay->find("raw");
            const uint64_t img_tile_max = uint64_t(lay->tile) * (4096ull * 4 + 4 + 4352ull);
            check(raw && raw->bytes >= 72 * kMiB && raw->bytes >= img_tile_max &&
                      lay->external_plan_bytes == kWorkspaceBytes && !lay->find("iq1"),
                  "img_v1 + chunk_iq=" + std::to_string(lay->iq_chunk) + " raw (" + std::to_string(raw ? raw->bytes : 0) +
                      " B) >= tile image+token max (" + std::to_string(img_tile_max) + " B)");
        }
        // Invalid chunk layout options are refused
        LayoutOptions bad = layout_options_chunk_iq_c16();
        bad.iq_nbuf = 3;
        check(throws([&] { check_layout_options(bad); }), "chunk_iq nbuf=3 refused");
        bad = layout_options_chunk_iq_c16();
        bad.iq_chunk = 12;
        check(throws([&] { check_layout_options(bad); }), "chunk_iq C=12 refused");
        bad = layout_options_chunk_iq_c8();
        bad.moe_chunk = 16;
        check(throws([&] { check_layout_options(bad); }), "chunk_iq C=8 with moe_chunk=16 refused");
        bad = layout_options_v1();
        bad.kv_in_place = true;
        check(throws([&] { check_layout_options(bad); }), "kv_in_place on v1 layout refused");
    }

    // 5.6. R7.4 Phase 2C: kv_in_place layout math (16GB <=4p, 24GB 2p, 32GB Tier 0) & kv_cache_quant interlock
    {
        // 16GB (4.188 GB / --cache-gib 3.9) @ 128K with kv_in_place: <= 4 passes (T >= 32K) for BOTH Q2 and Q3!
        const auto r16_q2 = wq2.plan_tiered(131072, kCap16, true, 8, 0, true, ForceTier::Auto);
        const auto r16_q3 = wq3.plan_tiered(131072, kCap16, true, 8, 0, true, ForceTier::Auto);
        check(r16_q2.ok && r16_q2.kv_in_place && r16_q2.tier == "chunk_iq_c16" && r16_q2.passes.size() == 4 &&
                  r16_q2.passes[0] >= 32768 && r16_q2.need_bytes <= kCap16,
              "16GB Q2 128K kv_in_place: chunk_iq_c16, 4 passes (T=" + std::to_string(r16_q2.ok ? r16_q2.passes[0] : 0) +
                  "), need " + std::to_string(r16_q2.need_bytes));
        check(r16_q3.ok && r16_q3.kv_in_place && r16_q3.tier == "chunk_iq_c8" && r16_q3.passes.size() == 4 &&
                  r16_q3.passes[0] >= 32768 && r16_q3.need_bytes <= kCap16,
              "16GB Q3 128K kv_in_place: chunk_iq_c8, 4 passes (T=" + std::to_string(r16_q3.ok ? r16_q3.passes[0] : 0) +
                  "), need " + std::to_string(r16_q3.need_bytes));
        const Region* kv16 = r16_q2.layout.find("kv");
        check(kv16 && kv16->bytes == 12ull * 4096ull, "kv_in_place kv region is exactly 12 * 4096 = 49152 B");

        // 24GB (6.442 GB / --cache-gib 6.0) @ 128K with kv_in_place: 2 passes (T = 65536, chunk_iq_c16) for BOTH Q2 and Q3!
        const auto r24_q2 = wq2.plan_tiered(131072, kCap24, true, 8, 0, true, ForceTier::Auto);
        const auto r24_q3 = wq3.plan_tiered(131072, kCap24, true, 8, 0, true, ForceTier::Auto);
        check(r24_q2.ok && r24_q2.kv_in_place && r24_q2.tier == "chunk_iq_c16" && r24_q2.passes.size() == 2 &&
                  r24_q2.passes[0] == 65536 && r24_q2.need_bytes <= kCap24,
              "24GB Q2 128K kv_in_place: chunk_iq_c16, 2 passes (T=65536), need " + std::to_string(r24_q2.need_bytes));
        check(r24_q3.ok && r24_q3.kv_in_place && r24_q3.tier == "chunk_iq_c16" && r24_q3.passes.size() == 2 &&
                  r24_q3.passes[0] == 65536 && r24_q3.need_bytes <= kCap24,
              "24GB Q3 128K kv_in_place: chunk_iq_c16, 2 passes (T=65536), need " + std::to_string(r24_q3.need_bytes));

        // 32GB (13.42 GB) stays Tier 0 (v2_default, 1-2 passes) with kv_in_place saving ~1.71 GB at 128K!
        const auto r32_kv = wq2.plan_tiered(131072, kCap32, true, 8, 0, true, ForceTier::Auto);
        const auto r32_nokv = wq2.plan_tiered(131072, kCap32, true, 8, 0, false, ForceTier::Auto);
        check(r32_kv.ok && r32_kv.kv_in_place && r32_kv.tier == "v2_default" && r32_kv.iq_chunk == 0 && r32_kv.passes.size() == 2 &&
                  r32_nokv.need_bytes - r32_kv.need_bytes > 1700000000ull,
              "32GB Q2 128K kv_in_place stays Tier 0 v2_default (2 passes) and saves >1.7 GB span");

        // SEIDAN_FASTPF_KV_IN_PLACE env parser (strictly opt-in, default OFF; only "1" enables)
        check(!parse_kv_in_place_env(nullptr) && !parse_kv_in_place_env("") && !parse_kv_in_place_env("0") &&
                  !parse_kv_in_place_env("true") && parse_kv_in_place_env("1"),
              "parse_kv_in_place_env: opt-in default OFF, only '1' enables kv_in_place");

        // Safety interlock simulation: kv_cache_quant != 0 (q8/q4) forces allow_kv_in_place=false
        auto kvip_gate = [](bool dll_has_kvip, int kv_cache_quant, bool has_mtp, const char* env_val) {
            return dll_has_kvip && kv_cache_quant == 0 && has_mtp && parse_kv_in_place_env(env_val);
        };
        check(!kvip_gate(true, 0, true, nullptr), "kv_in_place interlock: default (unset env) -> OFF");
        check(kvip_gate(true, 0, true, "1"), "kv_in_place interlock: DLL+fp16+MTP+SEIDAN_FASTPF_KV_IN_PLACE=1 -> ON");
        check(!kvip_gate(true, 1, true, "1"), "kv_in_place interlock: q8 KV -> auto OFF even with env=1");
        check(!kvip_gate(true, 2, true, "1"), "kv_in_place interlock: q4 KV -> auto OFF even with env=1");
        check(!kvip_gate(true, 0, true, "0"), "kv_in_place interlock: SEIDAN_FASTPF_KV_IN_PLACE=0 -> OFF");
        check(!kvip_gate(false, 0, true, "1"), "kv_in_place interlock: old DLL -> OFF");
        check(!kvip_gate(true, 0, false, "1"), "kv_in_place interlock: no NextN (11 MLA) -> OFF");
    }

    // 5.7. Opus 5.5 P1-2: SEIDAN_FASTPF_FORCE_TIER parsing & exact same-tile parity pairing
    {
        check(parse_force_tier(nullptr) == ForceTier::Auto && parse_force_tier("") == ForceTier::Auto &&
                  parse_force_tier("auto") == ForceTier::Auto &&
                  parse_force_tier("v2_default") == ForceTier::V2Default &&
                  parse_force_tier("lowmem_v2_mid") == ForceTier::LowmemV2Mid &&
                  parse_force_tier("lowmem_v2_min") == ForceTier::LowmemV2Min &&
                  parse_force_tier("chunk_iq_c16") == ForceTier::ChunkIqC16 &&
                  parse_force_tier("chunk_iq_c8") == ForceTier::ChunkIqC8 &&
                  parse_force_tier("bogus") == ForceTier::Invalid,
              "parse_force_tier accepts all 5 tiers + auto and rejects invalid");
        const auto mid = wq2.plan_tiered(16384, kCap32, true, 8, 0, false, ForceTier::LowmemV2Mid);
        const auto c16 = wq2.plan_tiered(16384, kCap32, true, 8, 0, false, ForceTier::ChunkIqC16);
        const auto min = wq2.plan_tiered(16384, kCap32, true, 8, 0, false, ForceTier::LowmemV2Min);
        const auto c8 = wq2.plan_tiered(16384, kCap32, true, 8, 0, false, ForceTier::ChunkIqC8);
        const auto def = wq2.plan_tiered(16384, kCap32, true, 8, 0, false, ForceTier::V2Default);
        check(mid.ok && c16.ok && mid.tier == "lowmem_v2_mid" && c16.tier == "chunk_iq_c16" &&
                  mid.iq_chunk == 0 && c16.iq_chunk == 16 &&
                  mid.layout.tile == 512 && c16.layout.tile == 512 &&
                  mid.layout.row_window == 8192 && c16.layout.row_window == 8192,
              "P1-2 same-tile parity pair: lowmem_v2_mid vs chunk_iq_c16 both tile=512 window=8192");
        check(min.ok && c8.ok && min.tier == "lowmem_v2_min" && c8.tier == "chunk_iq_c8" &&
                  min.iq_chunk == 0 && c8.iq_chunk == 8 &&
                  min.layout.tile == 256 && c8.layout.tile == 256 &&
                  min.layout.row_window == 4096 && c8.layout.row_window == 4096,
              "P1-2 same-tile parity pair: lowmem_v2_min vs chunk_iq_c8 both tile=256 window=4096");
        check(def.ok && def.tier == "v2_default" && def.layout.tile == 1024, "FORCE_TIER=v2_default -> tile=1024");
        const auto c16_old = wq2.plan_tiered(16384, kCap32, false, 8, 0, false, ForceTier::ChunkIqC16);
        const auto bad_t = wq2.plan_tiered(16384, kCap32, true, 8, 0, false, ForceTier::Invalid);
        check(!c16_old.ok && c16_old.err.find("chunk_iq_unsupported") != std::string::npos,
              "FORCE_TIER=chunk_iq_c16 on old DLL refused");
        check(!bad_t.ok && bad_t.err.find("SEIDAN_FASTPF_FORCE_TIER") != std::string::npos,
              "FORCE_TIER invalid refused");
    }

    // 5.8. Opus 5.5 P2-5: max-context (256K) scratch & dense weights peaks <= region bytes for every tier
    {
        constexpr uint64_t kMaxCtx = 262144;
        constexpr uint64_t kNp = kMaxCtx / 4;          // 65536 pools
        constexpr uint64_t kSelStride = 2052;          // (2051 + 3) & ~3
        // Max dense layer (L0) expanded weights: 280.47 MiB (design sec.2.1)
        constexpr uint64_t kMaxDenseLayerWeightsBytes = 294100992ull;  // ceil(280.47 MiB)
        auto scratch_peak_256k = [&](const LayoutOptions& o) -> uint64_t {
            const uint64_t n = uint64_t(o.tile), w = uint64_t(o.row_window);
            auto take = [](uint64_t& u, uint64_t bytes) { u = align_up(u) + bytes; };
            // MLA-DSA core @ 256K (resident.cu:236-253)
            uint64_t mla_u = 0;
            take(mla_u, n * 4096 * 4);
            take(mla_u, n * 512 * 4);
            take(mla_u, n * 128 * 4);
            take(mla_u, n * 128 * 4);
            take(mla_u, n * 32 * 128 * 4);
            take(mla_u, n * 32 * 4);
            take(mla_u, n * 64 * 512 * 4);
            take(mla_u, n * 64 * 512 * 4);
            take(mla_u, n * 32 * 128 * 2);
            take(mla_u, n * 64 * 512 * 2);
            take(mla_u, n * kNp * 4);
            take(mla_u, n * kSelStride * 4);
            take(mla_u, n * 4);
            // KDA @ tile (resident.cu:206-216)
            uint64_t kda_u = 0;
            const uint64_t nd = n * 8192;
            take(kda_u, nd * 3 * 4);
            take(kda_u, nd * 4);
            take(kda_u, nd * 4);
            take(kda_u, n * 64 * 4);
            take(kda_u, n * 4096 * 4);
            take(kda_u, 3 * 8192 * 4 * 4);
            for (int k = 0; k < 4; ++k) take(kda_u, nd * 4);
            take(kda_u, n * 64 * 4);
            take(kda_u, 9 * 8192 * 4);
            for (int k = 0; k < 2; ++k) take(kda_u, nd * 4);
            take(kda_u, ((n + 63) / 64) * 64 * 64 * 64 * 4);
            take(kda_u, ((n + 63) / 64) * 64 * 64 * 64 * 4);
            for (int k = 0; k < 2; ++k) take(kda_u, nd * 4);
            take(kda_u, 64 * 128 * 128 * 4);
            for (int k = 0; k < 2; ++k) take(kda_u, nd * 4);
            // MoE @ row_window (resident_moe.cuh:65-66: xq, G, U, D, hq, sh)
            uint64_t moe_u = 0;
            take(moe_u, w * 4096);
            take(moe_u, w * 2048 * 4);
            take(moe_u, w * 2048 * 4);
            take(moe_u, w * 4096 * 4);
            take(moe_u, w * 2048);
            take(moe_u, w * 4);
            return std::max({mla_u, kda_u, moe_u});
        };
        const std::vector<std::pair<const char*, LayoutOptions>> all_tiers = {
            {"v2_default", layout_options_v2()},
            {"lowmem_v2_mid", layout_options_lowmem_v2_mid()},
            {"lowmem_v2_min", layout_options_lowmem_v2_min()},
            {"chunk_iq_c16", layout_options_chunk_iq_c16()},
            {"chunk_iq_c8", layout_options_chunk_iq_c8()},
        };
        for (const auto& t : all_tiers) {
            const uint64_t peak = scratch_peak_256k(t.second);
            check(peak <= t.second.scratch,
                  std::string("P2-5 ") + t.first + " 256K scratch peak (" + std::to_string(peak) +
                      " B) <= scratch region (" + std::to_string(t.second.scratch) + " B)");
            check(kMaxDenseLayerWeightsBytes <= t.second.weights,
                  std::string("P2-5 ") + t.first + " max dense weights (" + std::to_string(kMaxDenseLayerWeightsBytes) +
                      " B) <= weights region (" + std::to_string(t.second.weights) + " B)");
        }
    }

    // 5.9. SEIDAN_FASTPF_KV_IN_PLACE_QUANT kill switch parser (default fp16-only, fail-closed on invalid)
    {
        check(parse_kv_in_place_quant_env(nullptr) == KvInPlaceQuantPolicy::Fp16Only,
              "kv_in_place_quant unset -> Fp16Only");
        check(parse_kv_in_place_quant_env("") == KvInPlaceQuantPolicy::Fp16Only,
              "kv_in_place_quant empty -> Fp16Only");
        check(parse_kv_in_place_quant_env("fp16") == KvInPlaceQuantPolicy::Fp16Only,
              "kv_in_place_quant 'fp16' -> Fp16Only");
        check(parse_kv_in_place_quant_env("q8") == KvInPlaceQuantPolicy::Fp16AndQ8,
              "kv_in_place_quant 'q8' -> Fp16AndQ8");
        check(parse_kv_in_place_quant_env("all") == KvInPlaceQuantPolicy::All,
              "kv_in_place_quant 'all' -> All");
        for (const char* bad : {"Q8", "q4", "invalid", "FP16", "ALL", "fp16 ", " all", "1", "0"}) {
            const KvInPlaceQuantPolicy pol = parse_kv_in_place_quant_env(bad);
            check(pol == KvInPlaceQuantPolicy::Invalid,
                  std::string("kv_in_place_quant rejects invalid token: ") + bad);
            check(kv_in_place_quant_policy_allows(pol, 0) &&
                      !kv_in_place_quant_policy_allows(pol, 1) &&
                      !kv_in_place_quant_policy_allows(pol, 2) &&
                      !kv_in_place_quant_policy_allows(pol, 3) &&
                      !kv_in_place_quant_policy_allows(pol, -1),
                  std::string("kv_in_place_quant invalid token fails closed to fp16 only: ") + bad);
        }
        check(kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16Only, 0) &&
                  !kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16Only, 1) &&
                  !kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16Only, 2),
              "Fp16Only allows only mode 0");
        check(kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16AndQ8, 0) &&
                  kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16AndQ8, 1) &&
                  !kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::Fp16AndQ8, 2),
              "Fp16AndQ8 allows modes 0 and 1 only");
        check(kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::All, 0) &&
                  kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::All, 1) &&
                  kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::All, 2) &&
                  !kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::All, 3) &&
                  !kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy::All, -1),
              "All allows modes 0, 1, 2 only");

        // Verify SEIDAN_ -> STRATA_GLM_ alias resolution
        auto set_env = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v && *v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        const char* prev_s = std::getenv("SEIDAN_FASTPF_KV_IN_PLACE_QUANT");
        const char* prev_l = std::getenv("STRATA_GLM_FASTPF_KV_IN_PLACE_QUANT");
        const std::string saved_s = prev_s ? prev_s : "";
        const std::string saved_l = prev_l ? prev_l : "";
        set_env("SEIDAN_FASTPF_KV_IN_PLACE_QUANT", "");
        set_env("STRATA_GLM_FASTPF_KV_IN_PLACE_QUANT", "");
        check(env_kv_in_place_quant_policy() == KvInPlaceQuantPolicy::Fp16Only &&
                  env_kv_in_place_quant_allowed(0) && !env_kv_in_place_quant_allowed(1) &&
                  !env_kv_in_place_quant_allowed(2),
              "env unset defaults to fp16 only");
        set_env("STRATA_GLM_FASTPF_KV_IN_PLACE_QUANT", "q8");
        const char* resolved_name = nullptr;
        const char* resolved_val = env_kv_in_place_quant_raw(&resolved_name);
        check(resolved_val && std::strcmp(resolved_val, "q8") == 0 &&
                  resolved_name && std::strcmp(resolved_name, "STRATA_GLM_FASTPF_KV_IN_PLACE_QUANT") == 0 &&
                  env_kv_in_place_quant_policy() == KvInPlaceQuantPolicy::Fp16AndQ8 &&
                  env_kv_in_place_quant_allowed(1) && !env_kv_in_place_quant_allowed(2),
              "STRATA_GLM_ alias fallback works when SEIDAN_ is unset");
        set_env("SEIDAN_FASTPF_KV_IN_PLACE_QUANT", "all");
        resolved_val = env_kv_in_place_quant_raw(&resolved_name);
        check(resolved_val && std::strcmp(resolved_val, "all") == 0 &&
                  resolved_name && std::strcmp(resolved_name, "SEIDAN_FASTPF_KV_IN_PLACE_QUANT") == 0 &&
                  env_kv_in_place_quant_policy() == KvInPlaceQuantPolicy::All &&
                  env_kv_in_place_quant_allowed(2),
              "SEIDAN_ takes precedence over STRATA_GLM_");
        check(sanitize_kv_in_place_quant_env_for_log("bad\nsecond\r\tline") == "bad_second__line",
              "sanitize replaces CR/LF/TAB to keep stderr warning single-line");
        check(sanitize_kv_in_place_quant_env_for_log(nullptr).empty(),
              "sanitize handles null");
        check(sanitize_kv_in_place_quant_env_for_log(std::string(80, 'x').c_str()) == std::string(64, 'x') + "...",
              "sanitize bounds oversized values");
        set_env("SEIDAN_FASTPF_KV_IN_PLACE_QUANT", saved_s.c_str());
        set_env("STRATA_GLM_FASTPF_KV_IN_PLACE_QUANT", saved_l.c_str());
    }
    (void) vectors;
    (void) tmp;
}
}  // namespace

int main(int argc, char** argv) {
    std::string vectors = "tests/fast_prefill/vectors", golden, pack, tmp;
    std::vector<std::string> cases = {"x01_64k_back_lookup", "x02_48k_front_sum_rare", "x03_32k_front_twohop"};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--vectors" && has) vectors = argv[++i];
        else if (a == "--golden" && has) golden = argv[++i];
        else if (a == "--pack" && has) pack = argv[++i];
        else if (a == "--tmp" && has) tmp = argv[++i];
        else if (a == "--cases" && has) cases = detail::split(argv[++i], ',');
        else { std::fprintf(stderr, "usage: %s [--vectors DIR] [--golden DIR] [--cases a,b] [--pack DIR] [--tmp DIR]\n", argv[0]); return 2; }
    }
    section_vectors();
    section_refusals();
    section_tiny(vectors, tmp);
    if (!golden.empty()) section_golden(golden, cases, pack, tmp);
    else skip("4. golden programs (no --golden)");
    section_lowmem_and_chunk_iq(vectors, tmp);
    std::printf("%s: %d failure(s), %d skipped\n", failures ? "FAILED" : "PASSED", failures, skips);
    return failures ? 1 : 0;
}
