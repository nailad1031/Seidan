// GLMNEXT-26 gamma0 C3: the C1 <-> C2 adapter (fast_prefill_adapter.hpp) - FastPlannerC2 over ProgramWriter (v1 and v2
// layouts, C1's fast_check_plan accepts its plans, write_program writes program.py's bytes) and FastSinkC2 over
// EmitCollector (the factory's refusals, the refusal reason in finish's err, a full synthetic export, the meta).
// Host only: no CUDA, no model, no DLL.  Reads tests/fast_prefill/vectors (C2's tiny pack); writes only into <tmp>.
//   fast_prefill_adapter_test <vectors dir> <tmp dir>
#include "strata/glm/fast_prefill_adapter.hpp"
#include "strata/glm/fast_lend_plan.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

using namespace strata::glm;

static int g_checks = 0, g_fail = 0;
static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
}
static bool slurp(const std::string& path, std::string& out) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) return false;
    std::ostringstream s;
    s << f.rdbuf();
    out = s.str();
    return true;
}
static constexpr uint64_t kGiB = 1ull << 30;

/// export_method.inc's order for n tokens with constant finite payloads (F32 0.5, F16 / BF16 0.5).
static bool emit_all(FastPrefillSink& s, int64_t n, int ring, bool skip_head = false) {
    const uint32_t f32 = 0x3F000000u;
    const uint16_t f16 = 0x3800u, bf16 = 0x3F00u;
    std::vector<uint8_t> buf(fastpf::kEmitChunkBytes);
    auto one = [&](int kind, int L, uint64_t count, int type) {
        const uint64_t width = type == kFastTypeF32 ? 4 : 2, step = fastpf::kEmitChunkBytes / width;
        for (uint64_t i = 0; i < std::min(count, step); ++i) {
            if (width == 4) std::memcpy(buf.data() + 4 * i, &f32, 4);
            else std::memcpy(buf.data() + 2 * i, type == kFastTypeF16 ? &f16 : &bf16, 2);
        }
        for (uint64_t at = 0; at < count; at += step)
            if (fast_prefill_emit(&s, kind, L, type, at, buf.data(), std::min(count - at, step))) return false;
        return true;
    };
    for (int L : fastpf::kda_trunk_layers())
        if (!one(kFastEmitMatrix, L, uint64_t(64) * 128 * 128, kFastTypeF32) || !one(kFastEmitHistory, L, uint64_t(9) * 64 * 128, kFastTypeF32))
            return false;
    std::vector<int> mla = fastpf::mla_trunk_layers();
    mla.push_back(45);
    for (int L : mla)
        if (!one(kFastEmitLatent, L, uint64_t(n) * 512, kFastTypeF16) || !one(kFastEmitPool, L, uint64_t(n / 4) * 128, kFastTypeF16) ||
            !one(kFastEmitRawKey, L, uint64_t(ring) * 128, kFastTypeF16) || !one(kFastEmitRawGate, L, uint64_t(ring) * 128, kFastTypeF16))
            return false;
    if (!one(kFastEmitHidden, -1, 4096, kFastTypeBF16) || !one(kFastEmitResidual, -1, 16384, kFastTypeBF16)) return false;
    return skip_head || one(kFastEmitHead, -1, 154880, kFastTypeF32);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: fast_prefill_adapter_test <vectors dir> <tmp dir>\n"); return 2; }
    const std::string vectors = argv[1], tmp = argv[2];
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::u8path(tmp), ec);

    // ---- 1. the planner, v1 layout (2 faces, 24 x 32 MiB)
    FastPlannerC2 v1;
    std::string err;
    check(v1.open(vectors + "/tinypack", 2, err) && v1.ready(), "open tinypack, faces 2: " + err);
    const uint64_t cap = uint64_t(15.0 * double(kGiB));
    const FastPrefillPassPlan p1 = v1.plan(100, cap);
    check(p1.ok && p1.total == 100 && p1.passes == std::vector<int>({100}), "v1 plan(100, 15 GiB): 1 x 100");
    check(p1.arena_bytes == 2451806208ull, "v1 arena = program.json's 2451806208 (C2 plan test)");
    check(p1.plan_bytes == 24ull * kFastWorkspaceBytes && p1.faces == 2, "v1 plan_bytes 24 x 32 MiB, faces 2");
    FastPrefillOptions o1;
    o1.faces = 2; o1.workspaces = 24;
    std::string why;
    check(fast_check_plan(p1, 100, o1, cap, why), "C1 fast_check_plan accepts the v1 plan: " + why);
    const std::string prog1 = tmp + "/adapter_v1_model.tsv";
    check(v1.write_program(prog1, p1, err), "v1 write_program: " + err);
    std::string got, want;
    check(slurp(prog1, got) && slurp(vectors + "/tinypack_program/model.tsv", want) && got == want,
          "v1 model.tsv == program.py prepare() bytes (tinypack_program)");
    // a plan the writer did not make is refused (the layout would not match)
    FastPrefillPassPlan forged = p1;
    forged.passes = {50, 50};
    check(!v1.write_program(tmp + "/adapter_forged.tsv", forged, err), "a forged plan is refused by write_program");
    // no fit / length refusals carry a reason and ok = false
    const FastPrefillPassPlan tiny = v1.plan(100, 1000);
    check(!tiny.ok && !tiny.reason.empty() && tiny.total == 100, "plan(100, 1000 B): refused with a reason (" + tiny.reason + ")");
    const FastPrefillPassPlan zero = v1.plan(0, cap);
    check(!zero.ok && zero.reason == "plan_length", "plan(0): plan_length (" + zero.reason + ")");
    const FastPrefillPassPlan big = v1.plan(262145, cap);
    check(!big.ok && big.reason == "plan_length", "plan(262145): plan_length");
    check(!fast_check_plan(tiny, 100, o1, cap, why), "C1 fast_check_plan refuses a refused plan");
    // the plan is pure: the same request gives the same answer, and write_program after a different plan still works
    const FastPrefillPassPlan p1b = v1.plan(64, cap);
    check(p1b.ok && v1.write_program(tmp + "/adapter_v1_64.tsv", p1b, err), "v1 plan(64) + write_program: " + err);
    check(v1.write_program(tmp + "/adapter_v1_again.tsv", p1, err), "v1 write_program of the earlier plan re-plans it: " + err);
    std::string again;
    check(slurp(tmp + "/adapter_v1_again.tsv", again) && again == want, "the re-planned program has the same bytes");

    // ---- 2. the planner, v2 layout (1 face, one shared 32 MiB workspace)
    FastPlannerC2 v2;
    check(v2.open(vectors + "/tinypack", 1, err), "open tinypack, faces 1: " + err);
    const FastPrefillPassPlan p2 = v2.plan(100, cap);
    check(p2.ok && p2.plan_bytes == kFastWorkspaceBytes && p2.faces == 1, "v2 plan: 32 MiB, faces 1");
    check(p2.arena_bytes < p1.arena_bytes, "v2 arena smaller than v1 (no iq1 face)");
    FastPrefillOptions o2;
    o2.api = 2; o2.faces = 1; o2.workspaces = 1;
    check(fast_check_plan(p2, 100, o2, cap, why), "C1 fast_check_plan accepts the v2 plan: " + why);
    check(!fast_check_plan(p1, 100, o2, cap, why), "C1 refuses a v1 plan under v2 options (" + why + ")");
    const std::string prog2 = tmp + "/adapter_v2_model.tsv";
    std::string t2;
    check(v2.write_program(prog2, p2, err) && slurp(prog2, t2), "v2 write_program: " + err);
    check(t2.find("\niq1\t") == std::string::npos && t2.find("R\tiq1") == std::string::npos, "v2 program has no iq1 region row");
    FastPlannerC2 bad;
    check(!bad.open(vectors + "/tinypack", 3, err), "faces 3 refused");
    check(!bad.open(tmp + "/no-such-pack", 2, err), "a missing pack refused");
    // prefix DLL v3.3 WEIGHTS: an opened planner shows the digests of the metadata it read and its T rows
    {
        FastPackDigests d{}, want_d{};
        const char* files[3] = {"glm_model.json", "glm_tensors.tsv", "glm_experts.tsv"};
        bool read = true;
        for (int k = 0; k < 3; ++k) {
            std::string bytes;
            read = slurp(vectors + "/tinypack/" + files[k], bytes) && read;
            read = fast_sha256_from_hex(prefix_sha256(bytes.data(), bytes.size()), want_d[size_t(k)]) && read;
        }
        check(read && v1.table_digests(d) && d == want_d, "the opened planner's digests are the three files' SHA-256");
        const FastTensorOrigin o = v1.table_row("token_embd.weight");
        check(o.found && o.ggml_type == 14 && o.ne[0] == 4096 && o.ne[1] == 154880 && o.ne[2] == 1 && o.ne[3] == 1 &&
                  o.offset == 520451616ull && o.bytes == 520396800ull && o.shard_name == "tiny-00001-of-00002.gguf" &&
                  o.shard_path.size() > o.shard_name.size() &&
                  o.shard_path.compare(o.shard_path.size() - o.shard_name.size(), o.shard_name.size(), o.shard_name) == 0,
              "the opened planner's row for token_embd.weight (glm_tensors.tsv, its shard's resolved path)");
        check(!v1.table_row("no.such.tensor").found, "a name the planner's table lacks: not found");
        FastPlannerC2 none;
        check(!none.table_digests(d), "an unopened planner shows no digests");
    }

    // ---- 3. the sink factory and the sink
    const FastPrefillSinkFactory make = fast_sink_factory_c2(fast_convert_options(1));
    std::vector<int32_t> ids(8);
    for (int i = 0; i < 8; ++i) ids[size_t(i)] = 100 + i;
    check(make(ids.data(), 0) == nullptr, "factory: n 0 -> no sink (refused)");
    check(make(ids.data(), 262145) == nullptr, "factory: n 262145 -> no sink (refused)");
    {
        auto s = make(ids.data(), 8);
        check(s != nullptr, "factory: n 8 -> a sink");
        const float x = 0.5f;
        check(fast_prefill_emit(s.get(), 9, 3, kFastTypeF32, 0, &x, 1) != 0, "unknown kind 9 rejected");
        check(fast_prefill_emit(s.get(), kFastEmitHidden, -1, kFastTypeBF16, 0, &x, 1) != 0, "after a refusal everything is rejected");
        PrefixImage img;
        std::string e;
        check(!s->finish(img, e) && e.find("emit refused") != std::string::npos && e.find("unknown") != std::string::npos,
              "finish carries the refusal reason: " + e);
    }
    check(fast_prefill_emit(nullptr, kFastEmitHidden, -1, kFastTypeBF16, 0, nullptr, 1) == 1, "null user rejected");
    {
        auto s = make(ids.data(), 8);
        check(emit_all(*s, 8, fastpf::kDllRawRing, true), "a full export without the head");
        PrefixImage img;
        std::string e;
        check(!s->finish(img, e) && !e.empty(), "a missing head refuses finish: " + e);
    }
    {
        auto s = make(ids.data(), 8);
        check(emit_all(*s, 8, fastpf::kDllRawRing), "a full synthetic export (n 8, ring 8)");
        PrefixImage img;
        std::string e;
        check(s->finish(img, e), "finish: " + e);
        check(img.get("position") == "8", "meta position 8");
        check(img.get("tokens_sha256") == prefix_tokens_sha256(ids.data(), 8), "meta tokens_sha256 = the prompt's");
        check(img.get("producer") == "strata-glm-gamma0-borrowed-v1", "meta producer names the fast route (v1)");
        check(img.get("source_state_sha256", "x") == "", "meta source_state_sha256 stays '' (no handoff file)");
        const PrefixArray* lg = img.find("logits");
        check(lg && lg->dtype == "f32" && lg->data.size() == size_t(154880) * 4, "logits f32 x 154880");
        std::string lay;
        bool ignored = false;
        check(prefix_image_check_layout(img, fastpf::convert_prefix_layout(), 8, &ignored, lay) == 8, "prefix_image_check_layout: " + lay);
    }
    check(fast_convert_options(2).producer == "strata-glm-gamma0-borrowed-v2" && !fast_convert_options(2).check_layout &&
          fast_convert_options(2).raw_ring == 8 && !fast_convert_options(2).kv_in_place, "convert options v2");

    // ---- 4. GLMNEXT-26 W239 build 5 Part 3: the pooled factory and verified_finite
    {
        struct Plain final : FastPrefillSink {   // a sink that does not override verified_finite: the default is false
            int emit(int, int, int, uint64_t, const void*, uint64_t) noexcept override { return 1; }
            bool finish(PrefixImage&, std::string&) override { return false; }
        } plain;
        check(!plain.verified_finite(), "W239 FastPrefillSink::verified_finite() defaults to false");
        auto s0 = make(ids.data(), 8);
        check(s0 && s0->verified_finite(), "W239 FastSinkC2::verified_finite() is true");
        const FastPrefillPoolSinkFactory pooled = fast_sink_factory_c2_pooled(fast_convert_options(1));
        PrefixBufferPool pool;
        check(pooled(ids.data(), 0, &pool, true) == nullptr && pooled(ids.data(), 262145, &pool, true) == nullptr,
              "W239 pooled factory: n 0 / 262145 -> no sink");
        std::string first_sha;
        for (int round = 0; round < 3; ++round) {   // round 0 fills the pool; rounds 1-2 reuse 0xFF-poisoned buffers
            auto s = pooled(ids.data(), 8, &pool, true);
            check(s && s->verified_finite(), "W239 pooled factory: n 8 -> a verified sink");
            if (!s) break;
            check(emit_all(*s, 8, fastpf::kDllRawRing), "W239 pooled: full synthetic export");
            PrefixImage img;
            std::string e;
            check(s->finish(img, e), "W239 pooled: finish: " + e);
            std::string lay;
            bool ignored = false;
            check(prefix_image_check_layout(img, fastpf::convert_prefix_layout(), 8, &ignored, lay) == 8, "W239 pooled: layout (finite): " + lay);
            PrefixSha256 h;
            for (const auto& a : img.arrays) h.update(a.data.data(), a.data.size());
            const std::string hx = h.hex();               // hex() finalizes: once
            if (round == 0) first_sha = hx;
            check(hx == first_sha, "W239 pooled: round " + std::to_string(round) + " array bytes == round 0's");
            s.reset();
            for (auto& a : img.arrays) if (!a.data.empty()) std::memset(a.data.data(), 0xFF, a.data.size());
            pool.recycle(img);
            check(pool.bufs.size() == 118, "W239 pooled: 118 buffers kept");
        }
        {   // the same bytes as the unpooled sink
            auto s = make(ids.data(), 8);
            PrefixImage img;
            std::string e;
            check(s && emit_all(*s, 8, fastpf::kDllRawRing) && s->finish(img, e), "W239 unpooled reference export");
            PrefixSha256 h;
            for (const auto& a : img.arrays) h.update(a.data.data(), a.data.size());
            check(h.hex() == first_sha, "W239 pooled image bytes == the unpooled sink's");
        }
        {   // a sink that never finishes gives its buffers back (sizes 0)
            auto s = pooled(ids.data(), 8, &pool, true);
            check(s && emit_all(*s, 8, fastpf::kDllRawRing, true), "W239 pooled: export without the head");
            PrefixImage img;
            std::string e;
            check(s && !s->finish(img, e) && img.arrays.empty(), "W239 pooled: missing head refused, no image");
            s.reset();
            bool all_empty = pool.bufs.size() == 118;
            for (const auto& kv : pool.bufs) all_empty = all_empty && kv.second.empty();
            check(all_empty, "W239 pooled: the refused sink gave the 118 buffers back with size 0");
        }
    }

    // ---- 5. Phase 1 + 2A/2B: FastPlannerC2 chunk_iq capability gating & model.tsv generation
    {
        FastPlannerC2 p;
        check(p.open(vectors + "/tinypack", 1, err) && !p.has_chunk_iq(), "FastPlannerC2 defaults has_chunk_iq() == false");
        // Tight cap where tinypack (~2.4 GiB v1, ~2.1 GiB v2) needs Tier 1 (lowmem) or Tier 2 (chunk_iq C=8)
        // tinypack iq_bytes = 13000 (tiny), so v2_default fixed is ~2.16 GB, lowmem_v2_min fixed is ~1.58 GB, chunk_iq_c8 is ~1.18 GB
        const uint64_t tight_cap = uint64_t(1.35 * double(kGiB));   // ~1.45 GB: only chunk_iq_c8 (moe_weights halved) fits!
        const FastPrefillPassPlan p_old = p.plan_for(100, tight_cap, false, 8);
        check(!p_old.ok && p_old.iq_chunk == 0, "tight cap without chunk_iq (old DLL): refused, never emits iq_chunk");
        const FastPrefillPassPlan p_new = p.plan_for(100, tight_cap, true, 8);
        check(p_new.ok && p_new.iq_chunk == 8 && p_new.tier == "chunk_iq_c8",
              "tight cap with chunk_iq=true: selects chunk_iq_c8");
        check(fast_check_plan(p_new, 100, o2, tight_cap, why), "fast_check_plan accepts chunk_iq_c8 under v2 options: " + why);
        check(!fast_check_plan(p_new, 100, o1, tight_cap, why), "fast_check_plan refuses chunk_iq under v1 options");
        const std::string prog_c8 = tmp + "/adapter_c8_model.tsv";
        std::string tc8;
        check(p.write_program(prog_c8, p_new, err) && slurp(prog_c8, tc8), "chunk_iq_c8 write_program: " + err);
        check(tc8.find("\nC\t8\t2") != std::string::npos && tc8.find("R\tiq1\t") == std::string::npos,
              "chunk_iq_c8 model.tsv has C\\t8\\t2 and no iq1");
        // Legacy v2 plan has NO C row
        const FastPrefillPassPlan p_big = p.plan_for(100, cap, true, 8);
        check(p_big.ok && p_big.iq_chunk == 0 && p_big.tier == "v2_default", "generous cap keeps Tier 0 v2_default");
        const std::string prog_t0 = tmp + "/adapter_t0_model.tsv";
        std::string tt0;
        check(p.write_program(prog_t0, p_big, err) && slurp(prog_t0, tt0), "Tier 0 write_program: " + err);
        check(tt0.find("\nC\t") == std::string::npos, "Tier 0 model.tsv has NO C row");
        // FastPrefillApi helpers
        FastPrefillApi api{};
        check(!fast_api_has_chunk_iq(api), "default FastPrefillApi has_chunk_iq == false");
        check(!fast_api_has_kv_in_place(api), "default FastPrefillApi has_kv_in_place == false");
    }

    // ---- 6. R7.4 Phase 2C: kv_in_place planner, convert options, sink & check_kv_in_place_layout
    {
        const auto co_kv = fast_convert_options(2, true);
        check(co_kv.kv_in_place && co_kv.producer == "strata-glm-gamma0-borrowed-v3" && !co_kv.check_layout && co_kv.raw_ring == 8,
              "fast_convert_options(2, true) sets kv_in_place=true and v3 producer");
        FastPlannerC2 pk;
        check(pk.open(vectors + "/tinypack", 1, err) && !pk.has_kv_in_place(), "FastPlannerC2 defaults has_kv_in_place() == false");
        const FastPrefillPassPlan p_kv = pk.plan_for(100, cap, true, 8, true);
        const FastPrefillPassPlan p_nokv = pk.plan_for(100, cap, true, 8, false);
        check(p_kv.ok && p_kv.kv_in_place && !p_nokv.kv_in_place && p_kv.arena_bytes < p_nokv.arena_bytes,
              "kv_in_place plan shrinks arena (region kv only 48 KiB)");
        check(fast_check_plan(p_kv, 100, o2, cap, why), "fast_check_plan accepts kv_in_place plan: " + why);
        const std::string prog_kv = tmp + "/adapter_kvip_model.tsv";
        std::string tkv;
        check(pk.write_program(prog_kv, p_kv, err) && slurp(prog_kv, tkv), "kv_in_place write_program: " + err);
        check(tkv.find("R\tkv\t") != std::string::npos && tkv.find("\t49152") != std::string::npos,
              "kv_in_place model.tsv declares 12 * 4096 = 49152 B kv region");

        // kv_in_place sink: refuses kind 5 / 8, accepts all other kinds, passes check_kv_in_place_layout
        const FastPrefillSinkFactory make_kv = fast_sink_factory_c2(co_kv);
        auto skv = make_kv(ids.data(), 8);
        check(skv != nullptr, "kv_in_place sink factory creates sink");
        const uint16_t f16 = 0x3800u;
        const uint32_t f32 = 0x3F000000u;
        const uint16_t bf16 = 0x3F00u;
        {
            auto sref = make_kv(ids.data(), 8);
            check(fast_prefill_emit(sref.get(), kFastEmitLatent, 3, kFastTypeF16, 0, &f16, 1) != 0,
                  "kv_in_place sink rejects kind 5 (latent)");
            auto sref2 = make_kv(ids.data(), 8);
            check(fast_prefill_emit(sref2.get(), kFastEmitPool, 3, kFastTypeF16, 0, &f16, 1) != 0,
                  "kv_in_place sink rejects kind 8 (pooled)");
        }
        std::vector<uint8_t> buf(fastpf::kEmitChunkBytes);
        auto emit_one = [&](FastPrefillSink& s, int kind, int L, uint64_t count, int type) {
            const uint64_t width = type == kFastTypeF32 ? 4 : 2, step = fastpf::kEmitChunkBytes / width;
            for (uint64_t i = 0; i < std::min(count, step); ++i) {
                if (width == 4) std::memcpy(buf.data() + 4 * i, &f32, 4);
                else std::memcpy(buf.data() + 2 * i, type == kFastTypeF16 ? &f16 : &bf16, 2);
            }
            for (uint64_t at = 0; at < count; at += step)
                if (fast_prefill_emit(&s, kind, L, type, at, buf.data(), std::min(count - at, step))) return false;
            return true;
        };
        bool emitted = true;
        for (int L : fastpf::kda_trunk_layers())
            emitted = emitted && emit_one(*skv, kFastEmitMatrix, L, uint64_t(64) * 128 * 128, kFastTypeF32) &&
                      emit_one(*skv, kFastEmitHistory, L, uint64_t(9) * 64 * 128, kFastTypeF32);
        std::vector<int> mla = fastpf::mla_trunk_layers();
        mla.push_back(45);
        for (int L : mla)
            emitted = emitted && emit_one(*skv, kFastEmitRawKey, L, uint64_t(fastpf::kDllRawRing) * 128, kFastTypeF16) &&
                      emit_one(*skv, kFastEmitRawGate, L, uint64_t(fastpf::kDllRawRing) * 128, kFastTypeF16);
        emitted = emitted && emit_one(*skv, kFastEmitHidden, -1, 4096, kFastTypeBF16) &&
                  emit_one(*skv, kFastEmitResidual, -1, 16384, kFastTypeBF16) &&
                  emit_one(*skv, kFastEmitHead, -1, 154880, kFastTypeF32);
        skv->set_kv_in_place_quant(1);                    // the mode the engine sent (q8): the image records it
        PrefixImage kv_img;
        std::string ke;
        check(emitted && skv->finish(kv_img, ke), "kv_in_place synthetic export finish: " + ke);
        check(kv_img.get(kFastKvInPlaceQuantMeta) == "1" &&
                  fast_kv_in_place_import_three_way(1, kv_img.find_meta(kFastKvInPlaceQuantMeta), 1) &&
                  !fast_kv_in_place_import_three_way(0, kv_img.find_meta(kFastKvInPlaceQuantMeta), 0) &&
                  !fast_kv_in_place_import_three_way(1, kv_img.find_meta(kFastKvInPlaceQuantMeta), 0),
              "kv_in_place image carries kv_in_place_quant=1 and passes the 3-way check only as q8 / q8 / q8");
        bool ignored = false;
        std::string lay_err;
        check(kv_img.get("kv_in_place") == "1" && !kv_img.find("mla/3/latent") && !kv_img.find("mla/45/pooled") &&
                  fastpf::check_kv_in_place_layout(kv_img, fastpf::convert_prefix_layout(), 8, &ignored, lay_err, true) == 8 &&
                  fastpf::check_kv_in_place_layout(kv_img, fastpf::convert_prefix_layout(), 8, &ignored, lay_err, false) == 8,
              "kv_in_place image passes check_kv_in_place_layout (with and without check_finite): " + lay_err);
    }

    std::printf("fast_prefill_adapter_test: %d checks, %d failed\n", g_checks, g_fail);
    if (g_fail) return 1;
    std::printf("fast_prefill_adapter_test: %d checks OK\n", g_checks);
    return 0;
}
