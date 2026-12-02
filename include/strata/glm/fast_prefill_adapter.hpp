// include/strata/glm/fast_prefill_adapter.hpp - GLMNEXT-26 gamma0 C3 (opt-in, default OFF): the adapter between C1's two
// interfaces (fast_prefill_types.hpp FastPrefillPlanner / FastPrefillSink) and C2's program writer and emit converter
// (fast_prefill_plan.hpp fastpf::ProgramWriter, fast_prefill_convert.hpp fastpf::EmitCollector).  C1 README sec.7.
// Host only: no CUDA, no Windows headers.  Nothing here runs unless the serve was given --fast-prefill-dll.
//
//   FastPlannerC2  - ProgramWriter opened once on the pack with the DLL's layout (v1: 2 IQ faces, 24 x 32 MiB LtPlan
//                    workspaces; v2: 1 face, one shared 32 MiB workspace).  plan() maps PlanResult onto
//                    FastPrefillPassPlan; write_program() plans again from the plan's total and the cap the plan was
//                    made for (ProgramWriter::plan is pure, so the layout is the same) and checks the passes agree.
//   FastSinkC2     - one EmitCollector per request.  emit -> receive; finish -> set_tokens(ids, n) + finish.  A refusal's
//                    reason (EmitCollector::error(), the first refused chunk) goes into finish's err: the DLL's pi_error
//                    only says "consumer rejected data".
//   fast_sink_factory_c2 - the FastPrefillSinkFactory: EmitCollector's ctor throws on an n outside 1..262,144; the factory
//                    turns that into a null sink (Engine::fast_prefill reports "refused / sink").
// Naming: C1 calls emit kind 3 kFastEmitMatrix, C2 calls it kEmitState (both 3); the static_asserts pin every kind.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "strata/glm/fast_prefill_types.hpp"
#include "strata/glm/fast_weight_table.hpp"
#include "strata/glm/fast_prefill_plan.hpp"
#include "strata/glm/fast_prefill_convert.hpp"
#include "strata/glm/prefix_image.hpp"

namespace strata::glm {

static_assert(kFastEmitHidden == fastpf::kEmitHidden && kFastEmitResidual == fastpf::kEmitResidual &&
              kFastEmitMatrix == fastpf::kEmitState && kFastEmitHistory == fastpf::kEmitHistory &&
              kFastEmitLatent == fastpf::kEmitLatent && kFastEmitRawKey == fastpf::kEmitRawKey &&
              kFastEmitRawGate == fastpf::kEmitRawGate && kFastEmitPool == fastpf::kEmitPool &&
              kFastEmitHead == fastpf::kEmitHead, "C1 and C2 emit kinds agree (native.h)");
static_assert(kFastTypeF32 == fastpf::kEmitF32 && kFastTypeBF16 == fastpf::kEmitBF16 && kFastTypeF16 == fastpf::kEmitF16,
              "C1 and C2 emit element types agree (native.h)");
static_assert(kFastMaxTotal == int(fastpf::kMaxTotalTokens), "request.h kMaxTotal");

/// The program layout of a DLL api: 1 = DLL v1 (2 faces, 24 workspaces), 2 = DLL v2 (1 face, 1 shared workspace).
inline fastpf::LayoutOptions fast_layout_for(int faces) {
    return faces == 1 ? fastpf::layout_options_v2() : fastpf::layout_options_v1();
}

/// Phase 2A/2B: capability probe helper for p2_prefix_has_chunk_iq (false on old DLLs).
inline bool fast_api_has_chunk_iq(const FastPrefillApi& api) noexcept { return api.has_chunk_iq(); }

/// R7.4 Phase 2C: capability probe helper for p2_prefix_has_kv_in_place (false on old DLLs).
inline bool fast_api_has_kv_in_place(const FastPrefillApi& api) noexcept { return api.has_kv_in_place(); }

/// FastPrefillPassPlan from C2's PlanResult (the fields C1's fast_check_plan reads).
inline FastPrefillPassPlan fast_pass_plan_from(const fastpf::PlanResult& r, int n, int faces) {
    FastPrefillPassPlan p;
    p.ok = r.ok;
    p.total = r.ok ? int(r.tokens) : n;
    p.passes = r.passes;
    p.arena_bytes = r.arena_bytes;
    p.plan_bytes = r.plan_bytes;
    p.faces = faces;
    p.iq_chunk = r.ok ? r.iq_chunk : 0;
    p.kv_in_place = r.ok ? r.kv_in_place : false;
    p.tier = r.ok ? r.tier : std::string();
    if (!r.ok) {                                          // a short token for INFO (the full text stays in r.err)
        const std::string& e = r.err;
        p.reason = e.find("chunk_iq_unsupported") != std::string::npos ? "chunk_iq_unsupported"
                 : e.find("FORCE_TIER") != std::string::npos ? "invalid_force_tier"
                 : e.find("FORCE_CHUNK_IQ") != std::string::npos ? "invalid_force_chunk_iq"
                 : e.find("lend cap") != std::string::npos || e.find("fit") != std::string::npos ? "plan_no_fit"
                 : e.find("prompt length") != std::string::npos ? "plan_length"
                 : e.find("model table") != std::string::npos ? "plan_no_table" : "plan_refused";
    }
    return p;
}

/// prefix DLL v3.3 WEIGHTS: a ModelTable's provenance - the digests of the metadata it was built from (the three hex
/// sha256 it keeps) and its row for a tensor (name, type, shape, offset, bytes, shard name and the path it resolved).
inline bool fast_table_digests(const fastpf::ModelTable& m, FastPackDigests& out) noexcept {
    return fast_pack_digests_from_hex(m.sha256_model_json, m.sha256_tensors_tsv, m.sha256_experts_tsv, out);
}
inline FastTensorOrigin fast_table_row(const fastpf::ModelTable& m, const std::string& name) {
    FastTensorOrigin o;
    for (const fastpf::Tensor& t : m.tensors) {
        if (t.name != name) continue;
        if (t.type < 0 || t.offset < 0 || t.bytes < 0) return o;
        for (int d = 0; d < 4; ++d)
            if (t.ne[d] < 0) return o;
        o.found = true;
        o.ggml_type = uint32_t(t.type);
        for (int d = 0; d < 4; ++d) o.ne[d] = uint64_t(t.ne[d]);
        o.shard_name = t.shard;
        o.shard_path = t.path;
        o.offset = uint64_t(t.offset);
        o.bytes = uint64_t(t.bytes);
        return o;
    }
    return o;
}

class FastPlannerC2 final : public FastPrefillPlanner {
public:
    /// Opens the pack's three metadata files (glm_model.json, glm_tensors.tsv, glm_experts.tsv) once.
    /// has_chunk_iq and has_kv_in_place default to false (old DLLs never receive new layouts unless probed/enabled).
    bool open(const std::string& pack_dir, int faces, std::string& err, bool allow_chunk_iq = false,
              bool allow_kv_in_place = false) {
        if (faces != 1 && faces != 2) { err = "fast prefill planner: faces must be 1 or 2"; return false; }
        faces_ = faces;
        has_chunk_iq_ = allow_chunk_iq && faces == 1;
        has_kv_in_place_ = allow_kv_in_place && faces == 1;
        return writer_.open(pack_dir, fast_layout_for(faces), err);
    }
    bool ready() const { return writer_.ready(); }
    int faces() const { return faces_; }
    bool has_chunk_iq() const noexcept { return has_chunk_iq_; }
    bool has_kv_in_place() const noexcept { return has_kv_in_place_; }
    void set_has_chunk_iq(bool on) noexcept { has_chunk_iq_ = on && faces_ == 1; }
    void set_has_kv_in_place(bool on) noexcept { has_kv_in_place_ = on && faces_ == 1; }
    void set_max_passes(int max_passes) noexcept { if (max_passes > 0) max_passes_ = max_passes; }
    const fastpf::ProgramWriter& writer() const { return writer_; }

    FastPrefillPassPlan plan(int n, uint64_t lend_cap_bytes) const override {
        return plan_for(n, lend_cap_bytes, has_chunk_iq_, max_passes_, has_kv_in_place_);
    }
    FastPrefillPassPlan plan_for(int n, uint64_t lend_cap_bytes, bool allow_chunk_iq, int max_passes) const override {
        return plan_for(n, lend_cap_bytes, allow_chunk_iq, max_passes, has_kv_in_place_);
    }
    FastPrefillPassPlan plan_for(int n, uint64_t lend_cap_bytes, bool allow_chunk_iq, int max_passes,
                                 bool allow_kv_in_place) const override {
        const bool eff_chunk = allow_chunk_iq && faces_ == 1;
        const bool eff_kvip = allow_kv_in_place && faces_ == 1;
        const int eff_passes = max_passes > 0 ? max_passes : max_passes_;
        const fastpf::PlanResult r = writer_.plan_tiered(int64_t(n), lend_cap_bytes, eff_chunk, eff_passes, -2, eff_kvip);
        FastPrefillPassPlan p = fast_pass_plan_from(r, n, faces_);
        if (r.ok) {
            std::lock_guard<std::mutex> lock(mu_);
            last_ = r;                                    // write_program's layout (the same request, the next call)
            last_cap_ = lend_cap_bytes;
            last_allow_chunk_iq_ = eff_chunk;
            last_allow_kv_in_place_ = eff_kvip;
            last_max_passes_ = eff_passes;
        }
        return p;
    }
    bool write_program(const std::string& path, const FastPrefillPassPlan& plan, std::string& err) const override {
        fastpf::PlanResult r;
        uint64_t cap = 0;
        bool allow_chunk = false;
        bool allow_kvip = false;
        int mp = max_passes_;
        {
            std::lock_guard<std::mutex> lock(mu_);
            r = last_;
            cap = last_cap_;
            allow_chunk = last_allow_chunk_iq_;
            allow_kvip = last_allow_kv_in_place_;
            mp = last_max_passes_;
        }
        // the plan the engine checked must be the one the layout came from (plan() is pure: same n, same cap)
        if (!r.ok || r.tokens != int64_t(plan.total) || r.passes != plan.passes || r.arena_bytes != plan.arena_bytes ||
            r.plan_bytes != plan.plan_bytes || r.iq_chunk != plan.iq_chunk || r.kv_in_place != plan.kv_in_place ||
            r.tier != plan.tier) {
            r = writer_.plan_tiered(int64_t(plan.total), cap, allow_chunk, mp, -2, plan.kv_in_place);
            if (!r.ok || r.passes != plan.passes || r.arena_bytes != plan.arena_bytes || r.plan_bytes != plan.plan_bytes ||
                r.iq_chunk != plan.iq_chunk || r.kv_in_place != plan.kv_in_place || r.tier != plan.tier) {
                err = "fast prefill program: the plan does not match the writer's layout";
                return false;
            }
        }
        if (r.iq_chunk != 0 && !(allow_chunk || has_chunk_iq_)) {
            err = "fast prefill program: chunk_iq model.tsv refused (DLL lacks p2_prefix_has_chunk_iq)";
            return false;
        }
        return writer_.write_program(path, r, err);
    }
    /// The table write_program's T rows come from (read once at open): its metadata digests and rows.
    bool table_digests(FastPackDigests& out) const override {
        return writer_.ready() && fast_table_digests(writer_.table(), out);
    }
    FastTensorOrigin table_row(const std::string& name) const override {
        return writer_.ready() ? fast_table_row(writer_.table(), name) : FastTensorOrigin{};
    }

private:
    fastpf::ProgramWriter writer_;
    int faces_ = 2;
    bool has_chunk_iq_ = false;
    bool has_kv_in_place_ = false;
    int max_passes_ = 8;
    mutable std::mutex mu_;
    mutable fastpf::PlanResult last_;
    mutable uint64_t last_cap_ = 0;
    mutable bool last_allow_chunk_iq_ = false;
    mutable bool last_allow_kv_in_place_ = false;
    mutable int last_max_passes_ = 8;
};

class FastSinkC2 final : public FastPrefillSink {
public:
    /// Throws std::invalid_argument (EmitCollector) when n is outside 1..262,144 or the ring is invalid.
    FastSinkC2(const int32_t* ids, int n, fastpf::ConvertOptions opt)
        : ids_(ids), n_(n), collector_(int64_t(n), std::move(opt)) {}
    int emit(int kind, int layer, int type, uint64_t offset, const void* data, uint64_t count) noexcept override {
        return collector_.receive(kind, layer, type, offset, data, count);
    }
    bool finish(PrefixImage& image, std::string& err) override {
        if (!collector_.error().empty()) { err = "emit refused: " + collector_.error(); return false; }
        if (!ids_ || n_ < 1) { err = "no prompt ids"; return false; }
        if (!collector_.set_tokens(ids_, size_t(n_), err)) return false;
        if (!collector_.finish(image, err)) {
            if (!collector_.error().empty() && err.find(collector_.error()) == std::string::npos) err += " (" + collector_.error() + ")";
            return false;
        }
        // a kv_in_place image carries the mode the engine sent to the DLL (import_prefix's 3-way check)
        if (kv_quant_ >= 0 && image.get("kv_in_place") == "1") image.set(kFastKvInPlaceQuantMeta, std::to_string(kv_quant_));
        return true;
    }
    void set_kv_in_place_quant(int mode) noexcept override { kv_quant_ = (mode >= 0 && mode <= 2) ? mode : -1; }
    const std::string& error() const { return collector_.error(); }
    /// W239 Part 3: EmitCollector::receive refuses any chunk with an Inf / NaN (F32, F16; BF16 before widening) and the
    /// raw tail comes from received rows only, so a finished image holds finite values only.
    bool verified_finite() const noexcept override { return true; }

private:
    const int32_t* ids_;
    int n_;
    int kv_quant_ = -1;                                   // set_kv_in_place_quant (-1: not told, no tag)
    fastpf::EmitCollector collector_;
};

/// The image meta of an in-memory image (C2 README sec.3-4, the open point W149A left): source_state_sha256 stays ''
/// (there is no handoff state.bin to hash; a made-up value would claim a file that does not exist), and producer names
/// the fast route so an image can always be told from the Python converter's ('glmnext-x8d-resident') and from the
/// engine's own export ('strata-glm-prod-export').
inline fastpf::ConvertOptions fast_convert_options(int api, bool kv_in_place = false) {
    fastpf::ConvertOptions c;
    c.raw_ring = fastpf::kDllRawRing;                     // the DLL emits 8 raw rows per MLA layer (export_method.inc)
    c.kv_in_place = kv_in_place;                          // R7.4 Phase 2C: DLL v3/img_v2 + fp16 KV only
    c.check_layout = false;                               // import_prefix runs prefix_image_check_layout / check_kv_in_place_layout
    c.producer = api == 2 ? (kv_in_place ? "strata-glm-gamma0-borrowed-v3" : "strata-glm-gamma0-borrowed-v2")
                          : "strata-glm-gamma0-borrowed-v1";
    return c;
}

/// One FastSinkC2 per request; EmitCollector's refusal of the request (an exception) becomes a null sink ("refused").
inline FastPrefillSinkFactory fast_sink_factory_c2(fastpf::ConvertOptions opt) {
    return [opt](const int32_t* ids, int n) -> std::unique_ptr<FastPrefillSink> {
        try {
            return std::unique_ptr<FastPrefillSink>(new FastSinkC2(ids, n, opt));
        } catch (const std::exception&) {
            return nullptr;
        }
    };
}

/// W239 build 5 Part 3 (STRATA_GLM_FAST_PREFILL_OPT bit 0): as fast_sink_factory_c2, the arrays from / back to `pool`.
inline FastPrefillPoolSinkFactory fast_sink_factory_c2_pooled(fastpf::ConvertOptions opt) {
    return [opt](const int32_t* ids, int n, PrefixBufferPool* pool, bool uninit) -> std::unique_ptr<FastPrefillSink> {
        try {
            fastpf::ConvertOptions c = opt;
            c.buffer_pool = pool;
            c.uninit_arrays = uninit;
            return std::unique_ptr<FastPrefillSink>(new FastSinkC2(ids, n, std::move(c)));
        } catch (const std::exception&) {
            return nullptr;
        }
    };
}

}  // namespace strata::glm
