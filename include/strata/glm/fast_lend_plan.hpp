// include/strata/glm/fast_lend_plan.hpp - GLMNEXT-26 gamma0 (opt-in, default OFF): the host decisions around the fast prefill
// DLL, without CUDA, so src/glm/fast_{lend,view,off}_test.cpp run exactly what engine.cu runs (the prefill_gate.hpp way).
//
//   fast_prefill_mode      open: OFF (dll_path empty and nothing else set) / ON (a complete configuration) / refuse
//   fast_open_sequence     open's end, ON only: engine fits -> DLL (sha256, LoadLibraryW, symbols) -> view -> staging ->
//                          DLL thread -> guard -> pi_open between two cudaMemGetInfo -> one INFO line.  OFF calls none
//                          of them and prints nothing.
//   fast_check_plan        a planner's answer against request.h (check_request) and borrow.h check_borrow's layout
//   fast_lend_check        the refusals that leave the cache untouched: no byte cache, the W8 ring lent, inside a
//                          prompt (el_prompt > 0), need > segment 0's usable at open, usable changed since open, free
//                          VRAM below the physical reserve
//   fast_lend_sequence     el_update(n, 0) -> drain (stager, s / xs / ss / cs / ps / es) -> pf_clear ->
//                          set_segment_usable(0, keep) + byte_admit (W133 sec.3.3; no "2 x 288 slots kept" rule)
//   fast_return_sequence   drain proof -> set_segment_usable(0, usable at open) + byte_admit -> warm_next = 0 ->
//                          byte_warm; no proof -> the span stays out of the cache and the engine is broken
//   fast_view_build/check  the LeaseExpert[46 * 288] host view of the expert arena; borrow.h iq_plan's checks
#pragma once

#include "strata/glm/fast_prefill_types.hpp"

#include <cstdint>
#include <exception>
#include <string>
#include <vector>

namespace strata::glm {

inline constexpr uint64_t fast_align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

/// The span a plan needs: borrow.h check_borrow's align_up(arena + plan_bytes, 256).
inline uint64_t fast_plan_need(const FastPrefillPassPlan& p) {
    return fast_align_up(p.arena_bytes + p.plan_bytes, kFastAlign);
}

inline bool fast_is_sha256_hex(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    return true;
}
inline std::string fast_lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}
/// borrow.h base_name: the part after the last '/' or '\'.
inline std::string fast_base_name(const std::string& path) {
    const size_t at = path.find_last_of("/\\");
    return at == std::string::npos ? path : path.substr(at + 1);
}

// ---- open: OFF / ON / refuse ------------------------------------------------------------------------------------------
enum class FastPrefillMode { Off, On, Refuse };

inline FastPrefillMode fast_prefill_mode(const FastPrefillOptions& o, std::string& why) {
    why.clear();
    if (o.dll_path.empty()) {
        const FastPrefillOptions d;
        const bool other = !o.dll_sha256.empty() || !o.permit.empty() || !o.report_dir.empty() || !o.pack_dir.empty() ||
                           o.planner != nullptr || bool(o.make_sink) || o.api != d.api || o.owner != d.owner ||
                           o.physical_reserve != d.physical_reserve || o.faces != d.faces ||
                           o.workspaces != d.workspaces || o.deadline_s != d.deadline_s ||
                           o.optional != d.optional || o.max_passes != d.max_passes;   // GLMNEXT-83 WP2 / Phase 1-2
        if (!other) return FastPrefillMode::Off;
        why = "fast prefill: options given without dll_path (a partial configuration is refused, not ignored)";
        return FastPrefillMode::Refuse;
    }
    auto refuse = [&why](const char* w) { why = w; return FastPrefillMode::Refuse; };
    if (!fast_is_sha256_hex(o.dll_sha256)) return refuse("fast prefill: dll_sha256 must be the DLL file's SHA-256 (64 hex)");
    if (o.api != 1 && o.api != 2) return refuse("fast prefill: api must be 1 or 2");
    if (o.faces != 1 && o.faces != 2) return refuse("fast prefill: faces must be 1 or 2");
    if (o.workspaces != 1 && o.workspaces != kFastWorkspacesV1) return refuse("fast prefill: workspaces must be 24 or 1");
    if (o.max_passes < 1 || o.max_passes > 1024) return refuse("fast prefill: max_passes must be in 1..1024");
    if (o.api == 1) {
        // borrow.h set_lease_guard's own name test (the DLL refuses anything else at the guard call)
        const std::string name = fast_base_name(o.permit);
        if (name.rfind("GPU-PERMIT-", 0) != 0 || name.size() < 16 || name.substr(name.size() - 4) != ".txt")
            return refuse("fast prefill: api 1 needs permit = the window's GPU-PERMIT-*.txt (the DLL v1 guard)");
        if (o.faces != 2 || o.workspaces != kFastWorkspacesV1)
            return refuse("fast prefill: api 1 (DLL v1) runs 2 IQ faces and 24 LtPlan workspaces only");
    } else {
        if (o.owner.empty()) return refuse("fast prefill: api 2 needs an owner for the v2 guard");
        if (!o.permit.empty()) return refuse("fast prefill: permit is for api 1 only");
    }
    if (o.physical_reserve == 0) return refuse("fast prefill: physical_reserve must be positive");
    if (o.deadline_s < 60 || o.deadline_s > 86400) return refuse("fast prefill: deadline_s must be in 60..86400");
    if (o.report_dir.empty()) return refuse("fast prefill: report_dir is required (per-request program and report)");
    if (!o.planner || !o.make_sink) return refuse("fast prefill: a planner and a sink factory are required");
    return FastPrefillMode::On;
}

/// Engine::open's last step (after every allocation, before the "ready" memory line).  OFF calls nothing: no
/// LoadLibraryW, guard, pi_open, view, staging or thread, and no stderr line.  Each op returns false with err set
/// (open fails: the serve refuses to start rather than run without the DLL it was given).
///   engine_fits    byte cache with an arena, the 5090 the DLL picks by name, report / pack dirs, no diagnostics
///   load           sha256 of the file (a mismatch never loads it), LoadLibraryW, the v1 symbols (v2 optional)
///   view           LeaseExpert[46 * 288] from the arena, checked as borrow.h iq_plan checks it
///   staging        the pinned staging cell (cudaHostAllocPortable, the largest blob rounded to 256 B)
///   start_thread   the DLL thread: pi_open, every guard and every run happen on it
///   guard          on the DLL thread: lease_guard_v1(permit, "", "", now + deadline) / lease_guard_v2(owner, ...)
///   dll_open       on the DLL thread: the 5090 current, cudaMemGetInfo, pi_open, cudaMemGetInfo
///   report         the INFO line (free before / after pi_open, its time)
///
/// GLMNEXT-83 WP2: f (optional) records the failing stage and code.  f->stage is set BEFORE each op runs, so an exception
/// out of an op still names its stage; an op may set f->code / f->os_error itself (engine.cu's ops do), otherwise the
/// stage's default code is filled in on failure (fast_open_default_code).  f == nullptr: exactly the R6 sequence.
struct FastOpenFailure {
    std::string stage;        ///< cli / mode / planner / engine_fits / load / view / staging / thread / guard / dll_open / report
    std::string code;         ///< a closed-vocabulary token (sec.3.2.2 of the GLMNEXT-83 design), "" = not failed
    std::string class_name;   ///< config / integrity / internal / unsupported / environment (fast_open_class)
    int os_error = 0;         ///< LoadLibraryW's GetLastError (126 = a dependent DLL missing, 193 = bad format, ...)
    std::string msg;          ///< the raw error text (engine log only; never telemetry)
};

/// The default code of a stage whose op failed without naming one.
inline const char* fast_open_default_code(const std::string& stage) {
    if (stage == "mode") return "mode";
    if (stage == "engine_fits") return "cuda";     // ECK(cudaGetDeviceCount / Properties): the only unnamed exit
    if (stage == "load") return "loader";
    if (stage == "view") return "view";
    if (stage == "staging") return "staging_alloc";
    if (stage == "thread") return "thread";
    if (stage == "guard") return "guard";
    if (stage == "dll_open") return "pi_open";
    if (stage == "cli") return "cli";
    if (stage == "planner") return "planner";
    return "threw";
}

template <class Ops>
bool fast_open_sequence(const FastPrefillOptions& o, Ops& ops, std::string& err, FastOpenFailure* f = nullptr) {
    auto at = [f](const char* stage) { if (f) { f->stage = stage; f->code.clear(); f->os_error = 0; } };
    auto failed = [f, &err]() {
        if (f) {
            if (f->code.empty()) f->code = fast_open_default_code(f->stage);
            f->msg = err;
        }
        return false;
    };
    std::string why;
    at("mode");
    const FastPrefillMode mode = fast_prefill_mode(o, why);
    if (mode == FastPrefillMode::Off) { if (f) *f = FastOpenFailure{}; return true; }
    if (mode == FastPrefillMode::Refuse) { err = why; return failed(); }
    at("engine_fits");
    if (!ops.engine_fits(err)) return failed();
    at("load");
    if (!ops.load(err)) return failed();
    at("view");
    if (!ops.view(err)) return failed();
    at("staging");
    if (!ops.staging(err)) return failed();
    at("thread");
    if (!ops.start_thread(err)) return failed();
    at("guard");
    if (!ops.guard(err)) return failed();
    at("dll_open");
    if (!ops.dll_open(err)) return failed();
    at("report");
    ops.report();
    if (f) *f = FastOpenFailure{};
    return true;
}

// ---- GLMNEXT-83 WP2: hard-fail / soft-fail at open (--fast-prefill-optional 1), design sec.3.2 -------------------------
/// The class of an open failure (sec.3.2.2's table).  A code outside the table is "internal" (hard): the safe side.
/// sha_mismatch and dll_unreadable are "integrity" in every stage (P3: a DLL whose content is not the pinned one is
/// never loaded and never silently skipped).  "threw" follows its stage when the stage is known to be soft (staging),
/// otherwise it is internal.
inline const char* fast_open_class(const FastOpenFailure& f) {
    const std::string& c = f.code;
    if (c == "sha_mismatch" || c == "dll_unreadable") return "integrity";
    if (c == "cli" || c == "mode" || c == "loader" || c == "api" || c == "sha_format" || c == "exports_v1" ||
        c == "exports_v2")
        return "config";
    if (c == "planner" || c == "gpu_unsupported" || c == "dll_missing" || c == "dll_load" || c == "view" ||
        c == "guard" || c == "pi_open")
        return "unsupported";
    if (c == "no_byte_cache" || c == "transfer_diag" || c == "report_dir" || c == "pack_dir" || c == "staging_alloc" ||
        c == "thread" || c == "dll_device" || c == "meminfo")
        return "environment";
    if (c == "threw" && f.stage == "staging") return "environment";
    return "internal";                                   // cuda, threw (any other stage), unknown
}

/// soft = the environment cannot run the DLL (unsupported / environment); hard = config / integrity / internal.
inline bool fast_open_is_soft(const FastOpenFailure& f) {
    const std::string k = fast_open_class(f);
    return k == "unsupported" || k == "environment";
}

/// What Engine::fast_prefill_status() reports (sec.3.2.3).  Default = OFF (nothing requested).
struct FastPrefillStatus {
    bool requested = false;   ///< a fast prefill configuration was given (dll_path set, or a refused partial one)
    bool on = false;          ///< the DLL is open (Engine::fast_prefill_on)
    bool skipped = false;     ///< optional=1 and a soft failure: the engine runs without the DLL
    std::string fail_class;   ///< "" or fast_open_class
    std::string stage;        ///< "" or the failing stage
    std::string code;         ///< "" or the failing code
    int os_error = 0;
};

/// fast_open_sequence with the optional soft-fail.  On a failure out_failure holds stage / code / class / os_error / msg.
/// o.optional && soft: ops.close() (pi_close if pi_open ran, the DLL thread joined, staging freed, view cleared, OFF),
/// ops.clear_cuda_error() (no stale cudaGetLastError for the next ECK), ops.warn(f) (E1, one stderr line), err cleared,
/// true (the engine opens without the DLL).  Otherwise false with err as R6 had it.  An exception out of an op is the
/// R6 error "fast prefill open: <what>" with code "threw" at the stage that was running.
template <class Ops>
bool fast_open_or_skip(const FastPrefillOptions& o, Ops& ops, std::string& err, FastOpenFailure& out_failure) {
    out_failure = FastOpenFailure{};
    bool ok = false;
    try {
        ok = fast_open_sequence(o, ops, err, &out_failure);
    } catch (const std::exception& e) {
        err = std::string("fast prefill open: ") + e.what();
        out_failure.code = "threw";
        out_failure.os_error = 0;
        out_failure.msg = err;
        ok = false;
    }
    if (ok) return true;
    out_failure.class_name = fast_open_class(out_failure);
    if (!(o.optional && fast_open_is_soft(out_failure))) return false;
    ops.close();
    ops.clear_cuda_error();
    ops.warn(out_failure);
    err.clear();
    return true;
}

/// A token for a line: [a-z0-9_] only, 1..64 characters; anything else is "other" (no path, no user text).
inline std::string fast_line_token(const std::string& s) {
    if (s.empty() || s.size() > 64) return "other";
    for (char c : s)
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) return "other";
    return s;
}

/// The raw text for msg=: CR / LF / TAB as spaces, at most max_bytes bytes (not cutting a UTF-8 sequence).
inline std::string fast_line_msg(const std::string& raw, size_t max_bytes = 200) {
    std::string s = raw;
    for (char& c : s) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    if (s.size() > max_bytes) {
        size_t n = max_bytes;
        while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;   // s[n] continues a sequence: back off
        s.resize(n);
    }
    return s;
}

/// E1 (stderr, one line, soft skip): WARN fast_prefill_open_skipped optional=1 class= stage= code= os_error= msg=
inline std::string fast_open_skipped_line(const FastOpenFailure& f) {
    return "WARN fast_prefill_open_skipped optional=1 class=" + fast_line_token(fast_open_class(f)) +
           " stage=" + fast_line_token(f.stage) + " code=" + fast_line_token(f.code) +
           " os_error=" + std::to_string(f.os_error) + " msg=" + fast_line_msg(f.msg);
}

/// E2 (stderr, optional=1 and a hard failure, before the serve's "strata-glm-serve: ..." line):
/// ERROR fast_prefill_open_failed class= stage= code= os_error=
inline std::string fast_open_failed_line(const FastOpenFailure& f) {
    return "ERROR fast_prefill_open_failed class=" + fast_line_token(fast_open_class(f)) +
           " stage=" + fast_line_token(f.stage) + " code=" + fast_line_token(f.code) +
           " os_error=" + std::to_string(f.os_error);
}

/// O2 (stdout before READY, skipped): INFO fast_prefill=0 fast_prefill_optional=1 fast_prefill_off_class= _stage= _code=
/// (no generic key such as reason=: server.py flattens every INFO before READY into one dict).
inline std::string fast_open_off_info_line(const FastPrefillStatus& s) {
    return "INFO fast_prefill=0 fast_prefill_optional=1 fast_prefill_off_class=" + fast_line_token(s.fail_class) +
           " fast_prefill_off_stage=" + fast_line_token(s.stage) + " fast_prefill_off_code=" + fast_line_token(s.code);
}

/// O1: the suffix of the ON line "INFO fast_prefill=1 ..." (optional=1 only; optional=0 keeps the R6 line).
inline const char* fast_open_on_suffix(bool optional) { return optional ? " fast_prefill_optional=1" : ""; }

// ---- GLMNEXT-83 WP2: the failure detail of one fast_prefill call (design sec.3.4.2) -----------------------------------
/// A closed-vocabulary token for a failed / refused / broken call's raw error text (the first row that matches, in the
/// table's order; nothing matched = "other").  The raw text never becomes the token (paths and names may be in it).
inline const char* fast_detail_token(const std::string& reason, const std::string& raw) {
    auto has = [&raw](const char* s) { return raw.find(s) != std::string::npos; };
    if (has("PREFIX_LEASE_STOP")) return "lease_stop";
    if (has("PREFIX_IMAGE_")) return "image_rows";        // GLMNEXT-85 B1: the DLL refused the PrefixImageRows (img_v1)
    if (has("PREFIX_KV_IN_PLACE_NONFINITE")) return "nonfinite";
    if (has("PREFIX_KV_IN_PLACE_")) return "kv_in_place"; // R7.4 Phase 2C: the DLL refused PrefixKvInPlace
    if (has("prefix lease physical reserve")) return "physical_reserve";
    if (has("resident VRAM admission")) return "vram_admission";
    if (has("LtPlan workspace cap")) return "lt_cap";
    if (has("out of memory")) return "oom";
    if (has("invalid resource handle")) return "invalid_resource_handle";
    if (has("short tensor read") || has("embedding row read") || has("short IQ layer read")) return "pack_read";
    if (has("token ID range")) return "token_range";
    if (has("nonfinite router input")) return "nonfinite";
    if (has("prefix export consumer rejected")) return "emit_rejected";
    if (has("cudaSetDevice on the DLL thread")) return "dll_device";
    if (has("image position")) return "convert_position";
    if (has("tokens_sha256")) return "convert_tokens";
    if (has("image logits")) return "convert_logits";
    if (reason == "import") return "import";
    // GLMNEXT-85 B1: Engine::fast_prefill_images' own refusals (before anything changed)
    if (reason.rfind("images_", 0) == 0) return "image_rows";
    if (reason == "no_img_v1" || reason == "img_v1_api" || reason == "image_mtp_off") return "img_v1";
    return "other";
}

/// stderr, once per failed / refused / broken call (ON only):
/// INFO fast_prefill_fallback route=<failed|refused|broken> reason=<token> detail=<token> msg=<raw, 200 bytes at most>
inline std::string fast_fallback_line(const std::string& route, const std::string& reason, const std::string& detail,
                                      const std::string& raw) {
    std::string r = reason.empty() ? std::string("-") : reason.substr(0, 64);
    for (char& c : r) if (c == ' ' || c == '\t' || c == '\n' || c == '\r') c = '_';   // as fast_report's reason
    return "INFO fast_prefill_fallback route=" + fast_line_token(route) + " reason=" + r +
           " detail=" + fast_line_token(detail) + " msg=" + fast_line_msg(raw);
}

// ---- a planner's answer ------------------------------------------------------------------------------------------------
/// request.h check_request (total <= 262,144, each pass 1..65,536, the passes cover the total), as tokens.
inline bool fast_check_passes(int total, const std::vector<int>& passes, std::string& why) {
    if (passes.empty() || total < 1 || total > kFastMaxTotal || passes.size() > size_t(total)) {
        why = "request_invalid"; return false;                           // "invalid prefix request"
    }
    int sum = 0;
    for (int p : passes) {
        if (p < 1 || p > total - sum) { why = "pass_coverage"; return false; }   // "prefix pass coverage"
        if (p > kFastMaxPass) { why = "pass_limit"; return false; }             // "prefix pass limit"
        sum += p;
    }
    if (sum != total) { why = "pass_total"; return false; }                      // "prefix pass total"
    return true;
}

/// The plan against the request contract, the options' program layout and the lend cap.
inline bool fast_check_plan(const FastPrefillPassPlan& p, int n, const FastPrefillOptions& o, uint64_t lend_cap,
                            std::string& why) {
    if (!p.ok) { why = p.reason.empty() ? "planner_refused" : p.reason; return false; }
    if (p.total != n) { why = "plan_total"; return false; }
    if (!fast_check_passes(n, p.passes, why)) return false;
    if (p.faces != o.faces) { why = "plan_faces"; return false; }
    if (p.arena_bytes == 0 || p.arena_bytes % kFastAlign || p.arena_bytes > (1ull << 50)) { why = "plan_arena"; return false; }
    if (p.plan_bytes != uint64_t(o.workspaces) * kFastWorkspaceBytes) { why = "plan_workspaces"; return false; }
    if (p.iq_chunk != 0) {
        if ((p.iq_chunk != 16 && p.iq_chunk != 8) || o.api != 2 || o.faces != 1 || o.workspaces != 1) {
            why = "plan_iq_chunk";
            return false;
        }
    }
    if (p.kv_in_place) {
        if (o.api != 2 || o.faces != 1 || o.workspaces != 1) {
            why = "plan_kv_in_place";
            return false;
        }
    }
    if (fast_plan_need(p) > lend_cap) { why = "need_exceeds_lend_cap"; return false; }
    return true;
}

/// The W133 / W134 timing model for C3's rule function: F per pass (7.4 s), 0.342 ms per token and gamma0's lend / return
/// / warm / convert / import (1.5 s, W134 sec.0-5).  The process's first DLL call's 7.3-8.6 s is paid at open (pi_open).
/// Opus 5.5 P2-1: kFastChunkPassFixedS calibrated to 3.2 s (matching measured 128K 8p = 92.9 s).
inline constexpr double kFastPassFixedS = 7.4, kFastChunkPassFixedS = 3.2, kFastPerTokenS = 0.342e-3, kFastOverheadS = 1.5;
inline double fast_prefill_estimate_s(int n, int passes) {
    return double(passes) * kFastPassFixedS + double(n) * kFastPerTokenS + kFastOverheadS;
}
/// Phase 2A/2B + P2-1: Chunk-IQ overlaps IQ H2D with MoE compute; calibrated non-hidden per-pass fixed cost is 3.2 s.
/// For full-IQ (iq_chunk == 0), this is identical to the 2-argument fast_prefill_estimate_s(n, passes).
inline double fast_prefill_estimate_s(int n, int passes, int iq_chunk) {
    if (iq_chunk == 0) return fast_prefill_estimate_s(n, passes);
    return double(passes) * kFastChunkPassFixedS + double(n) * kFastPerTokenS + kFastOverheadS;
}

// ---- lend ---------------------------------------------------------------------------------------------------------
enum class FastLendRefusal { None, NoByteCache, RingLent, InsidePrompt, NeedExceedsUsable, UsableChanged, BelowReserve };

inline const char* fast_lend_refusal_name(FastLendRefusal r) {
    switch (r) {
    case FastLendRefusal::None: return "none";
    case FastLendRefusal::NoByteCache: return "no_byte_cache";
    case FastLendRefusal::RingLent: return "ring_lent";
    case FastLendRefusal::InsidePrompt: return "inside_prompt";
    case FastLendRefusal::NeedExceedsUsable: return "need_exceeds_usable";
    case FastLendRefusal::UsableChanged: return "usable_changed";
    case FastLendRefusal::BelowReserve: return "free_below_reserve";
    }
    return "unknown";
}

/// The engine state fast_lend_check reads (taken before anything changes).
struct FastLendInputs {
    bool byte_cache = false;        ///< Impl::bytes_on with segment 0 and its base pointer
    bool ring_lent = false;         ///< W8-VRAM: segment 0's tail lent as the group prompt's ring (ring_lend && ring)
    int el_prompt = 0;              ///< Impl::el_prompt: > 0 inside a prompt
    uint64_t usable_open = 0;       ///< segment 0's usable bytes recorded at open
    uint64_t usable_now = 0;        ///< ea.segment_usable(0) now (a cache_slots knob or a rebuild changes it)
    uint64_t need = 0;              ///< fast_plan_need(plan)
    uint64_t free_bytes = 0;        ///< cudaMemGetInfo free just before (lending moves no physical VRAM)
    uint64_t physical_reserve = 0;  ///< FastPrefillOptions::physical_reserve (the DLL checks the same, entry_borrowed.inc:43-45)
};

inline FastLendRefusal fast_lend_check(const FastLendInputs& in) {
    if (!in.byte_cache) return FastLendRefusal::NoByteCache;
    if (in.ring_lent) return FastLendRefusal::RingLent;
    if (in.el_prompt > 0) return FastLendRefusal::InsidePrompt;
    if (in.need == 0 || fast_align_up(in.need, kFastAlign) > in.usable_open) return FastLendRefusal::NeedExceedsUsable;
    if (in.usable_now != in.usable_open) return FastLendRefusal::UsableChanged;
    if (in.free_bytes < in.physical_reserve) return FastLendRefusal::BelowReserve;
    return FastLendRefusal::None;
}

/// The cache keeps segment 0's [0, keep); [keep, usable_open) is lent, at least align(need, 256) bytes.
inline uint64_t fast_lend_keep(uint64_t usable_open, uint64_t need) {
    const uint64_t lend = fast_align_up(need, kFastAlign);
    return lend >= usable_open ? 0 : (usable_open - lend) & ~(kFastAlign - 1);
}

enum class FastLendStep {
    Lent,      ///< segment 0 is cut at keep; the span [keep, usable_open) is the DLL's
    Refused,   ///< a precondition failed (nothing changed) or the allocator refused the cut (atomic: nothing cut)
    Failed,    ///< el_update / the drain failed: the engine's streams are suspect (the caller resets the sequence)
};

/// The lend after fast_lend_check passed.  Ops:
///   bool el_update0(std::string& why)          Impl::el_update(n, 0): S and the C blocks below n + 64 taken back
///   bool drain(std::string& why)               Impl::el_drain(): stager, pf_last, streams s / xs / ss / cs / ps / es
///   void pf_clear()                            Impl::pf_clear(): no prefetch flag survives an eviction
///   bool cut(uint64_t keep, std::string& why)  set_segment_usable(0, keep) + byte_admit (busy: nothing cut)
template <class Ops>
FastLendStep fast_lend_sequence(Ops& ops, const FastLendInputs& in, uint64_t& keep, std::string& why) {
    keep = in.usable_open;
    const FastLendRefusal r = fast_lend_check(in);
    if (r != FastLendRefusal::None) { why = fast_lend_refusal_name(r); return FastLendStep::Refused; }
    if (!ops.el_update0(why)) return FastLendStep::Failed;
    if (!ops.drain(why)) return FastLendStep::Failed;
    ops.pf_clear();
    const uint64_t k = fast_lend_keep(in.usable_open, in.need);
    if (!ops.cut(k, why)) return FastLendStep::Refused;
    keep = k;
    return FastLendStep::Lent;
}

// ---- return ---------------------------------------------------------------------------------------------------------
/// The DLL drained its compute and copy streams after the call (entry_borrowed.inc:52-55): the span is free again.
inline bool fast_completion_proof(const PrefixCompletion& c, uint64_t epoch) {
    return epoch != 0 && c.epoch == epoch && c.join_complete == 1 && c.join_recorded == epoch;
}
/// The v3.3 entry's proof: the v3.2 proof, and the DLL's IQ producer / chunk streamer threads all joined
/// (worker_alive == 0) and no CUDA error on its streams (cuda_error == 0, the expand stream's final synchronize
/// included).  The v3.3 DLL may read the engine's weights, stage cells and CopyPool, so a call that cannot show all
/// three keeps them quarantined.
inline bool fast_completion_proof_v33(const PrefixCompletion& c, uint64_t epoch) {
    return fast_completion_proof(c, epoch) && c.worker_alive == 0 && c.cuda_error == 0;
}

// ---- kv_in_place: the engine's own device check of the caches it hands over -----------------------------------------
/// One latent / pooled base of a kv_in_place layer as cudaPointerGetAttributes saw it (engine.cu push_layer, before the
/// lend): the query succeeded (query_ok; the caller clears a failed query's error), the memory is device memory
/// (cudaMemoryTypeDevice) and it lives on the device the DLL runs on (device; < 0, no DLL device: refused).  The DLL
/// checks the same before any enqueue; this keeps an unsuitable cache from being offered at all (the call is refused
/// before anything is lent and the prompt takes the usual prefill).
inline bool fast_kv_in_place_device_ok(bool query_ok, bool device_memory, int ptr_device, int device) noexcept {
    return query_ok && device_memory && device >= 0 && ptr_device == device;
}

/// Ops:
///   void quarantine(std::string& why)                 no proof: the span stays out of the cache, the engine is broken
///   bool restore(uint64_t usable, std::string& why)   set_segment_usable(0, usable at open) + byte_admit
///   void rewind_warm()                                warm_next = 0
///   bool warm(std::string& why)                       byte_warm: the profile order into the free space (no eviction)
template <class Ops>
bool fast_return_sequence(Ops& ops, bool proof, uint64_t usable_open, std::string& why) {
    if (!proof) { ops.quarantine(why); return false; }
    if (!ops.restore(usable_open, why)) return false;
    ops.rewind_warm();
    return ops.warm(why);
}

// ---- the arena's host view ------------------------------------------------------------------------------------------
/// view[il * 288 + e] for il in moe_layers (each 3..44): host = A.blob(il, e), mapped = pinned ? host : nullptr,
/// bytes = the layer's blob, ty = {gate/up type, gate/up type, down type}, off = {0, up_off, down_off} (arena.cpp:69-73).
/// Every other row (0..2, 45) is zero.  Arena: ExpertArena or a test double with has(il), layer(il) (blob, up_off,
/// down_off, gu_type, d_type), blob(il, e) and pinned(il, e).
template <class Arena>
bool fast_view_build(const Arena& A, const std::vector<int>& moe_layers, std::vector<LeaseExpert>& view, std::string& err) {
    view.assign(size_t(kFastViewExperts), LeaseExpert{});
    for (int il : moe_layers) {
        if (il < kFastFirstRouted || il > kFastLastRouted) {
            err = "fast prefill view: routed layer " + std::to_string(il) + " outside 3..44 (borrow.h iq_plan)";
            return false;
        }
        if (!A.has(il)) { err = "fast prefill view: the arena has no layer " + std::to_string(il); return false; }
        const auto& l = A.layer(il);
        for (int e = 0; e < kFastRouted; ++e) {
            LeaseExpert& x = view[size_t(il) * size_t(kFastRouted) + size_t(e)];
            x.host = A.blob(il, e);
            x.mapped = A.pinned(il, e) ? x.host : nullptr;
            x.remote = nullptr;
            x.bytes = l.blob;
            x.ty[0] = l.gu_type; x.ty[1] = l.gu_type; x.ty[2] = l.d_type;
            x.off[0] = 0; x.off[1] = l.up_off; x.off[2] = l.down_off;
        }
    }
    return true;
}

/// borrow.h iq_plan's checks for routed layer L, without throwing: role bytes are positive multiples of 288, every
/// expert has host bytes, bytes = the three slices, off = {0, gate, gate + up}, ty = the roles' types.
inline bool fast_view_check_layer(int L, const LeaseExpert* ex, const uint64_t role_bytes[3], const int role_type[3],
                                  std::string& err) {
    const std::string at = "fast prefill view: layer " + std::to_string(L) + ": ";
    if (L < kFastFirstRouted || L > kFastLastRouted) { err = at + "routed main layer 3..44 only"; return false; }
    uint64_t slice[3];
    for (int r = 0; r < 3; ++r) {
        if (!role_bytes[r] || role_bytes[r] % kFastRouted) { err = at + "role bytes"; return false; }
        slice[r] = role_bytes[r] / kFastRouted;
    }
    for (int e = 0; e < kFastRouted; ++e) {
        const LeaseExpert& d = ex[size_t(L) * size_t(kFastRouted) + size_t(e)];
        if (!d.host) { err = at + "expert " + std::to_string(e) + " without host backing"; return false; }
        if (d.bytes != slice[0] + slice[1] + slice[2]) { err = at + "expert " + std::to_string(e) + " bytes"; return false; }
        uint64_t off = 0;
        for (int r = 0; r < 3; ++r) {
            if (d.off[r] != off || d.ty[r] != role_type[r]) {
                err = at + "expert " + std::to_string(e) + " role layout/type";
                return false;
            }
            off += slice[r];
        }
    }
    return true;
}

}  // namespace strata::glm
