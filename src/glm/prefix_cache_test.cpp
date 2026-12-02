// src/glm/prefix_cache_test.cpp - GLMNEXT-32 Phase 1 host test (no CUDA, no GPU, no model).
//
// Tests:
//   1. Default OFF (ram_gib == 0): CLI/env parsing (0..128, SEIDAN_ > SPARSION_ > STRATA_GLM_), PrefixCache(0)
//      no-op, Sequence with hooks unset is byte-identical to legacy behavior.
//   2. req=74-style 1-turn rollback: checkpoints at T1=20,000 and T2=63,631, live at 64,004 -> new prompt diverges
//      at 63,631 -> hits T2 checkpoint, recomputes ONLY 373 tokens, tokens match full-prefill oracle identically.
//   3. req=9-style scoped image-span matching: text checkpoint at 31,135 reused when new prompt (39,433) has 3 images
//      starting at pos >= 31,135 (via RAM cache AND resident/snapshot when scoped_image_prefix_reuse=true); refused
//      when image lies inside [0, 31,135), straddles 31,135, has mismatched SHA-256, or rows are unreadable; text
//      request refused on image state; --image-prefix-reuse 0 preserves legacy behavior even when RAM cache is ON.
//   4. Multi-conversation LRU switching (req=58/75 style): Chat A / B / C switching, LRU eviction order, exact byte
//      accounting, oversized entry skipped safely without evicting or crashing, duplicate/precision upgrade rules.
//   5. Precision provenance tag separation (Exact vs FastPrefillApprox) + Fast Prefill route interaction:
//      do not overwrite longer RAM checkpoint reuse (63,631 / 64,004 -> 373 todo) with slower Fast Prefill restart.
//   6. Safe fallback & engine invariants: restore failure falls back cleanly (aged_heat_reset == false), save failure /
//      bad_alloc continues cleanly without resetting engine, MTP cumulative counters stay synchronized, never downgrade
//      from longer live resident/snapshot state, structured INFO prefix_cache log format check.
// GLMNEXT-32 Phase 2 (auto-pin; the Phase 2 design, sec. 5.1):
//   T7  PrefixPinPlanner: chained-hash LCP (binary search = brute force), own history, snap / align, image clamp,
//       min_tokens / gain / covered / promote_end, pin_first (M2), observe, the CLI value parsers.
//   T8  PrefixCache classes: I1-I4, soft split, pin_max, the decayed score (hot / cold, grace, First), probation,
//       distinct-suffix promotion, AlreadyPresent promotion, SkippedNoRoom (put and reserve), reserve / commit / cancel
//       and the overrun settle, clear(scope), side-effect-free queries, block-hash byte accounting, P == 0 == Phase 1.
//   T9  Sequence split prefill on every route (forward, prompt step, Text FastPF prefix / no split / unplanned / how 3
//       refused and failed), Phase B short pass, promote_end, cancel in Phase A / B, observe on every return path,
//       export failure / bad_alloc, prefix_cache_reused == (prefix_cache_used ? reused : 0), digest rows (N4).
//   T10 Vision: text pin from an image request, clamp, image_no_reuse (X1), Option B1 / Option A (split_eff = B,
//       B == split, B < split without the conditions), no double read of [0, split).
//   T11 CLI / env values (the parsers, the --context bounds of options(): explicit > context refused, defaults
//       clamped; serve.cpp's options() itself is checked by the serve build).
//   T12 auto-pin OFF: the Phase 1 scenarios through PrefixCache(PrefixCacheConfig{P = 0}) equal PrefixCache(T);
//       the report lines.
//   T13 2,000 pseudo-random requests (3 systems, 10 conversations, rollbacks, images, cancels, fast refused / failed,
//       PCACHE CLEAR) with I1-I4, the oracle and the reuse definition checked after every request.
// native q8 / q4 entries:
//   the estimate (prefix_export_shape with the row bytes) covers every commit on the production layout: reserve_overrun 0,
//      actual <= expected + max(2 MiB, expected / 64), short boundaries, NextN on / off, Turn / Pinned, f16 / q8 / q4.
//   entry bytes at 128K / 256K and the slots of a 16 GiB budget (9/15/24, 4/8/13).
//   single-format: put / commit refuse every other format (F16, q4, tags without rows, stride, kv_in_place, duplicates) as Invalid
//      before any eviction, upgrade, promotion or accounting; the reservation is released once.
//   fp16: --prefix-cache-kv-native is a no-op (estimate, entries, results, event line).
//   2,000 operations on a q8 native cache with cache invariants after each.   the CLI / env value and the cache format helpers.
#include "strata/glm/prefix_cache.hpp"
#include "strata/glm/prefix_pin_planner.hpp"
#include "serve_protocol.hpp"
#include "serve_fast_prefill.hpp"
#include "prefix_cache_report.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::glm;
using namespace strata::glm::serve;

static int g_checks = 0;
static int g_fails = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

static bool has(const std::string& s, const std::string& sub) {
    return s.find(sub) != std::string::npos;
}

static void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v && *v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

// Synthetic image fixtures matching image_prefix_reuse_test.cpp's row layout (width = 16 for fast CPU tests).
constexpr size_t kImgW = 16;
constexpr int32_t kImgTok = 7;

struct ImgFixture {
    std::vector<int32_t> positions;
    std::vector<float> rows;
};
static std::map<std::string, ImgFixture> g_img_files;

static std::vector<float> make_img_rows(int count, int seed, int poke_idx = -1) {
    std::vector<float> r(size_t(count) * kImgW);
    uint32_t x = 2463534242u ^ uint32_t(seed * 7919 + 13);
    for (float& v : r) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        v = float(x % 20001) / 1000.0f - 10.0f;
    }
    if (poke_idx >= 0 && size_t(poke_idx) < r.size()) {
        uint32_t bits = 0;
        std::memcpy(&bits, &r[size_t(poke_idx)], 4);
        bits ^= 1u;
        std::memcpy(&r[size_t(poke_idx)], &bits, 4);
    }
    return r;
}

static uint64_t img_row_digest(const float* row) {
    uint64_t h = 14695981039346656037ull;
    const auto* b = reinterpret_cast<const uint8_t*>(row);
    for (size_t i = 0; i < kImgW * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

struct ImgSpec { int begin, count, seed, poke = -1; };

static std::vector<int32_t> make_text_ids(size_t n, int salt) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        int32_t tok = int32_t((i * 7 + size_t(salt) * 3 + 1) % 16);
        if (tok == kImgTok) tok = 3;
        v[i] = tok;
    }
    return v;
}

static Request make_img_req(std::vector<int32_t> ids, const std::string& key, const std::vector<ImgSpec>& imgs, int max_new = 4) {
    Request r;
    r.max_new = max_new;
    ImgFixture fx;
    for (const auto& im : imgs) {
        auto rows = make_img_rows(im.count, im.seed, im.poke);
        for (int i = 0; i < im.count; ++i) {
            ids[size_t(im.begin + i)] = kImgTok;
            fx.positions.push_back(im.begin + i);
        }
        fx.rows.insert(fx.rows.end(), rows.begin(), rows.end());
    }
    r.ids = std::move(ids);
    if (!imgs.empty()) {
        g_img_files[key] = std::move(fx);
        r.vision_path = key;
    }
    return r;
}

struct FakeStats {
    int expert_hits = 0, expert_v100 = 0, expert_loads = 0, expert_cpu = 0;
    int drafted = 0, accepted = 0;
    double ms = 0;
};

// Recurrent fake engine: every token or image row folds into `state`, so any wrong prefix/rollback/image immediately
// diverges from the full-prefill oracle.  Supports export_prefix / import_prefix (storing state + synthetic payload
// proportional to length) and fast_prefill.
struct FakeEngine {
    std::vector<int32_t> fed;
    uint64_t state = 0;
    bool vision = false;
    int resets = 0;
    int heat_resets = 0;
    int prefill_tokens_computed = 0;
    int fast_calls = 0;
    int drafted = 0, accepted = 0;
    size_t payload_bytes_per_tok = 8; // synthetic PrefixImage payload size per token for deterministic budget tests
    size_t payload_fixed_bytes = 256;
    bool fail_export = false;
    bool fail_import = false;
    bool throw_bad_alloc_save = false;
    bool fast_on = true;
    double fast_plan_est_s = 12.0;    // realistic ~12s fast prefill estimate for 64K
    // GLMNEXT-32 Phase 2 test controls
    int prompt_steps = 0;             // prompt_step calls
    int stop_at_prompt_step = 0;      // > 0: the call with this count sets *stop_flag and answers cancelled
    std::atomic<bool>* stop_flag = nullptr;
    bool fail_prompt_step = false;    // answers false without a stop (Sequence throws: an ERR request)
    std::string fast_mode = "fast";   // fast | refused (nothing changed) | failed (reset) | cancelled (reset)
    int plan_refuse_n = -1;           // fast_prefill_plan(n) answers ok = false for this n
    std::vector<int> fast_reads;      // n of every fast_prefill call

    int64_t position() const { return int64_t(fed.size()); }
    void reset() {
        fed.clear(); state = 0; vision = false; drafted = 0; accepted = 0; ++resets;
    }
    bool reset_heat_new_prompt() { ++heat_resets; return true; }

    void mix(uint64_t v) { state = state * 1000003ull + v + 1ull; }
    static void logits_from(uint64_t st, std::vector<float>& logits) {
        logits.assign(16, -10.0f);
        logits[size_t(st % 16)] = 10.0f;
    }

    bool forward(const int32_t* ids, int n, std::vector<float>& logits, FakeStats* st, std::string&) {
        for (int i = 0; i < n; ++i) {
            fed.push_back(ids[i]);
            mix(uint64_t(ids[i]));
        }
        prefill_tokens_computed += n;
        logits_from(state, logits);
        if (st) st->expert_hits = n;
        return true;
    }

    bool prompt_step(const Request& r, size_t begin, std::vector<float>& logits, FakeStats* st, std::string& err,
                     const std::atomic<bool>& stop) {
        ++prompt_steps;
        if (fail_prompt_step) { err = "injected prompt failure"; return false; }
        if (stop_flag && stop_at_prompt_step > 0 && prompt_steps >= stop_at_prompt_step) {
            stop_at_prompt_step = 0;
            stop_flag->store(true);
        }
        if (stop.load()) { err = "canceled"; return false; }
        if (begin != fed.size()) { err = "begin != position"; return false; }
        ImgFixture images;
        if (!r.vision_path.empty()) {
            auto it = g_img_files.find(r.vision_path);
            if (it == g_img_files.end()) { err = "missing fixture"; return false; }
            images = begin == 0 ? it->second : image_suffix(it->second, begin, kImgW);
            vision = true;
        }
        const size_t n = r.ids.size() - begin;
        for (size_t i = 0; i < n; ++i) {
            const int pos = int(begin + i);
            auto itp = std::lower_bound(images.positions.begin(), images.positions.end(), pos);
            fed.push_back(r.ids[size_t(pos)]);
            if (itp != images.positions.end() && *itp == pos) {
                mix(img_row_digest(images.rows.data() + size_t(itp - images.positions.begin()) * kImgW) | (1ull << 63));
            } else {
                mix(uint64_t(r.ids[size_t(pos)]));
            }
        }
        prefill_tokens_computed += int(n);
        logits_from(state, logits);
        if (st) st->expert_hits = int(n);
        return true;
    }

    bool export_prefix(PrefixImage& img, std::string& err) const {
        if (throw_bad_alloc_save) throw std::bad_alloc();
        if (fail_export || vision || fed.empty()) { err = "export refused"; return false; }
        img = PrefixImage{};
        img.set("position", std::to_string(fed.size()));
        img.set("state", std::to_string(state));
        const size_t bytes = payload_fixed_bytes + fed.size() * payload_bytes_per_tok;
        auto& arr = img.put("state/blob", "f32", {int64_t(bytes / 4)}, false);
        if (arr.data.size() >= sizeof(uint64_t)) {
            std::memcpy(arr.data.data(), &state, sizeof(uint64_t));
        }
        return true;
    }

    bool import_prefix(const PrefixImage& img, std::string& err) {
        if (fail_import) { err = "injected import failure"; return false; }
        const std::string pos_s = img.get("position");
        const std::string st_s = img.get("state");
        if (pos_s.empty() || st_s.empty()) { err = "bad image meta"; return false; }
        // Mimic real Engine::import_prefix -> reset_sequence(false)
        drafted = 0; accepted = 0; vision = false;
        state = std::stoull(st_s);
        const size_t n = size_t(std::stoull(pos_s));
        fed.assign(n, 0); // caller overwrites fed with entry->ids; position() == n
        return true;
    }

    // FastPromptDriver interface
    bool fast_prefill_on() const { return fast_on; }
    FastPrefillPlan fast_prefill_plan(int n) const {
        FastPrefillPlan p;
        p.ok = true; p.lend_cap = 1000000; p.need = 1000;
        p.passes = {n};
        p.est_s = fast_plan_est_s;
        if (n == plan_refuse_n) { p.ok = false; p.passes.clear(); p.reason = "test_refused"; }
        return p;
    }
    bool fast_prefill(const int32_t* ids, int n, std::vector<float>& logits, FakeStats* st, std::string&,
                      const std::atomic<bool>*, FastPrefillInfo* info) {
        ++fast_calls;
        fast_reads.push_back(n);
        if (fast_mode != "fast") {
            if (fast_mode != "refused") reset();
            if (info) { info->route = fast_mode; info->reason = "test"; }
            return false;
        }
        reset();
        for (int i = 0; i < n; ++i) { fed.push_back(ids[i]); mix(uint64_t(ids[i])); }
        logits_from(state, logits);
        if (st) *st = FakeStats{};
        if (info) { info->route = "fast"; info->passes = 1; }
        return true;
    }
};

struct Rig {
    FakeEngine e;
    PrefixCache cache;
    std::vector<std::string> logs;
    bool spans_throw = false;
    bool snap_valid = false;
    std::vector<int32_t> snap_fed;
    uint64_t snap_state = 0;
    bool snap_vision = false;
    int snap_drafted = 0, snap_accepted = 0;
    bool allow_approx_lookup = true;
    Sequence<FakeEngine, FakeStats> q;

    // Phase 1: PrefixCache(budget).  GLMNEXT-32 Phase 2: PrefixCache(PrefixCacheConfig) (auto-pin tests).
    explicit Rig(uint64_t cache_budget_bytes, bool ipr = true, bool snapshots = true, bool with_mtp = false)
        : Rig(PrefixCache(cache_budget_bytes), ipr, snapshots, with_mtp) {}
    explicit Rig(const PrefixCacheConfig& cache_config, bool ipr = true, bool snapshots = true, bool with_mtp = false)
        : Rig(PrefixCache(cache_config), ipr, snapshots, with_mtp) {}
    Rig(PrefixCache&& c, bool ipr, bool snapshots, bool with_mtp)
        : cache(std::move(c)),
          q(e, 262144, 4096, {},
            with_mtp
                ? Sequence<FakeEngine, FakeStats>::MtpStep(
                      [this](int32_t tok, std::vector<int32_t>& em, std::vector<float>& lg, FakeStats& st, std::string& err, int) {
                          if (!e.forward(&tok, 1, lg, &st, err)) return false;
                          st.drafted = ++e.drafted;
                          st.accepted = ++e.accepted;
                          em = {int32_t(e.state % 16)};
                          return true;
                      })
                : Sequence<FakeEngine, FakeStats>::MtpStep{},
            [this](const Request& r, size_t b, std::vector<float>& lg, FakeStats& st, std::string& err,
                   const std::atomic<bool>& stop, const std::function<void(size_t, size_t)>& pp) {
                const bool ok = e.prompt_step(r, b, lg, &st, err, stop);
                if (ok) pp(r.ids.size() - b, r.ids.size() - b);
                return ok;
            }) {
        q.short_max = 0;
        q.text_prompt_callback = true;
        if (snapshots) {
            q.prompt_snapshot_save = [this](std::string&) {
                snap_fed = e.fed; snap_state = e.state; snap_vision = e.vision;
                snap_drafted = e.drafted; snap_accepted = e.accepted; snap_valid = true;
                return true;
            };
            q.prompt_snapshot_restore = [this](std::string& err) {
                if (!snap_valid) { err = "unavailable"; return false; }
                e.fed = snap_fed; e.state = snap_state; e.vision = snap_vision;
                e.drafted = snap_drafted; e.accepted = snap_accepted;
                return true;
            };
            q.prompt_snapshot_clear = [this] { snap_valid = false; snap_fed.clear(); };
            q.prompt_snapshot_size = [this] { return snap_valid ? uint64_t(123) : 0ull; };
        }
        if (ipr) {
            q.image_prefix_reuse = true;
            q.image_spans_of = [this](const Request& r) {
                if (spans_throw) throw std::runtime_error("unreadable");
                const auto& fx = g_img_files.at(r.vision_path);
                return image_spans(fx.positions, fx.rows.data(), kImgW);
            };
        }
        if (cache.enabled()) {
            q.scoped_image_prefix_reuse = true;
            auto to_cs = [](const std::vector<ImageSpan>& in) {
                std::vector<PrefixImageSpan> out;
                for (const auto& s : in) out.push_back({s.begin, s.count, s.digest});
                return out;
            };
            auto from_cs = [](const std::vector<PrefixImageSpan>& in) {
                std::vector<ImageSpan> out;
                for (const auto& s : in) out.push_back({s.begin, s.count, s.digest});
                return out;
            };
            q.prefix_cache_lookup = [this, to_cs](const std::vector<int32_t>& ids,
                                                  const std::vector<ImageSpan>& cur_spans,
                                                  size_t min_len) {
                const auto m = cache.best_match(ids, to_cs(cur_spans), allow_approx_lookup, min_len);
                Sequence<FakeEngine, FakeStats>::PrefixCacheHit out;
                if (!m.hit) {
                    char ex[64];
                    std::snprintf(ex, sizeof ex, "resident_reused=%zu", min_len);
                    logs.push_back(PrefixCache::format_event_line("miss", ex, cache.used_bytes(), cache.slots(), ids.size(), 0.1));
                    return out;
                }
                out.hit = true;
                out.id = m.id;
                out.len = m.matched_len;
                out.approximate = (m.precision != PrefixPrecision::Exact);
                return out;
            };
            q.prefix_cache_restore = [this, from_cs](uint64_t id,
                                                     std::vector<int32_t>& out_ids,
                                                     std::vector<float>& out_lg,
                                                     std::vector<ImageSpan>& out_spans,
                                                     bool& out_approx,
                                                     std::string& err) {
                const PrefixCacheEntry* ent = cache.find_by_id(id);
                if (!ent || !e.import_prefix(ent->image, err)) {
                    logs.push_back(PrefixCache::format_event_line("skip", "reason=import_failed", cache.used_bytes(), cache.slots(), 0, 0.1));
                    return false;
                }
                e.fed = ent->ids;
                out_ids = ent->ids;
                out_lg = ent->logits;
                out_spans = from_cs(ent->image_spans);
                out_approx = (ent->precision != PrefixPrecision::Exact);
                char ex[128];
                std::snprintf(ex, sizeof ex, "id=%llu precision=%s",
                              (unsigned long long)ent->id, prefix_precision_name(ent->precision));
                logs.push_back(PrefixCache::format_event_line("hit", ex, cache.used_bytes(), cache.slots(), ent->ids.size(), 0.5));
                return true;
            };
            q.prefix_cache_save = [this, to_cs](const std::vector<int32_t>& ids,
                                                const std::vector<float>& lg,
                                                const std::vector<ImageSpan>& spans,
                                                bool approx,
                                                std::string& err) {
                const PrefixPrecision prec = approx ? PrefixPrecision::FastPrefillApprox : PrefixPrecision::Exact;
                auto cs = to_cs(spans);
                if (cache.contains_equivalent(ids, cs, prec, true)) return false;
                PrefixImage img;
                if (!e.export_prefix(img, err)) {
                    logs.push_back(PrefixCache::format_event_line("skip", "reason=export_failed", cache.used_bytes(), cache.slots(), ids.size(), 0.1));
                    return false;
                }
                img.set("tokens_sha256", prefix_tokens_sha256(ids.data(), ids.size()));
                img.set("precision", prefix_precision_name(prec));
                const auto res = cache.put(ids, std::move(cs), lg, std::move(img), prec);
                for (const auto& ev : res.evicted) {
                    char ex[128];
                    std::snprintf(ex, sizeof ex, "id=%llu precision=%s entry_mib=%.1f",
                                  (unsigned long long)ev.id, prefix_precision_name(ev.precision),
                                  double(ev.bytes) / 1048576.0);
                    logs.push_back(PrefixCache::format_event_line("evict", ex, cache.used_bytes(), cache.slots(), ev.len, 0.0));
                }
                if (res.status == PrefixCachePutStatus::Stored || res.status == PrefixCachePutStatus::UpgradedExact) {
                    char ex[160];
                    std::snprintf(ex, sizeof ex, "id=%llu precision=%s entry_mib=%.1f",
                                  (unsigned long long)res.id, prefix_precision_name(prec),
                                  double(res.entry_bytes) / 1048576.0);
                    logs.push_back(PrefixCache::format_event_line("save", ex, cache.used_bytes(), cache.slots(), ids.size(), 0.4));
                    return true;
                }
                return false;
            };
        }
    }

    Result run(const Request& r, std::vector<int32_t>* out = nullptr) {
        std::atomic<bool> stop{false};
        e.stop_flag = &stop;
        struct Clear { std::atomic<bool>*& f; ~Clear() { f = nullptr; } } clear_flag{e.stop_flag};
        return q.run(r, stop, [this](size_t a, size_t b) { pp.emplace_back(a, b); },
                     [&](int32_t tok) { if (out) out->push_back(tok); });
    }
    std::vector<std::pair<size_t, size_t>> pp;   // every PP (read, total) of the requests run
};

static std::vector<int32_t> oracle_tokens(const Request& r) {
    Rig ref(0, false, false);
    std::vector<int32_t> out;
    ref.run(r, &out);
    return out;
}

static void test_cli_env_and_default_off() {
    // CLI parser validation
    check(parse_prefix_cache_ram_gib("0") == 0.0, "parse 0");
    check(parse_prefix_cache_ram_gib("0.0") == 0.0, "parse 0.0");
    check(std::abs(parse_prefix_cache_ram_gib("16.5") - 16.5) < 1e-9, "parse 16.5");
    check(parse_prefix_cache_ram_gib("128") == 128.0, "parse 128");
    for (const char* bad : {"", "-0.1", "-1", "128.1", "256", "nan", "NaN", "inf", "-inf", "16gib", "abc"}) {
        bool threw = false;
        try { (void)parse_prefix_cache_ram_gib(bad); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, std::string("parse rejects '") + bad + "'");
    }

    // Env fallback precedence: SEIDAN_ > SPARSION_ > STRATA_GLM_
    set_env_var("SEIDAN_PREFIX_CACHE_RAM_GIB", "");
    set_env_var("SPARSION_PREFIX_CACHE_RAM_GIB", "");
    set_env_var("STRATA_GLM_PREFIX_CACHE_RAM_GIB", "");
    check(sparsion::getenv_prefixed("STRATA_GLM_PREFIX_CACHE_RAM_GIB") == nullptr, "env unset");
    set_env_var("STRATA_GLM_PREFIX_CACHE_RAM_GIB", "8");
    check(std::string(sparsion::getenv_prefixed("STRATA_GLM_PREFIX_CACHE_RAM_GIB")) == "8", "env legacy fallback");
    set_env_var("SPARSION_PREFIX_CACHE_RAM_GIB", "12");
    check(std::string(sparsion::getenv_prefixed("STRATA_GLM_PREFIX_CACHE_RAM_GIB")) == "12", "env SPARSION wins over STRATA_GLM");
    set_env_var("SEIDAN_PREFIX_CACHE_RAM_GIB", "24");
    check(std::string(sparsion::getenv_prefixed("STRATA_GLM_PREFIX_CACHE_RAM_GIB")) == "24", "env SEIDAN wins over SPARSION");
    set_env_var("SEIDAN_PREFIX_CACHE_RAM_GIB", "");
    set_env_var("SPARSION_PREFIX_CACHE_RAM_GIB", "");
    set_env_var("STRATA_GLM_PREFIX_CACHE_RAM_GIB", "");

    // Disabled PrefixCache(0) is a complete no-op
    PrefixCache off_cache(0);
    check(!off_cache.enabled() && off_cache.budget_bytes() == 0 && off_cache.used_bytes() == 0 && off_cache.slots() == 0,
          "PrefixCache(0) disabled");
    PrefixImage img;
    img.put("a", "f32", {4});
    auto pr = off_cache.put({1, 2, 3}, {}, {0.0f}, img, PrefixPrecision::Exact);
    check(pr.status == PrefixCachePutStatus::Disabled && off_cache.slots() == 0, "PrefixCache(0) put is no-op");
    auto mr = off_cache.best_match({1, 2, 3}, {}, true);
    check(!mr.hit && off_cache.stats().misses == 0, "PrefixCache(0) best_match is no-op");

    // Default OFF Sequence matches legacy behavior byte-for-byte
    Rig off(0, true, true);
    Request t1; t1.max_new = 4; t1.ids = make_text_ids(32, 1);
    std::vector<int32_t> o1;
    auto r1 = off.run(t1, &o1);
    check(!r1.prefix_cache_used && !r1.prefix_cache_saved && r1.prefix_cache_restore_ms == 0.0 &&
          r1.prefix_cache_save_ms == 0.0 && off.logs.empty(), "OFF: zero prefix_cache activity");
    // Image on text state with OFF (scoped_image_prefix_reuse == false) keeps W27 image_kind refusal
    auto e2 = t1.ids;
    for (int i = 0; i < 4; ++i) e2.push_back(kImgTok);
    e2.push_back(2);
    auto img_req = make_img_req(e2, "off_img", {{32, 4, 101}});
    auto r2 = off.run(img_req);
    check(r2.reused == 0 && r2.prompt_reuse_reason == "image_kind", "OFF: preserves W27 image_kind refusal");
}

static void test_req74_one_turn_rollback() {
    // Exact production numbers from req=74: T1=20,000, T2=63,631, live T3=64,004 -> edit diverges at 63,631 ->
    // hits T2 checkpoint (63,631), recomputes ONLY 373 tokens!
    Rig rig(uint64_t(64) << 20, true, true); // 64 MiB synthetic RAM budget (each 64K entry ~512 KiB in fake)

    const auto base = make_text_ids(64004, 7);
    Request t1; t1.max_new = 3; t1.ids.assign(base.begin(), base.begin() + 20000);
    Request t2; t2.max_new = 3; t2.ids.assign(base.begin(), base.begin() + 63631);
    Request t3; t3.max_new = 3; t3.ids = base;

    auto r1 = rig.run(t1);
    check(r1.prefix_cache_saved && rig.cache.slots() == 1, "req=74: T1(20,000) saved");
    auto r2 = rig.run(t2);
    check(r2.prefix_cache_saved && rig.cache.slots() == 2, "req=74: T2(63,631) saved");
    auto r3 = rig.run(t3);
    check(r3.prefix_cache_saved && rig.cache.slots() == 3, "req=74: T3(64,004) saved");
    // Now live resident fed is > 64,004 and prompt_end snapshot moved to 64,004!

    // New prompt (req=74): 64,004 tokens matching [0, 63,631), diverging at index 63,631
    Request req74 = t3;
    req74.ids[63631] = (req74.ids[63631] + 5) % 16;
    if (req74.ids[63631] == kImgTok) req74.ids[63631] = 2;

    const int computed_before = rig.e.prefill_tokens_computed;
    std::vector<int32_t> out74;
    auto r4 = rig.run(req74, &out74);
    const int prefill_plus_decode_fed = rig.e.prefill_tokens_computed - computed_before;
    const int decode_fed = r4.generated > 0 ? r4.generated - 1 : 0; // last sampled token is unfed
    const int prefill_recomputed = prefill_plus_decode_fed - decode_fed;

    check(r4.prefix_cache_used && r4.reused == 63631, "req=74: hit T2 checkpoint at 63,631");
    check(prefill_recomputed == 373, "req=74: recomputed ONLY 373 tokens (not 64,004!)");
    check(r4.prompt_reuse_reason == "ram_cache", "req=74: reason=ram_cache");
    check(out74 == oracle_tokens(req74), "req=74: tokens match full-prefill oracle identically");

    // Verify structured log lines were emitted for save and hit
    bool saw_save = false, saw_hit = false;
    for (const auto& l : rig.logs) {
        if (has(l, "INFO prefix_cache event=save ") && has(l, "used_mib=") && has(l, "slots=") && has(l, "len=63631 ") && has(l, "ms="))
            saw_save = true;
        if (has(l, "INFO prefix_cache event=hit ") && has(l, "precision=exact ") && has(l, "len=63631 ") && has(l, "ms="))
            saw_hit = true;
    }
    check(saw_save && saw_hit, "req=74: structured INFO prefix_cache save & hit logs verified");
}

static void test_req9_scoped_image_span_matching() {
    // Exact production numbers from req=9: text checkpoint at 31,135, then 39,433-token prompt with 3 images starting
    // at pos >= 31,135!
    const auto base = make_text_ids(39433, 19);
    const std::vector<ImgSpec> imgs_after = {
        {31135, 256, 41},
        {33000, 256, 42},
        {36000, 256, 43},
    };
    const Request req9 = make_img_req(base, "req9_imgs", imgs_after, 4);
    const auto expect_req9 = oracle_tokens(req9);

    // (a) RAM cache hit: Turn 1 text at 31,135 -> unrelated Turn 2 moves live engine away -> Turn 3 is req=9!
    {
        Rig rig(uint64_t(64) << 20, true, true);
        Request t1; t1.max_new = 2; t1.ids.assign(base.begin(), base.begin() + 31135);
        auto r1 = rig.run(t1);
        check(r1.prefix_cache_saved, "req=9 (RAM): text checkpoint 31,135 saved");

        // Unrelated chat moves resident engine and prompt_end snapshot away
        Request other; other.max_new = 2; other.ids = make_text_ids(500, 99);
        rig.run(other);

        const int comp0 = rig.e.prefill_tokens_computed;
        std::vector<int32_t> out;
        auto r9 = rig.run(req9, &out);
        const int decode_fed = r9.generated > 0 ? r9.generated - 1 : 0;
        const int recomputed = (rig.e.prefill_tokens_computed - comp0) - decode_fed;

        check(r9.prefix_cache_used && r9.reused == 31135, "req=9 (RAM): reused 31,135 text prefix for image prompt");
        check(recomputed == 39433 - 31135, "req=9 (RAM): only prefilled [31,135, 39,433) suffix");
        check(r9.image_spans == 3 && r9.image_reused_spans == 0, "req=9 (RAM): 3 suffix images, 0 reused spans");
        check(out == expect_req9, "req=9 (RAM): tokens match full-prefill oracle identically");
    }

    // (b) Resident / prompt_end snapshot scoped match (no RAM move needed): Turn 1 text 31,135 -> Turn 2 is req=9
    {
        Rig rig(uint64_t(64) << 20, true, true);
        Request t1; t1.max_new = 3; t1.ids.assign(base.begin(), base.begin() + 31135);
        rig.run(t1);
        // req9 diverges from t1's decoded answer tokens at 31,135 -> restores prompt_end snapshot at 31,135!
        std::vector<int32_t> out;
        auto r9 = rig.run(req9, &out);
        check(r9.reused == 31135 && !r9.prefix_cache_used && r9.prompt_snapshot_used &&
              r9.prompt_reuse_reason == "restored", "req=9 (snapshot): scoped text snapshot at 31,135 reused");
        check(out == expect_req9, "req=9 (snapshot): tokens match oracle");
    }

    // (c) Resident fed scoped match (live text fed matches exact boundary before first image)
    {
        Rig rig(uint64_t(64) << 20, true, false);
        Request t1; t1.max_new = 3; t1.ids = make_text_ids(100, 11);
        rig.run(t1);
        auto ext = rig.e.fed;
        const int at = int(ext.size());
        for (int i = 0; i < 6; ++i) ext.push_back(kImgTok);
        ext.push_back(4);
        auto img_next = make_img_req(ext, "req9_fed", {{at, 6, 55}});
        std::vector<int32_t> out;
        auto r = rig.run(img_next, &out);
        check(r.reused == size_t(at) && !r.prefix_cache_used && out == oracle_tokens(img_next),
              "req=9 (resident fed): scoped live text prefix reused");
    }

    // (d) Refused when image lies inside [0, 31,135) or straddles 31,135 or has mismatched SHA-256 or unreadable rows
    {
        Rig rig(uint64_t(64) << 20, true, true);
        Request t1; t1.max_new = 2; t1.ids.assign(base.begin(), base.begin() + 31135);
        rig.run(t1);

        // Image strictly inside [0, 31,135)
        auto inside_req = make_img_req(base, "req9_inside", {{1000, 16, 61}, {31135, 16, 62}});
        std::vector<int32_t> out_in;
        auto rin = rig.run(inside_req, &out_in);
        check(rin.reused == 0 && out_in == oracle_tokens(inside_req), "image inside [0, 31,135) refused on text checkpoint");

        // Image straddling boundary 31,135 ([31130, 31140))
        auto straddle_req = make_img_req(base, "req9_straddle", {{31130, 10, 63}});
        std::vector<int32_t> out_st;
        auto rst = rig.run(straddle_req, &out_st);
        check(rst.reused == 0 && out_st == oracle_tokens(straddle_req), "image straddling boundary 31,135 refused");

        // Unreadable / missing image hash
        rig.spans_throw = true;
        std::vector<int32_t> out_un;
        auto run = rig.run(req9, &out_un);
        rig.spans_throw = false;
        check(run.reused == 0 && out_un == expect_req9, "unreadable image rows refuse RAM/scoped reuse");
    }

    // (e) Direct unit checks on prefix_image_spans_match_scoped & image_prefix_matches_scoped
    {
        auto rA = make_img_rows(4, 1);
        auto rA_poke = make_img_rows(4, 1, 7);
        auto sA = image_spans({10, 11, 12, 13}, rA.data(), kImgW);
        auto sA_poke = image_spans({10, 11, 12, 13}, rA_poke.data(), kImgW);
        auto sLater = image_spans({20, 21, 22, 23}, rA.data(), kImgW);
        auto sStraddle = image_spans({18, 19, 20, 21}, rA.data(), kImgW);
        ImageSpan poisoned{-1, 0, {}};

        check(image_prefix_matches_scoped({}, sLater, 20), "scoped: empty cached + suffix image at 20 -> true");
        check(!image_prefix_matches_scoped({}, sStraddle, 20), "scoped: straddling boundary -> false");
        check(!image_prefix_matches_scoped({}, sA, 20), "scoped: image inside [0, 20) vs text -> false");
        check(!image_prefix_matches_scoped(sA, {}, 20), "scoped: image state vs text request -> false");
        check(image_prefix_matches_scoped(sA, sA, 20), "scoped: exact image match inside [0, 20) -> true");
        check(!image_prefix_matches_scoped(sA, sA_poke, 20), "scoped: 1-bit SHA-256 mismatch -> false");
        check(!image_prefix_matches_scoped({poisoned}, sLater, 20), "scoped: poisoned cached span -> false");
        check(!image_prefix_matches_scoped({}, {poisoned}, 20), "scoped: poisoned current span -> false");

        // Unsorted, duplicate, overlapping, and INT64_MAX overflow spans must all be rejected!
        auto rB = make_img_rows(4, 2);
        auto sB = image_spans({2, 3, 4, 5}, rB.data(), kImgW);
        std::vector<ImageSpan> unsorted_pair = {sA[0], sB[0]};      // begin 10 before begin 2
        std::vector<ImageSpan> duplicate_pair = {sB[0], sB[0]};     // overlapping duplicate
        std::vector<ImageSpan> adjacent_pair = {ImageSpan{2, 5, sB[0].digest}, ImageSpan{7, 4, sA[0].digest}};
        check(!image_prefix_matches_scoped(unsorted_pair, unsorted_pair, 20), "scoped: unsorted cached/current rejected");
        check(!image_prefix_matches_scoped({}, unsorted_pair, 20), "scoped: unsorted current rejected");
        check(!image_prefix_matches_scoped(duplicate_pair, duplicate_pair, 20), "scoped: duplicate spans rejected");
        check(image_prefix_matches_scoped(adjacent_pair, adjacent_pair, 20), "scoped: adjacent non-overlapping spans accepted");
        std::vector<ImageSpan> true_overlap = {ImageSpan{2, 5, sB[0].digest}, ImageSpan{6, 4, sA[0].digest}};
        check(!image_prefix_matches_scoped(true_overlap, true_overlap, 20), "scoped: overlapping spans rejected");

        // Signed-overflow safe check on PrefixImageSpan helpers
        std::vector<PrefixImageSpan> p_unsorted = {
            PrefixImageSpan{10, 4, sA[0].digest},
            PrefixImageSpan{2, 4, sB[0].digest},
        };
        std::vector<PrefixImageSpan> p_overflow = {
            PrefixImageSpan{INT64_MAX - 2, 10, sA[0].digest},
        };
        check(!prefix_image_spans_valid(p_unsorted, 20), "prefix_image_spans_valid: unsorted rejected");
        check(!prefix_image_spans_valid(p_overflow, 20), "prefix_image_spans_valid: INT64_MAX overflow rejected");
        check(!prefix_image_spans_match_scoped(p_unsorted, p_unsorted, 20), "prefix_image_spans_match_scoped: unsorted rejected");
        check(!prefix_image_spans_match_scoped({}, p_overflow, 20), "prefix_image_spans_match_scoped: overflow rejected");
    }

    // (f) --image-prefix-reuse 0 with RAM cache ON: image requests NEVER reuse (exact legacy behavior)
    {
        Rig rig(uint64_t(64) << 20, /*ipr=*/false, true);
        Request t1; t1.max_new = 2; t1.ids.assign(base.begin(), base.begin() + 31135);
        rig.run(t1);
        std::vector<int32_t> out;
        auto r9 = rig.run(req9, &out);
        check(r9.reused == 0 && !r9.prefix_cache_used && r9.prompt_reuse_reason == "image" && out == expect_req9,
              "image-prefix-reuse 0: image request never reuses RAM cache");
    }
}

static void test_lru_switching_budget_and_oversized() {
    auto mk_img = [](size_t n) {
        PrefixImage img;
        img.put("blob", "f32", {int64_t((256 + n * 8) / 4)});
        return img;
    };
    auto idsA = make_text_ids(100, 1);
    auto idsB = make_text_ids(100, 2);
    auto idsC = make_text_ids(100, 3);
    std::vector<float> lg(16, 0.0f);

    // Measure exact capacity-inclusive footprint of 1 entry, set budget = 2 * one + 64 -> fits at most 2 entries!
    auto probe_ids = idsA; probe_ids.shrink_to_fit();
    auto probe_lg = lg; probe_lg.shrink_to_fit();
    auto probe_img = mk_img(100);
    probe_img.arrays.shrink_to_fit();
    for (auto& a : probe_img.arrays) { a.data.shrink_to_fit(); a.shape.shrink_to_fit(); }
    const uint64_t one_bytes = prefix_cache_entry_bytes(probe_ids, {}, probe_lg, probe_img);
    const uint64_t budget = one_bytes * 2 + 64;
    PrefixCache cache(budget);

    // Reserve huge excess capacity before put() to verify shrink_to_fit() + capacity accounting stay within budget.
    auto idsA_spare = idsA;
    idsA_spare.reserve(50000);
    auto pA = cache.put(std::move(idsA_spare), {}, lg, mk_img(100), PrefixPrecision::Exact);
    auto pB = cache.put(idsB, {}, lg, mk_img(100), PrefixPrecision::Exact);
    check(pA.status == PrefixCachePutStatus::Stored && pB.status == PrefixCachePutStatus::Stored, "Chat A & B stored");
    check(cache.slots() == 2 && cache.used_bytes() == one_bytes * 2 && cache.used_bytes() <= budget,
          "exact capacity-inclusive byte accounting (2 slots <= budget)");

    // Touch Chat A via best_match -> now B is LRU, A is MRU
    auto mA = cache.best_match(idsA, {}, true);
    check(mA.hit && mA.matched_len == 100, "switch back to Chat A hits");

    // Store Chat C -> must evict Chat B (LRU), keeping A and C!
    auto pC = cache.put(idsC, {}, lg, mk_img(100), PrefixPrecision::Exact);
    check(pC.status == PrefixCachePutStatus::Stored && pC.evicted.size() == 1 && pC.evicted[0].id == pB.id,
          "Chat C evicts LRU Chat B");
    check(cache.slots() == 2 && cache.used_bytes() == one_bytes * 2, "exact byte accounting after eviction");
    check(!cache.best_match(idsB, {}, true).hit, "Chat B evicted");
    check(cache.best_match(idsA, {}, true).hit && cache.best_match(idsC, {}, true).hit, "Chat A and C still resident");

    // Oversized entry (> budget) must be skipped WITHOUT evicting A or C and without crashing!
    auto idsBig = make_text_ids(1000, 4);
    auto pBig = cache.put(idsBig, {}, lg, mk_img(1000), PrefixPrecision::Exact);
    check(pBig.status == PrefixCachePutStatus::SkippedOversized && pBig.evicted.empty(), "oversized entry skipped safely");
    check(cache.slots() == 2 && cache.used_bytes() == one_bytes * 2 && cache.stats().skipped_oversized == 1,
          "oversized skip preserves existing entries and exact bytes");

    // Duplicate & precision upgrade rules
    auto pDupApprox = cache.put(idsA, {}, lg, mk_img(100), PrefixPrecision::FastPrefillApprox);
    check(pDupApprox.status == PrefixCachePutStatus::AlreadyPresent && cache.find_by_id(pA.id)->precision == PrefixPrecision::Exact,
          "Exact entry is never downgraded to FastPrefillApprox");

    // End-to-end multi-conversation switching through Sequence (Chat A -> Chat B -> Chat A -> Chat B)
    Rig rig(uint64_t(64) << 20, true, true);
    Request chatA; chatA.max_new = 3; chatA.ids = make_text_ids(200, 31);
    Request chatB; chatB.max_new = 3; chatB.ids = make_text_ids(220, 47);
    rig.run(chatA);
    rig.run(chatB);
    // Switch back to Chat A with a 10-token follow-up
    Request chatA2 = chatA;
    for (int i = 0; i < 10; ++i) chatA2.ids.push_back((i * 3 + 1) % 16 == kImgTok ? 2 : (i * 3 + 1) % 16);
    std::vector<int32_t> outA2;
    auto rA2 = rig.run(chatA2, &outA2);
    check(rA2.prefix_cache_used && rA2.reused == 200 && outA2 == oracle_tokens(chatA2),
          "multi-chat switch: Chat A restored from RAM cache");
    // Switch back to Chat B with a 10-token follow-up
    Request chatB2 = chatB;
    for (int i = 0; i < 10; ++i) chatB2.ids.push_back((i * 5 + 2) % 16 == kImgTok ? 4 : (i * 5 + 2) % 16);
    std::vector<int32_t> outB2;
    auto rB2 = rig.run(chatB2, &outB2);
    check(rB2.prefix_cache_used && rB2.reused == 220 && outB2 == oracle_tokens(chatB2),
          "multi-chat switch: Chat B restored from RAM cache");
}

static void test_precision_provenance_and_fast_prefill_interaction() {
    // 1. Precision tag separation in PrefixCache
    PrefixCache cache(uint64_t(16) << 20);
    auto ids64 = make_text_ids(64, 5);
    auto ids32 = std::vector<int32_t>(ids64.begin(), ids64.begin() + 32);
    auto mk = [](size_t n) { PrefixImage i; i.put("x", "f32", {int64_t(n)}); return i; };
    std::vector<float> lg(16, 0.0f);

    cache.put(ids32, {}, lg, mk(32), PrefixPrecision::Exact);
    cache.put(ids64, {}, lg, mk(64), PrefixPrecision::FastPrefillApprox);

    auto m_allow = cache.best_match(ids64, {}, /*allow_approx=*/true);
    check(m_allow.hit && m_allow.matched_len == 64 && m_allow.precision == PrefixPrecision::FastPrefillApprox,
          "allow_approx=true returns longer FastPrefillApprox (64)");

    auto m_exact = cache.best_match(ids64, {}, /*allow_approx=*/false);
    check(m_exact.hit && m_exact.matched_len == 32 && m_exact.precision == PrefixPrecision::Exact,
          "allow_approx=false skips FastPrefillApprox and returns Exact (32)");

    // Upgrading ids64 from FastPrefillApprox to Exact
    auto up = cache.put(ids64, {}, lg, mk(64), PrefixPrecision::Exact);
    check(up.status == PrefixCachePutStatus::UpgradedExact, "FastPrefillApprox upgraded to Exact");
    auto m_exact2 = cache.best_match(ids64, {}, /*allow_approx=*/false);
    check(m_exact2.hit && m_exact2.matched_len == 64 && m_exact2.precision == PrefixPrecision::Exact,
          "upgraded entry now satisfies allow_approx=false");

    // 2. Fast Prefill route interaction with Sequence + RAM PrefixCache:
    //    - Cold 64K prompt takes Fast Prefill -> saved in RAM cache tagged FastPrefillApprox.
    //    - Next turn rolls back to 63,631 -> RAM cache restores 63,631, leaving 373 todo.
    //    - FastPromptDriver sees todo=373 (cur_est_s = 373/600 = 0.62s) vs fast(64004) = 12.0s ->
    //      MUST return restart_slower and NOT overwrite the 63,631 RAM reuse!
    Rig rig(uint64_t(64) << 20, true, true);
    FastRouteConfig fcfg;
    fcfg.min_tokens = 8192;
    fcfg.max_tokens = 131072;
    fcfg.max_passes = 8;
    fcfg.restart = true;
    fcfg.restart_keep = true;
    fcfg.base_tps = 600.0;
    std::vector<std::string> fast_lines;
    FastPromptDriver<FakeEngine, FakeStats> driver(rig.e, fcfg, [&](const std::string& l) { fast_lines.push_back(l); });
    rig.q.fast_prompt_decide = [&](const Request& req, size_t begin) {
        return driver.decide(req.ids, begin, !req.vision_path.empty());
    };
    rig.q.fast_prompt = [&](const Request& req, std::vector<float>& lg_out, FakeStats& st, std::string& err,
                            const std::atomic<bool>& stop, const std::function<void(size_t, size_t)>& pp) {
        return driver.run(req.ids, lg_out, st, err, stop, pp);
    };

    const auto base = make_text_ids(64004, 13);
    Request t2; t2.max_new = 2; t2.ids.assign(base.begin(), base.begin() + 63631);
    rig.e.fast_plan_est_s = 12.0; // faster than 63631/600 = 106s -> takes Fast Prefill
    auto r2 = rig.run(t2);
    check(rig.e.fast_calls == 1 && r2.prefix_cache_saved, "cold 63,631 prompt takes Fast Prefill and saves to RAM cache");
    const PrefixCacheEntry* saved_t2 = rig.cache.find_by_id(1);
    check(saved_t2 != nullptr && saved_t2->precision == PrefixPrecision::FastPrefillApprox,
          "Fast Prefill checkpoint is tagged FastPrefillApprox (never mislabeled Exact)");

    // Move live engine to another conversation
    Request other; other.max_new = 2; other.ids = make_text_ids(100, 77);
    rig.run(other);

    // Now send 64,004 prompt sharing [0, 63,631) with t2:
    // RAM cache restores 63,631 -> todo = 373 -> Fast Prefill must NOT restart (restart_slower)!
    Request t3; t3.max_new = 2; t3.ids = base;
    fast_lines.clear();
    auto r3 = rig.run(t3);
    check(r3.prefix_cache_used && r3.reused == 63631, "RAM cache restores 63,631 before Fast Prefill decision");
    check(rig.e.fast_calls == 1, "Fast Prefill does NOT overwrite longer RAM checkpoint reuse");
    bool saw_restart_slower = false;
    for (const auto& l : fast_lines) if (has(l, "reason=restart_slower")) saw_restart_slower = true;
    check(saw_restart_slower, "Fast Prefill route logged reason=restart_slower");
}

static void test_safe_fallback_and_invariants() {
    // 1. Never downgrade from longer live resident state to shorter RAM checkpoint
    {
        Rig rig(uint64_t(64) << 20, true, true);
        const auto base = make_text_ids(100, 5);
        Request t1; t1.max_new = 3; t1.ids.assign(base.begin(), base.begin() + 50);
        rig.run(t1); // saves RAM checkpoint at 50; live fed is now 52
        Request t2; t2.max_new = 2; t2.ids = rig.e.fed; t2.ids.push_back(9); t2.ids.push_back(10);
        auto r2 = rig.run(t2);
        check(r2.reused == 52 && !r2.prefix_cache_used && r2.prompt_reuse_reason == "full_prefix",
              "never downgrade from live resident (52) to shorter RAM checkpoint (50)");
    }

    // 2. Restore failure falls back cleanly to full prefill (aged_heat_reset == false, oracle tokens preserved)
    {
        Rig rig(uint64_t(64) << 20, true, true);
        const auto base = make_text_ids(80, 9);
        Request t1; t1.max_new = 2; t1.ids.assign(base.begin(), base.begin() + 60);
        rig.run(t1);
        Request other; other.max_new = 2; other.ids = make_text_ids(30, 88);
        rig.run(other);
        const int heats_before = rig.e.heat_resets;
        rig.e.fail_import = true;
        Request t2; t2.max_new = 3; t2.ids = base;
        std::vector<int32_t> out;
        auto r2 = rig.run(t2, &out);
        rig.e.fail_import = false;
        check(!r2.prefix_cache_used && r2.reused == 0 && r2.prompt_reuse_reason == "ram_restore_failed",
              "restore failure falls back cleanly with ram_restore_failed");
        check(!r2.aged_heat_reset && rig.e.heat_resets == heats_before,
              "restore failure preserves aged_reset_new_prompt invariant (not a new prompt)");
        check(out == oracle_tokens(t2), "restore failure fallback produces exact oracle tokens");
    }

    // 3. Export failure and std::bad_alloc during save are non-fatal and keep engine healthy
    {
        Rig rig(uint64_t(64) << 20, true, true);
        Request t1; t1.max_new = 3; t1.ids = make_text_ids(40, 21);
        rig.e.fail_export = true;
        std::vector<int32_t> out1;
        auto r1 = rig.run(t1, &out1);
        rig.e.fail_export = false;
        check(!r1.prefix_cache_saved && r1.generated == 3 && out1 == oracle_tokens(t1),
              "export failure is non-fatal and generation succeeds");

        rig.e.throw_bad_alloc_save = true;
        Request t2; t2.max_new = 3; t2.ids = make_text_ids(45, 22);
        std::vector<int32_t> out2;
        auto r2 = rig.run(t2, &out2);
        rig.e.throw_bad_alloc_save = false;
        check(!r2.prefix_cache_saved && r2.generated == 3 && out2 == oracle_tokens(t2),
              "bad_alloc during save is non-fatal and generation succeeds");
    }

    // 4. MTP cumulative counters stay synchronized across RAM cache restores (no regression throw!)
    {
        Rig rig(uint64_t(64) << 20, true, true, /*with_mtp=*/true);
        const auto base = make_text_ids(80, 33);
        Request t1; t1.max_new = 4; t1.ids.assign(base.begin(), base.begin() + 50);
        auto r1 = rig.run(t1);
        check(r1.mtp_offered == 3 && r1.mtp_accepted == 3, "MTP turn 1 counts");
        Request other; other.max_new = 4; other.ids = make_text_ids(25, 44);
        rig.run(other);
        Request t2; t2.max_new = 4; t2.ids = base;
        auto r2 = rig.run(t2);
        check(r2.prefix_cache_used && r2.reused == 50 && r2.mtp_offered == 3 && r2.mtp_accepted == 3,
              "MTP cumulative counters reset cleanly on RAM restore");
    }
}

// ===================================================================================================================
// GLMNEXT-32 Phase 2 (auto-pin) host tests
// ===================================================================================================================

constexpr int32_t kEnd = 14;          // the test's boundary token (<|im_end|>); mk_ids never produces 7 (image) or 14
constexpr int32_t kAsst = 15;         // an assistant header token after a user turn

static std::vector<int32_t> mk_ids(size_t n, uint32_t salt) {
    std::vector<int32_t> v(n);
    uint32_t x = 2166136261u ^ (salt * 16777619u + 1u);
    for (auto& t : v) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        int32_t k = int32_t(x % 13u);
        if (k >= 7) ++k;              // 0..6, 8..13
        t = k;
    }
    return v;
}
static std::vector<int32_t> sys_block(size_t n, uint32_t salt) {   // ... <|im_end|>
    auto v = mk_ids(n - 1, salt);
    v.push_back(kEnd);
    return v;
}
static std::vector<int32_t> user_turn(size_t n, uint32_t salt) {   // ... <|im_end|> <assistant>
    auto v = mk_ids(n - 2, salt);
    v.push_back(kEnd);
    v.push_back(kAsst);
    return v;
}
static std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
static Request text_req(std::vector<int32_t> ids, int max_new = 3) {
    Request r;
    r.max_new = max_new;
    r.ids = std::move(ids);
    return r;
}
static PrefixPinPlannerConfig test_planner_cfg(bool pin_first = false) {
    PrefixPinPlannerConfig c;
    c.min_tokens = 256;
    c.min_gain = 256;
    c.align = 64;
    c.snap_window = 8192;
    c.history = 16;
    c.pin_first = pin_first;
    c.first_min_suffix = 32;
    c.boundary_ids = {kEnd};
    return c;
}
static PrefixCacheConfig test_cache_cfg(uint64_t T = uint64_t(64) << 20, uint64_t P = uint64_t(16) << 20, size_t M = 4) {
    PrefixCacheConfig c;
    c.budget_bytes = T;
    c.pin_budget_bytes = P;
    c.pin_max = M;
    c.block_hash = true;
    return c;
}
static bool reuse_def_ok(const Result& r) {
    return r.prefix_cache_reused == (r.prefix_cache_used ? r.reused : 0) && ((r.prefix_cache_kind == 0) == !r.prefix_cache_used);
}

// The serve.cpp auto-pin hooks on a Rig (the same calls: plan + admission, contains -> reserve -> export -> commit,
// promote, note_restored on a restore, observe + tick).
struct PinEnv {
    Rig& rig;
    PrefixPinPlanner planner;
    uint64_t seq = 0;                 // requests observed (the current request is seq + 1)
    const std::vector<int32_t>* req_ids = nullptr;
    int observed = 0;
    int pin_saves = 0;
    PinEnv(Rig& r, PrefixPinPlannerConfig pc) : rig(r), planner(std::move(pc)) { install(); }
    PinEnv(const PinEnv&) = delete;
    PinEnv& operator=(const PinEnv&) = delete;

    uint64_t expected(size_t n) const {
        return uint64_t(sizeof(PrefixCacheEntry)) + 1024 + rig.e.payload_fixed_bytes + uint64_t(n) * (rig.e.payload_bytes_per_tok + 5);
    }
    static std::vector<PrefixImageSpan> to_cs(const std::vector<ImageSpan>& in) {
        std::vector<PrefixImageSpan> out;
        for (const auto& sp : in) out.push_back({sp.begin, sp.count, sp.digest});
        return out;
    }
    bool export_into(const std::vector<int32_t>& ids, const std::vector<float>& lg, std::vector<PrefixImageSpan> cs,
                     PrefixPrecision prec, PrefixEntryClass cls, PrefixPinOrigin origin, std::string& err) {
        auto rv = rig.cache.reserve(expected(ids.size()), cls, origin, seq + 1);
        if (rv.status != PrefixCachePutStatus::Stored) return false;
        try {
            PrefixImage img;
            if (!rig.e.export_prefix(img, err)) { rig.cache.cancel(rv); return false; }
            img.set("tokens_sha256", prefix_tokens_sha256(ids.data(), ids.size()));
            const auto res = rig.cache.commit(rv, ids, std::move(cs), lg, std::move(img), prec, seq + 1);
            if (res.status == PrefixCachePutStatus::Stored || res.status == PrefixCachePutStatus::UpgradedExact) return true;
            if (res.status == PrefixCachePutStatus::AlreadyPresent) {
                const PrefixCacheEntry* e = rig.cache.find_by_id(res.id);
                return cls == PrefixEntryClass::Turn || (e && e->cls == PrefixEntryClass::Pinned);
            }
            return false;
        } catch (...) {
            rig.cache.cancel(rv);
            throw;
        }
    }
    void install() {
        auto& q = rig.q;
        q.prefix_cache_lookup = [this](const std::vector<int32_t>& ids, const std::vector<ImageSpan>& cur, size_t min_len) {
            req_ids = &ids;
            const auto m = rig.cache.best_match(ids, to_cs(cur), rig.allow_approx_lookup, min_len);
            Sequence<FakeEngine, FakeStats>::PrefixCacheHit out;
            if (!m.hit) return out;
            out.hit = true;
            out.id = m.id;
            out.len = m.matched_len;
            out.approximate = m.precision != PrefixPrecision::Exact;
            out.pinned = m.entry && m.entry->cls == PrefixEntryClass::Pinned;
            return out;
        };
        auto phase1_restore = q.prefix_cache_restore;
        q.prefix_cache_restore = [this, phase1_restore](uint64_t id, std::vector<int32_t>& ids, std::vector<float>& lg,
                                                        std::vector<ImageSpan>& sp, bool& approx, std::string& err) {
            const bool ok = phase1_restore(id, ids, lg, sp, approx, err);
            if (ok && req_ids) rig.cache.note_restored(id, *req_ids, seq + 1);
            return ok;
        };
        q.prefix_cache_save = [this](const std::vector<int32_t>& ids, const std::vector<float>& lg,
                                     const std::vector<ImageSpan>& sp, bool approx, std::string& err) {
            const PrefixPrecision prec = approx ? PrefixPrecision::FastPrefillApprox : PrefixPrecision::Exact;
            auto cs = to_cs(sp);
            if (rig.cache.contains_equivalent(ids, cs, prec, true)) return false;
            return export_into(ids, lg, std::move(cs), prec, PrefixEntryClass::Turn, PrefixPinOrigin::None, err);
        };
        q.prefix_pin_plan = [this](const Request& req, const std::vector<ImageSpan>& spans, bool spans_ok, size_t reused) {
            Sequence<FakeEngine, FakeStats>::PrefixPinDecision d;
            size_t first_image = req.ids.size();
            bool image_ok = true;
            if (!req.vision_path.empty()) {
                image_ok = rig.q.image_prefix_reuse && spans_ok && !spans.empty();
                if (image_ok) first_image = size_t(spans.front().begin);
            }
            const size_t covered = image_ok ? rig.cache.longest_pinned_prefix(req.ids, to_cs(spans)) : 0;
            const PinPlan p = planner.plan(req.ids, first_image, image_ok, reused, covered);
            d.split = p.B;
            d.promote_end = p.promote_end;
            d.origin = uint8_t(p.origin);
            d.reason = p.reason;
            if (p.B > 0) {
                const auto adm = rig.cache.can_admit_pin(prefix_reserve_bytes(expected(p.B), rig.cache.config()), p.origin, seq + 1);
                if (!adm.ok) { d.split = 0; d.reason = adm.reason; }
            }
            return d;
        };
        q.prefix_pin_save = [this](const std::vector<int32_t>& pre, const std::vector<float>& lg, bool approx, uint8_t origin,
                                   std::string& err) {
            const PrefixPrecision prec = approx ? PrefixPrecision::FastPrefillApprox : PrefixPrecision::Exact;
            if (const PrefixCacheEntry* e = rig.cache.find_equivalent(pre)) {
                if (e->cls == PrefixEntryClass::Pinned) return true;
                if (e->precision == PrefixPrecision::Exact || prec == PrefixPrecision::FastPrefillApprox)
                    return rig.cache.promote_to_pin(e->id, PrefixPinOrigin(origin), seq + 1);
            }
            const bool ok = export_into(pre, lg, {}, prec, PrefixEntryClass::Pinned, PrefixPinOrigin(origin), err);
            if (ok) ++pin_saves;
            return ok;
        };
        q.prefix_pin_promote = [this](const std::vector<int32_t>& ids, uint8_t origin) {
            const PrefixCacheEntry* e = rig.cache.find_equivalent(ids);
            if (!e || e->cls == PrefixEntryClass::Pinned) return false;
            return rig.cache.promote_to_pin(e->id, PrefixPinOrigin(origin), seq + 1);
        };
        q.prefix_pin_observe = [this](const Request& req, const Result&, const std::vector<ImageSpan>& spans, bool spans_ok) {
            ++observed;
            size_t len = req.ids.size();
            if (!req.vision_path.empty())
                len = rig.q.image_prefix_reuse && spans_ok && !spans.empty() && spans.front().begin > 0 ? size_t(spans.front().begin) : 0;
            planner.observe(req.ids, len);
            ++seq;
            rig.cache.tick_request(seq);
            req_ids = nullptr;
        };
    }
};

// The serve.cpp fast hooks (text, the pin prefix, Option A with and without split_eff) on a Rig.
struct FastEnv {
    FastPromptDriver<FakeEngine, FakeStats> d;
    std::vector<std::string> lines;
    FastEnv(Rig& rig, FastRouteConfig c, bool vision_prefix = false, bool pin_vision = true)
        : d(rig.e, c, [this](const std::string& l) { lines.push_back(l); }) {
        auto& q = rig.q;
        q.fast_prompt_decide = [this](const Request& r, size_t b) { return d.decide(r.ids, b, !r.vision_path.empty()); };
        q.fast_prompt = [this](const Request& r, std::vector<float>& lg, FakeStats& st, std::string& e,
                               const std::atomic<bool>& stop, const std::function<void(size_t, size_t)>& pp) {
            return d.run(r.ids, lg, st, e, stop, pp);
        };
        q.fast_prompt_prefix = [this](const Request& r, size_t B, std::vector<float>& lg, FakeStats& st, std::string& e,
                                      const std::atomic<bool>& stop, const std::function<void(size_t, size_t)>& pp) {
            return d.run_prefix(r.ids, B, lg, st, e, stop, pp);
        };
        q.pin_fast_min = size_t(c.min_tokens);
        if (vision_prefix) {
            q.fast_vision_decide = [this](const Request& r, size_t b, size_t sp) { return d.decide_vision(r.ids, b, sp); };
            q.fast_vision_prompt = [this](const Request& r, size_t sp, std::vector<float>& lg, FakeStats& st, std::string& e,
                                          const std::atomic<bool>& stop, const std::function<void(size_t, size_t)>& pp) {
                return d.run_vision(r.ids, sp, lg, st, e, stop, pp);
            };
            if (pin_vision) {
                q.fast_vision_pin_decide = [this](const Request& r, size_t b, size_t sp) { return d.decide_vision(r.ids, b, sp, true); };
                q.fast_vision_pin_prompt = [this](const Request& r, size_t sp, std::vector<float>& lg, FakeStats& st,
                                                  std::string& e, const std::atomic<bool>& stop,
                                                  const std::function<void(size_t, size_t)>& pp) {
                    return d.run_vision(r.ids, sp, lg, st, e, stop, pp, true);
                };
            }
        }
    }
    int count(const std::string& sub) const {
        int n = 0;
        for (const auto& l : lines) if (has(l, sub)) ++n;
        return n;
    }
};
static FastRouteConfig test_fast_cfg(int min_tokens = 512) {
    FastRouteConfig c;
    c.min_tokens = min_tokens;
    c.max_tokens = 131072;
    c.max_passes = 8;
    c.base_tps = 600.0;
    return c;
}
static int decode_fed(const Result& r) { return r.generated > 0 ? r.generated - 1 : 0; }

// ---- T7 -------------------------------------------------------------------------------------------------------------
static void test_t7_planner() {
    // common_blocks (binary search) == brute force over random chains with a divergence point
    std::mt19937 rng(7);
    for (int it = 0; it < 200; ++it) {
        const size_t n = 64 * (1 + rng() % 40) + rng() % 64;
        auto a = mk_ids(n, 3);
        auto b = a;
        const size_t div = rng() % (n + 1);
        if (div < n) b[div] = (b[div] + 1) % 13;
        if (rng() % 3 == 0) b.resize(rng() % (n + 1));
        std::vector<uint64_t> ha, hb;
        prefix_block_chain(a.data(), a.size(), ha);
        prefix_block_chain(b.data(), b.size(), hb);
        size_t brute = 0;
        while (brute < ha.size() && brute < hb.size() && ha[brute] == hb[brute]) ++brute;
        size_t eq = 0;
        while (eq < a.size() && eq < b.size() && a[eq] == b[eq]) ++eq;
        const size_t got = PrefixPinPlanner::common_blocks(ha, hb);
        if (got != brute || got != eq / 64) {
            check(false, "T7 common_blocks == brute force == floor(lcp / 64)");
            break;
        }
    }
    check(true, "T7 common_blocks binary search over 200 random chains");

    const auto S = sys_block(1024, 1);
    const auto A = cat(S, user_turn(300, 11));
    const auto B = cat(S, user_turn(280, 12));
    {   // LCP at a block boundary, snapped to the boundary token at 1023 (B = 1024)
        PrefixPinPlanner pl(test_planner_cfg());
        auto p0 = pl.plan(A, A.size(), true, 0, 0);
        check(p0.B == 0 && std::string(p0.reason) == "no_lcp", "T7 empty history -> no_lcp");
        pl.observe(A, A.size());
        auto p = pl.plan(B, B.size(), true, 0, 0);
        check(p.B == 1024 && p.lcp == 1024 && p.origin == PrefixPinOrigin::Lcp && std::string(p.reason) == "lcp",
              "T7 LCP 1024 snapped to the boundary -> B = 1024 (lcp)");
        // the same conversation's next turn: own history only
        auto A2 = cat(A, user_turn(100, 33));
        PrefixPinPlanner own(test_planner_cfg());
        own.observe(A, A.size());
        auto pown = own.plan(A2, A2.size(), true, 0, 0);
        check(pown.B == 0 && std::string(pown.reason) == "own_history", "T7 X2: own previous turn is not evidence");
        // a short (64..127-token) unrelated prompt in the history: lcp 0 is no_lcp, not own_history
        PrefixPinPlanner shortp(test_planner_cfg());
        shortp.observe(mk_ids(100, 77), 100);
        auto pshort = shortp.plan(B, B.size(), true, 0, 0);
        check(pshort.B == 0 && pshort.lcp == 0 && std::string(pshort.reason) == "no_lcp",
              "T7 X2: a short unrelated history entry (lcp 0) is no_lcp, not own_history");
        // gain / covered / short
        auto pg = pl.plan(B, B.size(), true, 900, 0);
        check(pg.B == 0 && std::string(pg.reason) == "no_gain", "T7 reused 900 + gain 256 > 1024 -> no_gain");
        auto pc = pl.plan(B, B.size(), true, 0, 1000);
        check(pc.B == 0 && std::string(pc.reason) == "covered", "T7 a pin of 1000 covers B = 1024 -> covered");
        auto pc0 = pl.plan(B, B.size(), true, 0, 600);
        check(pc0.B == 1024, "T7 a pin of 600 does not cover 1024 (600 + 256 < 1024)");
        PrefixPinPlanner sh(test_planner_cfg());
        const auto S2 = sys_block(200, 2);
        sh.observe(cat(S2, user_turn(300, 1)), 500);
        auto ps = sh.plan(cat(S2, user_turn(300, 2)), 500, true, 0, 0);
        check(ps.B == 0 && std::string(ps.reason) == "short", "T7 LCP below min_tokens -> short");
        // image clamp / image_no_reuse
        auto pi = pl.plan(B, 700, true, 0, 0);
        check(pi.B == 640 && pi.lcp == 1024, "T7 image at 700: clamp to 700, align 64 -> B = 640");
        auto pi2 = pl.plan(B, 200, true, 0, 0);
        check(pi2.B == 0 && std::string(pi2.reason) == "image_clamp", "T7 image at 200: clamp below min_tokens -> image_clamp");
        auto pn = pl.plan(B, 700, false, 0, 0);
        check(pn.B == 0 && std::string(pn.reason) == "image_no_reuse", "T7 X1: image_ok false -> image_no_reuse");
        // B == N -> promote_end (no split)
        auto pe = pl.plan(S, S.size(), true, 0, 0);
        check(pe.B == 0 && pe.promote_end && std::string(pe.reason) == "promote", "T7 B == N -> promote_end");
        auto pe2 = pl.plan(S, S.size(), true, 0, 900);
        check(!pe2.promote_end && std::string(pe2.reason) == "covered", "T7 R2-N3: covered is checked before promote_end");
    }
    {   // snap: no boundary token below B_raw -> align; snap_window 0; align 2048
        auto c = test_planner_cfg();
        c.snap_window = 0;
        PrefixPinPlanner pl(c);
        const auto S3 = mk_ids(1500, 5);          // no boundary token at all
        pl.observe(cat(S3, user_turn(300, 1)), 1800);
        auto p = pl.plan(cat(S3, user_turn(300, 2)), 1800, true, 0, 0);
        check(p.B == 1472 && p.lcp == 1472, "T7 snap 0: B = floor(1472 / 64) * 64");
        auto c2 = test_planner_cfg();
        c2.align = 1024;
        PrefixPinPlanner pa(c2);
        pa.observe(cat(S3, user_turn(300, 1)), 1800);
        auto p2 = pa.plan(cat(S3, user_turn(300, 2)), 1800, true, 0, 0);
        check(p2.B == 1024, "T7 align 1024 without a boundary: B = 1024");
        // a boundary outside the snap window -> align
        auto c3 = test_planner_cfg();
        c3.snap_window = 100;
        PrefixPinPlanner pw(c3);
        auto S4 = sys_block(600, 7);              // boundary at 599
        auto S4x = cat(S4, mk_ids(900, 8));       // shared up to 1500
        pw.observe(cat(S4x, user_turn(100, 1)), 1600);
        auto p3 = pw.plan(cat(S4x, user_turn(100, 2)), 1600, true, 0, 0);
        check(p3.B == 1472, "T7 boundary 873 tokens below B_raw (window 100) -> align 1472");
        auto c4 = test_planner_cfg();
        c4.snap_window = 8192;
        PrefixPinPlanner pw2(c4);
        pw2.observe(cat(S4x, user_turn(100, 1)), 1600);
        auto p4 = pw2.plan(cat(S4x, user_turn(100, 2)), 1600, true, 0, 0);
        check(p4.B == 600, "T7 boundary inside the window -> B_snap = 600");
    }
    {   // pin_first (M2)
        PrefixPinPlanner pf(test_planner_cfg(true));
        auto p = pf.plan(A, A.size(), true, 0, 0);
        check(p.B == 1024 && p.origin == PrefixPinOrigin::First && std::string(p.reason) == "first",
              "T7 pin_first: the end of the system block (B_sys = 1024)");
        auto single = user_turn(3000, 4);         // one boundary (the user turn's end)
        auto p1 = pf.plan(single, single.size(), true, 0, 0);
        check(p1.B == 0, "T7 M2: a single turn without a system block (one boundary) -> no pin");
        auto shortsuf = cat(S, user_turn(20, 5)); // N - B_sys = 20 < 32
        auto p2 = pf.plan(shortsuf, shortsuf.size(), true, 0, 0);
        check(p2.B == 0, "T7 M2: N - B_sys < first_min_suffix -> no pin");
        auto p3 = pf.plan(A, 900, true, 0, 0);
        check(p3.B == 0 && std::string(p3.reason) == "image_clamp", "T7 pin_first behind the first image -> image_clamp");
    }
    {   // observe: history bound, duplicates, image sketch
        auto c = test_planner_cfg();
        c.history = 3;
        PrefixPinPlanner pl(c);
        for (uint32_t i = 0; i < 5; ++i) pl.observe(cat(sys_block(512, 100 + i), user_turn(100, i)), 612);
        check(pl.history_size() == 3, "T7 observe keeps at most `history` sketches");
        pl.observe(cat(sys_block(512, 104), user_turn(100, 4)), 612);
        check(pl.history_size() == 3, "T7 observe: the same sketch only moves to the front");
        pl.observe(A, 0);
        check(pl.history_size() == 3, "T7 observe(len 0) registers nothing (unverified image)");
        PrefixPinPlanner im(test_planner_cfg());
        im.observe(A, 1024);                      // an image request cut at its first image (1024)
        auto p = im.plan(B, B.size(), true, 0, 0);
        check(p.B == 0 && std::string(p.reason) == "own_history",
              "T7 an image sketch cut at the first image: a later prompt containing it is own history");
        im.clear();
        check(im.history_size() == 0, "T7 clear() drops the sketches");
    }
}

// ---- T11 (the value parsers) ----------------------------------------------------------------------------------------
static void test_t11_cli_values() {
    auto ids = parse_prefix_pin_boundary_ids("151336,151329,151336");
    check(ids.size() == 2 && ids[0] == 151336 && ids[1] == 151329, "T11 boundary ids: parsed, duplicates dropped");
    for (const char* bad : {"", ",1", "1,", "1,,2", "-1", "+3", "a", "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17", "99999999999"}) {
        bool threw = false;
        try { (void)parse_prefix_pin_boundary_ids(bad); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, std::string("T11 boundary ids reject '") + bad + "'");
    }
    check(prefix_pin_boundary_ids_in_vocab({1, 2}, 3) && !prefix_pin_boundary_ids_in_vocab({1, 3}, 3),
          "T11 boundary ids against the vocabulary");
    bool is_auto = false;
    check(parse_prefix_cache_pin_gib("auto", is_auto) == 0.0 && is_auto, "T11 pin-gib auto");
    check(std::abs(parse_prefix_cache_pin_gib("2.5", is_auto) - 2.5) < 1e-9 && !is_auto, "T11 pin-gib 2.5");
    for (const char* bad : {"", "0", "-1", "nan", "inf", "129", "2g"}) {
        bool threw = false;
        try { (void)parse_prefix_cache_pin_gib(bad, is_auto); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, std::string("T11 pin-gib rejects '") + bad + "'");
    }
    check(prefix_pin_budget_bytes(16.0, true, 0) == (uint64_t(4) << 30), "T11 auto: 16 GiB -> 4 GiB");
    check(prefix_pin_budget_bytes(64.0, true, 0) == (uint64_t(8) << 30), "T11 auto: 64 GiB -> min(16, 8) = 8 GiB");
    check(prefix_pin_budget_bytes(16.0, false, 2.0) == (uint64_t(2) << 30), "T11 pin-gib 2 of 16");
    bool threw = false;
    try { (void)prefix_pin_budget_bytes(4.0, false, 5.0); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "T11 pin-gib > ram-gib refused");
    check(parse_prefix_pin_int("64", 64, 65536, "x") == 64, "T11 int parse");
    for (const char* bad : {"", "63", "65537", "1e3", "64 ", " 64", "x"}) {
        bool t = false;
        try { (void)parse_prefix_pin_int(bad, 64, 65536, "x"); } catch (const std::invalid_argument&) { t = true; }
        check(t, std::string("T11 int rejects '") + bad + "'");
    }
    // --context bounds (min-tokens, max-suffix, snap-window): -1 = omitted (CLI and env), as serve.cpp's options()
    auto bounds = [](int context, int mt, int ms, int sw, int& omt, int& oms, int& osw) {
        omt = mt; oms = ms; osw = sw;
        try { resolve_prefix_pin_context_bounds(context, omt, oms, osw); } catch (const std::invalid_argument&) { return false; }
        return true;
    };
    {
        int mt = 0, ms = 0, sw = 0;
        check(bounds(4096, -1, -1, -1, mt, ms, sw) && mt == 2048 && ms == 4096 && sw == 4096,
              "T11 --context 4096 --prefix-cache-auto-pin 1: the defaults clamp (2048, 4096, 4096), no refusal");
        check(bounds(2048, -1, -1, -1, mt, ms, sw) && mt == 2048 && ms == 2048 && sw == 2048,
              "T11 --context 2048 --prefix-cache-auto-pin 1: the defaults clamp (2048, 2048, 2048)");
        check(bounds(1024, -1, -1, -1, mt, ms, sw) && mt == 1024 && ms == 1024 && sw == 1024,
              "T11 --context 1024: min-tokens clamps to the context too");
        check(bounds(128, -1, -1, -1, mt, ms, sw) && mt == 256 && ms == 128 && sw == 128,
              "T11 --context 128: min-tokens stays 256 (no pin possible), no refusal");
        check(bounds(262144, -1, -1, -1, mt, ms, sw) && mt == 2048 && ms == 4096 && sw == 8192,
              "T11 --context 262144: the unclamped defaults (2048, 4096, 8192)");
        check(bounds(4096, 512, 0, 4096, mt, ms, sw) && mt == 512 && ms == 0 && sw == 4096,
              "T11 explicit values <= context are kept");
        check(!bounds(4096, -1, -1, 5000, mt, ms, sw), "T11 --context 4096 --prefix-cache-pin-snap-window 5000 refused");
        check(!bounds(4096, -1, 4097, -1, mt, ms, sw), "T11 --context 4096 --prefix-cache-pin-max-suffix 4097 refused");
        check(!bounds(2048, 4096, -1, -1, mt, ms, sw), "T11 --context 2048 --prefix-cache-pin-min-tokens 4096 refused");
    }
    PrefixClearScope sc = PrefixClearScope::All;
    check(parse_prefix_clear_scope("pins", sc) && sc == PrefixClearScope::Pins && parse_prefix_clear_scope("turns", sc) &&
          sc == PrefixClearScope::Turns && parse_prefix_clear_scope("all", sc) && sc == PrefixClearScope::All &&
          !parse_prefix_clear_scope("ALL", sc) && !parse_prefix_clear_scope("", sc), "T11 PCACHE CLEAR scopes");
    // env precedence for the new names (SEIDAN_ > SPARSION_ > STRATA_GLM_)
    set_env_var("STRATA_GLM_PREFIX_CACHE_AUTO_PIN", "0");
    set_env_var("SPARSION_PREFIX_CACHE_AUTO_PIN", "");
    set_env_var("SEIDAN_PREFIX_CACHE_AUTO_PIN", "1");
    check(std::string(sparsion::getenv_prefixed("STRATA_GLM_PREFIX_CACHE_AUTO_PIN")) == "1", "T11 SEIDAN_PREFIX_CACHE_AUTO_PIN wins");
    set_env_var("SEIDAN_PREFIX_CACHE_AUTO_PIN", "");
    set_env_var("STRATA_GLM_PREFIX_CACHE_AUTO_PIN", "");
    // the startup line (before READY)
    serve::PrefixCacheStartup st;
    check(serve::prefix_cache_startup_line(st).empty(), "T11 startup line: nothing with auto-pin 0 and report 0");
    st.report = true;
    st.budget_bytes = uint64_t(16) << 30;
    check(serve::prefix_cache_startup_line(st) == "INFO prefix_cache_pin=0 prefix_cache_budget_mib=16384 prefix_cache_evict=lru prefix_cache_report=1",
          "T11 startup line: report 1 & auto-pin 0");
    st.auto_pin = true;
    st.pin_budget_bytes = uint64_t(4) << 30;
    st.pin_max = 4; st.pin_min_tokens = 2048; st.pin_first = 1; st.pin_align = 64;
    check(serve::prefix_cache_startup_line(st) ==
              "INFO prefix_cache_pin=1 prefix_cache_budget_mib=16384 prefix_cache_pin_budget_mib=4096 prefix_cache_pin_max=4 "
              "prefix_cache_pin_min_tokens=2048 prefix_cache_pin_first=1 prefix_cache_pin_align=64 prefix_cache_evict=lru prefix_cache_report=1",
          "T11 startup line: auto-pin 1");
}

// ---- T8 -------------------------------------------------------------------------------------------------------------
static PrefixImage blob_img(size_t bytes) {
    PrefixImage img;
    img.put("blob", "f32", {int64_t(bytes / 4)}, false);
    return img;
}
static uint64_t entry_size(const PrefixCache& c, std::vector<int32_t> ids, size_t blob) {
    ids.shrink_to_fit();
    std::vector<float> lg(16, 0.0f);
    lg.shrink_to_fit();
    auto img = blob_img(blob);
    img.arrays.shrink_to_fit();
    for (auto& a : img.arrays) { a.data.shrink_to_fit(); a.shape.shrink_to_fit(); }
    img.meta.shrink_to_fit();
    std::vector<uint64_t> bh;
    if (c.config().block_hash) { prefix_block_chain(ids.data(), ids.size(), bh); bh.shrink_to_fit(); }
    return prefix_cache_entry_bytes(ids, {}, lg, img, &bh);
}
static PrefixCachePutResult add_pin(PrefixCache& c, const std::vector<int32_t>& ids, size_t blob, PrefixPinOrigin o, uint64_t now) {
    auto rv = c.reserve(entry_size(c, ids, blob), PrefixEntryClass::Pinned, o, now);
    if (rv.status != PrefixCachePutStatus::Stored) {
        PrefixCachePutResult r;
        r.status = rv.status;
        return r;
    }
    return c.commit(rv, ids, {}, std::vector<float>(16, 0.0f), blob_img(blob), PrefixPrecision::Exact, now);
}
static PrefixCachePutResult add_turn(PrefixCache& c, const std::vector<int32_t>& ids, size_t blob) {
    return c.put(ids, {}, std::vector<float>(16, 0.0f), blob_img(blob), PrefixPrecision::Exact);
}
static bool inv(const PrefixCache& c, const std::string& what) {
    std::string why;
    const bool ok = c.check_invariants(&why);
    check(ok, what + " (invariants: " + why + ")");
    return ok;
}

static void test_t8_cache_classes() {
    const size_t MiB = size_t(1) << 20;
    auto base = [&](uint64_t T, uint64_t P, size_t M) {
        auto c = test_cache_cfg(T, P, M);
        c.reserve_margin_min = 0;                 // scaled-down sizes: the margin is expected / 64 only
        c.block_hash = false;
        return c;
    };
    {   // I3: a turn save never evicts a pin; soft split (turns borrow the unused P, pins take it back)
        PrefixCache c(base(16 * MiB, 4 * MiB, 2));
        check(add_pin(c, mk_ids(100, 1), MiB, PrefixPinOrigin::Lcp, 1).status == PrefixCachePutStatus::Stored &&
              add_pin(c, mk_ids(100, 2), MiB, PrefixPinOrigin::Lcp, 1).status == PrefixCachePutStatus::Stored, "T8 two pins stored");
        for (uint32_t i = 0; i < 10; ++i) add_turn(c, mk_ids(100, 10 + i), 3 * MiB);
        check(c.pins() == 2 && c.stats().used_pin >= 2 * MiB, "T8 I3: ten 3 MiB turns never evicted the pins");
        inv(c, "T8 I1-I4 after turns");
        PrefixCache b(base(16 * MiB, 4 * MiB, 2));
        for (uint32_t i = 0; i < 5; ++i) add_turn(b, mk_ids(100, 30 + i), 3 * MiB);
        check(b.slots() == 5 && b.stats().used_turn > 13 * MiB, "T8 soft split: turns borrow the unused pin budget");
        const auto before = b.slots();
        check(add_pin(b, mk_ids(100, 40), 2 * MiB, PrefixPinOrigin::Lcp, 1).status == PrefixCachePutStatus::Stored &&
              b.slots() < before + 1 && b.pins() == 1, "T8 soft split: a pin takes the budget back by evicting turns");
        inv(b, "T8 I1-I4 after the pin reclaimed");
    }
    {   // SkippedNoRoom (B2-3): T = 4, P = 2, used_pin = 1.5, a 3.33 turn - put and reserve evict nothing
        PrefixCache c(base(4 * MiB, 2 * MiB, 2));
        check(add_pin(c, mk_ids(50, 1), size_t(1.5 * double(MiB)), PrefixPinOrigin::Lcp, 1).status == PrefixCachePutStatus::Stored,
              "T8 1.5 MiB pin");
        add_turn(c, mk_ids(50, 2), 600 * 1024);
        add_turn(c, mk_ids(50, 3), 600 * 1024);
        const size_t slots0 = c.slots();
        const auto st0 = c.stats();
        const auto pr = add_turn(c, mk_ids(50, 4), size_t(3.33 * double(MiB)));
        check(pr.status == PrefixCachePutStatus::SkippedNoRoom && pr.evicted.empty() && c.slots() == slots0,
              "T8 put: 3.33 MiB turn -> SkippedNoRoom, no turn removed");
        auto rv = c.reserve(uint64_t(3.33 * double(MiB)), PrefixEntryClass::Turn, PrefixPinOrigin::None, 2);
        check(rv.status == PrefixCachePutStatus::SkippedNoRoom && rv.evicted.empty() && c.slots() == slots0 &&
              c.stats().no_room == st0.no_room + 2, "T8 reserve: 3.33 MiB turn -> SkippedNoRoom, nothing evicted");
        inv(c, "T8 I1-I4 after no_room");
    }
    {   // the score recurrence, hot / cold, grace, First never demotes a cold pin with hits, fixation bound
        auto cfg = base(64 * MiB, 8 * MiB, 2);
        cfg.half_life = 4;
        cfg.probation = 1000;
        PrefixCache c(cfg);
        const auto p1 = add_pin(c, mk_ids(100, 1), MiB, PrefixPinOrigin::Lcp, 10);
        const auto p2 = add_pin(c, mk_ids(200, 2), MiB, PrefixPinOrigin::Lcp, 10);
        check(c.pins() == 2, "T8 two pins (M = 2)");
        auto req = mk_ids(300, 1);
        std::copy(c.find_by_id(p1.id)->ids.begin(), c.find_by_id(p1.id)->ids.end(), req.begin());
        check(c.note_restored(p1.id, req, 10) == 1, "T8 pin hit counted");
        const PrefixCacheEntry* e1 = c.find_by_id(p1.id);
        check(std::abs(c.decayed_score(*e1, 10) - 1.0) < 1e-12 && std::abs(c.decayed_score(*e1, 14) - 0.5) < 1e-12,
              "T8 decay: 1 at the hit, 0.5 one half-life later");
        c.note_restored(p1.id, req, 14);
        check(std::abs(c.decayed_score(*e1, 14) - 1.5) < 1e-12 && std::abs(c.decayed_score(*e1, 18) - 0.75) < 1e-12,
              "T8 decayed_hits <- decay + 1 (1.5, then 0.75)");
        auto req2 = mk_ids(300, 2);
        std::copy(c.find_by_id(p2.id)->ids.begin(), c.find_by_id(p2.id)->ids.end(), req2.begin());
        c.note_restored(p2.id, req2, 14);
        // both hot at 15: a new candidate (Lcp) cannot get in
        check(!c.can_admit_pin(MiB, PrefixPinOrigin::Lcp, 15).ok && c.hot(*e1, 15), "T8 hot pins are not demoted (pin_full)");
        // p2 (1 hit at 14) is cold once 1 * 0.5^(dt/4) < 0.5: dt > 4
        const auto a18 = c.can_admit_pin(MiB, PrefixPinOrigin::Lcp, 18);
        check(!a18.ok, "T8 p2 still hot exactly one half-life after its hit (0.5)");
        const auto a19 = c.can_admit_pin(MiB, PrefixPinOrigin::Lcp, 19);
        check(a19.ok && a19.victims.size() == 1 && a19.victims[0] == p2.id, "T8 no fixation: p2 cold after H requests -> victim (V1)");
        const auto f19 = c.can_admit_pin(MiB, PrefixPinOrigin::First, 19);
        check(!f19.ok && std::string(f19.reason) == "pin_full", "T8 a First candidate never demotes a pin with hits (V1)");
        check(c.pins() == 2 && c.stats().pin_demotions == 0, "T8 can_admit_pin changed nothing");
        // admit at 19: p2 demoted to Turn (not evicted)
        const auto p3 = add_pin(c, mk_ids(150, 3), MiB, PrefixPinOrigin::Lcp, 19);
        check(p3.status == PrefixCachePutStatus::Stored && c.find_by_id(p2.id) && c.find_by_id(p2.id)->cls == PrefixEntryClass::Turn &&
              c.stats().pin_demotions == 1 && c.pins() == 2, "T8 the victim is demoted to Turn, the new pin stored");
        inv(c, "T8 I1-I4 after a demotion");
        // grace: p3 (no hit, created at 19) is not a victim at 20, is at 21 (V0) - even for a First candidate
        const auto g20 = c.can_admit_pin(MiB, PrefixPinOrigin::First, 20);
        check(!g20.ok, "T8 grace: a pin younger than 2 requests is not a victim");
        const auto g21 = c.can_admit_pin(MiB, PrefixPinOrigin::First, 21);
        check(g21.ok && g21.victims.size() == 1 && g21.victims[0] == p3.id, "T8 V0 past grace is a victim, also for First");
        // no thrash: a stream of one-off candidates cannot push out the hot p1
        for (uint64_t now = 21; now < 40; ++now) {
            c.note_restored(p1.id, req, now);
            add_pin(c, mk_ids(120, uint32_t(100 + now)), MiB, PrefixPinOrigin::Lcp, now);
            if (c.find_by_id(p1.id)->cls != PrefixEntryClass::Pinned) break;
        }
        check(c.find_by_id(p1.id)->cls == PrefixEntryClass::Pinned, "T8 no thrash: one-off candidates never demote the hot pin");
        inv(c, "T8 I1-I4 after the candidate stream");
    }
    {   // probation, promotion by distinct suffixes, the no-repromote window, AlreadyPresent promotion
        auto cfg = base(64 * MiB, 8 * MiB, 4);
        cfg.probation = 8;
        PrefixCache c(cfg);
        const auto pp = add_pin(c, mk_ids(100, 1), MiB, PrefixPinOrigin::First, 5);
        check(c.tick_request(12).empty() && c.pins() == 1, "T8 probation: kept before 8 requests");
        const auto dem = c.tick_request(13);
        check(dem.size() == 1 && dem[0] == pp.id && c.pins() == 0 && c.find_by_id(pp.id)->cls == PrefixEntryClass::Turn,
              "T8 probation: no hit in 8 requests -> demoted to Turn");
        check(!c.promote_to_pin(pp.id, PrefixPinOrigin::Promoted, 20) && c.promote_to_pin(pp.id, PrefixPinOrigin::Promoted, 21),
              "T8 E11: no re-promotion inside the probation window");
        const auto t1 = add_turn(c, mk_ids(100, 2), MiB);
        auto r1 = c.find_by_id(t1.id)->ids;
        check(c.note_restored(t1.id, r1, 30) == 0 && c.find_by_id(t1.id)->hits == 0, "T8 a same-length hit (re-send) is not counted");
        auto rx = cat(r1, mk_ids(80, 50));
        auto ry = cat(r1, mk_ids(80, 51));
        check(c.note_restored(t1.id, rx, 30) == 0 && c.find_by_id(t1.id)->hits == 1, "T8 distinct suffix 1");
        check(c.note_restored(t1.id, rx, 31) == 0 && c.find_by_id(t1.id)->hits == 1, "T8 the same suffix again is not counted");
        check(c.note_restored(t1.id, ry, 32) == 2 && c.find_by_id(t1.id)->cls == PrefixEntryClass::Pinned &&
              c.find_by_id(t1.id)->origin == PrefixPinOrigin::Promoted, "T8 distinct suffix 2 -> promoted (Promoted)");
        check(c.hot(*c.find_by_id(t1.id), 32) && c.find_by_id(t1.id)->decayed_hits >= 1.0, "T8 R2-N4: a promoted turn starts hot");
        // AlreadyPresent with a pin reservation promotes the existing Turn entry
        const auto t2 = add_turn(c, mk_ids(100, 3), MiB);
        const auto pa = add_pin(c, mk_ids(100, 3), MiB, PrefixPinOrigin::Lcp, 40);
        check(pa.status == PrefixCachePutStatus::AlreadyPresent && pa.id == t2.id &&
              c.find_by_id(t2.id)->cls == PrefixEntryClass::Pinned, "T8 AlreadyPresent: the equivalent Turn entry becomes the pin");
        inv(c, "T8 I1-I4 after promotions");
    }
    {   // reserve / commit / cancel: per-class accounting, overrun settle, second reservation, export failure
        PrefixCache c(base(16 * MiB, 4 * MiB, 2));
        auto rv = c.reserve(MiB, PrefixEntryClass::Pinned, PrefixPinOrigin::Lcp, 1);
        check(rv.status == PrefixCachePutStatus::Stored && c.stats().reserved_pin == rv.bytes && rv.bytes == MiB + MiB / 64,
              "T8 reserve: reserved_pin = expected + expected / 64");
        bool threw = false;
        try { (void)c.reserve(MiB, PrefixEntryClass::Turn, PrefixPinOrigin::None, 1); } catch (const std::logic_error&) { threw = true; }
        check(threw, "T8 a second outstanding reservation is a logic error");
        inv(c, "T8 I1-I4 with a reservation outstanding");
        c.cancel(rv);
        check(c.stats().reserved_pin == 0 && !c.reservation_outstanding() && c.stats().reserve_wasted == 1, "T8 cancel releases it");
        // overrun: reserve 1 MiB, commit 2.5 MiB (P = 4): settled inside P
        auto ro = c.reserve(MiB, PrefixEntryClass::Pinned, PrefixPinOrigin::Lcp, 2);
        auto co = c.commit(ro, mk_ids(100, 9), {}, std::vector<float>(16, 0.0f), blob_img(size_t(2.5 * double(MiB))),
                           PrefixPrecision::Exact, 2);
        check(co.status == PrefixCachePutStatus::Stored && co.overrun_bytes > 0 && c.stats().reserve_overrun == 1,
              "T8 commit: actual > reserved is settled (stored, overrun counted)");
        inv(c, "T8 I1-I4 after the overrun settle");
        // overrun that no demotion can cover: 1 more MiB reserved, 3 MiB actual with 2.5 used and a hot pin -> pin_full
        auto req = mk_ids(200, 9);
        c.note_restored(co.id, req, 2);
        auto rf = c.reserve(MiB / 2, PrefixEntryClass::Pinned, PrefixPinOrigin::Lcp, 3);
        check(rf.status == PrefixCachePutStatus::Stored, "T8 a small pin reserved");
        auto cf = c.commit(rf, mk_ids(100, 10), {}, std::vector<float>(16, 0.0f), blob_img(3 * MiB), PrefixPrecision::Exact, 3);
        check(cf.status == PrefixCachePutStatus::SkippedPinFull && !c.reservation_outstanding() && c.pins() == 1,
              "T8 commit: an overrun that cannot fit P -> SkippedPinFull, reservation released");
        inv(c, "T8 I1-I4 after SkippedPinFull");
        // turn reservation: evicts first, commit overrun beyond the room -> SkippedNoRoom
        for (uint32_t i = 0; i < 4; ++i) add_turn(c, mk_ids(80, 60 + i), 3 * MiB);
        auto rt = c.reserve(3 * MiB, PrefixEntryClass::Turn, PrefixPinOrigin::None, 4);
        check(rt.status == PrefixCachePutStatus::Stored && !rt.evicted.empty(), "T8 a turn reservation evicts LRU turns first");
        inv(c, "T8 I1-I4 with a turn reservation");
        auto ct = c.commit(rt, mk_ids(80, 70), {}, std::vector<float>(16, 0.0f), blob_img(15 * MiB), PrefixPrecision::Exact, 4);
        check(ct.status == PrefixCachePutStatus::SkippedNoRoom, "T8 commit: a turn overrun beyond T - used_pin -> SkippedNoRoom");
        inv(c, "T8 I1-I4 after a turn overrun");
        auto bad = c.commit(rt, mk_ids(80, 71), {}, std::vector<float>(16, 0.0f), blob_img(MiB), PrefixPrecision::Exact, 4);
        check(bad.status == PrefixCachePutStatus::Invalid, "T8 a consumed reservation cannot be committed twice");
    }
    {   // clear(scope), side-effect-free queries, block-hash byte accounting
        auto cfg = base(64 * MiB, 8 * MiB, 4);
        cfg.block_hash = true;
        PrefixCache c(cfg);
        const auto ids = mk_ids(1000, 1);
        const auto t = add_turn(c, ids, MiB);
        check(c.used_bytes() == entry_size(c, ids, MiB) && !c.find_by_id(t.id)->block_hash.empty(),
              "T8 N3: the block hash chain is counted in the entry bytes");
        add_pin(c, mk_ids(500, 2), MiB, PrefixPinOrigin::Lcp, 1);
        const auto s0 = c.stats();
        const uint64_t lu = c.find_by_id(t.id)->last_use_seq;
        (void)c.longest_pinned_prefix(cat(mk_ids(500, 2), mk_ids(10, 3)), {});
        (void)c.can_admit_pin(MiB, PrefixPinOrigin::Lcp, 2);
        (void)c.find_equivalent(ids);
        const auto s1 = c.stats();
        check(s0.hits == s1.hits && s0.misses == s1.misses && s0.pins == s1.pins && s0.used_bytes == s1.used_bytes &&
              c.find_by_id(t.id)->last_use_seq == lu, "T8 queries change no statistics and no LRU order");
        check(c.longest_pinned_prefix(cat(mk_ids(500, 2), mk_ids(10, 3)), {}) == 500 &&
              c.longest_pinned_prefix(cat(mk_ids(400, 2), mk_ids(110, 3)), {}) == 0, "T8 longest_pinned_prefix");
        // block hash prefilter: best_match still exact
        auto m = c.best_match(cat(ids, mk_ids(5, 9)), {}, true);
        check(m.hit && m.matched_len == 1000, "T8 best_match with block hashes");
        auto ids2 = ids;
        ids2[700] = (ids2[700] + 1) % 13;
        check(!c.best_match(cat(ids2, mk_ids(5, 9)), {}, true).hit, "T8 best_match: a mid-entry divergence misses");
        add_turn(c, mk_ids(300, 5), MiB);
        c.clear(PrefixClearScope::Pins);
        check(c.pins() == 0 && c.slots() == 2 && c.stats().used_pin == 0, "T8 clear(pins) deletes the pins only");
        add_pin(c, mk_ids(500, 2), MiB, PrefixPinOrigin::Lcp, 3);
        c.clear(PrefixClearScope::Turns);
        check(c.pins() == 1 && c.slots() == 1 && c.stats().used_turn == 0, "T8 clear(turns) deletes the turns only");
        c.clear(PrefixClearScope::All);
        check(c.slots() == 0 && c.used_bytes() == 0, "T8 clear(all)");
        inv(c, "T8 I1-I4 after clears");
    }
    {   // E10: an Approx pin upgraded to Exact in place
        PrefixCache c(base(64 * MiB, 8 * MiB, 4));
        auto ids = mk_ids(100, 1);
        auto rv = c.reserve(MiB, PrefixEntryClass::Pinned, PrefixPinOrigin::Lcp, 1);
        const auto pin = c.commit(rv, ids, {}, std::vector<float>(16, 0.0f), blob_img(MiB), PrefixPrecision::FastPrefillApprox, 1);
        const auto up = c.put(ids, {}, std::vector<float>(16, 0.0f), blob_img(MiB), PrefixPrecision::Exact);
        check(up.status == PrefixCachePutStatus::UpgradedExact && up.id == pin.id &&
              c.find_by_id(pin.id)->cls == PrefixEntryClass::Pinned && c.find_by_id(pin.id)->precision == PrefixPrecision::Exact,
              "T8 E10: the pin stays Pinned and becomes Exact");
        inv(c, "T8 I1-I4 after E10");
    }
    {   // lineage eviction: an ancestor with two generations of descendants goes before the LRU entry
        auto cfg = base(10 * MiB, 0, 4);
        cfg.lineage_evict = true;
        PrefixCache c(cfg);
        const auto a = mk_ids(100, 1);
        const auto d = add_turn(c, mk_ids(100, 9), 2 * MiB);
        const auto ta = add_turn(c, a, 2 * MiB);
        add_turn(c, cat(a, mk_ids(50, 2)), 2 * MiB);
        add_turn(c, cat(cat(a, mk_ids(50, 2)), mk_ids(50, 3)), 2 * MiB);
        const auto pe = add_turn(c, mk_ids(100, 8), 2 * MiB);
        check(pe.evicted.size() == 1 && pe.evicted[0].id == ta.id && c.find_by_id(d.id) != nullptr,
              "T8 lineage: the ancestor goes first, the unrelated LRU entry stays");
        inv(c, "T8 I1-I4 lineage");
    }
    {   // P == 0: PrefixCache(PrefixCacheConfig) == PrefixCache(T) (Phase 1) for the same operations
        PrefixCache a(uint64_t(3) * MiB);
        PrefixCacheConfig cfg;
        cfg.budget_bytes = uint64_t(3) * MiB;
        PrefixCache b(cfg);
        bool same = true;
        for (uint32_t i = 0; i < 30; ++i) {
            auto ids = mk_ids(50 + (i % 7) * 10, i % 9);
            const size_t blob = (i % 5 + 1) * 300 * 1024;
            const auto ra = add_turn(a, ids, blob);
            const auto rb = add_turn(b, ids, blob);
            same = same && ra.status == rb.status && ra.id == rb.id && ra.evicted.size() == rb.evicted.size();
            const auto ma = a.best_match(cat(ids, {1}), {}, true);
            const auto mb = b.best_match(cat(ids, {1}), {}, true);
            same = same && ma.hit == mb.hit && ma.id == mb.id;
        }
        same = same && a.stats().used_bytes == b.stats().used_bytes && a.slots() == b.slots() && a.stats().hits == b.stats().hits &&
               b.stats().no_room == 0 && b.pins() == 0;
        check(same, "T8/T12 P == 0: the config constructor behaves exactly as PrefixCache(T)");
        check(b.reserve(MiB, PrefixEntryClass::Pinned, PrefixPinOrigin::Lcp, 1).status == PrefixCachePutStatus::Disabled &&
              !b.can_admit_pin(1, PrefixPinOrigin::Lcp, 1).ok && !b.promote_to_pin(1, PrefixPinOrigin::Lcp, 1),
              "T8 P == 0: no pin can exist");
    }
}

// ---- T9 -------------------------------------------------------------------------------------------------------------
static void test_t9_sequence_split() {
    const auto S = sys_block(1024, 1);
    const Request A = text_req(cat(S, user_turn(300, 11)));
    const Request B = text_req(cat(S, user_turn(280, 12)));
    const Request C = text_req(cat(S, user_turn(200, 13)));
    for (int mode = 0; mode < 2; ++mode) {      // 0: forward passes, 1: the prompt step
        const std::string tag = mode ? " (prompt step)" : " (forward)";
        Rig rig(test_cache_cfg());
        rig.q.text_prompt_callback = mode == 1;
        PinEnv pe(rig, test_planner_cfg());
        auto ra = rig.run(A);
        check(!ra.prefix_pin_saved && std::string(ra.prefix_pin_reason) == "no_lcp", "T9 conversation A: no pin" + tag);
        std::vector<int32_t> ob;
        auto rb = rig.run(B, &ob);
        check(rb.prefix_pin_saved && rb.prefix_pin_len == 1024 && rb.prefix_pin_route == 1 && std::string(rb.prefix_pin_reason) == "lcp",
              "T9 conversation B: pin at 1024 on the current path" + tag);
        check(ob == oracle_tokens(B), "T9 conversation B: tokens equal the oracle" + tag);
        check(rig.cache.pins() == 1 && rb.prefix_cache_saved, "T9 B: one pin and the prompt-end turn" + tag);
        const int c0 = rig.e.prefill_tokens_computed;
        std::vector<int32_t> oc;
        auto rc = rig.run(C, &oc);
        check(rc.prefix_cache_used && rc.prefix_cache_kind == 2 && rc.reused == 1024 && rc.prefix_cache_reused == 1024,
              "T9 conversation C: restores the pin (kind pin)" + tag);
        check(rig.e.prefill_tokens_computed - c0 - decode_fed(rc) == int(C.ids.size() - 1024),
              "T9 conversation C: prefills only its suffix" + tag);
        check(oc == oracle_tokens(C), "T9 conversation C: tokens equal the oracle" + tag);
        check(rig.cache.stats().pin_hits == 1 && std::string(rc.prefix_pin_reason) == "no_gain", "T9 C: pin hit counted, no new pin" + tag);
        check(reuse_def_ok(ra) && reuse_def_ok(rb) && reuse_def_ok(rc), "T9 prefix_cache_reused definition" + tag);
        check(pe.observed == 3, "T9 observe once per request" + tag);
        bool mono = true;                       // PP monotone of N per request
        for (size_t i = 1; i < rig.pp.size(); ++i)
            if (rig.pp[i].second == rig.pp[i - 1].second && rig.pp[i].first < rig.pp[i - 1].first) mono = false;
        check(mono, "T9 PP lines monotone with the denominator N" + tag);
        inv(rig.cache, "T9 I1-I4" + tag);
    }
    {   // pin_first: the second conversation already hits
        Rig rig(test_cache_cfg());
        PinEnv pe(rig, test_planner_cfg(true));
        auto ra = rig.run(A);
        check(ra.prefix_pin_saved && ra.prefix_pin_len == 1024 && std::string(ra.prefix_pin_reason) == "first",
              "T9 pin_first: the first request pins the system block");
        std::vector<int32_t> ob;
        auto rb = rig.run(B, &ob);
        check(rb.prefix_cache_kind == 2 && rb.reused == 1024 && ob == oracle_tokens(B), "T9 pin_first: the second conversation hits");
    }
    {   // Phase B short pass (B3-1): a suffix <= short_max takes the decode passes, not the prompt step
        Rig rig(test_cache_cfg());
        rig.q.short_max = 16;
        PinEnv pe(rig, test_planner_cfg());
        rig.run(A);
        const Request Bs = text_req(cat(S, user_turn(12, 14)));
        const int ps0 = rig.e.prompt_steps;
        std::vector<int32_t> out;
        auto r = rig.run(Bs, &out);
        check(r.prefix_pin_saved && rig.e.prompt_steps - ps0 == 1 && out == oracle_tokens(Bs),
              "T9 B3-1: Phase A on the prompt step, the 12-token Phase B on the short decode passes");
    }
    {   // promote_end (B == N): no split, the prompt-end entry becomes the pin
        Rig rig(test_cache_cfg());
        PinEnv pe(rig, test_planner_cfg());
        rig.run(A);
        std::vector<int32_t> out;
        auto r = rig.run(text_req(S), &out);
        check(r.prefix_pin_promoted && !r.prefix_pin_saved && rig.cache.pins() == 1 && out == oracle_tokens(text_req(S)),
              "T9 B == N: promote_end promotes the prompt-end entry");
        // The prompt-end snapshot of S ties with the pin (a RAM hit must be strictly longer), so an unrelated
        // conversation replaces the snapshot / resident state first; the pin then serves C from the RAM cache.
        auto rd = rig.run(text_req(cat(sys_block(512, 2), user_turn(64, 21))));
        check(!rd.prefix_cache_used && !rd.prefix_pin_saved && rig.cache.pins() == 1, "T9 B == N: an unrelated conversation in between");
        auto rc = rig.run(C);
        check(rc.prefix_cache_used && rc.prefix_cache_kind == 2 && rc.reused == 1024 && reuse_def_ok(rc),
              "T9 B == N: the promoted pin serves the next conversation");
    }
    {   // cancel in Phase A (no pin) / Phase B (the pin stays); observe on every return; never on an exception
        Rig rig(test_cache_cfg());
        PinEnv pe(rig, test_planner_cfg());
        rig.run(A);
        rig.e.stop_at_prompt_step = rig.e.prompt_steps + 1;   // the Phase A prompt step
        auto r1 = rig.run(B);
        check(r1.finish == "cancel" && !r1.prefix_pin_saved && rig.cache.pins() == 0 && pe.observed == 2,
              "T9 cancel in Phase A: no pin, observe called");
        rig.e.stop_at_prompt_step = rig.e.prompt_steps + 2;   // the Phase B prompt step
        auto r2 = rig.run(B);
        check(r2.finish == "cancel" && r2.prefix_pin_saved && rig.cache.pins() == 1 && pe.observed == 3,
              "T9 cancel in Phase B: the pin stays, observe called");
        rig.e.fail_prompt_step = true;
        bool threw = false;
        try { rig.run(C); } catch (const std::exception&) { threw = true; }
        rig.e.fail_prompt_step = false;
        check(threw && pe.observed == 3, "T9 M6: an ERR request (exception) is not observed");
        Rig mrig(test_cache_cfg(), true, true, /*with_mtp=*/true);
        PinEnv mpe(mrig, test_planner_cfg());
        mrig.run(A);
        std::vector<int32_t> out;
        auto rm = mrig.run(B, &out);
        check(rm.prefix_pin_saved && mpe.observed == 2 && rm.mtp_offered > 0, "T9 M6: the MTP return path is observed");
    }
    {   // export failure and bad_alloc in the pin export are not fatal; no reservation left behind
        Rig rig(test_cache_cfg());
        PinEnv pe(rig, test_planner_cfg());
        rig.run(A);
        rig.e.fail_export = true;
        std::vector<int32_t> o1;
        auto r1 = rig.run(B, &o1);
        rig.e.fail_export = false;
        check(!r1.prefix_pin_saved && std::string(r1.prefix_pin_reason) == "export_failed" && o1 == oracle_tokens(B) &&
              !rig.cache.reservation_outstanding(), "T9 export failure: export_failed, tokens unchanged");
        rig.e.throw_bad_alloc_save = true;
        std::vector<int32_t> o2;
        auto r2 = rig.run(C, &o2);
        rig.e.throw_bad_alloc_save = false;
        check(!r2.prefix_pin_saved && o2 == oracle_tokens(C) && !rig.cache.reservation_outstanding() && rig.cache.check_invariants(),
              "T9 bad_alloc in the export: not fatal, reservation released");
    }
    {   // N4: the split prompt step adds one digest row, like the unsplit prompt step
        set_env_var("STRATA_GLM_LOGITS_DIGEST", "1");
        uint64_t rows_plain = 0, rows_split = 0;
        {
            Rig plain(0, true, true);
            logits_digest().reset();
            plain.run(B);
            rows_plain = logits_digest().rows;
        }
        {
            Rig rig(test_cache_cfg());
            PinEnv pe(rig, test_planner_cfg());
            rig.run(A);
            logits_digest().reset();
            auto r = rig.run(B);
            rows_split = logits_digest().rows;
            check(r.prefix_pin_saved, "T9 N4: the split ran");
        }
        set_env_var("STRATA_GLM_LOGITS_DIGEST", "");
        logits_digest().prime();
        check(rows_plain == rows_split && rows_plain > 0, "T9 N4: the same digest rows with and without the split");
    }
}

static void test_t9_fast_routes() {
    const auto S = sys_block(1024, 1);
    const Request A = text_req(cat(S, user_turn(300, 11)));
    const Request B = text_req(cat(S, user_turn(280, 12)));
    const Request C = text_req(cat(S, user_turn(200, 13)));
    {   // N >= fp_min: the DLL reads [0, B), export, the current path reads [B, N); one route line per request
        Rig rig(test_cache_cfg());
        rig.e.fast_plan_est_s = 0.0001;
        PinEnv pe(rig, test_planner_cfg());
        FastEnv fe(rig, test_fast_cfg(512));
        rig.run(A);
        check(rig.e.fast_reads == std::vector<int>{int(A.ids.size())}, "T9 fast: conversation A through the DLL over [0, N)");
        std::vector<int32_t> ob;
        auto rb = rig.run(B, &ob);
        check(rb.prefix_pin_saved && rb.prefix_pin_route == 2 && rig.e.fast_reads.back() == 1024 && ob == oracle_tokens(B),
              "T9 fast: run_prefix reads [0, 1024), export, the suffix on the current path");
        check(fe.count("INFO fast_prefill_route") == 2 && fe.count("pin_split=1024 total=" + std::to_string(B.ids.size())) == 1,
              "T9 fast: decide once per request (as auto-pin OFF); the request line ends with pin_split");
        const PrefixCacheEntry* pin = nullptr;
        for (uint64_t id = 1; id < 10; ++id) if (const auto* e = rig.cache.find_by_id(id)) if (e->cls == PrefixEntryClass::Pinned) pin = e;
        check(pin && pin->precision == PrefixPrecision::FastPrefillApprox && pin->ids.size() == 1024, "T9 fast: the pin is FastPrefillApprox");
        std::vector<int32_t> oc;
        auto rc = rig.run(C, &oc);
        check(rc.prefix_cache_kind == 2 && rc.reused == 1024 && oc == oracle_tokens(C), "T9 fast: C hits the pin (continued, current path)");
        bool mono = true;
        size_t last = 0, total = 0;
        for (const auto& p : rig.pp) {
            if (p.second != total) { total = p.second; last = 0; }
            if (p.first < last) mono = false;
            last = p.first;
        }
        check(mono, "T9 fast: kPinPrefix PP monotone of N");
    }
    {   // B < fp_min <= N: no split (the DLL over [0, N)), never the current path instead
        Rig rig(test_cache_cfg());
        rig.e.fast_plan_est_s = 0.0001;
        PinEnv pe(rig, test_planner_cfg());
        FastEnv fe(rig, test_fast_cfg(1100));
        rig.run(A);
        auto rb = rig.run(B);
        check(!rb.prefix_pin_saved && std::string(rb.prefix_pin_reason) == "fast_short_prefix" &&
              rig.e.fast_reads.back() == int(B.ids.size()), "T9 fast: B < fp_min -> no split, the whole prompt through the DLL");
    }
    {   // N - B > pin_max_suffix: no split
        Rig rig(test_cache_cfg());
        rig.e.fast_plan_est_s = 0.0001;
        PinEnv pe(rig, test_planner_cfg());
        FastEnv fe(rig, test_fast_cfg(512));
        rig.q.pin_max_suffix = 100;
        rig.run(A);
        auto rb = rig.run(B);
        check(!rb.prefix_pin_saved && std::string(rb.prefix_pin_reason) == "suffix_long" && rig.e.fast_reads.back() == int(B.ids.size()),
              "T9 fast: N - B > pin_max_suffix -> no split");
    }
    {   // run_prefix 5 (no plan for B): the ordinary call in the same request, decide not called again
        Rig rig(test_cache_cfg());
        rig.e.fast_plan_est_s = 0.0001;
        rig.e.plan_refuse_n = 1024;
        PinEnv pe(rig, test_planner_cfg());
        FastEnv fe(rig, test_fast_cfg(512));
        rig.run(A);
        const size_t lines0 = fe.lines.size();
        std::vector<int32_t> ob;
        auto rb = rig.run(B, &ob);
        check(!rb.prefix_pin_saved && std::string(rb.prefix_pin_reason) == "fast_unplanned" &&
              rig.e.fast_reads.back() == int(B.ids.size()) && ob == oracle_tokens(B), "T9 fast: run_prefix 5 -> the ordinary fast_prompt");
        int route_lines = 0;
        for (size_t i = lines0; i < fe.lines.size(); ++i) if (has(fe.lines[i], "INFO fast_prefill_route")) ++route_lines;
        check(route_lines == 1, "T9 fast: one route line after 5");
    }
    for (const char* mode : {"refused", "failed"}) {   // how 3 (N5) with a reused prefix: refused -> split from it
        Rig rig(test_cache_cfg());
        rig.e.fast_plan_est_s = 0.0001;
        PinEnv pe(rig, test_planner_cfg());
        auto fc = test_fast_cfg(512);
        fc.restart = true;
        fc.restart_keep = true;
        FastEnv fe(rig, fc);
        rig.run(A);
        rig.run(text_req(std::vector<int32_t>(S.begin(), S.begin() + 200)));   // a 200-token turn entry (own history later)
        // An unrelated conversation replaces the 200-token prompt-end snapshot (it would tie with the RAM entry and win),
        // so B reuses the 200-token Turn entry from the RAM cache (kind 1).
        rig.run(text_req(cat(sys_block(512, 2), user_turn(64, 21))));
        rig.e.fast_mode = mode;
        std::vector<int32_t> ob;
        auto rb = rig.run(B, &ob);
        rig.e.fast_mode = "fast";
        const bool refused = std::string(mode) == "refused";
        check(rig.e.fast_reads.back() == 1024, std::string("T9 how 3 ") + mode + ": run_prefix was called for B = 1024");
        if (refused)
            check(rb.prefix_cache_used && rb.prefix_cache_kind == 1 && rb.reused == 200 && rb.prefix_pin_saved && rb.prefix_pin_route == 1,
                  "T9 how 3 refused (4): the reuse kept, split [200, 1024) -> export -> [1024, N)");
        else
            check(!rb.prefix_cache_used && rb.prefix_cache_kind == 0 && rb.prefix_cache_reused == 0 && rb.reused == 0 &&
                  rb.prefix_pin_saved && rb.prefix_pin_route == 1,
                  "T9 how 3 failed (1): B3-3 drop (kind 0, reused 0), split from 0");
        check(ob == oracle_tokens(B) && reuse_def_ok(rb), std::string("T9 how 3 ") + mode + ": tokens equal the oracle");
    }
    {   // R2 restart (how 2) after a pin hit: drop_ram_reuse, the pin stays and is not re-created
        Rig rig(test_cache_cfg());
        rig.e.fast_plan_est_s = 0.0001;
        PinEnv pe(rig, test_planner_cfg());
        auto fc = test_fast_cfg(512);
        fc.restart = true;
        FastEnv fe(rig, fc);
        rig.run(A);
        rig.run(B);
        const auto saves = rig.cache.stats().pin_saves;
        const Request Clong = text_req(cat(S, user_turn(3000, 15)));
        std::vector<int32_t> oc;
        auto rc = rig.run(Clong, &oc);
        check(!rc.prefix_cache_used && rc.prefix_cache_kind == 0 && rc.prefix_cache_reused == 0 &&
              rc.prompt_reuse_reason == "fast_restart" && rig.cache.pins() == 1 && rig.cache.stats().pin_saves == saves &&
              oc == oracle_tokens(Clong), "T9 E25: R2 restart after a pin hit drops the reuse fields, keeps the pin");
    }
}

// ---- T10 ------------------------------------------------------------------------------------------------------------
static void test_t10_vision() {
    const auto S = sys_block(1024, 1);
    const Request A = text_req(cat(S, user_turn(300, 11)));
    auto img_after = [&](uint32_t salt, int at, const std::string& key, int count = 8) {
        auto ids = cat(cat(S, mk_ids(size_t(at) - 1024, salt)), std::vector<int32_t>(size_t(count), kImgTok));
        ids = cat(ids, user_turn(40, salt + 1));
        return make_img_req(ids, key, {{at, count, int(salt)}}, 3);
    };
    {   // an image request (first image at 1100) pins the text at 1024; another image request hits it (scoped)
        Rig rig(test_cache_cfg());
        PinEnv pe(rig, test_planner_cfg());
        rig.run(A);
        const Request I1 = img_after(21, 1100, "t10_i1");
        std::vector<int32_t> o1;
        auto r1 = rig.run(I1, &o1);
        check(r1.prefix_pin_saved && r1.prefix_pin_len == 1024 && r1.prefix_pin_route == 1 && o1 == oracle_tokens(I1),
              "T10 image request: text pin at 1024 (Phase A text, Phase B images from 1024)");
        const Request I2 = img_after(31, 1200, "t10_i2");
        std::vector<int32_t> o2;
        auto r2 = rig.run(I2, &o2);
        check(r2.prefix_cache_kind == 2 && r2.reused == 1024 && o2 == oracle_tokens(I2), "T10 a later image request hits the text pin");
    }
    {   // an image before the LCP: clamp
        Rig rig(test_cache_cfg());
        PinEnv pe(rig, test_planner_cfg());
        rig.run(A);
        auto ids = cat(std::vector<int32_t>(S.begin(), S.begin() + 700), std::vector<int32_t>(8, kImgTok));
        ids = cat(ids, std::vector<int32_t>(S.begin() + 708, S.end()));
        ids = cat(ids, user_turn(50, 3));
        const Request Ic = make_img_req(ids, "t10_clamp", {{700, 8, 5}}, 3);
        std::vector<int32_t> o;
        auto r = rig.run(Ic, &o);
        check(r.prefix_pin_saved && r.prefix_pin_len == 640 && o == oracle_tokens(Ic), "T10 image at 700: pin clamped to 640");
    }
    {   // X1: --image-prefix-reuse 0, and unreadable rows: no pin
        Rig rig(test_cache_cfg(), /*ipr=*/false, true);
        PinEnv pe(rig, test_planner_cfg());
        rig.run(A);
        const Request I1 = img_after(21, 1100, "t10_x1");
        std::vector<int32_t> o;
        auto r = rig.run(I1, &o);
        check(!r.prefix_pin_saved && std::string(r.prefix_pin_reason) == "image_no_reuse" && o == oracle_tokens(I1),
              "T10 X1: image-prefix-reuse 0 -> image_no_reuse");
        Rig rig2(test_cache_cfg());
        PinEnv pe2(rig2, test_planner_cfg());
        rig2.run(A);
        rig2.spans_throw = true;
        auto r2 = rig2.run(img_after(22, 1100, "t10_x2"));
        rig2.spans_throw = false;
        check(!r2.prefix_pin_saved && std::string(r2.prefix_pin_reason) == "image_no_reuse", "T10 X1: unreadable rows -> image_no_reuse");
    }
    {   // Option A with split_eff = B (B < split): one decide, the DLL reads [0, B) only, then prompt_step(req, B)
        Rig rig(test_cache_cfg());
        rig.e.fast_plan_est_s = 0.0001;
        PinEnv pe(rig, test_planner_cfg());
        auto fc = test_fast_cfg(512);
        fc.vision_prefix = true;
        FastEnv fe(rig, fc, /*vision_prefix=*/true);
        rig.run(A);
        rig.e.fast_reads.clear();
        const Request I1 = img_after(21, 1100, "t10_oa1");
        std::vector<int32_t> o;
        auto r = rig.run(I1, &o);
        check(r.prefix_pin_saved && r.prefix_pin_route == 3 && rig.e.fast_reads == std::vector<int>{1024} && o == oracle_tokens(I1),
              "T10 Option A split_eff = B: the DLL reads [0, 1024) once, export, prompt_step from 1024");
        check(fe.count("pin_split=1") == 2, "T10 Option A split_eff: both INFO lines end with pin_split=1");
    }
    {   // Option A with B == split: the ordinary Option A call plus the export
        Rig rig(test_cache_cfg());
        rig.e.fast_plan_est_s = 0.0001;
        PinEnv pe(rig, test_planner_cfg());
        auto fc = test_fast_cfg(512);
        fc.vision_prefix = true;
        FastEnv fe(rig, fc, true);
        rig.run(A);
        rig.e.fast_reads.clear();
        const Request I1 = img_after(21, 1024, "t10_oa2");
        std::vector<int32_t> o;
        auto r = rig.run(I1, &o);
        check(r.prefix_pin_saved && r.prefix_pin_route == 3 && rig.e.fast_reads == std::vector<int>{1024} &&
              fe.count("pin_split=1") == 0 && o == oracle_tokens(I1), "T10 Option A B == split: split's call, then the export");
    }
    {   // Option A with B < split but the text [B, split) too long: the ordinary split, no pin (vision_prefix_route)
        Rig rig(test_cache_cfg());
        rig.e.fast_plan_est_s = 0.0001;
        PinEnv pe(rig, test_planner_cfg());
        auto fc = test_fast_cfg(512);
        fc.vision_prefix = true;
        FastEnv fe(rig, fc, true);
        rig.q.pin_max_suffix = 10;
        rig.run(A);
        rig.e.fast_reads.clear();
        const Request I1 = img_after(21, 1100, "t10_oa3");
        std::vector<int32_t> o;
        auto r = rig.run(I1, &o);
        check(!r.prefix_pin_saved && std::string(r.prefix_pin_reason) == "vision_prefix_route" &&
              rig.e.fast_reads == std::vector<int>{1100} && o == oracle_tokens(I1),
              "T10 Option A without the conditions: [0, split) once, no pin, no double read");
    }
    for (int b1 : {0, 1, 4}) {                    // Option B1: imported -> no pin; failed -> split from 0; refused -> Option A
        Rig rig(test_cache_cfg());
        PinEnv pe(rig, test_planner_cfg());
        int b1_calls = 0;
        rig.q.fast_vision_full_decide = [](const Request&, size_t) { return 1; };
        rig.q.fast_vision_full_prompt = [&rig, &b1_calls, b1](const Request& req, std::vector<float>& lg, FakeStats& st,
                                                               std::string& err, const std::atomic<bool>& stop,
                                                               const std::function<void(size_t, size_t)>&) {
            ++b1_calls;
            if (b1 == 4) return 4;
            rig.e.reset();
            if (b1 == 1) return 1;
            return rig.e.prompt_step(req, 0, lg, &st, err, stop) ? 0 : 1;
        };
        rig.run(A);
        const Request I1 = img_after(21, 1100, "t10_b1_" + std::to_string(b1));
        std::vector<int32_t> o;
        auto r = rig.run(I1, &o);
        if (b1 == 0)
            check(!r.prefix_pin_saved && std::string(r.prefix_pin_reason) == "vision_full_route" && o == oracle_tokens(I1),
                  "T10 B1 imported: no pin (vision_full_route)");
        else
            check(r.prefix_pin_saved && r.prefix_pin_route == 1 && o == oracle_tokens(I1),
                  std::string("T10 B1 ") + (b1 == 1 ? "failed: the current split from 0" : "refused: the current split"));
        check(b1_calls == 1, "T10 B1 called once");
    }
}

// ---- T12 ------------------------------------------------------------------------------------------------------------
static void test_t12_off_unchanged() {
    // The Phase 1 scenarios through PrefixCache(PrefixCacheConfig{P = 0}) give the same Result fields and logs.
    auto normalize = [](std::string s) {          // wall-clock values -> <t>
        for (const char* key : {"ms=", "_ms=", "_us="}) {
            size_t pos = 0;
            while ((pos = s.find(key, pos)) != std::string::npos) {
                pos += std::strlen(key);
                size_t end = pos;
                while (end < s.size() && (std::isdigit(static_cast<unsigned char>(s[end])) || s[end] == '.')) ++end;
                s.replace(pos, end - pos, "<t>");
            }
        }
        return s;
    };
    auto fields = [](const Result& r) {
        char buf[512];
        std::snprintf(buf, sizeof buf, "%d %zu %s %d %d %llu %s %s %zu %zu %d %d %d %d %s", r.generated, r.reused, r.finish.c_str(),
                      int(r.prefix_cache_used), int(r.prefix_cache_saved), (unsigned long long) r.prefix_cache_entry_id,
                      r.prompt_reuse_reason.c_str(), r.prompt_snapshot_error.c_str(), r.image_spans, r.image_reused_spans,
                      int(r.prompt_snapshot_used), int(r.prompt_snapshot_saved), int(r.prefix_pin_saved), int(r.prefix_pin_route),
                      r.prefix_pin_reason);
        return std::string(buf);
    };
    const auto base = make_text_ids(64004, 7);
    std::vector<Request> reqs;
    for (size_t n : {20000, 63631, 64004}) reqs.push_back(text_req(std::vector<int32_t>(base.begin(), base.begin() + std::ptrdiff_t(n))));
    Request r74 = reqs[2];
    r74.ids[63631] = (r74.ids[63631] + 5) % 16;
    if (r74.ids[63631] == kImgTok) r74.ids[63631] = 2;
    reqs.push_back(r74);
    reqs.push_back(make_img_req(cat(std::vector<int32_t>(base.begin(), base.begin() + 31135), std::vector<int32_t>(16, kImgTok)),
                                "t12_img", {{31135, 16, 3}}, 3));
    Rig a(uint64_t(64) << 20, true, true);
    PrefixCacheConfig cfg;
    cfg.budget_bytes = uint64_t(64) << 20;
    Rig b(cfg, true, true);
    bool same = true;
    for (const auto& r : reqs) {
        std::vector<int32_t> oa, ob;
        const auto ra = a.run(r, &oa);
        const auto rb = b.run(r, &ob);
        same = same && oa == ob && fields(ra) == fields(rb);
    }
    same = same && a.logs.size() == b.logs.size();
    for (size_t i = 0; same && i < a.logs.size(); ++i) same = normalize(a.logs[i]) == normalize(b.logs[i]);
    check(same, "T12 auto-pin OFF: Result fields and logs equal Phase 1 (times normalized)");
    // DONE keys (report 1): the request values and the cache counters, decimal integers and enum words
    Result r;
    r.prefix_cache_used = true;
    r.reused = 1024;
    r.prefix_cache_reused = 1024;
    r.prefix_cache_kind = 2;
    r.prefix_pin_reason = "lcp";
    r.prefix_pin_route = 2;
    r.prefix_pin_len = 1024;
    r.prefix_pin_saved = true;
    r.prefix_pin_save_ms = 1.5;
    PrefixCacheStats st;
    st.slots = 3;
    st.pins = 1;
    const std::string keys = serve::prefix_cache_done_keys(r, st);
    check(has(keys, " prefix_cache_kind=pin prefix_cache_reused=1024 ") && has(keys, " prefix_pin_save_us=1500 ") &&
              has(keys, " prefix_pin_reason=lcp prefix_pin_route=text_fast prefix_cache_slots=3 prefix_cache_pins=1 ") &&
              keys.front() == ' ' && !has(keys, "\n"), "T12 DONE keys format");
    Result off;
    check(has(serve::prefix_cache_done_keys(off, PrefixCacheStats{}), " prefix_cache_kind=none prefix_cache_reused=0 ") &&
              has(serve::prefix_cache_done_keys(off, PrefixCacheStats{}), " prefix_pin_reason=off prefix_pin_route=none "),
          "T12 report 1 & auto-pin 0: pin keys 0 / off");
    PrefixCacheStats cs;
    cs.slots = 2;
    cs.pins = 0;
    cs.used_bytes = uint64_t(3) << 20;
    check(serve::prefix_cache_cleared_line(PrefixClearScope::Pins, cs) ==
              "INFO prefix_cache_cleared scope=pins slots=2 pins=0 used_mib=3 pin_used_mib=0", "T12 PCACHE CLEAR answer line");
}

// ---- T13 ------------------------------------------------------------------------------------------------------------
static void test_t13_stress() {
    std::mt19937 rng(20261128);
    auto cfg = test_cache_cfg(uint64_t(48) << 10 << 10, uint64_t(12) << 20, 3);
    Rig rig(cfg);
    rig.e.fast_plan_est_s = 0.0001;
    rig.e.payload_bytes_per_tok = 1024;          // entries of about 1 MiB per 1K tokens: eviction pressure in 48 MiB
    auto pc = test_planner_cfg(true);
    PinEnv pe(rig, pc);
    auto fc = test_fast_cfg(1500);
    fc.restart = true;
    fc.restart_keep = true;
    FastEnv fe(rig, fc);
    const std::vector<int32_t> systems[3] = {sys_block(1024, 1), sys_block(1300, 2), sys_block(2112, 3)};
    std::vector<std::vector<int32_t>> conv(10);
    int ok_runs = 0, mismatches = 0, inv_fail = 0, def_fail = 0, cancels = 0, clears = 0, pin_hits = 0;
    for (int i = 0; i < 2000; ++i) {
        const int c = int(rng() % 10);
        auto& h = conv[size_t(c)];
        if (h.empty() || rng() % 13 == 0) h = systems[c % 3];
        else if (rng() % 9 == 0 && h.size() > systems[c % 3].size() + 64) h.resize(h.size() - 1 - rng() % 64);   // rollback
        h = cat(h, user_turn(20 + rng() % 400, uint32_t(i * 7 + c)));
        if (h.size() > 9000) h = cat(systems[c % 3], user_turn(50, uint32_t(i)));
        Request q = text_req(h, int(1 + rng() % 3));
        const bool image = rng() % 11 == 0;
        if (image) {
            auto ids = cat(h, std::vector<int32_t>(6, kImgTok));
            ids = cat(ids, user_turn(20, uint32_t(i)));
            q = make_img_req(ids, "t13_" + std::to_string(i), {{int(h.size()), 6, i}}, 2);
        }
        const unsigned roll = rng() % 20;
        rig.e.fast_mode = roll == 0 ? "refused" : roll == 1 ? "failed" : "fast";
        const bool cancel = rng() % 25 == 0;
        if (cancel) rig.e.stop_at_prompt_step = rig.e.prompt_steps + 1 + int(rng() % 2);
        if (rng() % 150 == 0) {                   // PCACHE CLEAR between requests
            const PrefixClearScope sc = PrefixClearScope(rng() % 3);
            rig.cache.clear(sc);
            if (sc == PrefixClearScope::All) pe.planner.clear();
            ++clears;
        }
        std::vector<int32_t> out;
        Result r;
        try {
            r = rig.run(q, &out);
        } catch (const std::exception& e) {
            check(false, std::string("T13 request threw: ") + e.what());
            break;
        }
        rig.e.stop_at_prompt_step = 0;
        rig.e.fast_mode = "fast";
        if (r.finish == "cancel") ++cancels;
        else {
            ++ok_runs;
            if (out != oracle_tokens(q)) ++mismatches;
        }
        if (!rig.cache.check_invariants() || rig.cache.reservation_outstanding()) ++inv_fail;
        if (!reuse_def_ok(r)) ++def_fail;
        if (r.prefix_cache_kind == 2) ++pin_hits;
        if (!cancel) h.insert(h.end(), out.begin(), out.end());   // the answer becomes history (as a client would)
    }
    char msg[256];
    std::snprintf(msg, sizeof msg, "T13 2000 requests: ok=%d cancels=%d clears=%d pin_hits=%d mismatches=%d inv_fail=%d def_fail=%d",
                  ok_runs, cancels, clears, pin_hits, mismatches, inv_fail, def_fail);
    std::printf("%s\n", msg);
    check(mismatches == 0 && inv_fail == 0 && def_fail == 0 && ok_runs > 1500 && pin_hits > 20, msg);
}

// ---- native q8 / q4 entries - estimate, slots, single-format, fp16 no-op, stress, CLI
namespace native_kv {
constexpr int kKda = 34, kTrunkMla = 11, kVocab = 154880, kHidden = 4096;
constexpr uint64_t kGiB = uint64_t(1) << 30, kMiB = uint64_t(1) << 20;

// The image Engine::export_prefix builds (engine.cu: the same arrays, shapes, meta and the native keys) plus serve's
// tokens_sha256 / precision: 34 KDA layers, 11 trunk MLA caches (+ the NextN cache 45 with nextn), the latent as F16
// [n,512] (mode 0) or native u8 [n,row_bytes(mode)], logits.  Data left unwritten (only the bytes are accounted).
static PrefixImage export_like(int64_t n, bool nextn, int mode) {
    PrefixImage img;
    img.arrays.reserve(45 * 4 + 8);
    const int64_t R = std::min<int64_t>(kPrefixRawRows, n);
    auto mla = [&](int L) {
        const std::string p = "mla/" + std::to_string(L) + "/";
        if (mode) img.put(p + "latent", "u8", {n, kvq::row_bytes(mode)}, false);
        else img.put(p + "latent", "f16", {n, 512}, false);
        img.put(p + "pooled", "f16", {n / 4, 128}, false);
        img.put(p + "raw_key", "f16", {R, 128}, false);
        img.put(p + "raw_gate", "f16", {R, 128}, false);
    };
    int trunk = 0;
    for (int il = 0; il < kKda + kTrunkMla; ++il) {
        if (il % 4 == 3 && trunk < kTrunkMla) { mla(il); ++trunk; continue; }
        const std::string p = "kda/" + std::to_string(il) + "/";
        img.put(p + "state", "f32", {64, 128, 128}, false);
        img.put(p + "hist", "f32", {3, 3, 8192}, false);
    }
    while (trunk < kTrunkMla) mla(100 + trunk++);
    if (nextn) { mla(kPrefixNextN); img.put("hprev", "f32", {kHidden}, false); }
    img.put("logits", "f32", {kVocab}, false);
    img.meta = {{"position", std::to_string(n)}, {"mpos", nextn ? std::to_string(n) : "0"}, {"nextn", nextn ? "1" : "0"},
                {"raw_rows", std::to_string(R)}, {"raw_begin", std::to_string(n - R)}, {"producer", "strata-glm-prod-export"},
                {"layout", "prod-v1"}, {"dsa_raw_capacity", "0"}};
    if (mode) {
        img.meta.emplace_back("kv_cache_quant", kvq::name(mode));
        img.meta.emplace_back("latent_row_bytes", std::to_string(kvq::row_bytes(mode)));
        img.meta.emplace_back("latent_format", kvq::latent_format(mode));
    }
    std::vector<int32_t> ids(size_t(n), 7);
    img.set("tokens_sha256", prefix_tokens_sha256(ids.data(), ids.size()));
    img.set("precision", "exact");
    return img;
}
static std::vector<int32_t> ids_of(int64_t n, int32_t salt) {
    std::vector<int32_t> out(static_cast<size_t>(n), 0);
    for (int64_t i = 0; i < n; ++i) out[size_t(i)] = int32_t((uint64_t(i) * 2654435761ull + uint64_t(uint32_t(salt)) * 97ull) % 150000ull);
    return out;
}
static PrefixCacheConfig cfg16(uint8_t kv_quant) {
    PrefixCacheConfig c;
    c.budget_bytes = 16 * kGiB;
    c.pin_budget_bytes = 4 * kGiB;
    c.pin_max = 4;
    c.block_hash = true;
    c.kv_quant = kv_quant;
    return c;
}
// serve.cpp: mla_caches counts every non-KDA layer of the model (11 trunk + NextN = 12) whether or not NextN is loaded
static PrefixExportShape serve_shape(uint8_t kv_quant) {
    return prefix_export_shape(kKda, kTrunkMla + 1, kVocab, kHidden, prefix_cache_latent_row_bytes(kv_quant));
}
// reserve -> commit as serve's pc_export_into; returns the committed entry bytes (0 on a refusal)
static uint64_t reserve_commit(PrefixCache& c, int64_t n, bool nextn, int mode, PrefixEntryClass cls, const std::string& what) {
    const PrefixExportShape sh = serve_shape(c.config().kv_quant);
    const uint64_t expected = prefix_expected_bytes(n, sh);
    const uint64_t margin = (std::max<uint64_t>)(2 * kMiB, expected / 64);
    auto rv = c.reserve(expected, cls, cls == PrefixEntryClass::Pinned ? PrefixPinOrigin::First : PrefixPinOrigin::None, 1);
    check(rv.status == PrefixCachePutStatus::Stored && rv.bytes == expected + margin, what + ": reserve");
    const auto res = c.commit(rv, ids_of(n, int32_t(n)), {}, std::vector<float>(size_t(kVocab), 0.0f), export_like(n, nextn, mode),
                              PrefixPrecision::Exact, 1);
    const auto st = c.stats();
    check(res.status == PrefixCachePutStatus::Stored, what + ": commit stored (" + prefix_cache_put_status_name(res.status) + ")");
    check(res.overrun_bytes == 0 && st.reserve_overrun == 0, what + ": reserve_overrun == 0");
    check(res.entry_bytes <= expected + margin, what + ": actual <= expected + max(2 MiB, expected / 64)");
    check(st.reserved_turn == 0 && st.reserved_pin == 0 && !c.reservation_outstanding(), what + ": reservation released once");
    if (nextn)   // the estimate counts exactly the exported caches: the reservation is not inflated beyond its margin
        check(rv.bytes - res.entry_bytes <= margin + kMiB + uint64_t(n), what + ": over-reservation within margin + 1 MiB + n");
    return res.status == PrefixCachePutStatus::Stored ? res.entry_bytes : 0;
}
}  // namespace native_kv

static void test_native_kv() {
    using namespace native_kv;
    // ---- the CLI / env value and the cache format ----
    check(parse_prefix_cache_kv_native("0", "--prefix-cache-kv-native") == 0 &&
          parse_prefix_cache_kv_native("1", "--prefix-cache-kv-native") == 1, "parse 0 / 1");
    for (const char* bad : {"2", "", " 1", "1 ", "true", "-1", "01"}) {
        bool threw = false;
        try { (void) parse_prefix_cache_kv_native(bad, "--prefix-cache-kv-native"); }
        catch (const std::invalid_argument& e) { threw = has(e.what(), "--prefix-cache-kv-native must be 0 or 1"); }
        check(threw, std::string("parse refuses '") + bad + "'");
    }
    check(resolve_prefix_cache_kv_native(-1, nullptr) && resolve_prefix_cache_kv_native(-1, ""), "default 1 (no env)");
    check(!resolve_prefix_cache_kv_native(-1, "0") && resolve_prefix_cache_kv_native(-1, "1"), "env 0 / 1");
    check(!resolve_prefix_cache_kv_native(0, "1") && resolve_prefix_cache_kv_native(1, "0"), "CLI wins over env");
    {
        bool threw = false;
        try { (void) resolve_prefix_cache_kv_native(-1, "yes"); }
        catch (const std::invalid_argument& e) { threw = has(e.what(), "SEIDAN_PREFIX_CACHE_KV_NATIVE"); }
        check(threw, "an invalid env value refuses (named)");
        threw = false;
        try { (void) resolve_prefix_cache_kv_native(5, nullptr); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "an out-of-range CLI value refuses");
    }
    {   // the effective KV mode: fp16 never reads (nor refuses) the env; q8 / q4 keep default 1, CLI first, env refusal
        bool ok = true;
        for (const char* env : {"true", "yes", "2", "", "1", "0"}) {
            for (int cli : {-1, 0, 1}) {
                try { ok = ok && !resolve_prefix_cache_kv_native(cli, env, kvq::kFp16); }
                catch (const std::exception&) { ok = false; }
            }
        }
        try { ok = ok && !resolve_prefix_cache_kv_native(-1, nullptr, kvq::kFp16) && !resolve_prefix_cache_kv_native(-1, "true", 7); }
        catch (const std::exception&) { ok = false; }
        check(ok, "fp16: an inherited invalid SEIDAN_PREFIX_CACHE_KV_NATIVE (true / yes / 2) passes, result false");
        check(resolve_prefix_cache_kv_native(-1, nullptr, kvq::kQ8) && resolve_prefix_cache_kv_native(-1, nullptr, kvq::kQ4) &&
              !resolve_prefix_cache_kv_native(-1, "0", kvq::kQ8) && !resolve_prefix_cache_kv_native(0, "1", kvq::kQ4) &&
              resolve_prefix_cache_kv_native(1, "0", kvq::kQ8), "q8 / q4: default 1, env 0, CLI wins over env");
        for (int mode : {kvq::kQ8, kvq::kQ4}) {
            bool threw = false;
            try { (void) resolve_prefix_cache_kv_native(-1, "true", mode); }
            catch (const std::invalid_argument& e) { threw = has(e.what(), "SEIDAN_PREFIX_CACHE_KV_NATIVE"); }
            check(threw, std::string("") + kvq::name(mode) + ": an invalid env value still refuses");
            bool cli_ok = false;
            try { cli_ok = !resolve_prefix_cache_kv_native(0, "true", mode); } catch (const std::exception&) { cli_ok = false; }
            check(cli_ok, std::string("") + kvq::name(mode) + ": an explicit CLI value is used without reading the env");
        }
    }
    check(prefix_cache_kv_quant(true, 1) == 1 && prefix_cache_kv_quant(true, 2) == 2 && prefix_cache_kv_quant(false, 1) == 0 &&
          prefix_cache_kv_quant(false, 2) == 0 && prefix_cache_kv_quant(true, 0) == 0 && prefix_cache_kv_quant(false, 0) == 0 &&
          prefix_cache_kv_quant(true, 7) == 0, "cache format: native only for q8 / q4 with kv_native");
    check(prefix_cache_latent_row_bytes(0) == 1024 && prefix_cache_latent_row_bytes(1) == 544 && prefix_cache_latent_row_bytes(2) == 288,
          "latent row bytes 1024 / 544 / 288");

    // ---- fp16 - the option is a no-op (the cache format, the estimate, the stored bytes and results) ----
    {
        const PrefixExportShape a = prefix_export_shape(kKda, 12, kVocab, kHidden);
        const PrefixExportShape b = serve_shape(prefix_cache_kv_quant(true, 0)), c = serve_shape(prefix_cache_kv_quant(false, 0));
        check(a.fixed_bytes == b.fixed_bytes && a.per_token_bytes == b.per_token_bytes && b.fixed_bytes == c.fixed_bytes &&
              b.per_token_bytes == c.per_token_bytes && a.per_token_bytes == 12 * (1024 + 64) + 4 + 1,
              "fp16: the estimate with native ON == OFF == the 4-argument call");
        PrefixCache on(cfg16(prefix_cache_kv_quant(true, 0))), off(cfg16(prefix_cache_kv_quant(false, 0)));
        const uint64_t e_on = reserve_commit(on, 4096, true, 0, PrefixEntryClass::Turn, "fp16 native ON");
        const uint64_t e_off = reserve_commit(off, 4096, true, 0, PrefixEntryClass::Turn, "fp16 native OFF");
        const auto p_on = on.put(ids_of(100, 1), {}, {0.0f}, export_like(100, true, 0), PrefixPrecision::Exact);
        const auto p_off = off.put(ids_of(100, 1), {}, {0.0f}, export_like(100, true, 0), PrefixPrecision::Exact);
        const auto s_on = on.stats(), s_off = off.stats();
        check(e_on == e_off && e_on > 0 && p_on.status == p_off.status && p_on.entry_bytes == p_off.entry_bytes &&
              s_on.used_bytes == s_off.used_bytes && s_on.slots == s_off.slots && s_on.saves == s_off.saves &&
              PrefixCache::format_event_line("save", "x", s_on.used_bytes, s_on.slots, 100, 0.0) ==
                  PrefixCache::format_event_line("save", "x", s_off.used_bytes, s_off.slots, 100, 0.0),
              "fp16: entry bytes, results, stats and the event line are identical with native ON / OFF");
    }

    // ---- the estimate covers the commit (reserve_overrun == 0) on the production layout ----
    for (int mode : {0, 1, 2}) {
        for (bool nextn : {true, false}) {
            for (int64_t n : {int64_t(1), int64_t(3), int64_t(4), int64_t(5), int64_t(8), int64_t(9), int64_t(63), int64_t(64),
                              int64_t(65), int64_t(1000), int64_t(4097), int64_t(32768)}) {
                for (PrefixEntryClass cls : {PrefixEntryClass::Turn, PrefixEntryClass::Pinned}) {
                    if (cls == PrefixEntryClass::Pinned && n > 4097) continue;
                    PrefixCache c(cfg16(uint8_t(mode)));
                    char what[128];
                    std::snprintf(what, sizeof what, "mode=%s nextn=%d n=%lld class=%s", mode ? kvq::name(mode) : "f16",
                                  int(nextn), (long long) n, prefix_entry_class_name(cls));
                    (void) reserve_commit(c, n, nextn, mode, cls, what);
                    inv(c, what);
                }
            }
        }
    }
    {   // with the F16 estimate for a native entry the reservation would be ~1.7x / 2.8x the entry: shown, then fixed
        const int64_t n = 32768;
        const uint64_t old_expected = prefix_expected_bytes(n, serve_shape(0));
        const uint64_t q8_expected = prefix_expected_bytes(n, serve_shape(1)), q4_expected = prefix_expected_bytes(n, serve_shape(2));
        check(old_expected - q8_expected == uint64_t(n) * 12 * (1024 - 544) && old_expected - q4_expected == uint64_t(n) * 12 * (1024 - 288),
              "the native estimate drops exactly 12 x (1024 - row) bytes per token");
    }

    // ---- 128K / 256K bytes and slots at T = 16 GiB (expected slots: 9 / 15 / 24 and 4 / 8 / 13) ----
    {
        const int64_t n1 = 4096, n2 = 8192, n3 = 32768;
        const int want128[3] = {9, 15, 24}, want256[3] = {4, 8, 13};
        const double gib128[3] = {1.738, 1.034, 0.659}, gib256[3] = {3.332, 1.926, 1.176};
        for (int mode : {0, 1, 2}) {
            auto actual = [&](int64_t n) {
                PrefixCache c(cfg16(uint8_t(mode)));
                const auto r = c.put(ids_of(n, 3), {}, std::vector<float>(size_t(kVocab), 0.0f), export_like(n, true, mode), PrefixPrecision::Exact);
                return r.status == PrefixCachePutStatus::Stored ? r.entry_bytes : 0;
            };
            const uint64_t a1 = actual(n1), a2 = actual(n2), a3 = actual(n3);
            const uint64_t step = a2 - a1;                       // per 4096 tokens: 12 x (row + 64) + 4 ids, + 512 B block hash
            auto pred_at = [&](int64_t n) { return a1 + step * uint64_t((n - n1) / (n2 - n1)); };
            check(a1 && a2 && a3 == pred_at(n3) && step == uint64_t(n2 - n1) * (12 * (uint64_t(kvq::row_bytes(mode)) + 64) + 4) + 512,
                  std::string("") + kvq::name(mode) + ": entry bytes affine in n (checked at 32K), 12 x (row + 64) + 4 + 1/8 B per token");
            for (int which = 0; which < 2; ++which) {
                const int64_t n = which ? 262144 : 131072;
                const uint64_t pred = pred_at(n);
                const uint64_t expected = prefix_expected_bytes(n, serve_shape(uint8_t(mode)));
                const uint64_t margin = (std::max<uint64_t>)(2 * kMiB, expected / 64);
                const double gib = double(pred) / double(kGiB);
                const int slots = int((16 * kGiB) / pred);
                char what[180];
                std::snprintf(what, sizeof what, "%s n=%lld: %.3f GiB (table %.3f), %d slots in 16 GiB (table %d), within the estimate",
                              kvq::name(mode), (long long) n, gib, which ? gib256[mode] : gib128[mode], slots,
                              which ? want256[mode] : want128[mode]);
                std::printf("%s\n", what);
                check(pred <= expected + margin && std::fabs(gib - (which ? gib256[mode] : gib128[mode])) < 0.002 &&
                          slots == (which ? want256[mode] : want128[mode]), what);
            }
        }
    }

    // ---- single-format - a cache refuses every image of another format, before any change ----
    {
        PrefixCacheConfig c8 = cfg16(1);
        c8.budget_bytes = 64 * kMiB;
        c8.pin_budget_bytes = 16 * kMiB;
        auto small_native = [](int64_t n, int mode) {           // a small q8 / q4 image (2 latents + a blob)
            PrefixImage im;
            im.put("mla/3/latent", "u8", {n, kvq::row_bytes(mode)}, false);
            im.put("mla/45/latent", "u8", {n, kvq::row_bytes(mode)}, false);
            im.put("blob", "f32", {int64_t(256 * 1024)}, false);
            im.meta = {{"position", std::to_string(n)}, {"kv_cache_quant", kvq::name(mode)},
                       {"latent_row_bytes", std::to_string(kvq::row_bytes(mode))}, {"latent_format", kvq::latent_format(mode)}};
            return im;
        };
        auto small_f16 = [](int64_t n) {
            PrefixImage im;
            im.put("mla/3/latent", "f16", {n, 512}, false);
            im.put("blob", "f32", {int64_t(256 * 1024)}, false);
            im.meta = {{"position", std::to_string(n)}};
            return im;
        };
        std::vector<std::pair<std::string, PrefixImage>> wrong;
        wrong.push_back({"F16 payload", small_f16(64)});
        wrong.push_back({"native q4", small_native(64, 2)});
        { auto im = small_f16(64); im.set("kv_cache_quant", "q8"); im.set("latent_row_bytes", "544"); im.set("latent_format", "kvq-g32-f16scale-v1");
          wrong.push_back({"q8 tags on an F16 latent", im}); }
        { auto im = small_native(64, 1); im.meta.resize(1); wrong.push_back({"untagged u8 latent", im}); }
        { auto im = small_native(64, 1); im.arrays[0].shape = {64, 288}; im.arrays[0].data.resize(64 * 288);
          wrong.push_back({"q8 tags with a 288-byte stride", im}); }
        { auto im = small_native(64, 1); im.set("latent_format", "kvq-g32-f16scale-v2"); wrong.push_back({"unknown latent_format", im}); }
        { auto im = small_native(64, 1); im.set("kv_in_place", "1"); wrong.push_back({"native + kv_in_place", im}); }
        { auto im = small_f16(64); im.arrays.clear(); im.put("blob", "f32", {16}); im.set("kv_in_place", "1"); wrong.push_back({"kv_in_place", im}); }
        { auto im = small_native(64, 1); im.arrays.push_back(im.arrays[2]); wrong.push_back({"duplicate array", im}); }
        { auto im = small_native(64, 1); im.meta.emplace_back("kv_cache_quant", "q8"); wrong.push_back({"duplicate kv_cache_quant", im}); }
        { auto im = small_native(64, 1); im.arrays[2].data.pop_back(); wrong.push_back({"short payload", im}); }
        // shapes whose byte count would wrap size_t (2^59 x 544 = 17 x 2^64 -> 0 with an empty payload), negative
        // dimensions and a native latent of 0 rows
        { auto im = small_native(64, 1); im.arrays[0].shape = {int64_t(1) << 59, 544}; im.arrays[0].data.clear();
          wrong.push_back({"native latent [2^59, 544] (byte count wraps to 0)", im}); }
        { auto im = small_native(64, 1); im.arrays[2].shape = {int64_t(1) << 62}; im.arrays[2].data.clear();
          wrong.push_back({"f32 [2^62] (byte count wraps to 0)", im}); }
        { auto im = small_native(64, 1); im.arrays[2].shape = {int64_t(1) << 31, int64_t(1) << 31, 4}; im.arrays[2].data.clear();
          wrong.push_back({"f32 [2^31, 2^31, 4] (byte count wraps to 0)", im}); }
        { auto im = small_native(64, 1); im.arrays[0].shape = {-1, 544}; im.arrays[0].data.clear();
          wrong.push_back({"native latent [-1, 544]", im}); }
        { auto im = small_native(64, 1); im.arrays[2].shape = {-2, -131072}; wrong.push_back({"f32 [-2, -131072] (negative dimensions)", im}); }
        { auto im = small_native(64, 1); im.arrays[0].shape = {0, 544}; im.arrays[0].data.clear();
          wrong.push_back({"native latent [0, 544]", im}); }
        { auto im = small_native(64, 1); for (int k = 0; k < 2; ++k) { im.arrays[size_t(k)].shape = {0, 544}; im.arrays[size_t(k)].data.clear(); }
          wrong.push_back({"every native latent [0, 544]", im}); }
        for (auto& w : wrong) {
            PrefixCache c(c8);
            const auto keep = c.put(ids_of(64, 1), {}, {0.0f}, small_native(64, 1), PrefixPrecision::Exact);   // a right one
            const auto keep2 = c.put(ids_of(64, 2), {}, {0.0f}, small_native(64, 1), PrefixPrecision::FastPrefillApprox);
            const auto s0 = c.stats();
            // put: Invalid, nothing evicted (also for the equivalent Approx entry it would otherwise upgrade)
            const auto r1 = c.put(ids_of(64, 2), {}, {0.0f}, w.second, PrefixPrecision::Exact);
            const auto r2 = c.put(ids_of(4096, 3), {}, {0.0f}, w.second, PrefixPrecision::Exact);
            const auto s1 = c.stats();
            check(keep.status == PrefixCachePutStatus::Stored && keep2.status == PrefixCachePutStatus::Stored &&
                  r1.status == PrefixCachePutStatus::Invalid && r2.status == PrefixCachePutStatus::Invalid && r1.evicted.empty() &&
                  r2.evicted.empty() && s1.used_bytes == s0.used_bytes && s1.slots == s0.slots && s1.evictions == s0.evictions &&
                  c.find_by_id(keep.id) && c.find_by_id(keep2.id) && c.find_by_id(keep2.id)->precision == PrefixPrecision::FastPrefillApprox,
                  "put refuses " + w.first + ": Invalid, nothing evicted or upgraded");
            // commit after a reservation that already evicted (reserve's own effect is not undone)
            auto rv = c.reserve(60 * kMiB, PrefixEntryClass::Turn, PrefixPinOrigin::None, 1);
            const PrefixCachePutStatus rv_status = rv.status;      // commit consumes it (status Invalid afterwards)
            const auto s2 = c.stats();
            const auto r3 = c.commit(rv, ids_of(64, 2), {}, {0.0f}, w.second, PrefixPrecision::Exact, 1);
            const auto s3 = c.stats();
            check(rv_status == PrefixCachePutStatus::Stored && rv.status == PrefixCachePutStatus::Invalid && !rv.evicted.empty() && r3.status == PrefixCachePutStatus::Invalid &&
                  r3.evicted.empty() && r3.demoted.empty() && r3.overrun_bytes == 0 && s3.reserve_overrun == s2.reserve_overrun &&
                  !c.reservation_outstanding() && s3.reserved_turn == 0 && s3.reserved_pin == 0 && s3.used_bytes == s2.used_bytes &&
                  s3.slots == s2.slots && s3.evictions == s2.evictions,
                  "commit (Turn, after reserve evicted) refuses " + w.first + ": Invalid, reservation released once, nothing more changed");
            inv(c, "invariants after " + w.first);
            // a Pinned reservation whose equivalent Turn entry exists: no promotion on a refused commit
            PrefixCache d(c8);
            const auto t = d.put(ids_of(64, 9), {}, {0.0f}, small_native(64, 1), PrefixPrecision::Exact);
            auto pv = d.reserve(4 * kMiB, PrefixEntryClass::Pinned, PrefixPinOrigin::First, 1);
            const PrefixCachePutStatus pv_status = pv.status;
            const auto r4 = d.commit(pv, ids_of(64, 9), {}, {0.0f}, w.second, PrefixPrecision::Exact, 1);
            const auto s4 = d.stats();
            check(t.status == PrefixCachePutStatus::Stored && pv_status == PrefixCachePutStatus::Stored &&
                  r4.status == PrefixCachePutStatus::Invalid && s4.pins == 0 && s4.pin_promotions == 0 && s4.reserved_pin == 0 &&
                  !d.reservation_outstanding() && d.find_by_id(t.id) && d.find_by_id(t.id)->cls == PrefixEntryClass::Turn,
                  "commit (Pinned) refuses " + w.first + ": no promotion of the equivalent Turn entry");
            // a second commit of the consumed reservation is Invalid too (released exactly once)
            const auto r5 = d.commit(pv, ids_of(64, 9), {}, {0.0f}, small_native(64, 1), PrefixPrecision::Exact, 1);
            check(r5.status == PrefixCachePutStatus::Invalid && d.stats().reserved_pin == 0, "the consumed reservation cannot commit again");
        }
        {   // the right formats are stored: q8 cache <- q8, fp16 cache <- F16, q4 cache <- q4
            PrefixCache c(c8);
            PrefixCacheConfig c0 = c8, c4 = c8;
            c0.kv_quant = 0;
            c4.kv_quant = 2;
            PrefixCache f(c0), q(c4);
            check(c.put(ids_of(64, 1), {}, {0.0f}, small_native(64, 1), PrefixPrecision::Exact).status == PrefixCachePutStatus::Stored &&
                  f.put(ids_of(64, 1), {}, {0.0f}, small_f16(64), PrefixPrecision::Exact).status == PrefixCachePutStatus::Stored &&
                  q.put(ids_of(64, 1), {}, {0.0f}, small_native(64, 2), PrefixPrecision::Exact).status == PrefixCachePutStatus::Stored &&
                  f.put(ids_of(64, 2), {}, {0.0f}, small_native(64, 1), PrefixPrecision::Exact).status == PrefixCachePutStatus::Invalid &&
                  q.put(ids_of(64, 2), {}, {0.0f}, small_native(64, 1), PrefixPrecision::Exact).status == PrefixCachePutStatus::Invalid,
                  "each cache stores exactly its own format (fp16 / q8 / q4)");
            // a short image's 0-row pooled array (n / 4 == 0) stays valid next to native latents of n > 0 rows
            auto im = small_native(3, 1);
            im.put("mla/3/pooled", "f16", {0, 128});
            im.put("mla/45/pooled", "f16", {0, 128});
            check(c.put(ids_of(3, 5), {}, {0.0f}, im, PrefixPrecision::Exact).status == PrefixCachePutStatus::Stored,
                  "a 0-row pooled array of a short native image is stored");
        }
        {   // a PrefixCacheConfig kv_quant outside 0..2 accepts nothing
            PrefixCacheConfig bad = c8;
            bad.kv_quant = 3;
            PrefixCache c(bad);
            check(c.put(ids_of(64, 1), {}, {0.0f}, small_f16(64), PrefixPrecision::Exact).status == PrefixCachePutStatus::Invalid,
                  "an unknown cache kv_quant refuses every image");
        }
    }

    // ---- 2,000 pseudo-random operations on a q8 native cache: cache invariants after each ----
    {
        PrefixCacheConfig cs = cfg16(1);
        cs.budget_bytes = 48 * kMiB;
        cs.pin_budget_bytes = 12 * kMiB;
        cs.pin_max = 3;
        PrefixCache c(cs);
        std::mt19937 rng(20261128);
        std::vector<std::vector<int32_t>> seen;
        std::vector<uint64_t> ids_stored;
        auto img_of = [](int64_t n, int mode, bool f16) {
            PrefixImage im;
            if (f16) im.put("mla/3/latent", "f16", {n, 512}, false);
            else {
                im.put("mla/3/latent", "u8", {n, kvq::row_bytes(mode)}, false);
                im.put("mla/45/latent", "u8", {n, kvq::row_bytes(mode)}, false);
                im.meta = {{"kv_cache_quant", kvq::name(mode)}, {"latent_row_bytes", std::to_string(kvq::row_bytes(mode))},
                           {"latent_format", kvq::latent_format(mode)}};
            }
            im.put("blob", "f32", {int64_t(64 * 1024)}, false);
            return im;
        };
        bool ok = true, i5 = true;
        uint64_t invalid = 0, stored = 0, refused_wrong = 0;
        for (int i = 0; i < 2000 && ok; ++i) {
            const uint64_t now = uint64_t(i) + 1;
            const int op = int(rng() % 100);
            const int64_t n = 64 + int64_t(rng() % 8192);
            const int32_t salt = int32_t(rng() % 40);
            const bool wrong = rng() % 7 == 0;
            const PrefixImage im = wrong ? img_of(n, rng() % 2 ? 2 : 1, rng() % 2 == 0) : img_of(n, 1, false);
            const bool wrong_fmt = wrong && !prefix_cache_format_ok(im, 1);
            const auto s0 = c.stats();
            if (op < 40) {
                const auto r = c.put(ids_of(n, salt), {}, {0.0f}, im, rng() % 4 ? PrefixPrecision::Exact : PrefixPrecision::FastPrefillApprox);
                if (r.status == PrefixCachePutStatus::Stored || r.status == PrefixCachePutStatus::UpgradedExact) { ++stored; ids_stored.push_back(r.id); }
                if (r.status == PrefixCachePutStatus::Invalid) ++invalid;
                if (wrong_fmt) {
                    const auto s1 = c.stats();
                    ++refused_wrong;
                    ok = ok && r.status == PrefixCachePutStatus::Invalid && s1.used_bytes == s0.used_bytes && s1.slots == s0.slots;
                }
            } else if (op < 75) {
                const PrefixEntryClass cls = rng() % 3 == 0 ? PrefixEntryClass::Pinned : PrefixEntryClass::Turn;
                const uint64_t expected = uint64_t(n) * 2 * 544 + 256 * 1024 + 4096;
                auto rv = c.reserve(expected, cls, cls == PrefixEntryClass::Pinned ? PrefixPinOrigin::Lcp : PrefixPinOrigin::None, now);
                if (rv.status == PrefixCachePutStatus::Stored) {
                    if (rng() % 10 == 0) c.cancel(rv);
                    else {
                        const auto s1 = c.stats();
                        const auto r = c.commit(rv, ids_of(n, salt), {}, {0.0f}, im, PrefixPrecision::Exact, now);
                        if (r.status == PrefixCachePutStatus::Stored || r.status == PrefixCachePutStatus::UpgradedExact) { ++stored; ids_stored.push_back(r.id); }
                        if (wrong_fmt) {
                            const auto s2 = c.stats();
                            ++refused_wrong;
                            ok = ok && r.status == PrefixCachePutStatus::Invalid && s2.used_bytes == s1.used_bytes && s2.slots == s1.slots &&
                                 s2.pins == s1.pins && !c.reservation_outstanding();
                        }
                    }
                }
            } else if (op < 95) {
                (void) c.best_match(ids_of(n + int64_t(rng() % 64), salt), {}, true, 0);
            } else if (op < 98) {
                if (!ids_stored.empty()) (void) c.promote_to_pin(ids_stored[rng() % ids_stored.size()], PrefixPinOrigin::Promoted, now);
            } else {
                c.clear(rng() % 2 ? PrefixClearScope::Turns : PrefixClearScope::Pins);
            }
            std::string why;
            ok = ok && c.check_invariants(&why) && !c.reservation_outstanding();
            if (!ok) std::fprintf(stderr, "step %d op %d: %s\n", i, op, why.c_str());
            for (uint64_t id : ids_stored)
                if (const PrefixCacheEntry* e = c.find_by_id(id)) i5 = i5 && prefix_cache_format_ok(e->image, 1);
        }
        std::printf("stress: stored %llu, invalid %llu (wrong format %llu), slots %zu, pins %zu\n", (unsigned long long) stored,
                    (unsigned long long) invalid, (unsigned long long) refused_wrong, c.slots(), c.pins());
        check(ok && i5 && stored > 100 && refused_wrong > 50, "2,000 operations on a q8 native cache: budget invariants and single-format after each");
    }
}

int main() {
    try {
        test_cli_env_and_default_off();
        test_req74_one_turn_rollback();
        test_req9_scoped_image_span_matching();
        test_lru_switching_budget_and_oversized();
        test_precision_provenance_and_fast_prefill_interaction();
        test_safe_fallback_and_invariants();
        test_t7_planner();                         // GLMNEXT-32 Phase 2
        test_t11_cli_values();
        test_t8_cache_classes();
        test_t9_sequence_split();
        test_t9_fast_routes();
        test_t10_vision();
        test_t12_off_unchanged();
        test_t13_stress();
        test_native_kv();                       // native KV:-native
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION after %d checks: %s\n", g_checks, e.what());
        return 1;
    }
    std::printf("prefix_cache_test: %d checks, %d failed\n", g_checks, g_fails);
    if (g_fails) return 1;
    std::printf("prefix_cache_test: %d checks OK\n", g_checks);
    return 0;
}
