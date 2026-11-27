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
#include "strata/glm/prefix_cache.hpp"
#include "serve_protocol.hpp"
#include "serve_fast_prefill.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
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
        return p;
    }
    bool fast_prefill(const int32_t* ids, int n, std::vector<float>& logits, FakeStats* st, std::string&,
                      const std::atomic<bool>*, FastPrefillInfo* info) {
        ++fast_calls;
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

    explicit Rig(uint64_t cache_budget_bytes, bool ipr = true, bool snapshots = true, bool with_mtp = false)
        : cache(cache_budget_bytes),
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
        return q.run(r, stop, [](size_t, size_t) {}, [&](int32_t tok) { if (out) out->push_back(tok); });
    }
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

int main() {
    try {
        test_cli_env_and_default_off();
        test_req74_one_turn_rollback();
        test_req9_scoped_image_span_matching();
        test_lru_switching_budget_and_oversized();
        test_precision_provenance_and_fast_prefill_interaction();
        test_safe_fallback_and_invariants();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION after %d checks: %s\n", g_checks, e.what());
        return 1;
    }
    std::printf("prefix_cache_test: %d checks, %d failed\n", g_checks, g_fails);
    if (g_fails) return 1;
    std::printf("prefix_cache_test: %d checks OK\n", g_checks);
    return 0;
}
