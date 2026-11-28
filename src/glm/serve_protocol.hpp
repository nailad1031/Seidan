// GPU-independent pipe request, host sampler and resident sequence driver.
#pragma once
#include <algorithm>
#include "sparsion_env.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <numeric>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "image_signature.hpp"

namespace strata::glm::serve {
struct Sampling {
    float temperature = 0, top_p = 1, min_p = 0;
    int top_k = 20, penalty_last_n = 0;
    float penalty_repeat = 1, penalty_freq = 0, penalty_present = 0;
    uint64_t seed = 0;
};
struct Request {
    int max_new = 0;
    Sampling sampling;
    std::vector<int32_t> ids;
    std::string vision_path; // hex UTF-8 path on the private engine pipe
};
inline int64_t integer(const std::string& s) {
    size_t end = 0;
    const auto v = std::stoll(s, &end);
    if (end != s.size()) throw std::invalid_argument("integer");
    return v;
}
inline float number(const std::string& s) {
    size_t end = 0;
    const float v = std::stof(s, &end);
    if (end != s.size() || !std::isfinite(v)) throw std::invalid_argument("number");
    return v;
}
inline int bounded_int(const std::string& s, int lo, int hi) {
    const auto v = integer(s);
    if (v < lo || v > hi) throw std::invalid_argument("integer range");
    return static_cast<int>(v);
}
inline Request parse(const std::string& line, int vocab, bool allow_prefill_only=false) {
    Request r;
    std::istringstream in(line);
    std::string word, value;
    if (!(in >> word) || word != "GEN" || !(in >> word)) throw std::invalid_argument("expected GEN");
    r.max_new = bounded_int(word, allow_prefill_only ? 0 : 1, INT32_MAX);
    bool have_ids = false;
    while (in >> word) {
        const auto eq = word.find('=');
        if (eq == std::string::npos) { have_ids = true; break; }
        const auto key = word.substr(0, eq);
        value = word.substr(eq + 1);
        auto& p = r.sampling;
        if (key == "temperature") p.temperature = number(value);
        else if (key == "top_p") p.top_p = number(value);
        else if (key == "top_k") p.top_k = bounded_int(value, 0, INT32_MAX);
        else if (key == "min_p") p.min_p = number(value);
        else if (key == "penalty_last_n") p.penalty_last_n = bounded_int(value, 0, INT32_MAX);
        else if (key == "penalty_repeat") p.penalty_repeat = number(value);
        else if (key == "penalty_freq") p.penalty_freq = number(value);
        else if (key == "penalty_present") p.penalty_present = number(value);
        else if (key == "seed") {
            size_t end = 0;
            if (value.empty() || value[0] == '-') throw std::invalid_argument("seed");
            p.seed = std::stoull(value, &end);
            if (end != value.size()) throw std::invalid_argument("seed");
        }
        else if (key == "vision") {
            if(value.empty() || value.size()>65536 || value.size()%2) throw std::invalid_argument("vision path encoding");
            auto nib=[](char c)->int {if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;throw std::invalid_argument("vision path encoding");};
            for(size_t j=0;j<value.size();j+=2) {char c=char((nib(value[j])<<4)|nib(value[j+1]));if(!c)throw std::invalid_argument("vision path NUL");r.vision_path.push_back(c);}
        }
        // Unknown keys deliberately ignored, even when their value is not numeric.
    }
    if (!have_ids || word.empty() || word.back() == ',') throw std::invalid_argument("missing ids");
    std::istringstream ids(word);
    while (std::getline(ids, value, ',')) r.ids.push_back(bounded_int(value, 0, vocab - 1));
    if (r.ids.empty() || in >> word) throw std::invalid_argument("bad ids");
    const auto& p = r.sampling;
    if (p.temperature < 0 || p.top_p <= 0 || p.top_p > 1 || p.min_p < 0 || p.min_p > 1 || p.penalty_repeat <= 0)
        throw std::invalid_argument("sampling range");
    return r;
}

// GLM53FLASH-79: an inert-by-default bitwise identity aid. With STRATA_GLM_LOGITS_DIGEST set, every observable
// logits row (each prompt chunk's last row, each speculative decode round's row) and every emitted token id
// feeds one FNV-1a 64 digest, so two runs whose cache/prefetch behaviour differs can be compared exactly.
// It only reads values; no engine decision depends on it, and with the variable unset nothing is hashed.
struct LogitsDigest {
    bool enabled = false;
    uint64_t hash = 14695981039346656037ull, rows = 0, tokens = 0;
    // STRATA_GLM_PUBLIC_LOGITS_BYTES=<file>: diagnostic stream independent of
    // the old digest. Header S5LOG001, then [uint64 row length][F32 bytes] per
    // observable row, native little endian. No file/copy/hash when unset.
    std::FILE* bytes = nullptr;
    ~LogitsDigest() { if (bytes) std::fclose(bytes); }
    void prime() {
        if (bytes) { std::fclose(bytes); bytes = nullptr; }
        if (const char* path = sparsion::getenv_prefixed("STRATA_GLM_PUBLIC_LOGITS_BYTES"); path && *path) {
            bytes = std::fopen(path, "wb");
            if (!bytes || std::fwrite("S5LOG001", 1, 8, bytes) != 8)
                throw std::runtime_error("cannot open public logits byte diagnostic");
        }
        const char* v = sparsion::getenv_prefixed("STRATA_GLM_LOGITS_DIGEST");
        enabled = v && *v && std::atoi(v) != 0;
        if (!enabled) { hash = 14695981039346656037ull; rows = tokens = 0; }
    }
    void mix(uint32_t bits) {
        for (int i = 0; i < 4; ++i) { hash ^= (bits >> (8 * i)) & 0xff; hash *= 1099511628211ull; }
    }
    void row(const std::vector<float>& logits) {
        if (bytes) {
            const uint64_t n = logits.size();
            if (std::fwrite(&n, sizeof(n), 1, bytes) != 1 ||
                std::fwrite(logits.data(), sizeof(float), logits.size(), bytes) != logits.size() ||
                std::fflush(bytes) != 0)
                throw std::runtime_error("public logits byte diagnostic write failed");
        }
        if (!enabled || logits.empty()) return;
        ++rows;
        for (float v : logits) { uint32_t bits; std::memcpy(&bits, &v, sizeof bits); mix(bits); }
    }
    void token(int32_t id) {
        if (!enabled) return;
        uint32_t bits; std::memcpy(&bits, &id, sizeof bits); mix(bits);
        ++tokens;
    }
    void reset() { if (!enabled) return; hash = 14695981039346656037ull; rows = tokens = 0; }
};
inline LogitsDigest& logits_digest() { static LogitsDigest d; return d; }

// Same counter-based Philox draw and filter order as kernels/cuda/sampler.cu.
inline float uniform(uint64_t seed, uint64_t counter) {
    uint32_t a = uint32_t(counter), b = uint32_t(counter >> 32);
    uint32_t c = uint32_t(seed), d = uint32_t(seed >> 32);
    for (uint32_t i = 0; i < 10; ++i) {
        const uint64_t x = uint64_t(0x9E3779B9u) * a, y = uint64_t(0xBB67AE85u) * c;
        const uint32_t na = uint32_t(y >> 32) ^ b ^ i;
        const uint32_t nc = uint32_t(x >> 32) ^ d;
        a = na; b = uint32_t(y); c = nc; d = uint32_t(x);
    }
    return float(a >> 8) * (1.0f / 16777216.0f);
}
inline int32_t sample(const std::vector<float>& logits, const std::vector<int32_t>& history,
                      const Sampling& p, uint64_t counter) {
    if (logits.empty()) throw std::runtime_error("empty logits");
    std::vector<float> scores(logits);
    if (p.penalty_last_n > 0) {
        std::vector<int> counts(scores.size(), 0);
        const auto n = std::min(history.size(), size_t(std::min(p.penalty_last_n, 4096)));
        for (size_t i = history.size() - n; i < history.size(); ++i) ++counts.at(size_t(history[i]));
        for (size_t i = 0; i < scores.size(); ++i) if (counts[i]) {
            scores[i] = scores[i] <= 0 ? scores[i] * p.penalty_repeat : scores[i] / p.penalty_repeat;
            scores[i] -= float(counts[i]) * p.penalty_freq + p.penalty_present;
        }
    }
    for (float s : scores) if (!std::isfinite(s)) throw std::runtime_error("non-finite logits");
    if (p.temperature <= 0) return int32_t(std::max_element(scores.begin(), scores.end()) - scores.begin());
    std::vector<int32_t> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    // The Qwen pipe sampler caps top_k at 64; 0 / wider values mean its widest list.
    const size_t k = std::min(order.size(), size_t(p.top_k > 0 && p.top_k < 64 ? p.top_k : 64));
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    size_t keep = k;
    if (p.top_p < 1) {
        double sum = 0, cum = 0;
        for (size_t i = 0; i < k; ++i) sum += std::exp(double(scores[order[i]]) - scores[order[0]]);
        for (size_t i = 0; i < k; ++i) {
            cum += std::exp(double(scores[order[i]]) - scores[order[0]]) / sum;
            if (cum >= p.top_p) { keep = i + 1; break; }
        }
    }
    if (p.min_p > 0) {
        const float threshold = scores[order[0]] + std::log(p.min_p);
        for (size_t i = 1; i < keep; ++i) if (scores[order[i]] < threshold) { keep = i; break; }
    }
    const float inv_t = 1.0f / p.temperature;
    const float mx = scores[order[0]] * inv_t;
    double sum = 0, cum = 0;
    for (size_t i = 0; i < keep; ++i) sum += std::exp(double(scores[order[i]] * inv_t) - mx);
    const double u = uniform(p.seed, counter);
    for (size_t i = 0; i < keep; ++i) {
        cum += std::exp(double(scores[order[i]] * inv_t) - mx) / sum;
        if (u < cum) return order[i];
    }
    return order[keep - 1];
}

// Sparse probability law of the existing host sampler. OFF still calls sample() above unchanged.
struct Distribution {
    std::vector<int32_t> ids;
    std::vector<double> probabilities;
    double probability(int32_t id) const {
        for (size_t i=0; i<ids.size(); ++i) if (ids[i]==id) return probabilities[i];
        return 0;
    }
    int32_t draw(double u) const {
        if (ids.empty() || ids.size()!=probabilities.size()) throw std::runtime_error("empty distribution");
        double cum=0;
        for (size_t i=0; i<ids.size(); ++i) {
            cum+=probabilities[i]; if (u<cum) return ids[i];
        }
        return ids.back();
    }
};
inline Distribution distribution(const float* scores, size_t size, const Sampling& p) {
    if (!size) throw std::runtime_error("empty logits");
    for (size_t i=0; i<size; ++i) if (!std::isfinite(scores[i])) throw std::runtime_error("non-finite logits");
    std::vector<int32_t> order(size); std::iota(order.begin(),order.end(),0);
    const size_t k=std::min(size,size_t(p.top_k>0 && p.top_k<64 ? p.top_k : 64));
    std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](int32_t a,int32_t b) {
        return scores[a]==scores[b] ? a<b : scores[a]>scores[b];
    });
    if (p.temperature<=0) return {{order[0]},{1}};
    size_t keep=k;
    if (p.top_p<1) {
        double sum=0,cum=0;
        for (size_t i=0; i<k; ++i) sum+=std::exp(double(scores[order[i]])-scores[order[0]]);
        for (size_t i=0; i<k; ++i) {
            cum+=std::exp(double(scores[order[i]])-scores[order[0]])/sum;
            if (cum>=p.top_p) { keep=i+1; break; }
        }
    }
    if (p.min_p>0) {
        const float threshold=scores[order[0]]+std::log(p.min_p);
        for (size_t i=1; i<keep; ++i) if (scores[order[i]]<threshold) { keep=i; break; }
    }
    const float inv_t=1.0f/p.temperature, mx=scores[order[0]]*inv_t;
    double sum=0; Distribution d;
    d.ids.assign(order.begin(),order.begin()+keep);
    for (size_t i=0; i<keep; ++i) {
        d.probabilities.push_back(std::exp(double(scores[order[i]]*inv_t)-mx));
        sum+=d.probabilities.back();
    }
    // The original float-scaled sampler falls through to its final retained ID
    // when overflow makes the cumulative weights NaN. Preserve that point law.
    if (!std::isfinite(sum) || !(sum>0)) return {{order[keep-1]},{1}};
    for (double& v:d.probabilities) v/=sum;
    return d;
}
struct DraftDecision { int32_t token; bool accepted; };
// q is the actual proposal law. A deterministic argmax proposal is q=delta(d).
inline DraftDecision resolve_draft(const Distribution& p,const Distribution& q,int32_t draft,
                                   uint64_t seed,uint64_t& counter) {
    const double qd=q.probability(draft);
    if (!(qd>0)) throw std::runtime_error("draft outside proposal support");
    if (double(uniform(seed,counter++))<std::min(1.0,p.probability(draft)/qd)) return {draft,true};
    Distribution residual; double sum=0;
    for (size_t i=0; i<p.ids.size(); ++i) {
        const double v=std::max(0.0,p.probabilities[i]-q.probability(p.ids[i]));
        if (v>0) { residual.ids.push_back(p.ids[i]);residual.probabilities.push_back(v);sum+=v; }
    }
    if (!(sum>0)) throw std::runtime_error("empty speculative residual");
    for (double& v:residual.probabilities) v/=sum;
    return {residual.draw(uniform(seed,counter++)),false};
}
inline bool sampling_mtp_eligible(const Sampling& p) {
    return p.temperature>0 && p.penalty_last_n==0 && p.penalty_repeat==1 && p.penalty_freq==0 && p.penalty_present==0;
}
inline int verify_sampling(const int32_t* drafts,int count,const std::vector<float>& rows,
                           const Sampling& p,uint64_t& counter,const std::vector<int64_t>& stops,
                           std::vector<int32_t>& emitted) {
    if (count<0 || count>2 || rows.empty() || rows.size()%size_t(count+1))
        throw std::runtime_error("invalid verifier rows");
    const size_t vocab=rows.size()/size_t(count+1); emitted.clear(); int accepted=0;
    for (int i=0; i<=count; ++i) {
        const auto target=distribution(rows.data()+size_t(i)*vocab,vocab,p);
        int32_t token;
        bool keep=false;
        if (i<count) {
            if (!drafts || drafts[i]<0 || size_t(drafts[i])>=vocab) throw std::runtime_error("invalid draft");
            const auto d=resolve_draft(target,{{drafts[i]},{1}},drafts[i],p.seed,counter);
            token=d.token;keep=d.accepted;
            if (keep) ++accepted;
        } else token=target.draw(uniform(p.seed,counter++));
        emitted.push_back(token);
        if (!keep || std::find(stops.begin(),stops.end(),token)!=stops.end()) break;
    }
    return accepted;
}

// W8-GPUSAMP (opt-in, STRATA_GLM_TRUNK_PICK=1): the same law and draws from a row's best `avail` entries already in
// distribution()'s order (score desc, id asc; the engine's device pick) instead of the whole row.  distribution()
// reads nothing but its first k = min(size, top_k or 64) entries after its finiteness check (the engine only passes
// all-finite rows), so for avail >= k every number below is the one distribution() computes.
struct TopRow { const int32_t* ids; const float* vals; };
inline Distribution distribution_top(const TopRow& row, size_t avail, size_t size, const Sampling& p) {
    if (!size) throw std::runtime_error("empty logits");
    const size_t k=std::min(size,size_t(p.top_k>0 && p.top_k<64 ? p.top_k : 64));
    if (!row.ids || !row.vals || k>avail) throw std::runtime_error("short top rows");
    const int32_t* order=row.ids; const float* sc=row.vals;   // sc[i] == scores[order[i]]
    if (p.temperature<=0) return {{order[0]},{1}};
    size_t keep=k;
    if (p.top_p<1) {
        double sum=0,cum=0;
        for (size_t i=0; i<k; ++i) sum+=std::exp(double(sc[i])-sc[0]);
        for (size_t i=0; i<k; ++i) {
            cum+=std::exp(double(sc[i])-sc[0])/sum;
            if (cum>=p.top_p) { keep=i+1; break; }
        }
    }
    if (p.min_p>0) {
        const float threshold=sc[0]+std::log(p.min_p);
        for (size_t i=1; i<keep; ++i) if (sc[i]<threshold) { keep=i; break; }
    }
    const float inv_t=1.0f/p.temperature, mx=sc[0]*inv_t;
    double sum=0; Distribution d;
    d.ids.assign(order,order+keep);
    for (size_t i=0; i<keep; ++i) {
        d.probabilities.push_back(std::exp(double(sc[i]*inv_t)-mx));
        sum+=d.probabilities.back();
    }
    if (!std::isfinite(sum) || !(sum>0)) return {{order[keep-1]},{1}};
    for (double& v:d.probabilities) v/=sum;
    return d;
}
// verify_sampling() over TopRow rows (count + 1 of them, `avail` entries each, vocabulary `vocab`).
inline int verify_sampling_top(const int32_t* drafts,int count,const TopRow* rows,size_t avail,size_t vocab,
                               const Sampling& p,uint64_t& counter,const std::vector<int64_t>& stops,
                               std::vector<int32_t>& emitted) {
    if (count<0 || count>2 || !rows || !vocab) throw std::runtime_error("invalid verifier rows");
    emitted.clear(); int accepted=0;
    for (int i=0; i<=count; ++i) {
        const auto target=distribution_top(rows[i],avail,vocab,p);
        int32_t token;
        bool keep=false;
        if (i<count) {
            if (!drafts || drafts[i]<0 || size_t(drafts[i])>=vocab) throw std::runtime_error("invalid draft");
            const auto d=resolve_draft(target,{{drafts[i]},{1}},drafts[i],p.seed,counter);
            token=d.token;keep=d.accepted;
            if (keep) ++accepted;
        } else token=target.draw(uniform(p.seed,counter++));
        emitted.push_back(token);
        if (!keep || std::find(stops.begin(),stops.end(),token)!=stops.end()) break;
    }
    return accepted;
}

using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct Result {
    int generated = 0;
    size_t reused = 0;
    double prompt_ms = 0, decode_ms = 0;
    uint64_t hits = 0, lookups = 0;
    // GLMNEXT-26 W7: the parts of hits / lookups (5090 cache, V100, loads, CPU); printed only with STRATA_GLM_HIT_SPLIT=1
    uint64_t x_hits = 0, x_v100 = 0, x_loads = 0, x_cpu = 0;
    uint64_t mtp_accepted = 0, mtp_offered = 0; // request-local verified drafts, not cumulative step totals
    uint64_t decode_passes = 0;
    bool mtp_sampling_used = false; // at least one speculative sampling draft was verified
    bool transfer_counts_available=false;
    uint64_t h2d_bytes=0,d2h_bytes=0,v100_bytes=0;
    uint64_t prompt_h2d_bytes=0,prompt_d2h_bytes=0,prompt_v100_bytes=0;
    std::string finish = "length";
    bool prompt_snapshot_used = false, prompt_snapshot_saved = false;
    uint64_t prompt_snapshot_bytes = 0;
    double prompt_snapshot_save_ms = 0, prompt_snapshot_restore_ms = 0;
    std::string prompt_reuse_reason = "off";
    std::string prompt_snapshot_error = "none";
    // W27-IMGPREFIX2 (--image-prefix-reuse 1 only; untouched otherwise): the request's image spans, how many of them
    // the reused state already held, a short id of the set (no content) and the time to read + hash the rows.
    size_t image_spans = 0, image_reused_spans = 0;
    std::string image_id = "none";
    double image_hash_ms = 0;
    // GLMNEXT-26 W229 build 3 (W215 Part B): CPU-only counters for serve's opt-in "INFO decode_summary" (stderr,
    // --decode-summary 1); always kept, printed nowhere else.  mtp_acc_t1/t2/t3: MTP rounds that emitted 1 / 2 / >= 3
    // tokens.  prompt_x_*: x_* at the prefill -> decode boundary (x_* - prompt_x_* = the decode's own counts).
    // nextn_miss: the engine's NextN cache misses during the decode (0 for an engine without mtp_cache_misses()).
    // kv_len: engine.position() when the request ended (before a cancel's reset).
    uint64_t mtp_acc_t1 = 0, mtp_acc_t2 = 0, mtp_acc_t3 = 0;
    uint64_t prompt_x_hits = 0, prompt_x_v100 = 0, prompt_x_loads = 0, prompt_x_cpu = 0;
    uint64_t nextn_miss = 0;
    int64_t kv_len = 0;
    // GLMNEXT-26 W234 Part 3a (W233 M3): the engine reset its aged_lfu heat after this new prompt (false: not a new
    // prompt, not read in full, the option OFF, or an engine without reset_heat_new_prompt())
    bool aged_heat_reset = false;
    // GLMNEXT-32 Phase 1 (--prefix-cache-ram-gib > 0 only; untouched when OFF): multi-slot RAM prefix cache diagnostics.
    bool prefix_cache_used = false, prefix_cache_saved = false;
    uint64_t prefix_cache_entry_id = 0;
    double prefix_cache_save_ms = 0, prefix_cache_restore_ms = 0;
    // GLMNEXT-32 Phase 2 (--prefix-cache-auto-pin 1 / --prefix-cache-report 1 only; zero / "off" otherwise).
    // prefix_cache_reused = prefix_cache_used ? reused : 0 at every return (kept in step at each fast restart).
    uint8_t prefix_cache_kind = 0;        // 0 none / 1 turn / 2 pin: the RAM entry finally reused (0 after a fast restart)
    size_t prefix_cache_reused = 0;
    size_t prefix_pin_len = 0;            // B exported in this request (0: none)
    bool prefix_pin_saved = false, prefix_pin_promoted = false;
    double prefix_pin_save_ms = 0;        // inside prompt_ms
    const char* prefix_pin_reason = "off";   // closed vocabulary (prefix_pin_planner.hpp / design sec. 4.2)
    uint8_t prefix_pin_route = 0;         // 0 none / 1 current / 2 text_fast / 3 vision_prefix
    void snap_prompt_x() { prompt_x_hits = x_hits; prompt_x_v100 = x_v100; prompt_x_loads = x_loads; prompt_x_cpu = x_cpu; }
};

// W229 (W215 Part B): the engine's cumulative NextN cache misses; 0 for an engine (test mock) without the accessor
template<class E>
auto read_mtp_cache_misses(const E& e,int) -> decltype(uint64_t(e.mtp_cache_misses())) {
    return uint64_t(e.mtp_cache_misses());
}
template<class E> uint64_t read_mtp_cache_misses(const E&,long) { return 0; }
// W234 Part 3a (W233 M3): the engine's new-prompt heat reset; false (nothing called) for an engine without it
template<class E>
auto call_reset_heat_new_prompt(E& e,int) -> decltype(bool(e.reset_heat_new_prompt())) {
    return bool(e.reset_heat_new_prompt());
}
template<class E> bool call_reset_heat_new_prompt(E&,long) { return false; }

// Optional byte counters: generic Sequence callers with smaller Stats remain valid.
template<class Stats>
auto add_transfer_counts(Result& result,const Stats& st,int)
    -> decltype(st.h2d_bytes,st.d2h_bytes,st.v100_bytes,void()) {
    result.transfer_counts_available=true;
    result.h2d_bytes+=uint64_t(st.h2d_bytes);
    result.d2h_bytes+=uint64_t(st.d2h_bytes);
    result.v100_bytes+=uint64_t(st.v100_bytes);
}
template<class Stats> void add_transfer_counts(Result&,const Stats&,long) {}
// GLMNEXT-26 W7: hits / lookups and their parts, at every place that used to add hits / lookups
template<class Stats> void add_expert_counts(Result& r,const Stats& st) {
    r.hits+=uint64_t(st.expert_hits)+uint64_t(st.expert_v100);
    r.lookups+=uint64_t(st.expert_hits)+uint64_t(st.expert_v100)+uint64_t(st.expert_loads)+uint64_t(st.expert_cpu);
    r.x_hits+=uint64_t(st.expert_hits); r.x_v100+=uint64_t(st.expert_v100);
    r.x_loads+=uint64_t(st.expert_loads); r.x_cpu+=uint64_t(st.expert_cpu);
}

// step_mtp publishes cumulative totals since reset(); ordinary forward/prefill Stats may contain zeros.
struct MtpCounters { uint64_t drafted = 0, accepted = 0; };
template<class Stats>
auto observe_mtp_counts(Result& result,MtpCounters& previous,const Stats& st,int)
    -> decltype(int64_t(st.drafted),int64_t(st.accepted),void()) {
    const int64_t drafted=int64_t(st.drafted),accepted=int64_t(st.accepted);
    if(drafted<0 || accepted<0 || accepted>drafted)
        throw std::runtime_error("invalid cumulative MTP counters");
    const uint64_t d=uint64_t(drafted),a=uint64_t(accepted);
    if(d<previous.drafted || a<previous.accepted || a-previous.accepted>d-previous.drafted)
        throw std::runtime_error("cumulative MTP counters regressed or have invalid deltas");
    result.mtp_offered+=d-previous.drafted;
    result.mtp_accepted+=a-previous.accepted;
    previous={d,a};
}
template<class Stats> void observe_mtp_counts(Result&,MtpCounters&,const Stats&,long) {}

struct TextPromptRoute {
    bool use_callback = false;
    bool approximate = false;
};

// Fed tokens only: the final sampled/emitted token has NOT been forwarded.
// Retained logits let an exact-length prompt reuse all state without replaying its last token.
template<class Engine, class Stats> class Sequence {
public:
    /// Greedy self-speculative decoding (Engine::step_mtp): feeds `token` (+ the kept drafts), returns the 1-3 tokens
    /// it chose in `emitted` and the logits that chose the last one in `logits`; max_emit: the tokens still wanted.
    using MtpStep = std::function<bool(int32_t token, std::vector<int32_t>& emitted, std::vector<float>& logits,
                                       Stats& stats, std::string& err, int max_emit)>;
    using PromptStep = std::function<bool(const Request&,size_t,std::vector<float>&,Stats&,std::string&,
                                         const std::atomic<bool>&,const std::function<void(size_t,size_t)>&)>;
    using SamplingMtpStep = std::function<bool(int32_t,std::vector<int32_t>&,std::vector<float>&,Stats&,
                                               std::string&,int,const Sampling&,uint64_t&)>;
private:
    Engine& engine;
    int64_t context;
    int batch;
    std::vector<int32_t> fed;
    std::vector<float> logits;
    std::vector<int64_t> eog;
    MtpStep mtp;
    PromptStep prompt_step;
    bool last_vision=false;
    bool approximate_prefix=false; // Retained ON-derived state; a G0 suffix does not restore production bit parity.
    MtpCounters mtp_previous;
    std::vector<int32_t> prompt_ids;
    std::vector<float> prompt_logits;
    bool prompt_approximate = false;
    MtpCounters prompt_mtp_previous;
    std::vector<ImageSpan> fed_spans, prompt_spans; // W27: image spans inside fed / the snapshot (opt-in only)
    void clear_prompt() {
        std::vector<int32_t>().swap(prompt_ids);std::vector<float>().swap(prompt_logits);prompt_spans.clear();
        if (prompt_snapshot_clear) prompt_snapshot_clear();
    }
    void reset_sequence() {
        // Invalidate host ownership even if a generic engine's reset throws.
        fed.clear();logits.clear();last_vision=false;approximate_prefix=false;mtp_previous={};fed_spans.clear();
        clear_prompt();
        engine.reset();
    }
public:
    // Installed only by --prompt-end-reuse 1. No extra engine calls when absent.
    std::function<bool(std::string&)> prompt_snapshot_save, prompt_snapshot_restore;
    std::function<void()> prompt_snapshot_clear;
    std::function<uint64_t()> prompt_snapshot_size;
    std::function<const char*()> prompt_snapshot_error;
    std::function<bool()> prompt_snapshot_fatal;
    bool allow_prefill_only=false; // opt-in private reference protocol; OFF preserves GEN 0 rejection
    SamplingMtpStep sampling_mtp; // installed when the serve MTP sampling switch is active
    // W8-GPUSAMP (opt-in): the MTP step left the last row on the device; called once after the MTP loop to fill
    // `logits` (the retained row for prompt reuse). Empty (OFF): nothing is called.
    std::function<void(std::vector<float>&)> mtp_last_logits;
    // GLMNEXT-52 (--image-mtp 1, engine mtp_images): image requests decode with MTP too. false: unchanged.
    bool image_mtp=false;
    // W27-IMGPREFIX2 (--image-prefix-reuse 1): image requests may reuse the resident prefix / the prompt-end snapshot
    // when the token ids match AND every image span inside the reused length is bit-identical (image_prefix_matches on
    // SHA-256 of the injected rows).  image_spans_of reads the request's rows (throws -> no reuse, no snapshot).
    // false (default): every line below behaves exactly as before.
    bool image_prefix_reuse=false;
    std::function<std::vector<ImageSpan>(const Request&)> image_spans_of;
    // GLMNEXT-32 Phase 1 (opt-in, default false = 100% identical to W27): when true with image_prefix_reuse, compare
    // ONLY image spans strictly inside [0, L) so a text-only resident/snapshot/RAM state at L may serve an image
    // prompt whose images all start at pos >= L (fixes req=9 image_kind/mismatch miss).
    bool scoped_image_prefix_reuse=false;
    // GLMNEXT-32 Phase 1 (--prefix-cache-ram-gib > 0; empty when OFF -> zero extra calls, 100% identical to today):
    // Multi-slot host-RAM prefix cache hooks.  prefix_cache_lookup searches for the longest valid checkpoint strictly
    // longer than min_reusable_len; prefix_cache_restore imports it into the engine (non-fatal on false -> fallback);
    // prefix_cache_save exports and stores completed text prompt boundaries (non-fatal on false / bad_alloc).
    struct PrefixCacheHit {
        bool hit = false;
        uint64_t id = 0;
        size_t len = 0;
        bool approximate = false;
        bool pinned = false;              // GLMNEXT-32 Phase 2: the entry is a Pinned one (prefix_cache_kind 2)
    };
    std::function<PrefixCacheHit(const std::vector<int32_t>&,const std::vector<ImageSpan>&,size_t)> prefix_cache_lookup;
    std::function<bool(uint64_t,std::vector<int32_t>&,std::vector<float>&,std::vector<ImageSpan>&,bool&,std::string&)> prefix_cache_restore;
    std::function<bool(const std::vector<int32_t>&,const std::vector<float>&,const std::vector<ImageSpan>&,bool,std::string&)> prefix_cache_save;
    // Evaluated after exact prefix reuse is resolved. Empty preserves the existing dispatch.
    std::function<TextPromptRoute(const Request&,size_t,bool)> text_prompt_policy;
    bool text_prompt_callback=false; // explicitly opted-in layer-major prompt only
    // GLMNEXT-26 gamma0 (--fast-prefill-dll, opt-in; serve_fast_prefill.hpp). Empty (default): never called, every
    // line of run() behaves as before. For a long text prompt: decide -> 0 current path, 1 the fast path from 0,
    // 2 reset and the fast path from 0 (R2 restart); fast_prompt -> 0 imported, 1 fall back (the same reset as a failed
    // prefill, prompt-end snapshot included, then the current path), 2 cancelled; it throws when the engine broke.
    // GLMNEXT-83 N5 (--fast-prefill-restart 2 only): decide 3 = the fast path from 0 although a prefix is reused, with
    // no reset before the call (the engine's import resets itself); the reused prefix is dropped only once the engine
    // took the call - fast_prompt 4 (refused with nothing changed) keeps it and the current path reads the suffix.
    std::function<int(const Request&,size_t)> fast_prompt_decide;
    std::function<int(const Request&,std::vector<float>&,Stats&,std::string&,const std::atomic<bool>&,
                      const std::function<void(size_t,size_t)>&)> fast_prompt;
    // GLMNEXT-85 Option A (--fast-prefill-vision-prefix 1, with --image-prefix-reuse 1 only). Empty (default): never
    // called. An image request whose first image (cur_spans.front().begin = split) lies past the reused prefix:
    // fast_vision_decide(req, reused, split) answers as fast_prompt_decide over [0, split); fast_vision_prompt(req, split,
    // ...) reads [0, split) through the DLL with fast_prompt's answers; once imported the prompt step reads [split, N)
    // with the images (prompt_step(req, split): Engine::prefill_images_from). r.reused stays the true reuse (0 after
    // the import); only the prompt step's start moves to split.
    std::function<int(const Request&,size_t,size_t)> fast_vision_decide;
    std::function<int(const Request&,size_t,std::vector<float>&,Stats&,std::string&,const std::atomic<bool>&,
                      const std::function<void(size_t,size_t)>&)> fast_vision_prompt;
    // GLMNEXT-85 Option B1 (--fast-prefill-vision-full 1). Empty (default): never called. An image request of more than
    // short_max new tokens (rows readable when image_prefix_reuse hashes them): fast_vision_full_decide(req, reused)
    // answers as fast_prompt_decide over the whole prompt [0, N) (0 = no); then fast_vision_full_prompt(req, ...) reads
    // [0, N) through the DLL with the rows injected - no reset before the call (the engine's import resets itself),
    // the reused prefix is dropped only once the engine took the call. Its answers: 0 imported (an image state at N:
    // fed = ids, the spans and the snapshot as after a full image prefill), 1 failed after the engine changed things
    // (reset, then the current image path - not Option A), 2 cancelled, 4 refused with nothing changed (Option A when
    // bound, else the current path, from the reused prefix). It throws when the engine broke.
    std::function<int(const Request&,size_t)> fast_vision_full_decide;
    std::function<int(const Request&,std::vector<float>&,Stats&,std::string&,const std::atomic<bool>&,
                      const std::function<void(size_t,size_t)>&)> fast_vision_full_prompt;
    int short_max = 16, short_pass = 3;                  // a prompt suffix of <= short_max tokens: passes of short_pass
    // GLMNEXT-32 Phase 2 (--prefix-cache-auto-pin 1 only; every hook empty = Phase 1 behaviour, byte for byte).
    // prefix_pin_plan (host only, no output) proposes a split B once the reuse is known; the prompt is then read as
    // [reused, B) -> export (prefix_pin_save: contains -> reserve -> export -> commit) -> [B, N), inside whichever of
    // the four routes runs (Text FastPF, Option B1, Option A, the current path).  promote_end (B == N): no split, the
    // prompt-end entry is promoted after the Phase 1 save (prefix_pin_promote).  prefix_pin_observe runs once after
    // every request that does not end in ERR (cancel included) - it must read only scalar fields of the Result (the
    // Result may already have been moved into the return value).
    struct PrefixPinDecision {
        size_t split = 0;                 // B: 0 = no split in this request
        bool promote_end = false;         // B == N: no split; promote the Phase 1 prompt-end entry
        uint8_t origin = 0;               // PrefixPinOrigin
        const char* reason = "off";       // closed vocabulary
    };
    using PinObserve = std::function<void(const Request&,const Result&,const std::vector<ImageSpan>&,bool)>;
    std::function<PrefixPinDecision(const Request&,const std::vector<ImageSpan>&,bool,size_t)> prefix_pin_plan;
    std::function<bool(const std::vector<int32_t>&,const std::vector<float>&,bool,uint8_t,std::string&)> prefix_pin_save;
    std::function<bool(const std::vector<int32_t>&,uint8_t)> prefix_pin_promote;
    PinObserve prefix_pin_observe;
    // Text FastPF over the prefix [0, B) (bound only with --fast-prefill-dll and auto-pin): 0 imported (the engine at
    // B) / 1 failed after changes / 2 cancelled / 4 refused, nothing changed (after decide 3) / 5 no plan for B, nothing
    // changed (Sequence then makes the ordinary fast_prompt call over [0, N), decide is not called again).
    std::function<int(const Request&,size_t,std::vector<float>&,Stats&,std::string&,const std::atomic<bool>&,
                      const std::function<void(size_t,size_t)>&)> fast_prompt_prefix;
    // Option A with the split moved to B (split_eff = B < the first image): the same answers as fast_vision_decide /
    // fast_vision_prompt; the route / request INFO lines end with " pin_split=1".  Empty: Option A keeps its split.
    std::function<int(const Request&,size_t,size_t)> fast_vision_pin_decide;
    std::function<int(const Request&,size_t,std::vector<float>&,Stats&,std::string&,const std::atomic<bool>&,
                      const std::function<void(size_t,size_t)>&)> fast_vision_pin_prompt;
    size_t pin_fast_min = 0;              // FastRouteConfig::min_tokens (the DLL does not read a prefix below it)
    size_t pin_max_suffix = 4096;         // --prefix-cache-pin-max-suffix (0: never split on a fast route)
    Sequence(Engine& e, int64_t ctx, int max_batch, std::vector<int64_t> stops, MtpStep mtp_step = {}, PromptStep prompt = {})
        : engine(e), context(ctx), batch(max_batch), eog(std::move(stops)), mtp(std::move(mtp_step)),prompt_step(std::move(prompt)) { logits_digest().prime(); }
    ~Sequence() { if(prompt_snapshot_clear)prompt_snapshot_clear(); }
    Sequence(const Sequence&) = delete;
    Sequence& operator=(const Sequence&) = delete;
    Result run(const Request& req, const std::atomic<bool>& stop,
               const std::function<void(size_t, size_t)>& progress,
               const std::function<void(int32_t)>& emit) {
        if (req.ids.size() > size_t(context)) throw std::invalid_argument("prompt exceeds context");
        if(req.max_new==0 && !allow_prefill_only && !prompt_snapshot_save && !prefix_cache_save)
            throw std::invalid_argument("GEN 0 requires prompt-end reuse");
        try {
        Result r; // totals start at zero even when engine state and the cumulative watermark are reused
        const bool snapshots=bool(prompt_snapshot_save) && bool(prompt_snapshot_restore);
        const bool ram_cache=bool(prefix_cache_lookup) && bool(prefix_cache_restore);
        if(snapshots)r.prompt_reuse_reason="no_snapshot";
        // W27: with the opt-in the image gate is the span match; otherwise the original text-only gate.
        const bool ipr=image_prefix_reuse && bool(image_spans_of);
        std::vector<ImageSpan> cur_spans;
        bool cur_spans_ok=true;
        // GLMNEXT-32 Phase 2 (M6): prefix_pin_observe once at every return of this block (cancel included), never when
        // an exception leaves it (ERR).  Declared after r, cur_spans and cur_spans_ok: destroyed before them.
        struct PinObserveGuard {
            const PinObserve& f; const Request& q; const Result& res; const std::vector<ImageSpan>& sp; const bool& ok;
            const int exc0;
            PinObserveGuard(const PinObserve& f_,const Request& q_,const Result& r_,const std::vector<ImageSpan>& s_,const bool& o_)
                : f(f_),q(q_),res(r_),sp(s_),ok(o_),exc0(std::uncaught_exceptions()) {}
            PinObserveGuard(const PinObserveGuard&)=delete;
            PinObserveGuard& operator=(const PinObserveGuard&)=delete;
            ~PinObserveGuard() { if(f && std::uncaught_exceptions()==exc0) { try { f(q,res,sp,ok); } catch(...) {} } }
        } pin_observe_guard(prefix_pin_observe,req,r,cur_spans,cur_spans_ok);
        // GLMNEXT-32 Phase 2 (B3-3): a fast restart drops the RAM reuse; prefix_cache_kind / prefix_cache_reused follow
        // (the two Phase 1 fields get the same values as before)
        auto drop_ram_reuse=[&]{r.prefix_cache_used=false;r.prefix_cache_entry_id=0;r.prefix_cache_kind=0;r.prefix_cache_reused=0;};
        if(ipr && !req.vision_path.empty()) {
            const auto t=Clock::now();
            try { cur_spans=image_spans_of(req); } catch(const std::exception&) { cur_spans.clear(); cur_spans_ok=false; }
            if(cur_spans.empty())cur_spans_ok=false;      // a vision request without rows is never trusted
            r.image_hash_ms=elapsed(t);
            r.image_spans=cur_spans.size();r.image_id=image_set_id(cur_spans);
        }
        const bool text_gate=req.vision_path.empty() && !last_vision;
        // Also the same kind of state: the engine picks some prompt kernels by vision_sequence, so a text-computed prefix
        // under an image request (or the reverse) would not be bit-identical to the full image prefill it replaces.
        // GLMNEXT-32 (opt-in scoped_image_prefix_reuse): when active, compare only spans strictly inside [0, L), so a
        // text state at L validly serves an image prompt whose first image starts at pos >= L (req=9).
        const bool cur_vision=!req.vision_path.empty();
        auto span_match=[&](const std::vector<ImageSpan>& cached,const std::vector<ImageSpan>& current,size_t len) {
            return scoped_image_prefix_reuse ? image_prefix_matches_scoped(cached,current,len)
                                             : image_prefix_matches(cached,current,len);
        };
        const bool fed_kind_ok=scoped_image_prefix_reuse ? (fed_spans.empty() || cur_vision)
                                                         : (fed_spans.empty()!=cur_vision);
        const bool snap_kind_ok=scoped_image_prefix_reuse ? (prompt_spans.empty() || cur_vision)
                                                          : (prompt_spans.empty()!=cur_vision);
        const bool fed_gate=ipr ? cur_spans_ok && fed_kind_ok && span_match(fed_spans,cur_spans,fed.size()) : text_gate;
        const bool snap_gate=ipr ? cur_spans_ok && snap_kind_ok && span_match(prompt_spans,cur_spans,prompt_ids.size()) : text_gate;
        const bool fed_ok=fed_gate && !fed.empty() && engine.position() == int64_t(fed.size()) &&
                          fed.size() <= req.ids.size() && std::equal(fed.begin(), fed.end(), req.ids.begin());
        const bool snap_ok=!fed_ok && snapshots && snap_gate && !prompt_ids.empty() &&
                           (!prompt_snapshot_size || prompt_snapshot_size()>0) &&
                           engine.position()==int64_t(fed.size()) && prompt_ids.size()<=req.ids.size() &&
                           std::equal(prompt_ids.begin(),prompt_ids.end(),req.ids.begin());
        const size_t local_reusable_len=fed_ok ? fed.size() : (snap_ok ? prompt_ids.size() : 0);
        // GLMNEXT-32: consult RAM prefix cache only if enabled and the request is eligible (text always, vision only
        // when --image-prefix-reuse 1 and spans verified).  Only restore if strictly longer than resident/snapshot.
        PrefixCacheHit ram_hit;
        if(ram_cache && (!cur_vision || (ipr && cur_spans_ok))) {
            ram_hit=prefix_cache_lookup(req.ids,cur_spans,local_reusable_len);
        }
        bool restore_failed=false;                         // W234 Part 3a (set below, CPU only)
        if(ram_hit.hit && ram_hit.len > local_reusable_len) {
            std::vector<int32_t> next_ids;
            std::vector<float> next_logits;
            std::vector<ImageSpan> next_spans;
            bool next_approx=ram_hit.approximate;
            std::string err;
            const auto t=Clock::now();
            bool ok=false;
            try {
                ok=prefix_cache_restore(ram_hit.id,next_ids,next_logits,next_spans,next_approx,err);
            } catch(const std::bad_alloc&) {
                ok=false; err="host_alloc";
            }
            r.prefix_cache_restore_ms=elapsed(t);
            if(!ok) {
                if(snapshots)r.prompt_reuse_reason="ram_restore_failed";
                restore_failed=true;                       // same conversation, not a new prompt
                reset_sequence();
            } else {
                // import_prefix resets the engine's prompt_end slot and cumulative MTP counters (reset_sequence(false)).
                clear_prompt();
                fed=std::move(next_ids);
                logits=std::move(next_logits);
                fed_spans=ipr ? std::move(next_spans) : std::vector<ImageSpan>{};
                // Reusing a text-only state for a vision request switches prompt kernel family vs full vision prefill,
                // so mark provenance as approximate (consistent with GLMNEXT-85 Option A).
                approximate_prefix=next_approx || (cur_vision && fed_spans.empty());
                mtp_previous={};
                if(engine.position()!=int64_t(fed.size()))throw std::runtime_error("prefix cache position mismatch");
                r.reused=fed.size();
                r.prefix_cache_used=true;
                r.prefix_cache_entry_id=ram_hit.id;
                r.prefix_cache_kind=ram_hit.pinned ? 2 : 1;       // GLMNEXT-32 Phase 2
                r.prefix_cache_reused=fed.size();
                if(snapshots)r.prompt_reuse_reason="ram_cache";
            }
        } else if (fed_ok) {
            if(cur_vision && fed_spans.empty())approximate_prefix=true;
            r.reused = fed.size();
            if(snapshots)r.prompt_reuse_reason="full_prefix";
        } else if(snap_ok) {
            std::string err;const auto t=Clock::now();
            if(!prompt_snapshot_restore(err)) {
                if(!prompt_snapshot_fatal || prompt_snapshot_fatal())throw std::runtime_error(err);
                r.prompt_snapshot_error=prompt_snapshot_error ? prompt_snapshot_error() : "unavailable";
                r.prompt_reuse_reason="restore_failed"; // matched boundary, optional restore failure -> full prefill
                restore_failed=true;                       // W234 Part 3a: the same conversation, not a new prompt
                reset_sequence();
            } else {
            r.prompt_snapshot_restore_ms=elapsed(t);
            fed=prompt_ids;logits=prompt_logits;approximate_prefix=prompt_approximate;mtp_previous=prompt_mtp_previous;
            if(ipr)fed_spans=prompt_spans;
            if(cur_vision && fed_spans.empty())approximate_prefix=true;
            if(engine.position()!=int64_t(fed.size()))throw std::runtime_error("prompt snapshot position mismatch");
            r.reused=fed.size();r.prompt_snapshot_used=true;r.prompt_reuse_reason="restored";
            }
        } else {
            if(snapshots && ipr) {
                // Would the token ids alone have allowed reuse?  Then the images refused it.
                const bool fed_tokens=!fed.empty() && engine.position()==int64_t(fed.size()) && fed.size()<=req.ids.size() &&
                                      std::equal(fed.begin(),fed.end(),req.ids.begin());
                const bool snap_tokens=!prompt_ids.empty() && prompt_ids.size()<=req.ids.size() &&
                                       std::equal(prompt_ids.begin(),prompt_ids.end(),req.ids.begin());
                // image_kind: an image request on a text state or the reverse (or a poisoned state); image_mismatch:
                // the same kind but the spans inside the reused length differ (W28 F8).
                const bool kind=(fed_tokens && !fed_kind_ok) || (snap_tokens && !snap_kind_ok);
                r.prompt_reuse_reason=(fed_tokens || snap_tokens) ?
                    (!cur_spans_ok ? "image_unverified" : kind ? "image_kind" : "image_mismatch") :
                    prompt_ids.empty() || (prompt_snapshot_size && !prompt_snapshot_size()) ? "no_snapshot":"prompt_mismatch";
            } else if(snapshots)r.prompt_reuse_reason=(!req.vision_path.empty() || last_vision)?"image":
                prompt_ids.empty() || (prompt_snapshot_size && !prompt_snapshot_size()) ? "no_snapshot":"prompt_mismatch";
            reset_sequence();
        }
        if(ipr)for(const auto& s:cur_spans)if(uint64_t(s.begin)<r.reused)++r.image_reused_spans;
        // W234 Part 3a (W233 M3): new in the conversation sense, decided before R2 below may set reused to 0: nothing
        // reused (no full_prefix, no restored snapshot) and not a matched snapshot whose restore failed
        const bool new_prompt=r.reused==0 && !restore_failed;
        // Keep the old boundary across a partial chunk prefill. Invalidate only when replacing its bytes.
        const auto route=text_prompt_policy ? text_prompt_policy(req,r.reused,approximate_prefix) :
                                              TextPromptRoute{text_prompt_callback,false};
        last_vision=!req.vision_path.empty();
        if(last_vision && !prompt_step)throw std::invalid_argument("image input unavailable");
        auto forward = [&](const int32_t* tokens, int n) {
            Stats st{};
            std::string err;
            if (!engine.forward(tokens, n, logits, &st, err)) throw std::runtime_error(err);
            logits_digest().row(logits);
            fed.insert(fed.end(), tokens, tokens + n);
            add_transfer_counts(r,st,0);
            add_expert_counts(r,st);
        };
        auto start = Clock::now();
        bool fast_done=false;
        // GLMNEXT-32 Phase 2 (P0): the pin plan, once, after the reuse is known and before every fast route decision
        // (host only: no engine call, no stdout).  From here pin_B only ever drops to 0.
        PrefixPinDecision pin;
        if(prefix_pin_plan && !stop.load()) pin=prefix_pin_plan(req,cur_spans,cur_spans_ok,r.reused);
        size_t pin_B=pin.split<req.ids.size() && pin.split>r.reused ? pin.split : 0;
        if(prefix_pin_plan)r.prefix_pin_reason=pin.reason;
        size_t fast_pin_begin=0;                            // the text FastPF prefix import left the engine at pin_B
        auto pin_export=[&](bool approx) {                  // only with engine.position()==pin_B && fed==ids[0, pin_B)
            if(!prefix_pin_save)return;
            if(stop.load()) {r.prefix_pin_reason="cancelled";return;}
            const auto t=Clock::now();
            std::string err;
            try {
                const std::vector<int32_t> pre(req.ids.begin(),req.ids.begin()+std::ptrdiff_t(pin_B));
                r.prefix_pin_saved=prefix_pin_save(pre,logits,approx,pin.origin,err);
            } catch(const std::bad_alloc&) {
                r.prefix_pin_saved=false;
            }
            if(!r.prefix_pin_saved)r.prefix_pin_reason="export_failed";
            r.prefix_pin_save_ms=elapsed(t);
            r.prefix_pin_len=r.prefix_pin_saved ? pin_B : 0;
        };
        if(fast_prompt_decide && fast_prompt && req.vision_path.empty() && !stop.load() && r.reused<req.ids.size() &&
           req.ids.size()-r.reused>size_t(short_max)) {
            const int how=fast_prompt_decide(req,r.reused);
            // GLMNEXT-32 Phase 2: a fast route keeps the pin only when the DLL can read [0, B) and the suffix the current
            // path then reads stays short; otherwise no split - the ordinary call over [0, N), never the current path
            // in place of the DLL (B1-2).
            bool use_prefix=false;
            if(pin_B>0 && how!=0) {
                if(fast_prompt_prefix && pin_B>=pin_fast_min && req.ids.size()-pin_B<=pin_max_suffix) use_prefix=true;
                else {r.prefix_pin_reason=(!fast_prompt_prefix || pin_B<pin_fast_min) ? "fast_short_prefix" : "suffix_long";pin_B=0;}
            }
            auto prefix_imported=[&](const Stats& st) {     // the engine holds the DLL's state at pin_B
                fed.assign(req.ids.begin(),req.ids.begin()+std::ptrdiff_t(pin_B));
                approximate_prefix=true;                     // imported: not bit-equal; N4: no digest row for it
                add_transfer_counts(r,st,0);
                add_expert_counts(r,st);
                pin_export(true);
                fast_pin_begin=pin_B;                        // the current path reads [B, N) below
                r.prefix_pin_route=2;
            };
            if(how==2 && r.reused>0) {                      // R2: read the whole prompt again from position 0
                reset_sequence();r.reused=0;r.prompt_snapshot_used=false;drop_ram_reuse();
                if(snapshots)r.prompt_reuse_reason="fast_restart";
            }
            if((how==1 || how==2) && r.reused==0) {
                bool ordinary=true;                         // GLMNEXT-32 Phase 2: false once the prefix call was taken
                if(use_prefix) {
                    Stats st{};std::string err;
                    const int got=fast_prompt_prefix(req,pin_B,logits,st,err,stop,progress);
                    if(got==5) {pin_B=0;r.prefix_pin_reason="fast_unplanned";}   // nothing changed: the ordinary call
                    else {
                        ordinary=false;
                        if(got==0) prefix_imported(st);
                        else if(got==2) {r.kv_len=engine.position();r.snap_prompt_x();reset_sequence();r.finish="cancel";r.prompt_ms=elapsed(start);return r;}
                        else reset_sequence();              // the failed-prefill cleanup, then the current path (split)
                    }
                }
                if(ordinary) {
                Stats st{};std::string err;
                const int got=fast_prompt(req,logits,st,err,stop,progress);
                if(got==0) {
                    fed=req.ids;approximate_prefix=true;   // imported: not bit-equal to the current path's state
                    logits_digest().row(logits);
                    add_transfer_counts(r,st,0);
                    add_expert_counts(r,st);
                    fast_done=true;
                } else if(got==2) {r.kv_len=engine.position();r.snap_prompt_x();reset_sequence();r.finish="cancel";r.prompt_ms=elapsed(start);return r;}
                else reset_sequence();                      // the failed-prefill cleanup, then the current path below
                }
            } else if(how==3) {                             // GLMNEXT-83 N5 (W206): restart keeping the prefix until taken
                const bool restart=r.reused>0;
                bool ordinary=true;                         // GLMNEXT-32 Phase 2: false once the prefix call was taken
                if(use_prefix) {
                    Stats st{};std::string err;
                    std::vector<float> fast_logits;         // the old row stays in `logits` until the import succeeded
                    const int got=fast_prompt_prefix(req,pin_B,fast_logits,st,err,stop,progress);
                    // R2-N1: 5 changed nothing - the reuse is kept and the ordinary call below decides the drop
                    if(got==5) {pin_B=0;r.prefix_pin_reason="fast_unplanned";}
                    else {
                        ordinary=false;
                        if(restart && got!=4) {             // the engine replaced (0) or reset (1, 2) the sequence
                            r.reused=0;r.prompt_snapshot_used=false;drop_ram_reuse();
                            if(snapshots)r.prompt_reuse_reason="fast_restart";
                        }
                        if(got==0) {
                            fed.clear();last_vision=false;mtp_previous={};fed_spans.clear();clear_prompt();
                            logits.swap(fast_logits);
                            prefix_imported(st);
                        } else if(got==2) {r.kv_len=engine.position();r.snap_prompt_x();reset_sequence();r.finish="cancel";r.prompt_ms=elapsed(start);return r;}
                        else if(got==4 && restart) {}       // refused, nothing changed: the split from the reused prefix
                        else {reset_sequence();r.reused=0;} // the failed-prefill cleanup, then the current path (split)
                    }
                }
                if(ordinary) {
                Stats st{};std::string err;
                std::vector<float> fast_logits;             // the old row stays in `logits` until the import succeeded
                const int got=fast_prompt(req,fast_logits,st,err,stop,progress);
                if(restart && got!=4) {                     // the engine replaced (0) or reset (1, 2) the sequence
                    r.reused=0;r.prompt_snapshot_used=false;drop_ram_reuse();
                    if(snapshots)r.prompt_reuse_reason="fast_restart";
                }
                if(got==0) {
                    // import_prefix reset the engine and cleared its prompt-end slot (engine.cu 6857-6866): the host
                    // side forgets the old state the same way, without a second engine reset
                    fed.clear();last_vision=false;mtp_previous={};fed_spans.clear();clear_prompt();
                    logits.swap(fast_logits);
                    fed=req.ids;approximate_prefix=true;   // imported: not bit-equal to the current path's state
                    logits_digest().row(logits);
                    add_transfer_counts(r,st,0);
                    add_expert_counts(r,st);
                    fast_done=true;
                } else if(got==2) {r.kv_len=engine.position();r.snap_prompt_x();reset_sequence();r.finish="cancel";r.prompt_ms=elapsed(start);return r;}
                else if(got==4 && restart) {}               // refused, nothing changed: go on from the reused prefix
                else {reset_sequence();r.reused=0;}         // the failed-prefill cleanup, then the current path below
                }
            }
        }
        // GLMNEXT-85 Option B1 (opt-in): the whole image prompt through the DLL (rows injected inside it).  A refusal (4)
        // changed nothing: Option A below may still take the text prefix.  A failure after the lend: the current path.
        bool full_failed=false;
        if(fast_vision_full_decide && fast_vision_full_prompt && cur_vision && (!ipr || cur_spans_ok) && !stop.load() &&
           r.reused<req.ids.size() && req.ids.size()-r.reused>size_t(short_max)) {
            const int how=fast_vision_full_decide(req,r.reused);
            if(how!=0) {
                const bool restart=r.reused>0;
                Stats st{};std::string err;
                std::vector<float> fast_logits;             // the old row stays in `logits` until the import succeeded
                const int got=fast_vision_full_prompt(req,fast_logits,st,err,stop,progress);
                if(restart && got!=4) {                     // the engine replaced (0) or reset (1, 2) the sequence
                    r.reused=0;r.image_reused_spans=0;r.prompt_snapshot_used=false;drop_ram_reuse();
                    if(snapshots)r.prompt_reuse_reason="fast_restart";
                }
                if(got==0) {
                    // import_prefix reset the engine and cleared its prompt-end slot: the host side forgets the old state
                    // the same way; the engine now holds this image prompt (vision_sequence)
                    fed.clear();mtp_previous={};fed_spans.clear();clear_prompt();
                    logits.swap(fast_logits);
                    fed=req.ids;last_vision=true;approximate_prefix=true;   // imported: not bit-equal to the current path
                    logits_digest().row(logits);
                    add_transfer_counts(r,st,0);
                    add_expert_counts(r,st);
                    fast_done=true;
                    if(pin_B>0) {r.prefix_pin_reason="vision_full_route";pin_B=0;}   // GLMNEXT-32: an image state, no pin
                } else if(got==2) {r.kv_len=engine.position();r.snap_prompt_x();reset_sequence();r.finish="cancel";r.prompt_ms=elapsed(start);return r;}
                else if(got==4) {}                          // refused, nothing changed: Option A / the current path below
                else {reset_sequence();last_vision=true;r.reused=0;r.image_reused_spans=0;full_failed=true;}   // the failed-prefill cleanup
            }
        }
        // Where the prompt step / the forward passes below start: the reused prefix (always, without GLMNEXT-85), or the
        // first image position once the vision prefix was imported.
        size_t prompt_begin=fast_pin_begin ? fast_pin_begin : r.reused;   // GLMNEXT-32: B after the text prefix import
        // GLMNEXT-85 Option A (opt-in): the text before the first image through the DLL, the rest on the prompt step.
        // With image_prefix_reuse a vision request reuses only a vision state whose spans all lie inside the reused
        // length, so r.reused is 0 or past the first span's end: in practice this runs from 0 (restart is kept for
        // symmetry with the text path).  reset_sequence() clears last_vision; this request is still an image request.
        if(fast_vision_decide && fast_vision_prompt && !fast_done && !full_failed && ipr && cur_vision && cur_spans_ok && !cur_spans.empty() &&
           !stop.load() && cur_spans.front().begin>0 && uint64_t(cur_spans.front().begin)>uint64_t(r.reused) &&
           uint64_t(cur_spans.front().begin)<uint64_t(req.ids.size())) {
            const size_t split=size_t(cur_spans.front().begin);
            // GLMNEXT-32 Phase 2 (B1-3): Option A over [0, B) instead when the pin lies before the first image and the
            // text [B, split) the prompt step then reads stays short - one decide, one DLL call (split_eff = B)
            const bool pin_split=pin_B>0 && pin_B<split && fast_vision_pin_decide && fast_vision_pin_prompt &&
                                 pin_B>=pin_fast_min && split-pin_B<=pin_max_suffix;
            const size_t split_eff=pin_split ? pin_B : split;
            const int how=pin_split ? fast_vision_pin_decide(req,r.reused,split_eff) : fast_vision_decide(req,r.reused,split);
            auto vision_prompt=[&](std::vector<float>& lg,Stats& st,std::string& err) {
                return pin_split ? fast_vision_pin_prompt(req,split_eff,lg,st,err,stop,progress)
                                 : fast_vision_prompt(req,split,lg,st,err,stop,progress);
            };
            auto imported=[&](const Stats& st) {             // engine: position split_eff, a text (DLL) state
                fed.assign(req.ids.begin(),req.ids.begin()+std::ptrdiff_t(split_eff));
                approximate_prefix=true;                     // imported: not bit-equal to the current path's state
                add_transfer_counts(r,st,0);
                add_expert_counts(r,st);
                prompt_begin=split_eff;
                if(pin_B>0) {                                // GLMNEXT-32 Phase 2: the text state at B can be pinned
                    if(pin_B==split_eff) {pin_export(true);r.prefix_pin_route=3;}
                    else {r.prefix_pin_reason="vision_prefix_route";pin_B=0;}   // B < split read past by the DLL
                }
            };
            if(how==2 && r.reused>0) {                      // R2: read the whole prompt again from position 0
                reset_sequence();last_vision=true;r.reused=0;prompt_begin=0;r.prompt_snapshot_used=false;drop_ram_reuse();
                if(snapshots)r.prompt_reuse_reason="fast_restart";
            }
            if((how==1 || how==2) && r.reused==0) {
                Stats st{};std::string err;
                const int got=vision_prompt(logits,st,err);
                if(got==0) imported(st);
                else if(got==2) {r.kv_len=engine.position();r.snap_prompt_x();reset_sequence();r.finish="cancel";r.prompt_ms=elapsed(start);return r;}
                else {reset_sequence();last_vision=true;}  // the failed-prefill cleanup, then the whole prompt below
            } else if(how==3) {                             // N5: restart keeping the prefix until the engine took it
                const bool restart=r.reused>0;
                Stats st{};std::string err;
                std::vector<float> fast_logits;
                const int got=vision_prompt(fast_logits,st,err);
                if(restart && got!=4) {
                    r.reused=0;prompt_begin=0;r.prompt_snapshot_used=false;drop_ram_reuse();
                    if(snapshots)r.prompt_reuse_reason="fast_restart";
                }
                if(got==0) {
                    fed.clear();mtp_previous={};fed_spans.clear();clear_prompt();
                    logits.swap(fast_logits);
                    imported(st);
                } else if(got==2) {r.kv_len=engine.position();r.snap_prompt_x();reset_sequence();r.finish="cancel";r.prompt_ms=elapsed(start);return r;}
                else if(got==4 && restart) {}               // refused, nothing changed: go on from the reused prefix
                else {reset_sequence();last_vision=true;r.reused=0;prompt_begin=0;}
            }
        }
        // A short prompt suffix (a follow-up after a reused prefix, or a short first message) in passes of up to
        // short_pass tokens: those take the decode path (V100, cached experts, graphs) instead of the prompt path,
        // which copies every selected expert to the 5090 (a 9-token suffix took 0.69 s - Codex S).  The prompt callback
        // (layer-major) is for long prompts: a suffix of <= short_max tokens stays on the decode passes (GLM53FLASH-82).
        // GLMNEXT-32 Phase 2 (B3-1): the split on the current path - [prompt_begin, B) (an image request's text before its
        // first image goes through the text prompt step), the export, then [B, N); each phase picks its chunk and path
        // from its own length.  pin_B == 0 (every request without auto-pin), an export already tried, or a fast import:
        // the lines below this branch run unchanged.
        const bool pin_split_path=pin_B>prompt_begin && !fast_done && !stop.load();
        if(pin_split_path) {
            auto segment=[&](size_t from,size_t to,bool last)->bool {   // false: cancelled inside the prompt step
                const size_t seg=to-from;
                const size_t seg_chunk=seg<=size_t(short_max) ? size_t(std::max(1,std::min(short_pass,batch))) : size_t(batch);
                const bool seg_path=last_vision || (route.use_callback && seg>size_t(short_max));
                if(prompt_step && seg_path && from<to && !stop.load()) {
                    Request sub;
                    const Request* q=&req;
                    if(to<req.ids.size()) {                 // Phase A: the text [0, B) only
                        sub.max_new=req.max_new;sub.sampling=req.sampling;
                        sub.ids.assign(req.ids.begin(),req.ids.begin()+std::ptrdiff_t(to));
                        q=&sub;
                    }
                    Stats st{};std::string err;
                    auto report=[&](size_t n,size_t){progress(from+n,req.ids.size());};   // always of N
                    if(!prompt_step(*q,from,logits,st,err,stop,report)) {
                        if(stop.load())return false;
                        throw std::runtime_error(err);
                    }
                    fed.insert(fed.end(),req.ids.begin()+std::ptrdiff_t(from),req.ids.begin()+std::ptrdiff_t(to));
                    approximate_prefix=approximate_prefix || route.approximate;
                    if(last)logits_digest().row(logits);     // N4: the Phase A row is not a digest row
                    add_transfer_counts(r,st,0);
                    add_expert_counts(r,st);
                } else for(size_t read=from; read<to && !stop.load();) {   // forward: a row per chunk, as before
                    const int n=int(std::min(seg_chunk,to-read));
                    forward(req.ids.data()+read,n);
                    read+=size_t(n);
                    progress(read,req.ids.size());
                }
                return true;
            };
            if(!segment(prompt_begin,pin_B,false)) {r.kv_len=engine.position();r.snap_prompt_x();reset_sequence();r.finish="cancel";r.prompt_ms=elapsed(start);return r;}
            if(!stop.load()) {r.prefix_pin_route=1;pin_export(approximate_prefix);}
            else {r.prefix_pin_reason="cancelled";}         // a cancel inside Phase A: no pin
            if(!segment(pin_B,req.ids.size(),true)) {r.kv_len=engine.position();r.snap_prompt_x();reset_sequence();r.finish="cancel";r.prompt_ms=elapsed(start);return r;}
        }
        const size_t todo = req.ids.size() - std::min(req.ids.size(), prompt_begin);
        const size_t chunk = todo <= size_t(short_max) ? size_t(std::max(1, std::min(short_pass, batch))) : size_t(batch);
        const bool prompt_path = last_vision || (route.use_callback && todo > size_t(short_max));
        if(fast_done || pin_split_path) {
        } else if(prompt_step && prompt_path && prompt_begin<req.ids.size() && !stop.load()) {
            Stats st{};std::string err;
            auto report=[&](size_t n,size_t){progress(prompt_begin+n,req.ids.size());};
            if(!prompt_step(req,prompt_begin,logits,st,err,stop,report)) {
                if(stop.load()){r.kv_len=engine.position();r.snap_prompt_x();reset_sequence();r.finish="cancel";r.prompt_ms=elapsed(start);return r;}
                throw std::runtime_error(err);
            }
            fed.insert(fed.end(),req.ids.begin()+std::ptrdiff_t(prompt_begin),req.ids.end());
            approximate_prefix=approximate_prefix || route.approximate;
            logits_digest().row(logits);
            add_transfer_counts(r,st,0);
            add_expert_counts(r,st);
        } else for (size_t read = prompt_begin; read < req.ids.size() && !stop.load();) {
            const int n = int(std::min(chunk, req.ids.size() - read));
            forward(req.ids.data() + read, n);
            read += size_t(n);
            progress(read, req.ids.size());
        }
        // The resident state now holds exactly this request's images.  An image request whose rows could not be read
        // or hashed leaves an unverifiable state: a span that matches nothing, so no later request can reuse it.
        if(ipr)fed_spans=cur_spans_ok ? cur_spans : std::vector<ImageSpan>{ImageSpan{-1,0,{}}};
        // W234 Part 3a: once, after the whole new prompt was read (a cancel or a failure never gets here with it)
        if(new_prompt && !stop.load() && fed.size()==req.ids.size() && engine.position()==int64_t(req.ids.size()))
            r.aged_heat_reset=call_reset_heat_new_prompt(engine,0);
        if(snapshots && (ipr ? cur_spans_ok : !last_vision) && !stop.load() && fed==req.ids && engine.position()==int64_t(req.ids.size())) {
            std::string err;const auto t=Clock::now();
            try {
                // Allocate host metadata before invalidating the sole engine slot. Failure is optional too.
                auto next_ids=req.ids;auto next_logits=logits;
                const bool saved=prompt_snapshot_save(err);
                if(!saved) {
                    if(prompt_snapshot_fatal && prompt_snapshot_fatal())throw std::runtime_error(err);
                    clear_prompt();
                    r.prompt_snapshot_error=prompt_snapshot_error ? prompt_snapshot_error() : "save";
                } else {
                    prompt_ids.swap(next_ids);prompt_logits.swap(next_logits);
                    if(ipr)prompt_spans=cur_spans;
                    prompt_approximate=approximate_prefix;prompt_mtp_previous=mtp_previous;
                    r.prompt_snapshot_saved=true;
                    r.prompt_snapshot_bytes=prompt_snapshot_size?prompt_snapshot_size():0;
                }
            } catch(const std::bad_alloc&) {
                clear_prompt();r.prompt_snapshot_error="host_alloc";
            }
            r.prompt_snapshot_save_ms=elapsed(t);
        }
        // GLMNEXT-32 Phase 1: turn-boundary checkpoint save into host-RAM prefix cache (text sequences where
        // export_prefix is supported; non-fatal on failure / bad_alloc so generation continues unaffected).
        if(prefix_cache_save && !last_vision && !stop.load() && fed==req.ids && engine.position()==int64_t(req.ids.size())) {
            std::string save_err;
            const auto t=Clock::now();
            try {
                r.prefix_cache_saved=prefix_cache_save(req.ids,logits,{},approximate_prefix,save_err);
            } catch(const std::bad_alloc&) {
                r.prefix_cache_saved=false;
            }
            r.prefix_cache_save_ms=elapsed(t);
        }
        // GLMNEXT-32 Phase 2 (B3-2): B == N - the entry just saved (or already present) becomes a pin
        if(pin.promote_end && prefix_pin_promote && !last_vision && !stop.load() && fed==req.ids &&
           engine.position()==int64_t(req.ids.size()))
            r.prefix_pin_promoted=prefix_pin_promote(req.ids,pin.origin);
        r.prompt_ms = elapsed(start) + r.prompt_snapshot_restore_ms + r.prefix_cache_restore_ms;
        r.prompt_h2d_bytes=r.h2d_bytes;r.prompt_d2h_bytes=r.d2h_bytes;r.prompt_v100_bytes=r.v100_bytes;
        r.snap_prompt_x();                                                                               // W229
        const uint64_t nextn_miss0=read_mtp_cache_misses(engine,0);                                      // W229
        auto note_decode_end=[&]{r.kv_len=engine.position();r.nextn_miss=read_mtp_cache_misses(engine,0)-nextn_miss0;};
        start = Clock::now();
        auto sampling = req.sampling;
        if (!sampling.seed) sampling.seed = uint64_t(Clock::now().time_since_epoch().count());
        auto history = req.ids;
        // greedy without penalties: drafts verified by the trunk give exactly the argmax tokens, 1-2 per pass
        const bool greedy = sampling.temperature <= 0 && sampling.penalty_repeat == 1 && sampling.penalty_freq == 0 &&
                            sampling.penalty_present == 0;
        // the answer may not run past the context: prompt + answer <= context (an all-accepted MTP round emits up to
        // three tokens at once - Codex T-2)
        const int limit = int(std::min<int64_t>(req.max_new, std::max<int64_t>(0, context - int64_t(req.ids.size()))));
        const bool speculative_sampling=bool(sampling_mtp) && sampling_mtp_eligible(sampling);
        if (((mtp && greedy) || speculative_sampling) && (!last_vision || image_mtp) && r.generated < limit && !stop.load() && engine.position() < context) {
            int32_t token = sample(logits, history, sampling, 0);
            emit(token);
            ++r.generated;
            history.push_back(token);
            bool done = std::find(eog.begin(), eog.end(), token) != eog.end();
            if (done) r.finish = "stop";
            std::vector<int32_t> em;
            uint64_t rng_counter=1; // first token used counter 0; speculative draws have their own monotonic stream
            while (!done && r.generated < limit) {
                if (stop.load()) { r.finish = "cancel"; break; }
                if (engine.position() + 1 >= context) break;
                Stats st{};
                std::string err;
                const bool ok=speculative_sampling ? sampling_mtp(token,em,logits,st,err,limit-r.generated,sampling,rng_counter)
                                                   : mtp(token,em,logits,st,err,limit-r.generated);
                if (!ok) throw std::runtime_error(err);
                if (speculative_sampling && (em.empty() || em.size()>size_t(limit-r.generated)))
                    throw std::runtime_error("invalid MTP emission budget");
                ++r.decode_passes;
                if (em.size() <= 1) ++r.mtp_acc_t1; else if (em.size() == 2) ++r.mtp_acc_t2; else ++r.mtp_acc_t3;   // W229
                logits_digest().row(logits);   // the row this round's last emitted token was chosen from
                observe_mtp_counts(r,mtp_previous,st,0);
                if (speculative_sampling && r.mtp_offered) r.mtp_sampling_used=true;
                fed.push_back(token);
                for (size_t i=0; i+1<em.size(); ++i) fed.push_back(em[i]);
                add_transfer_counts(r,st,0);
                add_expert_counts(r,st);
                for (int32_t t : em) {
                    emit(t);
                    ++r.generated;
                    history.push_back(t);
                    if (std::find(eog.begin(), eog.end(), t) != eog.end()) { r.finish = "stop"; done = true; break; }
                    if (r.generated >= limit) { done = true; break; }
                }
                token = em.back();
            }
            if (mtp_last_logits) mtp_last_logits(logits);
            r.decode_ms = elapsed(start);
            note_decode_end();
            return r;
        }
        while (r.generated < req.max_new) {
            if (stop.load()) { r.finish = "cancel"; break; }
            // A sampled token occupies the next context position even though it is not fed yet.
            if (engine.position() >= context) break;
            const int32_t token = sample(logits, history, sampling, uint64_t(r.generated));
            emit(token);
            ++r.generated;
            history.push_back(token);
            if (std::find(eog.begin(), eog.end(), token) != eog.end()) { r.finish = "stop"; break; }
            if (stop.load()) { r.finish = "cancel"; break; }
            if (r.generated == req.max_new || engine.position() + 1 >= context) break;
            forward(&token, 1);
            ++r.decode_passes;
        }
        r.decode_ms = elapsed(start);
        note_decode_end();
        return r;
        } catch (...) {
            // A failed callback/sampler/observer cannot leave unseen cumulative work for the next request.
            try { reset_sequence(); } catch (...) {} // preserve the original error; host cache/watermark already cleared
            throw;
        }
    }
};
} // namespace strata::glm::serve
