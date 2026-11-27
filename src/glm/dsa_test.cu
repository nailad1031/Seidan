// src/glm/dsa_test.cu - parity of the DSA kernels (include/strata/glm/dsa.hpp) against the CPU oracle.
//
//   strata-glm-dsa-test <run1 dump dir> <run2_nofa dump dir> <test weights dir>
//
// run1 (flash attention on, all steps): for every MLA layer, the prompt then 4 single tokens are appended to the
// cache; checked: indexer key (LayerNorm) and gate, the new pooled keys, weights, indexer q, scores, the selection
// order of the pools, and the attention output after v_b (loose: the oracle's flash attention accumulates in F16).
// run2_nofa (flash attention off, 2 steps): the attention output after v_b against the non-FA oracle (tight).
// Formula parity: q8_0_head_gemv for attn_k_b against a CPU loop on random input.
#include "strata/glm/dsa.hpp"
#include "test_util.hpp"

#include <random>

using namespace strata::glm;
using namespace strata::glm::test;

namespace {

struct Layer {
    uint16_t *Wk, *Wg, *Wq;
    float *kn_w, *kn_b, *ape, *Wp;
    uint8_t *Kb, *Vb;
    std::vector<uint8_t> Kb_host;
};

Layer load(const std::string& wd, int il) {
    const std::string b = "blk." + std::to_string(il) + ".";
    Layer l;
    l.Wk = up(weight<uint16_t>(wd, b + "indexer.attn_k.weight"));
    l.Wg = up(weight<uint16_t>(wd, b + "indexer_compressor_gate.weight"));
    l.Wq = up(weight<uint16_t>(wd, b + "indexer.attn_q_b.weight"));
    l.kn_w = up(weight<float>(wd, b + "indexer.k_norm.weight"));
    l.kn_b = up(weight<float>(wd, b + "indexer.k_norm.bias"));
    l.ape = up(weight<float>(wd, b + "indexer_compressor_ape.weight"));
    l.Wp = up(weight<float>(wd, b + "indexer.proj.weight"));
    l.Kb_host = weight<uint8_t>(wd, b + "attn_k_b.weight");
    l.Kb = up(l.Kb_host);
    l.Vb = up(weight<uint8_t>(wd, b + "attn_v_b.weight"));
    return l;
}

DsaCache make_cache(int64_t cap, int64_t raw_cap = 0) {
    DsaCache c;
    c.cap = cap;
    c.raw_cap = raw_cap ? raw_cap : cap;
    c.latent = alloc<uint16_t>(cap * kLatent);
    c.key = alloc<uint16_t>(c.raw_cap * kIdxDim);
    c.gate = alloc<uint16_t>(c.raw_cap * kIdxDim);
    c.pooled = alloc<uint16_t>(cap / kPool * kIdxDim);
    return c;
}
void free_cache(DsaCache c) { cudaFree(c.latent); cudaFree(c.key); cudaFree(c.gate); cudaFree(c.pooled); }

float h2f_host(uint16_t h) {   // IEEE half -> float on the host
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else { float f = (float) m / 1024.0f / 16384.0f; std::memcpy(&u, &f, 4); u |= s; }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s <run1> <run2_nofa> <test weights>\n", argv[0]); return 2; }
    print_device();
    Dump d1(argv[1]), d2(argv[2]);
    const std::string wd = argv[3];
    Worst worst;
    const int64_t cap = 64, max_pools = cap / kPool;
    const float scale = 1.0f / 16.0f;
    int order_ok = 0, order_total = 0;

    float *x = alloc<float>(64 * 4096), *ik = alloc<float>(64 * kIdxDim), *ikn = alloc<float>(64 * kIdxDim);
    float *ig = alloc<float>(64 * kIdxDim), *lat = alloc<float>(64 * kLatent), *w = alloc<float>(64 * kIdxHeads);
    float *qr = alloc<float>(1536), *iq = alloc<float>(kIdxHeads * kIdxDim), *sc = alloc<float>(max_pools);
    float *qa = alloc<float>(kMlaHeads * kLatent), *ol = alloc<float>(kMlaHeads * kLatent);
    float *kqv = alloc<float>(kMlaHeads * kMlaHead), *work = alloc<float>(dsa_attention_work_floats(1));
    int32_t *sel = alloc<int32_t>(kSelCap), *nsel = alloc<int32_t>(1);

    for (int il = 0; il < 45; ++il) {
        if (!d1.has(0, L("kv_cmpr", il))) continue;
        Layer l = load(wd, il);
        // ---- run1: the whole indexer and the (flash-attention) output ----
        DsaCache c = make_cache(cap);
        int64_t pos = 0;
        for (int s = 0; s <= 4; ++s) {
            auto X = d1.get<float>(s, L("attn_norm", il));
            const int T = (int) (X.size() / 4096);
            put(x, X);
            gemv_bf16(l.Wk, x, ik, kIdxDim, 4096, T, nullptr);
            layer_norm(ik, l.kn_w, l.kn_b, ikn, T, kIdxDim, 9.999999974752427e-7f, nullptr);
            worst.note("indexer_k", rel(down(ikn, (size_t) T * kIdxDim), d1.get<float>(s, L("indexer_k", il))));
            gemv_bf16(l.Wg, x, ig, kIdxDim, 4096, T, nullptr);
            worst.note("indexer_gate", rel(down(ig, (size_t) T * kIdxDim), d1.get<float>(s, L("indexer_gate", il))));
            put(lat, d1.get<float>(s, L("kv_cmpr", il)));
            dsa_append(c, ikn, ig, lat, l.ape, pos, T, nullptr);
            // The oracle also pools the incomplete tail pool every step (and masks it out of the scores); only the
            // steps that complete pools are comparable.
            const int64_t completed = (pos + T) / kPool - pos / kPool;
            if (completed > 0 && d1.has(s, L("indexer_pool_k_new", il))) {
                auto want = d1.get<float>(s, L("indexer_pool_k_new", il));
                const int64_t n_new = completed;
                want.resize((size_t) n_new * kIdxDim);
                const int64_t first = (pos + T) / kPool - n_new;      // the pools this step completed
                auto got16 = down(c.pooled + first * kIdxDim, (size_t) n_new * kIdxDim);
                std::vector<float> got(got16.size());
                for (size_t i = 0; i < got.size(); ++i) got[i] = h2f_host(got16[i]);
                worst.note("indexer_pool_k_new", rel(got, want));
            }
            pos += T;
            if (s == 0) continue;
            gemv_f32(l.Wp, x, w, kIdxHeads, 4096, 1, 1.0f / 64.0f, nullptr);
            worst.note("indexer_weights", rel(down(w, kIdxHeads), d1.get<float>(s, L("indexer_weights", il))));
            put(qr, d1.get<float>(s, L("q_resid", il)));
            gemv_bf16(l.Wq, qr, iq, kIdxHeads * kIdxDim, 1536, 1, nullptr);
            worst.note("indexer_q", rel(down(iq, kIdxHeads * kIdxDim), d1.get<float>(s, L("indexer_q", il))));
            const int64_t qpos = pos - 1, n_complete = (qpos + 1) / kPool;
            dsa_scores(c, iq, w, qpos, 1, max_pools, sc, nullptr);
            auto got_sc = down(sc, (size_t) n_complete);
            auto want_sc = d1.get<float>(s, L("indexer_score", il));
            want_sc.resize((size_t) n_complete);
            worst.note("indexer_score", rel(got_sc, want_sc));
            dsa_select(sc, qpos, 1, max_pools, sel, nsel, nullptr);
            auto got_sel = down(sel, kSelCap);
            auto want_top = d1.get<int32_t>(s, L("indexer_top_k", il));
            bool same = true;
            for (int64_t i = 0; i < n_complete; ++i) same = same && got_sel[(size_t) i * kPool] == want_top[(size_t) i] * kPool;
            ++order_total; order_ok += same;
            put(qa, d1.get<float>(s, L("q_absorbed", il)));
            dsa_attention(c, qa, sel, nsel, ol, 1, scale, work, nullptr);
            q8_0_round(ol, ol, (int64_t) kMlaHeads * kLatent, nullptr);   // the Q8_0 weight sees a Q8_0 input
            q8_0_head_gemv(l.Vb, ol, kqv, kMlaHeads, kMlaHead, kLatent, 1, nullptr);
            worst.note("kqv_out(vs FA oracle)", rel(down(kqv, kMlaHeads * kMlaHead), d1.get<float>(s, L("kqv_out", il))));
        }
        free_cache(c);

        // ---- run2_nofa: attention output against the non-flash-attention oracle ----
        c = make_cache(cap);
        pos = 0;
        for (int s = 0; s <= 2; ++s) {
            auto K = d2.get<float>(s, L("kv_cmpr", il));
            const int T = (int) (K.size() / kLatent);
            put(lat, K);
            dsa_append(c, ikn, ig, lat, l.ape, pos, T, nullptr);    // key/gate content is irrelevant here
            pos += T;
            if (s == 0) continue;
            // every cell visible (short context): select all pools + the tail with a flat score
            std::vector<float> flat((size_t) max_pools, 0.0f);
            put(sc, flat);
            dsa_select(sc, pos - 1, 1, max_pools, sel, nsel, nullptr);
            put(qa, d2.get<float>(s, L("q_absorbed", il)));
            dsa_attention(c, qa, sel, nsel, ol, 1, scale, work, nullptr);
            q8_0_round(ol, ol, (int64_t) kMlaHeads * kLatent, nullptr);   // the Q8_0 weight sees a Q8_0 input
            q8_0_head_gemv(l.Vb, ol, kqv, kMlaHeads, kMlaHead, kLatent, 1, nullptr);
            worst.note("kqv_out(vs no-FA oracle)", rel(down(kqv, kMlaHeads * kMlaHead), d2.get<float>(s, L("kqv_out", il))));
            const int n = down(nsel, 1)[0];
            if (n != (int) pos) worst.note("n_sel != n_kv", 1.0);
        }
        free_cache(c);

        // ---- q8_0_head_gemv (attn_k_b: 512 rows x 256 cols per head) against a CPU loop ----
        if (il == 3) {
            std::mt19937 rng(7);
            std::normal_distribution<float> N(0.0f, 1.0f);
            std::vector<float> q((size_t) kMlaHeads * kMlaHead);
            for (auto& v : q) v = N(rng);
            std::vector<float> want((size_t) kMlaHeads * kLatent);
            const size_t rb = kMlaHead / 32 * 34;
            for (int h = 0; h < kMlaHeads; ++h)
                for (int r = 0; r < kLatent; ++r) {
                    const uint8_t* row = l.Kb_host.data() + ((size_t) h * kLatent + r) * rb;
                    double acc = 0;
                    for (int cc = 0; cc < kMlaHead; ++cc) {
                        const uint8_t* blk = row + (cc / 32) * 34;
                        acc += (double) h2f_host((uint16_t) (blk[0] | (blk[1] << 8))) * (int8_t) blk[2 + cc % 32] * q[(size_t) h * kMlaHead + cc];
                    }
                    want[(size_t) h * kLatent + r] = (float) acc;
                }
            float* dq = up(q);
            q8_0_head_gemv(l.Kb, dq, qa, kMlaHeads, kLatent, kMlaHead, 1, nullptr);
            worst.note("q8_0_head_gemv", rel(down(qa, want.size()), want));
            cudaFree(dq);
        }
        for (void* p : {(void*) l.Wk, (void*) l.Wg, (void*) l.Wq, (void*) l.kn_w, (void*) l.kn_b, (void*) l.ape,
                        (void*) l.Wp, (void*) l.Kb, (void*) l.Vb}) cudaFree(p);
    }
    GLM_CK(cudaDeviceSynchronize());
    std::printf("indexer: pool order identical in %d/%d (layer, step) pairs\n", order_ok, order_total);
    const bool ok = worst.report({{"indexer_k", 1e-5}, {"indexer_gate", 1e-5}, {"indexer_pool_k_new", 1e-3},
                                  {"indexer_weights", 1e-5}, {"indexer_q", 1e-5}, {"indexer_score", 1e-3},
                                  {"kqv_out(vs FA oracle)", 2e-2}, {"kqv_out(vs no-FA oracle)", 5e-3},
                                  {"q8_0_head_gemv", 1e-5}, {"n_sel != n_kv", 0.0}}) &&
                    order_ok == order_total;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
