#pragma once
// GLMNEXT-87 (STRATA_GLM_COLD_OVERLAP=1 only): the V100 tier's background upload, host only and templated on the copy
// operations so the host test can drive it with a mock DMA engine (src/glm/coldstart_test.cpp).
//
// Ops (one stream, in order):
//   uint8_t* staging(int k)                         pinned staging blob k (k < stages)
//   void host_copy(uint8_t* dst, const uint8_t* src, size_t n)
//   void h2d(size_t dst_off, const uint8_t* src, size_t n)   async on the stream (src pinned)
//   void record(int k) / void wait(int k)          event k after the last h2d / the host waits for it
//   void sync()                                     the host waits for the stream
//
// stages == 1: host copy, DMA, sync per blob (V100Tier::open's order).  stages == 2: blob k's host copy into staging
// k % 2 waits only for the DMA that last read that staging blob (event k % 2), so it overlaps blob k-1's DMA.  A
// `direct` blob (its arena slab is page-locked) is DMA'd from the arena without a staging copy.
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::glm::v100stage {

struct Blob {
    const uint8_t* src = nullptr;
    size_t bytes = 0;
    size_t dst_off = 0;
    bool direct = false;
};

/// The selection's indices grouped by layer, ascending (stable: rank order inside a layer).  The loader waits for
/// each layer of the arena once, in the order the arena's readers complete them.
inline std::vector<size_t> layer_order(const std::vector<std::pair<int, int>>& sel) {
    std::vector<size_t> idx(sel.size());
    int max_layer = -1;
    for (const auto& p : sel) max_layer = p.first > max_layer ? p.first : max_layer;
    std::vector<size_t> count((size_t) (max_layer + 2), 0);
    for (const auto& p : sel) ++count[(size_t) p.first + 1];
    for (size_t i = 1; i < count.size(); ++i) count[i] += count[i - 1];
    for (size_t i = 0; i < sel.size(); ++i) idx[count[(size_t) sel[i].first]++] = i;
    return idx;
}

struct StageCounts { size_t staged = 0, direct = 0, waits = 0, syncs = 0; };

template <class Ops> class StagePipeline {
public:
    StagePipeline(Ops& ops, int stages) : ops_(ops), stages_(stages == 2 ? 2 : 1) {}
    void push(const Blob& b) {
        if (b.direct) { ops_.h2d(b.dst_off, b.src, b.bytes); ++n_.direct; return; }
        ++n_.staged;
        if (stages_ == 1) {
            uint8_t* s = ops_.staging(0);
            ops_.host_copy(s, b.src, b.bytes);
            ops_.h2d(b.dst_off, s, b.bytes);
            ops_.sync();                                  // the single staging blob is reused by the next push
            ++n_.syncs;
            return;
        }
        const int k = next_;
        next_ ^= 1;
        if (used_[k]) { ops_.wait(k); ++n_.waits; }       // the DMA that last read staging k has finished
        uint8_t* s = ops_.staging(k);
        ops_.host_copy(s, b.src, b.bytes);
        ops_.h2d(b.dst_off, s, b.bytes);
        ops_.record(k);
        used_[k] = true;
    }
    void finish() { ops_.sync(); ++n_.syncs; }
    StageCounts counts() const { return n_; }
    int stages() const { return stages_; }

private:
    Ops& ops_;
    int stages_;
    int next_ = 0;
    bool used_[2] = {false, false};
    StageCounts n_;
};

}  // namespace strata::glm::v100stage
