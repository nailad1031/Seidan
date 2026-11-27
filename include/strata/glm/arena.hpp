// include/strata/glm/arena.hpp - every routed expert of the trunk in host RAM, as the blobs the kernels read.
//
// One blob per (layer, expert): [gate rows | up rows | down rows], the GGUF slices concatenated - the layout of the
// GPU slots (native_expert_grouped) and of the CPU expert path.  Blob size is per layer (the UD file mixes IQ2_S /
// IQ3_S gate/up with IQ3_S / IQ4_XS down).  The layers' regions are allocated separately (no single 102 GiB
// allocation) and page-locked with cudaHostRegister so the copy engine can DMA an expert.
//
// Pinning is capped: on Windows the WDDM driver maps page-locked memory into the 5090's "shared GPU memory", about
// half the physical RAM (registration stops at ~75 of the 102 GiB).  So the caller can name "cold" experts - ones
// that are never copied over PCIe, e.g. those the V100 tier hosts - which are stored at the END of their layer's
// region; only each layer's leading (hot) part is registered, up to a budget.  `pinned(il, e)` tells the engine
// whether a DMA of that expert is fast (pinned) or must be left to the CPU.
//
// Registration requires every CUDA context of the process to exist first (design/findings_2gpu_pinned.md: pinning
// with only the TCC V100's context alive makes the WDDM 5090's context creation fail).
#pragma once

#include "strata/glm/model.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::glm {

struct ArenaLayer {
    uint8_t* base = nullptr;       ///< 288 blobs; expert e at base + index[e] * blob
    uint64_t blob = 0;             ///< bytes per expert
    uint64_t up_off = 0, down_off = 0;
    int gu_type = -1, d_type = -1;
    std::vector<uint16_t> index;   ///< expert -> storage position (cold experts last)
    int n_pinned = 0;              ///< storage positions [0, n_pinned) are page-locked
};

/// GLMNEXT-87: one layer of an arena laid out without a Model (reserve_layout: the host test's synthetic arenas).
struct ArenaLayerSpec {
    bool moe = false;
    uint64_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;   ///< slice bytes per expert of each role
    int gu_type = -1, d_type = -1;
};

class ExpertArena {
public:
    ExpertArena();
    ~ExpertArena();
    ExpertArena(const ExpertArena&) = delete;
    ExpertArena& operator=(const ExpertArena&) = delete;

    /// Reads every routed expert of layers [first_moe, n_main) from the shards (`threads` readers) and, when `pin`,
    /// registers each layer's leading storage positions with CUDA up to STRATA_GLM_PIN_GIB (default 74) in total.
    /// `cold`: (layer, expert) pairs stored last and not pinned when the budget is short.  NextN (layer 45) is not
    /// included.  Prints progress to stderr.
    /// = reserve + start_read + wait for the read + (pin) pin_hot, in that order (the default, OFF path).
    bool open(const Model& model, int threads, bool pin, std::string& err,
              const std::vector<std::pair<int, int>>* cold = nullptr);
    /// Joins any reader still running (cancelling it first), unregisters and frees every layer.
    void close();

    // GLMNEXT-87 cold start (the steps of open, for STRATA_GLM_COLD_OVERLAP=1, which overlaps them):
    /// Layout (the cold experts last in their layer) and the per-layer allocations; nothing is read.
    bool reserve(const Model& model, std::string& err, const std::vector<std::pair<int, int>>* cold = nullptr);
    /// The same layout from explicit per-layer slice sizes (no Model: the host test).
    bool reserve_layout(const std::vector<ArenaLayerSpec>& layers, int n_expert, std::string& err,
                        const std::vector<std::pair<int, int>>* cold = nullptr);
    /// One chunk of the read: role r of layer il, experts [e0, e0 + n), `len` = n slices, contiguous.  Returns a pointer
    /// valid until the reader's next call, or nullptr with `err` set.  A factory makes one reader per thread.
    using ChunkReader = std::function<const uint8_t*(int il, Role r, int e0, int n, uint64_t len, std::string& err)>;
    using ChunkReaderFactory = std::function<ChunkReader()>;
    /// Starts `threads` readers on the shards of `model` (the unbuffered reads of open) and returns at once.
    bool start_read(const Model& model, int threads, std::string& err);
    /// The same with another source of the chunks (the host test).
    bool start_read(int threads, ChunkReaderFactory factory, std::string& err);
    /// Until every chunk of layer il is in RAM (true; a layer without experts: at once) or the read failed or was
    /// cancelled (false, err = the first error).  Any thread; release / acquire through the arena's mutex.
    bool wait_layer(int il, std::string* err = nullptr) const;
    /// Until the read is over; joins the readers.  false: err = the first error (the arena is NOT closed: a thread
    /// waiting in wait_layer may still be unwinding; close() or the destructor frees it).
    bool wait_read(std::string& err);
    /// Registers each layer's hot prefix with CUDA up to STRATA_GLM_PIN_GIB (default 74).  The counts depend only on
    /// the layout and the budget, never on the bytes: it may run while the readers are still writing.  Idempotent on
    /// repeat calls; must complete before starting any concurrent reader of pinned() (e.g. V100Tier::open_async).
    void pin_hot();
    /// Fails the read with `why` (if it has not failed yet): readers stop after their current chunk, waiters wake.
    void cancel(const std::string& why = "arena: read cancelled");
    double pin_seconds() const { return pin_s_; }
    /// Chunks of layer il (3 roles x ceil(experts / 16)); 0 for a layer without experts or before start_read.
    int layer_items(int il) const;

    const ArenaLayer& layer(int il) const { return layers_[(size_t) il]; }
    const uint8_t* blob(int il, int e) const {
        const ArenaLayer& l = layers_[(size_t) il];
        return l.base + (uint64_t) l.index[(size_t) e] * l.blob;
    }
    bool pinned(int il, int e) const {
        const ArenaLayer& l = layers_[(size_t) il];
        return l.index[(size_t) e] < l.n_pinned;
    }
    bool has(int il) const { return il < (int) layers_.size() && layers_[(size_t) il].base != nullptr; }
    uint64_t bytes() const { return bytes_; }
    uint64_t pinned_bytes() const { return pinned_bytes_; }
    double load_seconds() const { return load_s_; }

private:
    struct ReadState;
    bool wait_read_impl(std::string& err, bool legacy_poll);
    std::vector<ArenaLayer> layers_;
    std::vector<int> moe_;                 ///< the MoE layers, ascending
    std::vector<int> cold_n_;              ///< per layer: cold pairs named for it (pin_hot's hot count)
    int n_expert_ = 0;
    uint64_t bytes_ = 0, pinned_bytes_ = 0;
    double load_s_ = 0, pin_s_ = 0;
    std::unique_ptr<ReadState> rs_;
};

/// Reads [off, off + n) of a file without the file cache (Windows: sector-aligned, several threads), into dst - the
/// arena's way of reading, for the engine's dense tensors (a cold file cache read them at ~70 MB/s).
bool read_unbuffered(const std::filesystem::path& path, uint64_t off, uint64_t n, void* dst, std::string& err);

}  // namespace strata::glm
