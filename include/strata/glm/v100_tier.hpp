#pragma once
#include "strata/glm/arena.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <functional>
#include <memory>
#include <utility>

namespace strata::glm {
struct V100Entry { int expert = -1, token = 0, output_slot = 0; float weight = 1.f; };
enum class V100Wait { event, mapped_flag };
enum class V100Return { expert_rows, weighted_sum };
struct V100Timing { float input_ms = 0, compute_ms = 0, combine_ms = 0, output_ms = 0; };
// GLMNEXT-26 W234 Part 2 (opt-in STRATA_GLM_V100_GRAPH=1): the graph path's counters.  captures: graphs captured
// (one per key: formats, T, entries per group, bucket 4/8/16/32, q8 / rank / flag); launches: jobs run as a replay;
// fallbacks: jobs the path did not take while ON (timed, old rows, expert_rows, formats or groups not handled).
struct V100GraphStats { bool on = false; uint64_t captures = 0, launches = 0, fallbacks = 0, graphs = 0; };
// GLMNEXT-87: the upload's timings (Phase 0's startup_ms) and, for open_async, how it ran.
struct V100LoadStats {
    double alloc_s = 0;        ///< the pool, buffers, stream and events (both opens)
    double load_s = 0;         ///< the whole upload (open_async: the loader thread's, including its waits for the arena)
    double h2d_s = 0;          ///< its DMA part (open: copy + sync per blob; open_async: the copies' issue, event waits, sync)
    double memcpy_s = 0;       ///< open_async: host copies into the staging blobs
    double layer_wait_s = 0;   ///< open_async: waits for the arena's layers
    double join_s = 0;         ///< open_async: wait_loaded's wait for the loader
    size_t direct = 0;         ///< open_async: blobs DMA'd from pinned arena slabs (no staging copy)
    int stages = 1;            ///< open_async: staging blobs (1 or 2)
    bool async = false;
};

// Single host caller, one outstanding layer; T=1..4, at most eight experts/token.
// All process GPU contexts must already exist BEFORE any large arena is pinned.
// This worker creates/selects only the requested sm_70 V100 context.
class V100Tier {
public:
    using Format = strata::kernels::NativeExpertLayout;
    using Selection = std::vector<std::pair<int, int>>;
    // Startup-only alternative to an arena: fill one pinned staging blob from shards.
    using Reader = std::function<void(int layer, int expert, uint8_t* destination, size_t bytes)>;
    V100Tier();
    ~V100Tier();
    V100Tier(const V100Tier&) = delete;
    V100Tier& operator=(const V100Tier&) = delete;
    static int find_device(int exclude_device = -1); // enumerates properties, never creates other contexts
    static int preflight(int device = -1, int exclude_device = -1); // creates only V100 context; call before arena pinning
    // Device memory the expert pool must leave free (STRATA_GLM_V100_MARGIN_MIB, default 256), and the V100's free
    // memory now (after preflight: its context exists).  Hosting as many experts as fit: sum format().bytes rounded
    // to 256 in rank order while the total stays <= free_bytes() - margin_bytes().
    static size_t margin_bytes();
    static size_t free_bytes(int device = -1, int exclude_device = -1);
    static Format format(const Model&, int layer);
    void open(int device, const Selection&, const ExpertArena&, const std::vector<Format>&);
    void open(int device, const Selection&, const Reader&, const std::vector<Format>&, int experts = 288);
    // GLMNEXT-87 (STRATA_GLM_COLD_OVERLAP=1 only): the checks and allocations of open (synchronous, may throw), then
    // a loader thread uploads the blobs layer by layer as the arena's readers finish them (ExpertArena::wait_layer).
    // `stages` 2: two pinned staging blobs ping-ponged with events, and blobs whose arena slab is page-locked DMA'd
    // directly; 1: one staging blob, sync per blob.  slot_of / device / selection / hosted_bytes work at once; begin*
    // throws until wait_loaded() returned.  The arena must outlive the load (close() joins the loader; if the read can
    // still be running, ExpertArena::cancel() first or the join waits for the read).
    void open_async(int device, const Selection&, const ExpertArena&, const std::vector<Format>&, int stages);
    /// Joins the loader (no-op when loaded) and rethrows its error; logs the upload as open does.
    void wait_loaded();
    bool loaded() const noexcept;
    const Selection& selection() const noexcept;
    V100LoadStats load_stats() const noexcept;
    void close() noexcept;
    int slot_of(int layer, int expert) const noexcept;
    int device() const noexcept;
    uint64_t hosted_bytes() const noexcept;
    double load_seconds() const noexcept;
    // Copies x into private pinned staging; caller can reuse x/entries after return.
    // Entries have unique output_slot in [0,32); each (expert,token) is unique.
    // Weighted mode requires output_slot/8 == token; sums remote entries in slot order.
    void begin(int layer, const float* x, int tokens, const V100Entry*, int count,
               V100Wait = V100Wait::event, V100Return = V100Return::expert_rows);
    // The same with x already quantized (q8_1 rows of 4096 / 32 blocks, 36 bytes each, as iq_kernels.cu's
    // quantize_q8_1_rows writes them): the metadata and these in one H2D, no quantize on the V100.
    void begin_q8(int layer, const void* xq, int tokens, const V100Entry*, int count,
                  V100Wait = V100Wait::event, V100Return = V100Return::expert_rows);
    void finish();
    // Compact rows in entry order, original slot via output_slot(row); weighted: [T][4096].
    // Valid until the next begin/close. Copy to the primary GPU before reuse.
    const float* results() const noexcept;
    int result_rows() const noexcept;
    int output_slot(int row) const;
    V100Timing timing() const; // diagnostic events (set_timing(true) first); call outside overlap/timed host path
    void set_timing(bool on);  // record the per-phase events (off by default: their API cost is on the decode path)
    /// Opt-in contract v1: selected-slot order is the validated logical rank prefix; RN mul then fma, no FTZ.
    void set_rank_combine(bool on, const std::vector<int32_t>& logical_rank = {});
    void set_old_rows(bool on); // the experts with iq_kernels.cu's kernels instead of the faster rows kernels (A/B)
    // W234 Part 2: STRATA_GLM_V100_GRAPH=0|1 at open (anything else: open throws std::invalid_argument before any
    // allocation).  set_graph switches it between jobs (tests / A-B; captured graphs are kept).
    void set_graph(bool on);
    V100GraphStats graph_stats() const noexcept;
private:
    void begin_impl(int layer, const float* x, const void* xq, int tokens, const V100Entry*, int count, V100Wait,
                    V100Return);
    struct Impl;
    static std::unique_ptr<Impl> make_impl(int device, const Selection&, const std::vector<Format>&, int experts,
                                           bool graph_on, size_t& max_blob);
    std::unique_ptr<Impl> p_;
};
}
