// Host only: no CUDA headers, libraries, contexts, model weights or arena.
//
// The B-1 stage 1 layer-major group prompt (GLM53FLASH-82) has three decisions that need no GPU to check: which
// chunks a group holds and how many tokens each of them takes (the boundaries must be the chunk-major ones, or the
// kernels would run with a different T and the bitwise property would be gone), how large the residual ring is, and
// which G survives a VRAM refusal.  Engine::open and prefill_layer_major_group call the same functions, so this test
// covers the engine's arithmetic without building it.
#include "strata/glm/prompt_group.hpp"

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace strata::glm;

void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

namespace {

/// The chunk-major prompt's own loop (engine.cu's prefill_impl): the offsets and sizes the group path must reproduce.
std::vector<std::pair<int,int>> chunk_major_spans(int n, int Tm) {
    std::vector<std::pair<int,int>> spans;
    for (int i = 0; i < n; i += Tm) spans.push_back({i, prompt_chunk_tokens(n, Tm, i)});
    return spans;
}

std::vector<std::pair<int,int>> group_spans(int n, int Tm, int G) {
    std::vector<std::pair<int,int>> spans;
    for (const PromptGroup& g : prompt_groups(n, Tm, G))
        for (int c = 0; c < g.gc; ++c) {
            const int i = g.g0 + c * Tm;
            spans.push_back({i, prompt_chunk_tokens(n, Tm, i)});
        }
    return spans;
}

/// Engine::open's halving loop, with cudaMalloc's success modelled as "the ring fits in free_bytes".
int open_loop_faces(int requested, uint64_t free_bytes, uint64_t face_bytes) {
    int groups = requested;
    while (groups > 0) {
        if (uint64_t(groups) * face_bytes <= free_bytes) break;
        groups /= 2;
    }
    return groups;
}

}  // namespace

int main() {
    try {
        // --- the group plan ---------------------------------------------------------------
        check(prompt_groups(0, 2048, 4).empty(), "no tokens: no groups");
        check(prompt_groups(-8, 2048, 4).empty(), "negative prompt: no groups");
        check(prompt_groups(4096, 0, 4).empty(), "no chunk size: no groups");
        check(prompt_groups(4096, 2048, 0).empty(), "G=0: no groups");
        check(prompt_groups(4096, 2048, -1).empty(), "negative G: no groups");

        {   // one group, two chunks: the last chunk is the tail
            const auto g = prompt_groups(4100, 2048, 4);
            check(g.size() == 1 && g[0].g0 == 0 && g[0].gc == 3, "4100 tokens: one group of three chunks");
        }
        {   // C = G + 1: a full group and a one-chunk group
            const auto g = prompt_groups(10240, 2048, 4);
            check(g.size() == 2 && g[0].g0 == 0 && g[0].gc == 4 && g[1].g0 == 8192 && g[1].gc == 1,
                  "10240 tokens: 4 + 1 chunks");
        }
        {   // a half-final chunk: 9216 = 4 * 2048 + 1024
            const auto g = prompt_groups(9216, 2048, 4);
            check(g.size() == 2 && g[0].gc == 4 && g[1].gc == 1, "9216 tokens: 4 + 1 chunks");
        }
        {   // G larger than the prompt's chunk count
            const auto g = prompt_groups(5000, 2048, 8);
            check(g.size() == 1 && g[0].gc == 3, "G above C: one group of C chunks");
        }

        // --- the plan is the chunk-major loop, for every combination that matters ----------
        const int sizes[] = {1, 2, 3, 63, 64, 65, 100, 2047, 2048, 2049, 2052, 4096, 4097, 6144, 9216, 10240,
                             12288, 16384, 16385, 20480, 65536, 65537, 131072, 131073, 200000, 262104, 262144};
        for (int n : sizes)
            for (int Tm : {1, 4, 64, 100, 256, 512, 2048, 4096}) {
                for (int G : {1, 2, 3, 4, 8}) {
                    const auto want = chunk_major_spans(n, Tm), got = group_spans(n, Tm, G);
                    if (want != got) throw std::runtime_error("group spans differ from chunk-major at n=" +
                                                              std::to_string(n) + " Tm=" + std::to_string(Tm) +
                                                              " G=" + std::to_string(G));
                    int64_t covered = 0;
                    for (const auto& s : got) {
                        check(s.second >= 1 && s.second <= Tm, "a chunk holds 1..Tm tokens");
                        check(s.first + s.second <= n, "a chunk stays inside the prompt");
                        covered += s.second;
                    }
                    check(covered == n, "the groups cover the prompt exactly once");
                    bool short_group = false;
                    for (const PromptGroup& g : prompt_groups(n, Tm, G)) {
                        check(g.gc >= 1 && g.gc <= G, "a group holds 1..G chunks");
                        check(g.gc == G || !short_group, "only the last group may be short");
                        if (g.gc != G) short_group = true;
                    }
                    if (n > Tm) check(!prompt_groups(n, Tm, G).empty(), "a prompt above one chunk has a group");
                }
            }

        // --- the chunk boundaries the admission relies on ----------------------------------
        // a prompt the group path takes has a tail of 0 or > kDecT(4): T = 4 must be expressible, and the
        // boundaries of the largest and smallest chunk of a prompt must match the chunk-major expressions
        check(prompt_chunk_tokens(2049, 2048, 0) == 2048 && prompt_chunk_tokens(2049, 2048, 2048) == 1,
              "2049 tokens: 2048 + 1");
        check(prompt_chunk_tokens(2052, 2048, 2048) == 4, "2052 tokens: a 4-token tail (kDecT)");
        check(prompt_chunk_tokens(4100, 2048, 4096) == 4 && prompt_chunk_tokens(4101, 2048, 4096) == 5,
              "4100/4101 tokens: 4 versus 5 at the tail (kDecT boundary)");
        check(prompt_chunk_tokens(100, 2048, 0) == 100 && prompt_chunk_tokens(100, 2048, 100) == 0,
              "a prompt below one chunk");
        check(prompt_chunk_tokens(2048, 2048, 2048) == 0, "an exact multiple ends with an empty boundary");
        check(prompt_chunk_tokens(0, 2048, 0) == 0, "no tokens: no chunk");

        // --- the residual ring's size ------------------------------------------------------
        check(prompt_ring_face_bytes(0) == 0, "Tm=0: no face");
        check(prompt_ring_face_bytes(-1) == 0, "a negative max_batch: no face");
        check(prompt_ring_face_bytes(1) == kHc * kEmbd * 4, "one row: the four streams, F32");
        check(prompt_ring_face_bytes(2048) == 128ull << 20, "Tm=2048: 128 MiB a face");
        check(prompt_ring_bytes(0, 2048) == 0 && prompt_ring_bytes(-4, 2048) == 0, "no faces: no ring");
        check(prompt_ring_bytes(1, 2048) == 128ull << 20, "G=1: one face");
        check(prompt_ring_bytes(4, 2048) == 512ull << 20, "G=4 at Tm=2048: 512 MiB");
        check(prompt_ring_bytes(8, 2048) == 1ull << 30, "G=8 at Tm=2048: 1 GiB");
        check(prompt_ring_bytes(4, 1024) == 256ull << 20, "G=4 at Tm=1024: 256 MiB");
        check(prompt_ring_bytes(4, 64) == 16ull << 20, "G=4 at Tm=64: 16 MiB");
        check(prompt_ring_bytes(8, 4096) == 2ull << 30, "G=8 at Tm=4096: 2 GiB");

        // --- the G decision ----------------------------------------------------------------
        const uint64_t face = prompt_ring_face_bytes(2048);
        check(prompt_ring_faces(4, 512ull << 20, face) == 4, "a 512 MiB ring fits G=4");
        check(prompt_ring_faces(8, 1ull << 30, face) == 8, "a 1 GiB ring fits G=8");
        check(prompt_ring_faces(8, (1ull << 30) - 1, face) == 4, "one byte short of G=8: G=4");
        check(prompt_ring_faces(8, (512ull << 20) - 1, face) == 2, "one byte short of G=4: G=2");
        check(prompt_ring_faces(4, (256ull << 20) - 1, face) == 1, "one byte short of G=2: G=1");
        check(prompt_ring_faces(4, face - 1, face) == 0, "not even one face: no ring");
        check(prompt_ring_faces(1, face - 1, face) == 0, "G=1 with no room: no ring");
        check(prompt_ring_faces(-1, 1ull << 30, face) == 0, "a negative request: no ring");
        check(prompt_ring_faces(0, 1ull << 30, face) == 0, "G=0 requested: no ring");
        check(prompt_ring_faces(3, 2 * face + 1, face) == 1, "an odd G halves to 1 (3 -> 1)");
        for (int requested : {1, 2, 3, 4, 5, 6, 7, 8})
            for (uint64_t free = 0; free <= 8 * face; free += face / 4) {
                check(prompt_ring_faces(requested, free, face) == open_loop_faces(requested, free, face),
                      "the G decision matches Engine::open's halving loop");
            }
        std::printf("prompt_group_test: ok\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "prompt_group_test: %s\n", e.what());
        return 1;
    }
    return 0;
}
