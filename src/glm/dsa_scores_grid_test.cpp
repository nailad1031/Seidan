// Host only: no CUDA headers, libraries, contexts, model weights or arena.  dsa_scores_compact_blocks decides
// the scores kernel's grid.x when switch dsa_scores_compact is on, and it is pure integer arithmetic, so the
// boundaries can be checked here instead of on a GPU.
#include "strata/glm/dsa.hpp"

#include <cstdio>
#include <stdexcept>

using namespace strata::glm;

namespace {

void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

}  // namespace

int main() {
    try {
        check(kPoolsPerBlock == 64, "kPoolsPerBlock is 8 warps x 8 pools");
        // 2048 tokens at pos0 0 see 512 pools: the #72 chunk-1 case (16,384 blocks shrink to 8 per token row).
        check(dsa_scores_compact_blocks(0, 2048, 32768) == 8, "a 2048-token chunk at 0 launches 8 blocks");
        // Whole blocks: 64 visible pools need one, 65 need two.
        check(dsa_scores_compact_blocks(0, 256, 32768) == 1, "64 visible pools: one block");
        check(dsa_scores_compact_blocks(0, 261, 32768) == 2, "65 visible pools: two blocks");
        check(dsa_scores_compact_blocks(2048, 2048, 32768) == 16, "the second chunk of 2048: 16 blocks");
        check(dsa_scores_compact_blocks(0, 2047, 32768) == 8, "2047-token boundary");
        check(dsa_scores_compact_blocks(0, 2049, 32768) == 8, "2049-token boundary");
        check(dsa_scores_compact_blocks(0, 2052, 32768) == 9, "2052-token boundary");
        check(dsa_scores_compact_blocks(0, 4096, 32768) == 16, "4096-token boundary");
        // A chunk whose only token is position 0 has no completed pool (n_complete = (0 + 1) / 4 = 0): the
        // grid still needs one block, a launch cannot have grid.x = 0.
        check(dsa_scores_compact_blocks(0, 1, 32768) == 1, "nothing visible: one block");
        // Past the cache's capacity the visible pools are capped, so the grid is the switch OFF one.
        check(dsa_scores_compact_blocks(200000, 2048, 32768) == 512, "capped pools: the OFF grid");
        // The grid never grows past the switch OFF one, and every pool any row of the chunk can see stays
        // inside it (that coverage is what makes the dropped -inf entries unread).
        for (int64_t pos0 = 0; pos0 < 40000; pos0 += 97) {
            for (int T = 1; T <= 2052; T += 211) {
                const int64_t max_pools = 32768;
                const int64_t nb = dsa_scores_compact_blocks(pos0, T, max_pools);
                const int64_t nb_off = (max_pools + kPoolsPerBlock - 1) / kPoolsPerBlock;
                check(nb >= 1 && nb <= nb_off, "the grid stays between one block and the OFF grid");
                int64_t n_vis = (pos0 + T) / kPool;                 // the last token's n_complete
                if (n_vis > max_pools) n_vis = max_pools;
                check(nb * kPoolsPerBlock >= n_vis, "the grid covers the visible pools");
                check(nb == 1 || nb * kPoolsPerBlock - kPoolsPerBlock < n_vis, "no whole block is wasted");
                check((pos0 + T) / kPool <= nb * kPoolsPerBlock, "the last row is inside the grid");
                for (int t = 0; t < T; t += 37) {                   // sampled interior rows
                    const int64_t n_complete = (pos0 + t + 1) / kPool;
                    check(n_complete <= n_vis, "no row sees more than the last row");
                    check(n_complete <= nb * kPoolsPerBlock, "every row's pools are inside the grid");
                }
            }
        }
        // W229 A2: dsa_scores_reg_compact_blocks, the same rule with 128 pools per block (4 warps x 32)
        check(kScoreRegPoolsPerBlock == 128 && kScoreRegPoolsPerWarp % kScoreRegIlp == 0, "A2 block shape");
        check(dsa_scores_reg_compact_blocks(0, 1, 65536) == 1, "A2: nothing visible: one block");
        check(dsa_scores_reg_compact_blocks(0, 512, 65536) == 1, "A2: 128 visible pools: one block");
        check(dsa_scores_reg_compact_blocks(0, 516, 65536) == 2, "A2: 129 visible pools: two blocks");
        check(dsa_scores_reg_compact_blocks(262140, 4, 65536) == 512, "A2: 256K full: the graph grid");
        check(dsa_scores_reg_compact_blocks(400000, 4, 65536) == 512, "A2: capped pools");
        for (int64_t pos0 = 0; pos0 < 262144; pos0 += 89)
            for (int T = 1; T <= 4; ++T) {
                const int64_t max_pools = 65536;
                if (pos0 + T > 4 * max_pools) continue;
                const int64_t nb = dsa_scores_reg_compact_blocks(pos0, T, max_pools);
                const int64_t nb_graph = (max_pools + kScoreRegPoolsPerBlock - 1) / kScoreRegPoolsPerBlock;
                int64_t n_vis = (pos0 + T) / kPool;
                if (n_vis > max_pools) n_vis = max_pools;
                check(nb >= 1 && nb <= nb_graph, "A2: the grid stays between one block and the graph grid");
                check(nb * kScoreRegPoolsPerBlock >= n_vis, "A2: the grid covers the visible pools");
                check(nb == 1 || (nb - 1) * kScoreRegPoolsPerBlock < n_vis, "A2: no whole block is wasted");
            }
        std::printf("dsa_scores_compact grid: PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "dsa_scores_compact grid: FAIL %s\n", e.what());
        return 1;
    }
}
