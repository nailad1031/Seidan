# GLM-5.3-Flash Reference Benchmarks

**English** | [日本語](./readme_GLM_5.3_FlashJP.md) · [← Back to README](./README.md)

This document summarizes reference throughput and latency measurements for **GLM-5.3-Flash** (`UD-IQ3_XXS` / `UD-IQ2_XXS`) running on **Seidan**, along with analytical scaling estimates for consumer 24 GB / 16 GB GPUs.

> **Supported Model Sources (`1_download_model.bat`)**:
> - **Huihui-ai (`huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF`)**: Default preset; all measurements below were collected on this distribution.
> - **Unsloth (`unsloth/GLM-5.3-Flash-GGUF`)**: Supported via `1_download_model.bat` and `2_start_server.bat` (`model_source = "unsloth"`). **Note**: Same GGUF quantization layout (`UD-IQ3_XXS` / `UD-IQ2_XXS`), *but end-to-end runtime execution on the Unsloth GGUF files is currently unverified on real hardware*.

---

## Test Conditions & Notes

- **Test Machine**:
  - **CPU**: AMD Ryzen 7 9800X3D (8 Cores / 16 Threads)
  - **System RAM**: 160 GB DDR5-5600 (2×32 GB + 2×48 GB, Dual Channel, **89.6 GB/s** theoretical bandwidth)
  - **Primary GPU**: NVIDIA GeForce RTX 5090 (32 GB GDDR7, **1,792 GB/s** VRAM bandwidth, **PCIe 5.0 x16** link — 63.0 GB/s theoretical unidirectional)
  - **Secondary GPU (Optional)**: NVIDIA Tesla V100 PCIe (32 GB HBM2, **900 GB/s** VRAM bandwidth, connected via **PCIe 3.0 x1** — ~1.0 GB/s theoretical / 0.83 GB/s measured, keeping the primary GPU at full PCIe 5.0 x16)
- **Prompts (5 Japanese Benchmark Cases)**:
  - `Japanese (16K)`: `9,916` input tokens (cold prompt)
  - `Japanese (32K)`: `24,598` input tokens (cold prompt)
  - `Japanese (32K follow-up)`: `25,045` total tokens (`24,598` reused prefix + `447` new tokens)
  - `Japanese (128K)`: `100,529` input tokens (cold prompt)
  - `Japanese (128K follow-up)`: `101,128` total tokens (`100,529` reused prefix + `599` new tokens)
- **Generation Settings**: `max_tokens = 512`, `temperature = 0.6`, MTP Speculative Decoding ON
- **Simulated 24 GB / 16 GB VRAM Configurations (Sections 5–8)**:
  - Measured via `2_start_server.bat` on an RTX 5090 (32 GB) by pre-reserving excess VRAM (`8,192 MiB` for 24 GB / `16,384 MiB` for 16 GB) in a separate process while disabling automatic engine VRAM fill (`--fill-5090 -1`). Because compute, VRAM bandwidth, and PCIe 5.0 x16 remain RTX 5090 class, treat Sections 5–8 as reference ceilings for 24 GB / 16 GB GPUs (see Sections 3–4 for real-card analytical estimates).
- **Legend**:
  - `TTFT`: Time to First Token (seconds). All 24 GB / 16 GB tables (Sections 5–8) are **3-run averages** on Seidan v0.1.0 with 100% Fast Prefill execution on all cold prompts (16K / 32K / 128K) and exact prefix reuse on follow-ups.

---

## 1. RTX 5090 + Tesla V100

- **Context**: `256K`
- **KV Cache**: `FP16`
- **Model**: `GLM-5.3-Flash` (`UD-IQ3_XXS` / `UD-IQ2_XXS`)

### `UD-IQ3_XXS` (3-run average / Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 10.58 s | 940.9 | 60.4 |
| Japanese (32K) | 14.49 s | 1,702.7 | 68.8 |
| Japanese (32K follow-up) | 2.48 s | 181.5 | 66.6 |
| Japanese (128K) | 43.15 s | 2,334.0 | 63.6 |
| Japanese (128K follow-up) | 2.57 s | 238.5 | 64.7 |

### `UD-IQ2_XXS` (2-run average / Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 12.37 s | 854.8 | 83.3 |
| Japanese (32K) | 13.38 s | 1,843.8 | 92.8 |
| Japanese (32K follow-up) | 1.78 s | 253.7 | 88.0 |
| Japanese (128K) | 40.80 s | 2,468.2 | 85.7 |
| Japanese (128K follow-up) | 1.95 s | 316.6 | 85.4 |

---

## 2. RTX 5090 (Single GPU)

- **Context**: `256K`
- **KV Cache**: `FP16`
- **Model**: `GLM-5.3-Flash` (`UD-IQ3_XXS` / `UD-IQ2_XXS`)

### `UD-IQ3_XXS` (3-run average / Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 13.63 s *(warm 11.33 s)* | 768.0 *(warm 879.5)* | 25.9 |
| Japanese (32K) | 15.40 s | 1,602.4 | 28.0 |
| Japanese (32K follow-up) | 2.46 s | 183.1 | 26.1 |
| Japanese (128K) | 43.91 s | 2,293.9 | 27.1 |
| Japanese (128K follow-up) | 2.58 s | 238.5 | 25.3 |

### `UD-IQ2_XXS` (2-run average / Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 12.51 s | 837.2 | 38.3 |
| Japanese (32K) | 13.51 s | 1,825.6 | 41.1 |
| Japanese (32K follow-up) | 1.75 s | 258.3 | 39.1 |
| Japanese (128K) | 40.55 s | 2,483.5 | 40.5 |
| Japanese (128K follow-up) | 1.91 s | 324.5 | 38.3 |

---

## 3. Single GPU + Tesla V100 (32GB) (Estimated 128K Prefill / Decode)

> **Note: Analytical estimates modeled from the RTX 5090 VRAM-capped measurements in Sections 5–8 — NOT real-hardware measurements on each card.**
> - Assumes DDR5 System RAM (128–160 GB) residency and identical pass counts (expected error band: `±20–25%`).
> - **Critical PCIe Topology Caveat**: Place the secondary Tesla V100 in a chipset slot (even PCIe Gen3 x1–x4 is sufficient during decode) so the **primary GPU keeps its full PCIe x16 link**. If inserting a V100 bifurcates the primary slot from `x16 → x8`, the Decode boost drops substantially (rightmost column; Prefill also drops by a few % up to ~15% due to halved primary PCIe bandwidth).
> - Because Fast Prefill executes strictly on the primary GPU, 128K Prefill throughput matches Section 4 as long as the primary GPU keeps its PCIe lane width.

### `UD-IQ3_XXS` (Estimated: 24GB=256K FP16 / 16GB=128K Q4 KV)

| Primary GPU + Tesla V100 (32GB) | 128K Prefill (Est. TTFT) | Decode (`x16` kept) | Decode Speedup vs §4 Single | If Primary Bifurcates to `x8` |
|---|---:|---:|---:|---:|
| **RTX 4090** (24GB, PCIe 4.0 x16) | 1,730–1,850 t/s (`54–58 s`) | 31–38 t/s | 2.0–2.6× | 17–22 t/s (`1.1–1.5×`) |
| **RTX 3090** (24GB, PCIe 4.0 x16) | 1,030–1,310 t/s (`77–98 s`) | 30–36 t/s | 2.0–2.6× | 17–21 t/s (`1.2–1.6×`) |
| **RTX 5080** (16GB, PCIe 5.0 x16) | 875–946 t/s (`106–115 s`) | 37–40 t/s | 2.0–2.5× | 21–26 t/s (`1.1–1.7×`) |
| **RTX 5070 Ti** (16GB, PCIe 5.0 x16) | 767–887 t/s (`113–131 s`) | 36–40 t/s | 2.0–2.6× | 21–26 t/s (`1.1–1.7×`) |
| **RTX 4080 Super** (16GB, PCIe 4.0 x16) | 718–781 t/s (`129–140 s`) | 21–26 t/s | 1.9–2.4× | 12–14 t/s (`1.1–1.4×`) |
| **RTX 5060 Ti 16GB** (PCIe 5.0 x8) | 463–620 t/s (`162–217 s`) | 20–25 t/s | 2.0–2.6× | *(native x8; no bifurcation loss)* |
| **RTX 5060 Ti 16GB** (PCIe 4.0 x8 board) | 421–511 t/s (`197–239 s`) | 11–14 t/s | 1.8–2.5× | *(when installed on a PCIe 4.0 board)* |
| **RTX 4060 Ti 16GB** (PCIe 4.0 x8) | 381–479 t/s (`210–264 s`) | 11–14 t/s | 1.9–2.5× | *(native x8; no bifurcation loss)* |

### `UD-IQ2_XXS` (Estimated: 24GB=256K FP16 / 16GB=128K Q8 KV)

| Primary GPU + Tesla V100 (32GB) | 128K Prefill (Est. TTFT) | Decode (`x16` kept) | Decode Speedup vs §4 Single | If Primary Bifurcates to `x8` |
|---|---:|---:|---:|---:|
| **RTX 4090** (24GB, PCIe 4.0 x16) | 1,900–2,030 t/s (`50–53 s`) | 45–56 t/s | 2.0–2.7× | 27–34 t/s (`1.2–1.7×`) |
| **RTX 3090** (24GB, PCIe 4.0 x16) | 1,110–1,420 t/s (`71–90 s`) | 45–54 t/s | 2.2–2.7× | 27–33 t/s (`1.3–1.7×`) |
| **RTX 5080** (16GB, PCIe 5.0 x16) | 1,067–1,209 t/s (`83–94 s`) | 49–57 t/s | 2.0–2.4× | 30–38 t/s (`1.2–1.7×`) |
| **RTX 5070 Ti** (16GB, PCIe 5.0 x16) | 915–1,091 t/s (`92–110 s`) | 48–56 t/s | 2.0–2.5× | 30–38 t/s (`1.2–1.7×`) |
| **RTX 4080 Super** (16GB, PCIe 4.0 x16) | 936–1,064 t/s (`95–108 s`) | 29–37 t/s | 1.9–2.4× | 17–21 t/s (`1.1–1.5×`) |
| **RTX 5060 Ti 16GB** (PCIe 5.0 x8) | 533–747 t/s (`135–189 s`) | 27–36 t/s | 2.0–2.5× | *(native x8; no bifurcation loss)* |
| **RTX 5060 Ti 16GB** (PCIe 4.0 x8 board) | 529–685 t/s (`147–190 s`) | 16–21 t/s | 1.9–2.5× | *(when installed on a PCIe 4.0 board)* |
| **RTX 4060 Ti 16GB** (PCIe 4.0 x8) | 448–630 t/s (`160–225 s`) | 15–20 t/s | 2.0–2.6× | *(native x8; no bifurcation loss)* |

---

## 4. Single GPU (Estimated 128K Prefill / Decode)

> **Note: Analytical estimates modeled from the RTX 5090 VRAM-capped measurements in Sections 5–8 — NOT real-hardware measurements on each card.**
> - Modeled from measured H2D transfer volumes (24 GB: 2 passes / 16 GB: 7 passes IQ3, 5 passes IQ2), overlap ratios, PCIe effective bandwidth, VRAM bandwidth, and Tensor Core throughput (the same model predicted RTX 5090 Single 24 GB / 16 GB 128K Prefill within `0.5–1.6%` of actual measurements).
> - Real-world numbers may vary by an additional ±15–25% depending on display VRAM overhead, motherboard PCIe efficiency, and `sm_86`/`sm_89` kernel efficiency.

### `UD-IQ3_XXS` (Estimated: 24GB=256K FP16 / 16GB=128K Q4 KV)

| Single GPU (PCIe Link) | 128K Prefill (Est. TTFT) | Est. Decode | Primary Bottleneck |
|---|---:|---:|---|
| **RTX 4090** (24GB, 4.0 x16) | 1,730–1,850 t/s (`54–58 s`) | 14.7–15.9 t/s | PF: Long-context compute / Dec: PCIe |
| **RTX 3090** (24GB, 4.0 x16) | 1,030–1,310 t/s (`77–98 s`) | 13.1–14.7 t/s | PF: Tensor compute / Dec: PCIe |
| **RTX 5080** (16GB, 5.0 x16) | 875–946 t/s (`106–115 s`) | 14.7–18.8 t/s | PF: Compute + DMA / Dec: PCIe 5.0 |
| **RTX 5070 Ti** (16GB, 5.0 x16) | 767–887 t/s (`113–131 s`) | 14.0–18.7 t/s | PF: Tensor compute / Dec: PCIe 5.0 |
| **RTX 4080 Super** (16GB, 4.0 x16) | 718–781 t/s (`129–140 s`) | 9.7–11.7 t/s | PF: MoE DMA + compute / Dec: PCIe |
| **RTX 5060 Ti 16GB** (5.0 x8) | 463–620 t/s (`162–217 s`) | 7.7–11.1 t/s | PF: Tensor + VRAM 448 / Dec: PCIe |
| **RTX 5060 Ti 16GB** (4.0 x8 board) | 421–511 t/s (`197–239 s`) | 5.1–6.5 t/s | PF: MoE PCIe-bound / Dec: PCIe |
| **RTX 4060 Ti 16GB** (4.0 x8) | 381–479 t/s (`210–264 s`) | 4.6–6.2 t/s | PF: VRAM 288 + Tensor / Dec: PCIe |

### `UD-IQ2_XXS` (Estimated: 24GB=256K FP16 / 16GB=128K Q8 KV)

| Single GPU (PCIe Link) | 128K Prefill (Est. TTFT) | Est. Decode | Primary Bottleneck |
|---|---:|---:|---|
| **RTX 4090** (24GB, 4.0 x16) | 1,900–2,030 t/s (`50–53 s`) | 20.6–22.6 t/s | PF: Long-context compute / Dec: PCIe |
| **RTX 3090** (24GB, 4.0 x16) | 1,110–1,420 t/s (`71–90 s`) | 18.5–20.5 t/s | PF: Tensor compute / Dec: PCIe |
| **RTX 5080** (16GB, 5.0 x16) | 1,067–1,209 t/s (`83–94 s`) | 21.2–26.8 t/s | PF: Compute + DMA / Dec: PCIe 5.0 |
| **RTX 5070 Ti** (16GB, 5.0 x16) | 915–1,091 t/s (`92–110 s`) | 20.2–26.5 t/s | PF: Tensor compute / Dec: PCIe 5.0 |
| **RTX 4080 Super** (16GB, 4.0 x16) | 936–1,064 t/s (`95–108 s`) | 14.0–15.7 t/s | PF: MoE DMA + compute / Dec: PCIe |
| **RTX 5060 Ti 16GB** (5.0 x8) | 533–747 t/s (`135–189 s`) | 11.2–14.9 t/s | PF: Tensor + VRAM 448 / Dec: PCIe |
| **RTX 5060 Ti 16GB** (4.0 x8 board) | 529–685 t/s (`147–190 s`) | 7.4–8.7 t/s | PF: MoE PCIe-bound / Dec: PCIe |
| **RTX 4060 Ti 16GB** (4.0 x8) | 448–630 t/s (`160–225 s`) | 6.6–8.2 t/s | PF: VRAM 288 + Tensor / Dec: PCIe |

---

## 5. RTX 5090 (24 GB VRAM Cap) + Tesla V100 *(Simulated 24 GB GPU)*

- **Context**: `256K`
- **KV Cache**: `FP16` (`SEIDAN_FASTPF_KV_IN_PLACE=1`)
- **Model**: `GLM-5.3-Flash` (`UD-IQ3_XXS` / `UD-IQ2_XXS`)
- **Settings**: 3-run average via `2_start_server.bat` (Fast Prefill ON, `--max-batch 256`, `--cache-gib 8.0` [Q3] / `9.0` [Q2], 1 / 1 / 2 passes).

### `UD-IQ3_XXS` (3-run average / Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 11.98 s | 859.7 | 50.4 |
| Japanese (32K) | 14.38 s | 1,713.4 | 56.8 |
| Japanese (32K follow-up) | 3.11 s | 144.6 | 55.4 |
| Japanese (128K) | 44.54 s | 2,260.3 | 55.4 |
| Japanese (128K follow-up) | 3.25 s | 188.0 | 55.6 |

### `UD-IQ2_XXS` (3-run average / Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 10.75 s | 947.2 | 70.9 |
| Japanese (32K) | 13.40 s | 1,838.9 | 80.4 |
| Japanese (32K follow-up) | 2.32 s | 193.8 | 75.8 |
| Japanese (128K) | 40.68 s | 2,475.3 | 77.2 |
| Japanese (128K follow-up) | 2.46 s | 250.6 | 71.5 |

---

## 6. RTX 5090 (24 GB VRAM Cap, Single GPU) *(Simulated 24 GB GPU)*

- **Context**: `256K`
- **KV Cache**: `FP16` (`SEIDAN_FASTPF_KV_IN_PLACE=1`)
- **Model**: `GLM-5.3-Flash` (`UD-IQ3_XXS` / `UD-IQ2_XXS`)
- **Settings**: 3-run average via `2_start_server.bat` (Fast Prefill ON, `--max-batch 256`, `--cache-gib 8.0` [Q3] / `9.0` [Q2], `--v100-experts 0`, 1 / 1 / 2 passes).

### `UD-IQ3_XXS` (3-run average / Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 12.62 s | 814.1 | 21.8 |
| Japanese (32K) | 14.53 s | 1,695.1 | 23.2 |
| Japanese (32K follow-up) | 3.05 s | 147.3 | 21.8 |
| Japanese (128K) | 44.33 s | 2,271.0 | 22.7 |
| Japanese (128K follow-up) | 3.18 s | 192.1 | 22.6 |

### `UD-IQ2_XXS` (3-run average / Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 10.79 s | 941.4 | 32.1 |
| Japanese (32K) | 13.43 s | 1,835.2 | 33.2 |
| Japanese (32K follow-up) | 2.30 s | 195.9 | 31.7 |
| Japanese (128K) | 40.13 s | 2,509.4 | 33.9 |
| Japanese (128K follow-up) | 2.42 s | 254.5 | 30.6 |

---

## 7. RTX 5090 (16 GB VRAM Cap) + Tesla V100 *(Simulated 16 GB GPU)*

- **Context**: `128K` (`131,072`)
- **KV Cache**: `Q4` for `UD-IQ3_XXS` (`--kv-cache-quant q4`, `--max-batch 128`, `--cache-gib 3.4`, 1 / 1 / 7 passes) / `Q8` for `UD-IQ2_XXS` (`--kv-cache-quant q8`, `--max-batch 256`, `--cache-gib 3.8`, 1 / 1 / 5 passes)
- **Model**: `GLM-5.3-Flash` (`UD-IQ3_XXS` / `UD-IQ2_XXS`)
- **Settings**: 3-run average via `2_start_server.bat` with Chunk-Streamed Multi-Pass Fast Prefill ON (all 9/9 cold prompts verified `route=fast`).

### `UD-IQ3_XXS` (3-run average / `KV: Q4` / Multi-Pass Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 13.13 s | 794.0 | 37.5 |
| Japanese (32K) | 15.87 s | 1,552.3 | 40.9 |
| Japanese (32K follow-up) | 7.81 s | 57.4 | 38.5 |
| Japanese (128K) | 89.20 s | 1,130.2 | 43.0 |
| Japanese (128K follow-up) | 10.20 s | 59.1 | 36.1 |

### `UD-IQ2_XXS` (3-run average / `KV: Q8` / Multi-Pass Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 11.38 s | 901.1 | 52.8 |
| Japanese (32K) | 13.17 s | 1,872.2 | 57.8 |
| Japanese (32K follow-up) | 3.99 s | 112.7 | 55.8 |
| Japanese (128K) | 63.59 s | 1,582.6 | 53.7 |
| Japanese (128K follow-up) | 5.71 s | 106.1 | 51.8 |

---

## 8. RTX 5090 (16 GB VRAM Cap, Single GPU) *(Simulated 16 GB GPU)*

- **Context**: `128K` (`131,072`)
- **KV Cache**: `Q4` for `UD-IQ3_XXS` (`--kv-cache-quant q4`, `--max-batch 128`, `--cache-gib 3.4`, 1 / 1 / 7 passes) / `Q8` for `UD-IQ2_XXS` (`--kv-cache-quant q8`, `--max-batch 256`, `--cache-gib 3.8`, 1 / 1 / 5 passes)
- **Model**: `GLM-5.3-Flash` (`UD-IQ3_XXS` / `UD-IQ2_XXS`)
- **Settings**: 3-run average via `2_start_server.bat` with Chunk-Streamed Multi-Pass Fast Prefill ON (`--v100-experts 0`, all 9/9 cold prompts verified `route=fast`).

### `UD-IQ3_XXS` (3-run average / `KV: Q4` / Multi-Pass Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 13.37 s | 783.3 | 17.2 |
| Japanese (32K) | 15.63 s | 1,576.3 | 17.8 |
| Japanese (32K follow-up) | 7.35 s | 60.9 | 17.5 |
| Japanese (128K) | 85.61 s | 1,175.1 | 16.9 |
| Japanese (128K follow-up) | 9.72 s | 62.0 | 15.8 |

### `UD-IQ2_XXS` (3-run average / `KV: Q8` / Multi-Pass Fast Prefill ON)

| Case | TTFT | Prefill (t/s) | Decode (t/s) |
|---|---:|---:|---:|
| Japanese (16K) | 10.65 s | 962.0 | 25.1 |
| Japanese (32K) | 13.01 s | 1,893.6 | 24.9 |
| Japanese (32K follow-up) | 3.92 s | 114.5 | 23.9 |
| Japanese (128K) | 62.72 s | 1,604.7 | 24.5 |
| Japanese (128K follow-up) | 5.66 s | 107.1 | 22.9 |

---

*Last updated: 2026-11-28 (Seidan v0.1.0)*
