# Optimization log

How `mynf` reached its current speed, step by step. Measurements are taken on an M5 Pro (16-core GPU, 48 GB) and
use the prompts in [`bench/`](../bench). Each run generates 512 tokens with thinking off. Decode speeds are in
tok/s.

## 1. Fused decode engine

These are the plain and MTP-speculative baselines.

| Mode | Prose | Code | Long |
| --- | ---: | ---: | ---: |
| Plain decoding (`--draft 0`) | 64 | 65 | 60 |
| MTP speculative (2 drafts) | 70 | 90 | 70 |

A plain decode step takes 14.3 ms of GPU time, against a memory-bandwidth floor of about 11.5 ms.

## 2. DFlash2 block drafting (single path)

| Mode | Prose | Code | Long |
| --- | ---: | ---: | ---: |
| DFlash2 | 64–70 | 119–136 | 72–73 |
| MTP | 75 | 98–102 | 70–80 |

Code roughly doubled over plain decoding. On prose and the long prompt, though, the draft's accepted run was short,
and an 8-row check cost 31.6 ms against 14.3 ms for one row.

## 3. Draft trees, matrix-unit MoE, repacked experts

- **Draft trees** grow branches from the draft's candidates and add an n-gram lookup chain. Each check is sized by
  measured cost. Tokens per cycle rose to 2.0 on prose, 4.4 on code and 2.8 on the long prompt.
- **The MoE moved to the M5 matrix units**, using register-decoded MetalPerformancePrimitives `matmul2d`. Experts are
  grouped across the batch.
- **The 22 GB of experts are repacked at load** into 32-row tiles, so reads are contiguous. The MoE kernels rose from
  ~180 to ~250 GB/s.

| | Prose | Code | Long |
| --- | ---: | ---: | ---: |
| DFlash2 | 78–79 | 142–150 | 100 |

An 8-row check now takes 28.7 ms instead of 31.8 ms. The MoE share of that fell from 20.1 ms to 12.7 ms.

## 4. Dense projections on the matrix units

- **Dense projections:** the DeltaNet and attention projections use the same matrix-unit kernel over tiles repacked
  in place.
- **Expert grouping:** this pass over the batch is now parallel.

| | Prose | Code | Long |
| --- | ---: | ---: | ---: |
| DFlash2 | 84–85 | 148–151 | 103 |

GPU time of a forward pass, in ms, by rows checked:

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 14.25 | 17.21 | 19.77 | 21.43 | 22.81 | 23.93 | 25.33 | 28.66 |
| After | 14.40 | 16.64 | 18.83 | 20.28 | 21.40 | 22.76 | 23.99 | 26.86 |

## 5. Memory and per-cycle overhead

- **Experts are read with `F_NOCACHE` when repacking.** Repacking now takes 4 s instead of 13–14 s, and no longer
  fills memory with file pages.
- **GPU buffers are pinned in a Metal residency set.** The first prompt's prefill fell from 4–15 s to 0.4 s.
- **The PLE table is read into memory with 16 threads** in 2.5 s; with a single thread it took more than 30 s.
- **PLE lookups overlap the GPU's first layer.**
- **The draft model and the output head use repacked matrix-unit tiles.** A draft block now takes 2.30 ms instead of
  2.49 ms.

| Warm (repeat runs in one process) | Prose | Code | Long |
| --- | ---: | ---: | ---: |
| DFlash2 | 84–91 | 153–158 | 96–113 |

## What did not work

- **Threadgroup-staged matrix-unit kernels.** The staging limited occupancy, and the MoE took 27 ms. Decoding weights
  straight into registers fixed it.
- **A repacked copy of the dense weights alongside the GGUF one** (1.6 GB). GPU time fell, but the extra memory
  pushed the PLE table out of the page cache, and whole cycles got slower.
- **Locking the PLE table in RAM.** macOS caps wired memory at about 40.7 GB, and the pinned GPU buffers already use
  most of it.
- **Sleeping through part of the GPU wait.** This cost 10–15%, likely from timer slack on wake-up. Pure polling
  (`MYNF_SPIN=1`) gains 1–2%, but keeps a CPU core busy, so it is opt-in.
