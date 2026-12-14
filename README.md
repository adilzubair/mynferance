# mynf

**A purpose-built inference engine for Qwen4-35B-A3B on the Apple M5 Pro.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
![Platform: macOS 26+](https://img.shields.io/badge/platform-macOS%2026%2B-lightgrey)
![GPU: Apple M5](https://img.shields.io/badge/GPU-Apple%20M5-blue)
![Language: Objective--C++ and Metal](https://img.shields.io/badge/language-Objective--C%2B%2B%20%7C%20Metal-orange)

`mynf` runs Unsloth's `Qwen4-35B-A3B` GGUF (`UD-Q4_K_XL`) with RadixArk's DFlash2 speculative draft model. It is
written for one model on one machine, a MacBook Pro with an M5 Pro (16-core GPU, 48 GB). That narrow target lets
every kernel, buffer layout and scheduling decision be fitted to the model's exact shapes and the chip's matrix units.
It is a single self-contained binary, Objective-C++ host code plus Metal kernels compiled at start-up, with no
runtime dependencies beyond macOS.

- **Fast decoding.** 153–158 tok/s on code and 96–113 tok/s on a long-context question, level with Splash and
  2–3× llama.cpp on the same machine.
- **Tree speculative decoding.** DFlash2 block drafts grown into a token tree, plus an n-gram lookup chain. Each check
  is sized by measured cost.
- **M5 matrix units.** MoE and dense projections run as MetalPerformancePrimitives `matmul2d`, with quantized weights
  decoded into registers from a tile layout repacked at load. Every projection runs within about 10% of the
  memory-bandwidth floor.
- **Fits in 48 GB.** 27 GB of pinned GPU buffers plus an 11.5 GB CPU-side embedding table. The 22 GB of experts
  are repacked at load in about 4 s.
- **Validated** against an independent NumPy reference implementation of the architecture.

---

## Contents

- [Performance](#performance)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Troubleshooting](#troubleshooting)
- [Architecture](#architecture)
- [Validation](#validation)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Contributing](#contributing)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Performance

Decode throughput for 512 generated tokens, greedy, thinking off, one request at a time, on an M5 Pro (16-core GPU,
48 GB). Prompts are in [`bench/`](bench): a short story, a Python module with tests, and a question about a
6,253-token Python source file.

| Decode tok/s                      | **mynf** | Splash 1.7.8 | llama.cpp + MTP | llama.cpp |
| --------------------------------- | -------: | -----------: | --------------: | --------: |
| Prose                             | **84–91**   | 85–87     | 54              | 54        |
| Python code                       | **153–158** | 128–158   | 72              | 55        |
| Answer after a 6,253-token prompt | **96–113**  | 100–111   | 61              | 52        |

Both `mynf` and Splash use the DFlash2 draft model, and Splash was measured as a running server. The `mynf` figures
are warm runs, the second and later runs of a prompt in one process (`bench/run.sh`). The first run after start-up is
up to 20% slower while the embedding table is read into memory. Ranges cover repeated runs; each engine follows its own
greedy text.

| Per speculative cycle | Prose     | Code      | Long      |
| --------------------- | --------: | --------: | --------: |
| Tokens per cycle      | 2.0–2.1   | 4.3–4.4   | 2.8–3.2   |
| Cycle time (ms)       | 23.3–24   | 27.5–28   | 28–29     |

**GPU time of one forward pass**, short context:

| Rows checked | 1    | 2    | 4    | 8    |
| ------------ | ---: | ---: | ---: | ---: |
| ms           | 14.4 | 16.6 | 20.0 | 26.6 |

The model reads 3.1 GB of weights per token, so at the measured ~270 GB/s memory bandwidth a single decode step
cannot go below ~11.5 ms. Extra rows cost little apart from the additional distinct experts they route to: about 8 at
one row and about 42 at eight. Prefill runs at 400–550 tok/s.

The [optimization log](docs/optimization-log.md) traces how each step contributed, from 64 tok/s plain decoding to
the numbers above.

## Requirements

| | |
| --- | --- |
| Hardware | Apple M5-generation GPU (the kernels use its matrix units). Developed and tuned on an M5 Pro with a 16-core GPU and 48 GB of memory |
| OS | macOS 26 or later (Metal 4 shading language, Metal residency sets); developed on macOS 27.2 |
| Memory | About 40 GB free while running: close other large applications on a 48 GB Mac |
| Toolchain | Xcode Command Line Tools: `xcode-select --install` |
| Disk | About 36 GB for the model and 1.5 GB for the draft model |

## Installation

**1. Build.** This takes under a minute and produces one self-contained binary, `bin/mynf`.

```bash
git clone https://github.com/adilzubair/mynferance.git
```

```bash
cd mynferance && make
```

**2. Install** (optional). This puts `mynf` on your `PATH`, in `/usr/local/bin` by default; that may need `sudo`.
Use `make install PREFIX=~/.local` for a user directory instead.

```bash
make install
```

**3. Download the models** into the Hugging Face cache, where `mynf` finds them: about 38 GB. This needs the Hugging
Face CLI (`brew install hf`). To keep the cache elsewhere, set `HF_HOME` or `HF_HUB_CACHE` before both downloading and
running.

```bash
scripts/download-models.sh
```

**4. Run.**

```bash
mynf --chat -p "Explain the difference between a mutex and a semaphore." -n 512
```

Start-up takes about 7–10 s, mostly repacking the experts, and longer the first time the model is read from disk. Generated text goes to stdout; load time and speeds go to stderr.

Without the draft model (`scripts/download-models.sh --no-draft`), `mynf` uses the model's own multi-token-prediction
(MTP) layer for speculative decoding, at about 70–90 tok/s.

To reproduce the performance table:

```bash
make bench
```

## Usage

```
mynf [-m model] [-p prompt | -f file] [-n N] [-c ctx] [--chat] [--think] [--draft k]
     [--dflash dir | --no-dflash] [--dump-logits out.bin] [--profile] [--tokenize] [-q]
```

`mynf --help` lists every option.

| Flag | Description |
| --- | --- |
| `-m path` | Model: a `.gguf` file (sibling shards are found automatically) or a directory of shards. Default: the Hugging Face cache |
| `-p text`, `-f file` | Prompt text, or a file containing it |
| `--chat` | Wrap the prompt in the chat template, thinking off |
| `--think` | Chat template with thinking on |
| `-n N` | Tokens to generate (default 256). Stops early at end of turn |
| `-c N` | Context size (default 32768) |
| `--draft k` | Speculative decoding, on by default. `0` gives plain decoding; with MTP drafting, `k` drafts per step (default 2) |
| `--dflash dir` | DFlash2 draft model directory (default: the Hugging Face cache, when present) |
| `--no-dflash` | Draft with the model's MTP layer instead of DFlash2 |
| `-q` | Quiet: no prompt echo or load information |
| `--profile` | GPU time by kernel category for one forward pass |
| `--dump-logits f` | Write each prompt position's logits (float32) for comparison with `tools/ref.py` |
| `--tokenize` | Print the prompt's token ids and exit |
| `--kernels file` | Development: read the Metal sources from disk (`src/kernels.metal` and its siblings) instead of the built-in copy |

Decoding is greedy.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `error: model not found` | Run `scripts/download-models.sh`, or pass the model's location with `-m`. If you moved the Hugging Face cache, set `HF_HOME` or `HF_HUB_CACHE` for `mynf` too |
| `error: metal compile: ...` | The kernels need an Apple M5-generation GPU and macOS 26 or later. Older GPUs lack the matrix units the kernels are written for |
| `out of memory`, or the system becomes sluggish | `mynf` needs about 40 GB. Close other large applications. On a Mac with less than 48 GB it will not run well |
| Slower than the table | The first prompt after start-up runs while the 11.5 GB embedding table is being read into memory, so measure from the second run (`make bench` does). Low Power Mode and a hot machine also lower throughput. `MYNF_STATS=1` prints a per-cycle breakdown |
| `warning: mynf is built for Apple M5-generation GPUs` | Printed on other GPUs. `mynf` will try to run, but it has not been tested there |

## Architecture

### The model

Qwen4-35B-A3B is a 40-layer hybrid with about 3B active parameters per token:

- **Attention.** 30 Gated DeltaNet (linear-attention) layers and 10 full-attention layers. Beyond 2,051 tokens,
  attention is query-sparse (QSA).
- **Mixture of experts.** 256 experts with top-8 routing plus a shared expert in every layer.
- **Residual streams.** Four hyper-connection streams in place of a single residual.
- **Per-layer n-gram embedding (PLE).** Hashed 2- and 3-gram rows from an 11.5 GB table.
- **Multi-token prediction.** An extra MTP layer.

### Decode path

- **One fused forward per step.** Projections that share an input run as one multi-segment dispatch. Each
  hyper-connection mix is two kernels. The MoE reads only the routed and shared experts and adds straight into the
  residual streams.
- **Pipelined plain decode.** The CPU encodes step *i+1* while the GPU runs step *i*. The next token never leaves the
  GPU. Only the PLE rows, which the CPU looks up in the table, synchronise through a shared event.
- **Rejected drafts cost nothing to roll back.** Recurrent state (DeltaNet, PLE convolution) is committed one step
  late by replaying the accepted tokens.

### Speculative decoding

- **DFlash2 block drafting** ([`src/dflash.metal`](src/dflash.metal)). RadixArk's 5-layer draft model reads hidden
  states captured from five target layers. One pass proposes a block of 7 tokens. The target's output head ranks
  131,072 vocabulary rows into 16 candidates per position, and a low-rank codebook selector scores paths through them.
- **Tree drafting** ([`src/tree.hpp`](src/tree.hpp)). Candidates become branches, grown best-first using a calibration
  of the selector's confidence refitted online. An n-gram lookup chain from the longest earlier match in the text
  joins the tree. The number of rows to check is chosen to maximise expected tokens per millisecond, from measured
  per-width costs.
- **Tree verification.** Rows are checked in preorder in one batched forward:
  - attention masks each row to its ancestors;
  - DeltaNet computes every branch from the committed state without copying it;
  - the PLE hash and convolution follow each branch;
  - the accepted path's cache entries are compacted after acceptance.

### Matrix-unit kernels and weight layout

- **Register-decoded `matmul2d`** ([`src/moe_mpp.metal`](src/moe_mpp.metal)). Each simdgroup computes 32 output
  columns with MetalPerformancePrimitives `matmul2d(16, 32, 16)`. Each lane decodes the quantized weights it holds
  straight into registers, in half precision, so there is no threadgroup staging and no barrier in the inner loop.
  The MoE groups a batch's tokens by expert, so each expert is read once per batch.
- **Repacked tiles** ([`src/repack.hpp`](src/repack.hpp)). At load, weights are rearranged into 32-row tiles, so each
  matrix-unit step reads one contiguous run instead of 32 strided rows. The bytes per block are unchanged from GGUF.
  This lifted the MoE kernels from ~180 to ~250 GB/s. It covers the experts (22 GB, into new buffers), the dense
  projections and output head (in place), and the draft model's weights.
- **Prefill** uses tiled GEMMs on 8×8 simdgroup matrices, with expert-grouped MoE, in chunks of 2,048 tokens.

### Memory

The engine needs 27 GB of GPU buffers plus the 11.5 GB PLE table, which the CPU reads at random rows every step.
Within 48 GB that leaves little slack, so memory is managed explicitly:

- **Experts are read past the page cache** (`F_NOCACHE`). Loading therefore doesn't also fill memory with 22 GB of
  file pages, which made macOS compress the freshly repacked weights.
- **GPU buffers are pinned in a Metal residency set** layer by layer as they are written. There is no compression or
  paging during inference, and the first prompt is as fast as later ones.
- **The PLE table is read into memory** by 16 threads after load, in about 2.5 s.
- **PLE lookups overlap the GPU.** Each forward is committed first and waits on an event before the PLE layer, so the
  CPU's table reads overlap the embedding and first layer.

### Long context

Beyond 2,051 tokens, each full-attention layer keeps the indexer's top 512 blocks of 4 cells, selected with a radix
select. Decode attention is split across threadgroups flash-decoding style.

## Validation

[`tools/ref.py`](tools/ref.py) is an independent NumPy implementation of the architecture, written from llama.cpp's
`qwen4exp` model code. [`tools/dflash_ref.py`](tools/dflash_ref.py) does the same for the DFlash2 draft, and
[`tools/compare_logits.py`](tools/compare_logits.py) compares the engine's logits with the reference's.

| Check | Result |
| --- | --- |
| Float kernels (`MYNF_NOREPACK=1 MYNF_NODENSERP=1 MYNF_NOXMOE=1`) vs `ref.py`: decode, batched verify, prefill, QSA | ~1e-4 relative error; same top token at every position |
| Default half-precision matrix-unit kernels vs `ref.py` | Same top token except at exact ties; KL ~1e-3 |
| Default kernels vs float kernels, 192 positions of a code continuation | Same top token at every position; mean KL 5.6e-4 |
| DFlash2 draft vs `dflash_ref.py` (short context and position 6,253) | ~1.5e-4 relative error; same proposals |
| Repacked vs GGUF-layout prefill | Bit-identical logits |

The matrix-unit kernels trade a little precision for speed: weights and activations are multiplied in half
precision, as Splash does in bfloat16.

Speculative decoding only ever accepts the target model's own greedy choices. Batched and single-row paths sum in
different orders, so at rare near-ties (logits within rounding of each other) different check widths can pick
different tokens. llama.cpp's batched and unbatched paths behave the same way.

## Configuration

Behaviour can be adjusted with environment variables. The most useful:

| Variable | Default | Effect |
| --- | --- | --- |
| `MYNF_STATS` | off | Per-cycle timing breakdown and load statistics |
| `MYNF_REPEAT` | 1 | Run the prompt this many times in one process (warm numbers); text is printed once |
| `MYNF_CHUNK` | 2048 | Prefill chunk size |
| `MYNF_VROWS` | 8 | Most rows a speculative check verifies |
| `MYNF_NOTREE` | off | Check only the likeliest draft path |
| `MYNF_NOLOOKUP` | off | Disable the n-gram lookup chain |
| `MYNF_DFVOCAB` | 131072 | Vocabulary rows the DFlash2 draft head ranks |
| `MYNF_DBF16` | off | Keep draft weights in BF16 instead of Q8_0 |
| `MYNF_QSA_TOP` | 512 | Sparse-attention blocks kept per query |
| `MYNF_SPIN` | off | Poll for GPU completion instead of sleeping: 1–2% faster, one CPU core busy |
| `MYNF_UNPIN` | off | Release the residency set after load, letting macOS compress cold buffer pages |
| `MYNF_NOREPACK`, `MYNF_NODENSERP`, `MYNF_NOHEADRP` | off | Keep experts, dense projections or the output head in the GGUF layout |
| `MYNF_NOPLEWARM` | off | Don't read the PLE table into memory at load |

<details>
<summary>Profiling and debugging knobs</summary>

| Variable | Effect |
| --- | --- |
| `MYNF_PB`, `MYNF_PBTOK`, `MYNF_GRPFIX` | `--profile`: rows per forward, a token file to take them from, a fixed expert grouping |
| `MYNF_PDRAFT` | `--profile`: time one DFlash2 draft block by part |
| `MYNF_CYCLOG` | Write each speculative cycle's rows, accepted count and time to a file |
| `MYNF_FORCE` | Follow a fixed int32 token file, to measure draft acceptance on a given text |
| `MYNF_CAPLAYERS`, `MYNF_CAPDUMP` | Dump the target's captured hidden states for `tools/dflash_ref.py` |
| `MYNF_LASTLOG` | Write the last prompt position's logits to a file |
| `MYNF_EXPSTAT` | Distinct-expert statistics for batched forwards |

</details>

## Project layout

```
src/
  main.mm              command-line interface
  engine.mm            model loading, weight repacking, memory management, forward passes, decoding loops
  engine.hpp           engine interface
  kernels.metal        core kernels: embedding, attention, QSA, norms, quantized matvec
  fused.metal          fused decode kernels, DeltaNet and PLE with deferred commit, prefill GEMMs
  moe_mpp.metal        matrix-unit MoE and dense matvec kernels over repacked tiles
  dflash.metal         DFlash2 draft model kernels
  tree.hpp             draft tree, confidence calibration, n-gram lookup chain
  repack.hpp           32-row tile layouts for Q4_K, Q5_K, Q6_K and Q8_0
  gguf.hpp             GGUF reader and dequantization
  tokenizer.hpp        byte-level BPE tokenizer and chat template
scripts/
  download-models.sh   fetch the model and draft model into the Hugging Face cache
tools/                 Python reference implementations (pip install -r tools/requirements.txt)
  ref.py               NumPy forward pass of the full model
  dflash_ref.py        NumPy forward pass of the DFlash2 draft
  compare_logits.py    compare mynf's logits with ref.py's
  pytok.py             reference tokenizer
  gen_unicode.py       generates src/unicode_tables.hpp
bench/
  run.sh               decode benchmark (make bench)
  *.txt                benchmark prompts
docs/
  optimization-log.md  how each optimization contributed
```

The Metal sources are compiled into the binary at build time (`build/metal_source.inc`). The GPU driver compiles
them at start-up.

## Limitations and roadmap

- **Single target.** Tuned for one model and one GPU generation. Other Apple GPUs without M5 matrix units are not
  supported.
- **Greedy decoding only.** No sampling yet.
- **Trees beyond 2,051 tokens.** With sparse attention active, only the likeliest draft path is checked. Tree support
  there needs per-branch block selection in the indexer.
- **Draft/verify overlap.** Each cycle runs the draft, then the check. Overlapping them would need acceptance and cache
  compaction on the GPU.
- **Prefill** reaches about 5.5 TFLOPS on simdgroup matrices and is slower than llama.cpp's and Splash's. Moving it
  to the matrix units is the next step there.
- **Single request.** No batching across requests and no server interface.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to check correctness against the
reference implementation and measure speed. Please also read the [Code of Conduct](CODE_OF_CONDUCT.md); report
security issues as described in [SECURITY.md](SECURITY.md). Changes are tracked in [CHANGELOG.md](CHANGELOG.md).

## Acknowledgements

- [Splash](https://github.com/incoai/splash) (Apache-2.0) established much of what is possible on this hardware.
  `mynf` follows several of its techniques:
  - the matrix-unit lane layout and register-decoded weight operand (`moe_mpp.metal`);
  - the idea of repacking weights for contiguous reads (`repack.hpp`; the byte layouts are `mynf`'s own);
  - the draft-tree growth, online confidence calibration and lookup-chain acceptance prior (`tree.hpp`).
- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): the quantized dot-product and dequantization
  routines in `kernels.metal` and `fused.metal` are adapted from ggml-metal, and `tools/ref.py` follows llama.cpp's
  `qwen4exp` model code.
- [uzu](https://github.com/trymirai/uzu) was studied while designing the engine.
- RadixArk's [DFlash2 draft model](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) and sglang's
  `DFlash2DraftModel` reference implementation.
- [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) for the GGUF quantization.
- The long benchmark prompt, `bench/long.txt`, contains CPython's `argparse.py` (Python Software Foundation License).

## License

`mynf` is licensed under the [Apache License, Version 2.0](LICENSE). Portions adapted from other projects remain under
their original licenses (MIT for ggml, Apache-2.0 for Splash), as listed in [NOTICE](NOTICE) and noted in the source
files.
