# Contributing

Thanks for your interest in `mynf`. It is a deliberately narrow project, one model on one GPU generation, so changes
are judged on two things: **is the output still correct**, and **is it faster on the target machine**?

## Setting up

```bash
make
```

```bash
scripts/download-models.sh
```

```bash
python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt
```

The Python packages are needed only for the reference implementations in `tools/`.

During kernel work, `--kernels src/kernels.metal` reads the Metal sources from disk at start-up, so shader edits
need no rebuild.

## Checking correctness

Every change that touches numerics should be checked against the NumPy reference. Use the same prompt for both
(`ref.py` takes about 30 s for a short prompt):

```bash
./bin/mynf -q -p "The capital of France is" --dump-logits mynf.bin
```

```bash
.venv/bin/python tools/ref.py --prompt "The capital of France is" --dump ref.npz
```

```bash
.venv/bin/python tools/compare_logits.py mynf.bin ref.npz
```

What to expect:

- **Default kernels** (half precision on the matrix units): the top token agrees except at ties within rounding, and
  KL is around 1e-3. Some low-ranked logits can be off by about 1.
- **Float kernels** (`MYNF_NOREPACK=1 MYNF_NODENSERP=1 MYNF_NOXMOE=1`): relative error around 1e-4. Use these to
  isolate a bug from half-precision rounding.

Changes to the draft model can be checked the same way with `tools/dflash_ref.py`; see its header for usage.

Speculative decoding must only ever emit the target model's own greedy choices. If a change alters generated text,
explain why. For example, a different summation order can flip a near-tie, and that is acceptable if the logits still
agree.

## Measuring speed

```bash
bench/run.sh
```

The script runs each benchmark prompt three times in one process. Compare the warm runs (the second and later) before
and after a change, and alternate the two builds, because results vary by a few percent as the machine heats up. For
kernel-level work:

- `--profile` gives GPU time by kernel category for one forward pass;
- `MYNF_PB=N` sets how many rows that pass checks;
- `MYNF_STATS=1` breaks down each speculative cycle.

## Pull requests

- Keep a change focused, and state its effect in the description with before-and-after numbers.
- Match the existing style: 4-space indentation, short comments that explain *why*, and no new dependencies.
- New tuning knobs should default to the measured best and be documented in the README.
