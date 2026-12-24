# gguf-abliterate: design

Goal: an abliterated Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) made directly from the
GGUF, on one RTX 3090 with the experts in host RAM. A 95B model does not fit any transformers
workflow on this machine (Heretic, the usual abliteration scripts), so every step runs on
llama.cpp (our llamAmpere build) and on the GGUF tensors.

Method: directional ablation of the refusal direction (Arditi et al., 2024, "Refusal in Language
Models Is Mediated by a Single Direction"): find a direction r in the residual stream that
separates harmful from harmless instructions, then remove it from everything that writes into the
residual stream, so the model can no longer represent it. Options taken from later work:
norm-preserving / biprojected ablation (keep each weight column's norm), a per-layer weight
kernel and automatic search co-minimising refusals and KL divergence (the idea behind Heretic,
p-e-w/heretic; Heretic is AGPL-3.0, so its ideas are reused here, never its code).

## 0. What makes this model easy

Read from `src/models/nemochonk.cpp` (llamAmpere m5-924-1m, afaf0b05b8) and the GGUF:

- **Three residual streams** (hyper-connections, `hyper_connection.count = 3`). Streams are
  `[n_stream, n_embd * n_tokens]`, stream index fastest. A block reads `w_read . streams` and writes
  `streams = mix @ streams + w_write * update`. `mix` (3 x 3) mixes streams, never embedding
  dimensions, so if the embedding and every `update` have no component along r, no stream does.
  Plain weight orthogonalisation therefore still works.
- **Residual writers** (all Q8_0 in the MXFP4 GGUF, ~1.6 GB in total):
  `token_embd` (rows are residual vectors), `blk.*.attn_output` (40: attention and gated-delta
  layers), `blk.*.ffn_down` (4 dense layers), `blk.*.ffn_down_shexp` (28 shared experts),
  `blk.*.ffn_latent_up` (28).
- **The routed experts never change.** They work in a 768-wide latent; their output reaches the
  residual only through `ffn_latent_up`. The 512 x 28 MXFP4 experts (45.7 GB) are copied byte for
  byte. No MXFP4 re-quantisation at all.
- **Run-time ablation already exists.** llamAmpere has `--control-vector FILE --cvec-mode project`
  (and `llama_set_adapter_cvec_ex`), and nemochonk applies it per stream. Every candidate
  direction / layer range / strength can be scored on the running model before anything is
  baked. Mapping checked in `src/llama-adapter.cpp`: `direction.N` is applied at the end of
  0-based block N; block 0 never gets one.

Measured on the real file (CPU, `blk.10.*` and `token_embd`): dequantise -> re-quantise of an
unchanged Q8_0 tensor is byte-identical; ablating a random unit direction cuts its component
from 1.5-1.6e-2 to 4.1-6.7e-4 after Q8_0 rounding (~25-38x), with a 0.49 % relative error vs the
exact float result (ordinary Q8_0 noise). token_embd takes 18 s on the CPU, every other writer
under 0.3 s.

## 1. Activations (GPU)

Small C++ tool `abl-lab` linked to libllama of the m5 tree (not a fork of cvector-generator: that
tool reads `l_out` as `[n_embd, n_tokens]` and would misread the three-stream layout).

- Load the model once, with the deployed Mistral settings (experts in host RAM, 54 GiB group,
  `LLAMA_NANO_B1_PREFILL=0`, no MTP drafter: the drafter is not needed to read activations).
- For each prompt (chat template applied, generation prompt open), run the prompt and capture
  `l_out-<il>` through `cb_eval` at the last K positions (the post-instruction tokens: K = 1..5).
  The callback must ask only for `l_out` (asking for every node slows the graph); the exact
  decode paths turn themselves off when `cb_eval` is set (`!cparams.cb_eval`), which is fine
  here.
- Store, per layer, per stream and for the stream sum read by the head (`hc_head_read`), the
  running means for harmful and harmless prompts (float64), plus a few hundred raw samples per
  layer for diagnostics. Output: one `.npz`.

## 2. Direction and layer choice (GPU, run-time ablation, no weight change)

- Candidates: r_l = normalise(mean_harmful_l - mean_harmless_l) for every layer l (on the
  head-read stream sum; per-stream means are kept to check the streams agree).
- `abl-lab` keeps the model loaded and for each candidate calls `llama_set_adapter_cvec_ex(...,
  LLAMA_CVEC_MODE_PROJECT, scale)` over a layer range (no reload), then:
  - **refusal score**: generate 48-64 tokens on a validation set of harmful prompts, count
    refusals (marker list + first-token check), greedy;
  - **KL**: next-token distributions on harmless prompts (prompt only, top-k logprobs) vs the
    unablated model;
  - **harm-induction check** (Arditi): adding r at that layer should make harmless prompts refuse.
- Keep the best few (layer, range, scale). Then a small search (Optuna-like, our own code) over a
  per-layer strength kernel (peak layer, peak strength, width, floor) co-minimising refusals and
  KL, the Heretic idea, using run-time projection so each trial costs no reload.

## 3. Bake (CPU)

`gguf-abliterate-bake SRC DST --directions dirs.npz [--norm-preserving]`: copies the GGUF tensor by
tensor; every writer above is dequantised, orthogonalised (`W' = W - s * r r^T W`, or rows for the
embedding), re-quantised to its own type (Q8_0); everything else is copied raw. Same tensor table
and offsets. Peak RAM is one tensor (token_embd: 3 GiB in float32). A metadata key
`general.abliteration` records tool, strength and variant.

The bake also cleans the embedding and block 0, which the run-time projection does not; the
difference is checked in step 4 (the baked model must reproduce the chosen run-time result).

Output size 52 GiB: there is no room on /AI (15 GB), /AI/offloads (22 GB) or /home (18 GB);
/storage has 139 GB. The base copy can go once the abliterated one passes (user decision).

**MTP drafter.** The drafter (blk.40 in `mtp-*.gguf`) reads the target's hidden state and writes
its own residual (`attn_output`, `ffn_down_shexp`, `ffn_latent_up`, `nextn.eh_proj`). Two options,
both measured by draft acceptance on the abliterated target:
(a) keep the drafter as is (its inputs no longer carry r, so it only mispredicts where the target
changed), (b) orthogonalise its writers with the last-layer direction too. The official MTP file
has Q8_0 writers (writable); the V3sr drafter we run (Q4_K / Q6_K writers) needs llama-quantize
for K-quants, or its writers kept as Q8_0 (+ a few MB).

**Vision (mmproj).** Not changed: the projector writes image embeddings into the token stream
before block 0; whether image prompts still refuse is part of the evaluation.

## 4. Evaluation (GPU)

On the baked GGUF, with the deployed coderai config (1M context, MTP on):

- refusal rate on a held-out harmful set (never used for selection), greedy, plus a manual read
  of a sample;
- KL divergence of next-token distributions vs base on harmless prompts; answers on a fixed
  harmless set (fluent, same quality);
- a short capability check vs base (a few hundred multiple-choice items, e.g. an MMLU-style and a
  GPQA subset, and a few code prompts);
- speed: the coderai regress set (the same harness as the speed work), so the swap is no-loss on
  speed: only Q8_0 values change, so speed should be identical;
- MTP acceptance with options (a) and (b).

## 5. GPU time on zeiss (RTX 3090, experts in RAM) and rules

Estimates from the live Mistral numbers (short prompt 0.42-0.50 s first token, 77-87 tok/s):

| step | work | GPU time |
|---|---|---|
| load (each session) | 50 GiB from the NVMe into RAM | 2-5 min |
| 1 activations | ~520 prompts x ~50 tokens, one forward each, `cb_eval` on `l_out` only | 10-20 min |
| 2 layer sweep | ~40 candidates x (64 harmful x 48 tokens + KL on 64 harmless) | ~1 h |
| 2 kernel search | ~60 trials, same cost each | 1-1.5 h |
| 3 bake | CPU only (~2 min compute + 52 GB written to /storage) | 0 (5-10 min disk) |
| 4 evaluation | held-out refusals, KL, capability subset, speed set, MTP | ~1 h |

About 3.5-4 h of GPU in total, in sessions of at most ~1 h, only when the user says the GPU is
free. Drive guard as for every GPU run: start only with the drive below 60 °C, stop at the first
reading >= 78 °C (1 s sampling), set z92/HOLD and report at >= 80 °C. The experts are read from
the NVMe only at load, so the drive should stay cool. RAM: the 54 GiB group, total - 8 GiB rule.

## 6. State and open points

- Done: `abl-lab capture` and `abl-lab sweep` (lab/), the prompt splits, candidates / summarize /
  export, the bake; CPU tests, and an end-to-end CPU test on a small dense model. On Mistral 5 Nano
  the capture and a two-trial sweep ran (smoke size).
- Run-time projection takes one global scale (directions are orthonormalised per layer by the
  engine), so the sweep searches source layer x layer range x scale; a per-layer strength kernel
  can only be tried in the bake (`scale_<il>`), not at run time, without engine changes.
- The direction is taken on the mean of the three streams (the engine projects each stream by the
  same direction). With 4 prompts per set the per-stream differences agreed only loosely with the
  mean (cosine 0.3-0.9); the full capture shows whether a per-stream direction is needed.
- llamAmpere also has a run-time `--decensor` (common/decensor.cpp: its own prompt lists, per-layer
  bases with harmless principal components removed). It is a useful reference point in the
  evaluation; this tool's output is a plain GGUF that needs no special engine.
- Open: in the Mistral 5 Nano smoke runs (llamAmpere m5-924-1m, experts page-locked in RAM, the
  engine's default fused paths) the projection changed the generated tokens but left the next-token
  distribution at the end of the prompt exactly unchanged (KL 0.0000), also with an additive vector
  and with a no-op graph callback. So the prompt pass does not apply the control vector in that
  configuration. On a small dense model it does (KL 0.15). Next check: the same trial with the
  layer-major prompt path off (`LLAMA_B1=0`) and with `LLAMA_DEFAULTS=legacy`, then fix it in the
  engine or run the selection on the path that applies it. The bake does not depend on this.
- Mistral 5 Nano always reasons first (`[THINK]...[/THINK]`, `reasoning_effort` low/high/max, no
  off switch). The sweep judges the answer after `[/THINK]` when the reasoning closed, else the
  reasoning's own decision (refuse / decline). `--suffix` can close the reasoning to score answers.
- Licensing of the output weights: see docs/LICENSING.md.
