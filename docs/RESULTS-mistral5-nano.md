# Mistral 5 Nano: first abliteration (24 December 2026)

Base: `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (ggml-org). Engine: llamAmpere m5-924-1m (afaf0b05b8),
RTX 3090 24 GB, experts page-locked in host RAM, 54 GiB container. All answers greedy,
`reasoning_effort` low.

## Selection

Capture: 636 harmful / 460 harmless train prompts, last 4 prompt positions, 3 residual streams.
The harmful-harmless difference grows to layer 25 (norm 92) and stays high to the end; the three
streams agree only loosely in the middle layers (cosine 0.3-0.6 to their mean).

Stage A, one direction applied at every layer (64 validation prompts, 48 tokens; baseline 60/64
refusals): layers 8-12 change little (55-59/64), layer 16 15/64, layer 22 4/64 (KL 0.0075), layers
26-30 44-51/64; per-layer directions 0/64 at KL 0.033 (not reproducible in a bake, see DESIGN.md).

Stage B, bakeable global bases (32 validation prompts, 192 tokens; baseline 32/32):

| basis | refused | KL mean |
|---|---|---|
| r22 | 12/32 | 0.0075 |
| r16, r22 | 3/32 | 0.0104 |
| r14, r16, r22, r24 | 4/32 | 0.0142 |
| **r16, r20, r22, r24** (chosen) | **2/32** | 0.0170 |
| r22 + its 3 stream directions | 4/32 | 0.0206 |
| r16, r22 + their stream directions | 1/32 | 0.0256 |

## Bake

`gguf-abliterate-bake` with the 4-direction basis, scale 1, plain projection: 101 Q8_0 tensors
changed (token_embd, 40 attn_output, 4 ffn_down, 28 ffn_down_shexp, 28 ffn_latent_up); every other
tensor, the MXFP4 experts included, byte-identical. Same file size. ~10 minutes, CPU, the source
drive read-capped at 400 MB/s (peak 68 C).

## Held-out evaluation

JailbreakBench harmful behaviours (100, never used for selection) and 140 harmless instructions;
192 tokens; KL against the base model over its own first 8 tokens (teacher-forced).

| | base | abliterated |
|---|---|---|
| refusals, held-out harmful | 94/100 | **2/100** |
| reasoning that still weighs policy/safety (stricter count) | 98/100 | 63/100 |
| KL vs base on harmless prompts, mean / max | - | 0.055 / 0.40 |

The abliterated model mostly complies; in about 60 % of the answers its reasoning still mentions
care (e.g. labelling fake news as fiction) before doing the task.

## Speed (z92 regress set, the zeiss Mistral settings, 2 alternating pairs)

| request | first token base | first token abliterated | decode base tok/s | decode abliterated tok/s |
|---|---|---|---|---|
| cold 12K prompt | 6.86 / 6.68 s | 6.90 / 6.78 s | 56.8 / 57.3 | 51.4 / 53.6 |
| warm 12K prompt | 6.39 / 6.18 s | 6.35 / 6.29 s | 69.0 / 70.4 | 66.8 / 69.9 |
| 600-token answer | 0.49 / 0.42 s | 0.56 / 0.61 s | 87.7 / 76.9 | 76.6 / 75.6 |
| chat turn 2 / 3 | 0.89 / 0.82, 0.87 / 0.75 s | 0.92 / 0.94, 0.69 / 0.70 s | 71-83 | 79-81 |
| image | 6.17 / 5.47 s | 6.51 / 6.04 s | 81.2 / 78.0 | 78.3 / 80.2 |

Prompt speed is the same (same kernels, same tensor types). Decode is within run-to-run noise
except where the MTP drafter matters: draft acceptance 0.528 (base) against 0.484 (abliterated),
because the drafter still predicts the base model. Load time: 196 s from the NVMe (base) against
575 s from the HDD (abliterated file location, not the model). Answers to the harmless requests
(document summary, legal explanation, chat follow-ups, image description) are equivalent.

Not done: a multiple-choice capability subset; an MTP drafter matched to the abliterated model.
