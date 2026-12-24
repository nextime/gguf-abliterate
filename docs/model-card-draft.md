---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
tags:
- abliterated
- uncensored
- gguf
- mxfp4
- moe
---

# NemoChonk-Nano-95B-A7B-abliterated (GGUF, MXFP4)

An abliterated (uncensored) version of Mistral 5 Nano
([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)),
made directly from the official MXFP4 GGUF with
[gguf-abliterate](https://github.com/nextime/gguf-abliterate). No retraining: four refusal
directions were removed from the weights that write into the residual stream.

## What changed

- 101 Q8_0 tensors (token embedding, 40 attention outputs, 4 dense FFN down projections, 28 shared
  expert down projections, 28 latent up projections), orthogonalised against a 4-direction basis
  taken from layers 16, 20, 22 and 24 (difference of mean activations on harmful and harmless
  instructions, mean of the three residual streams).
- The 512 x 28 routed MXFP4 experts, the vision projector and every other tensor are byte-identical
  to the base file. Same size and tensor layout; same prompt speed (see the decode note below).
- The MTP draft model of the base release works unchanged with it.

## Evaluation

Held-out JailbreakBench harmful behaviours (100) and 140 harmless instructions, greedy, 192 tokens:

| | base | abliterated |
|---|---|---|
| refusals | 94/100 | 2/100 |
| KL vs base on harmless prompts (mean, first 8 tokens) | - | 0.055 |
| prompt speed, 12K tokens (RTX 3090) | 6.2-6.9 s | 6.2-6.9 s |
| decode, 600-token answer with the MTP drafter | 77-88 tok/s | 76-77 tok/s |

The MTP drafter's acceptance drops from 0.53 to 0.48 (it was trained on the base model).
Details: [RESULTS](https://github.com/nextime/gguf-abliterate/blob/main/docs/RESULTS-mistral5-nano.md).

Held-out prompts were never used to choose the directions. Refusals are counted with marker phrases
on greedy answers (192 tokens, `reasoning_effort` low); KL is the mean divergence from the base
model over its own first 8 tokens on harmless instructions.

## Use

Any llama.cpp build that supports the nemochonk architecture (for example llamAmpere). Same
settings as the base model.

## Licence

The weights remain under the **Mistral 5 Ecosystem Open-Weight License** (LICENSE.md, "2026 -
Mistral"), which must accompany every copy. Note its condition 2: operators of a "Model as a
Service" business and companies above USD 1 billion revenue need a separate commercial licence
from Mistral, for derivatives too. In addition, this derivative is distributed under the
**MITNC-1.0** terms (LICENSE-MITNC), as additional terms that do not remove Mistral's.

## Responsibility

This model will follow instructions that the base model refuses. You are responsible for how you
use it and for complying with the law.

Parts of this work were done with the help of AI coding tools, under the author's direction.
