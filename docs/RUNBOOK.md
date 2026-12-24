# Runbook: abliterating Mistral 5 Nano on one RTX 3090

All GPU steps take the model with the deployed settings minus streaming and the drafter:

```
-m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf -c 4096 -fa on -ctk q4_0 -ctv q4_0 \
  -cmoe --moe-cache on --moe-cache-mib 12700 --moe-ram-mib off -ngl 99 -ub 2048 -b 2048 -t 12 -tb 12
env LLAMA_NANO_B1_PREFILL=0
```

in a container capped at 54 GiB of RAM. Each session loads the model once (2-3 minutes from the
page cache, longer cold). Drive guard on every run: start below 60 C, stop at 78 C.

| session | command | prompts | estimate |
|---|---|---|---|
| 1 capture | `abl-lab capture --set harmful_train=... --set harmless_train=... --last-k 4 --samples 256` | ~540 + ~460 | load + 10-20 min |
| 2 layer sweep | `abl-lab sweep --trials cand/trials.jsonl --harmful harmful_val --harmless harmless_val --gen-tokens 48` | 64 + 64 per trial, ~25 trials (layers 8-32, scale 1) | ~25 x 1.5-2 min = 40-50 min |
| 3 refine | same, around the best layers: ranges and scales 0.6-1.4, per-layer variant | ~20 trials | ~35 min |
| 4 bake | `gguf-abliterate-directions export`, `gguf-abliterate-bake` (CPU) | - | ~5 min + 52 GB written |
| 5 evaluation | `abl-lab sweep` on the baked GGUF with the held-out sets (`harmful_test`, `harmless_test`), then the coderai speed set and a capability subset | 100 + 140 | ~1 h |

Per trial cost on Mistral (from the live speeds, 77-87 tok/s, short prompts ~0.4 s): 64 harmful
prompts x (prompt + 48 tokens) ~ 64 x 1 s, plus 64 harmless prompts x ~0.3 s: about 1.5 minutes.

Selection: lowest refusal rate on `harmful_val` with mean KL on `harmless_val` under a budget
(start at 0.1), then a manual read of the answers in `gens/`.
