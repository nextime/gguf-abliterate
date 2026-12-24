# gguf-abliterate

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

Abliterate a model straight from its GGUF file, on a machine far smaller than the model's
full-precision checkpoint needs: find the refusal direction with llama.cpp, test it at run time
with a projection control vector, then remove it from the weights that write into the residual
stream, tensor by tensor. Untouched tensors are copied byte for byte.

First target: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, 95B MoE), on one 24 GB GPU with the
experts in host RAM. On this model only ~1.6 GB of Q8_0 trunk tensors change; the 45.7 GB of
MXFP4 experts stay identical. See [docs/DESIGN.md](docs/DESIGN.md).

**Status: work in progress.** The whole pipeline runs end to end on a small model on the CPU. On
Mistral 5 Nano the capture works; in the sweep the run-time projection reaches the generated tokens
but not yet the prompt pass in our current engine configuration (open, see
[docs/DESIGN.md](docs/DESIGN.md)). The selection runs and the first abliterated Mistral 5 Nano come
after that.

## How it works

1. **Prompts** (`gguf-abliterate-prompts`): downloads pinned revisions of AdvBench, HarmBench,
   JailbreakBench and Dolly and writes disjoint train / validation / held-out splits
   ([data/README.md](data/README.md)).
2. **Capture** (`abl-lab capture`, C++ on libllama): runs every prompt through the model's chat
   template and reads the residual output of every block at the last prompt positions through the
   graph callback. Models with several residual streams (hyper-connections) are handled per stream.
3. **Candidates** (`gguf-abliterate-directions candidates`): `r_l = normalise(mean_harmful_l -
   mean_harmless_l)` per layer, one direction for the whole model per source layer (Arditi et al.,
   2024), plus a per-layer variant, and a trial list for the sweep.
4. **Sweep** (`abl-lab sweep`): the model stays loaded; each trial sets a projection control vector
   (`llama_set_adapter_cvec_ex`, no reload) and is scored by refusals on held-out harmful prompts
   (greedy answers, refusal markers) and by the KL divergence of the next-token distribution on
   harmless prompts against the unchanged model. `gguf-abliterate-directions summarize` ranks them.
5. **Bake** (`gguf-abliterate-directions export`, then `gguf-abliterate-bake`): the chosen trial is
   written into the weights: every residual writer is dequantised, orthogonalised against the
   direction (plain or norm-preserving) and re-quantised to its own type; everything else is copied
   unchanged. The bake also cleans the embedding and block 0, which run-time projection cannot.

Checked on the CPU with Qwen2.5-0.5B: after baking a direction, projecting the same direction at
run time changes the next-token distribution 50x less than on the original model (KL 0.003 against
0.153), so the direction is gone from the residual stream.

## Build abl-lab

abl-lab builds against a llama.cpp tree that has projection control vectors
(`llama_set_adapter_cvec_ex`) and `llama_set_eval_callback`; for Mistral 5 Nano that is
[llamAmpere](https://github.com/JakeATX/llamAmpere) (nemochonk architecture).

```
cmake -S lab -B build -DLLAMA_SRC=/path/to/llamAmpere -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target abl-lab -j
```

or in a container: `lab/build-docker.sh /path/to/llamAmpere build-dir cuda` (or `cpu`).

## Use

```
pip install -e .            # numpy + llama.cpp's gguf-py (GGUF_PY=/path/to/llama.cpp/gguf-py works too)
gguf-abliterate-prompts --out data

abl-lab capture --set harmful_train=data/harmful_train.txt --set harmless_train=data/harmless_train.txt \
    --out cap --last-k 4 -- -m model.gguf -c 4096 -ngl 99 [model/offload options]
gguf-abliterate-directions candidates cap --out cand --from 0.2 --to 0.8 --scales 1.0
abl-lab sweep --trials cand/trials.jsonl --harmful data/harmful_val.txt --harmless data/harmless_val.txt \
    --out sweep.jsonl --gens gens -- -m model.gguf ...
gguf-abliterate-directions summarize sweep.jsonl --kl-budget 0.1
gguf-abliterate-rescore gens --results sweep.jsonl      # stricter re-scoring of the saved answers
gguf-abliterate-directions export --dirs cand/cand_L20.npy --il-start 1 --il-end 39 --scale 1.0 --out bake.npz
gguf-abliterate-bake model.gguf model-abliterated.gguf --directions bake.npz [--norm-preserving]

# evaluation: the base model's reference, then the baked model against it
abl-lab sweep --trials /dev/null --harmful data/harmful_test.txt --harmless data/harmless_test.txt \
    --out base.jsonl --kl-ref-save ref.bin --gens gens-base -- -m model.gguf ...
abl-lab sweep --trials /dev/null --harmful data/harmful_test.txt --harmless data/harmless_test.txt \
    --out abl.jsonl --kl-ref-load ref.bin --gens gens-abl -- -m model-abliterated.gguf ...
```

The KL divergence is averaged over the base model's own first `--kl-tokens` tokens (default 8),
teacher-forced: right after the prompt a reasoning model is near-certain to open its reasoning,
and a KL taken at that single position hides any change.

Everything after `--` goes to llama.cpp's own argument parser, so the model loads with the same
options as your server.

## Tests

```
GGUF_PY=/path/to/llama.cpp/gguf-py python -m pytest -q
ABL_LAB=build/abl-lab ABL_TEST_MODEL=small-model.gguf python -m pytest -q   # adds the end-to-end CPU test
```

## Licence

The tool: MITNC-1.0 ([LICENSE](LICENSE)). Models made with it keep their own licence; for
Mistral 5 Nano see [docs/LICENSING.md](docs/LICENSING.md).

Parts of this project were written with the help of AI coding tools, under the author's direction;
every result reported here was measured on the author's hardware.
