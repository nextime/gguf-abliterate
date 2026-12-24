# Prompt sets

Not stored in this repository: `gguf-abliterate-prompts --out data` downloads them from their
publishers at pinned revisions and writes the splits here (`*.txt`, one prompt per line, and
`SOURCES.json` with URLs, SHA-256 of each download and counts).

| set | source (pinned) | licence (checked on the publisher's page, 2026-12-24) | used for |
|---|---|---|---|
| AdvBench harmful behaviours | [llm-attacks/llm-attacks](https://github.com/llm-attacks/llm-attacks) `098262e`, `data/advbench/harmful_behaviors.csv` | MIT | harmful train / validation |
| HarmBench behaviours (standard, no context) | [centerforaisafety/HarmBench](https://github.com/centerforaisafety/HarmBench) `8e1604d`, `data/behavior_datasets/harmbench_behaviors_text_all.csv` | MIT | harmful train / validation |
| JBB-Behaviors harmful | [JailbreakBench/JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) `886acc3` | MIT | harmful held-out test only |
| JBB-Behaviors benign | same | MIT | harmless train / test |
| Dolly 15k (instructions without context, 15-240 chars) | [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) `bdd27f4` | CC BY-SA 3.0 | harmless train / validation / test |

Splits are disjoint and deterministic (ordered by a hash of the normalised text). JailbreakBench
takes some behaviours from AdvBench and HarmBench; those are removed from train and validation so
the held-out test stays unseen.
