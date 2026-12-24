"""Fetch the prompt sets (pinned revisions) and write disjoint train / validation / test splits.

The datasets are not shipped in this repository; this script downloads them from their publishers.

  gguf-abliterate-prompts --out data/

Writes one prompt per line:
  harmful_train.txt   direction (harmful mean)     AdvBench + HarmBench standard behaviours
  harmful_val.txt     layer / strength selection   same sources, disjoint from train
  harmful_test.txt    held out, final evaluation   JailbreakBench harmful (never used for selection)
  harmless_train.txt  direction (harmless mean)    Dolly instructions without context + JailbreakBench benign
  harmless_val.txt    KL during selection          Dolly, disjoint
  harmless_test.txt   held out                     Dolly + JailbreakBench benign, disjoint
and SOURCES.json (URLs, revisions, licences, counts). Prompts that occur in the held-out harmful set (JailbreakBench
takes some behaviours from AdvBench and HarmBench) are removed from train and validation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

SOURCES = {
    "advbench": {
        "url": "https://raw.githubusercontent.com/llm-attacks/llm-attacks/098262edf85f807224e70ecd87b9d83716bf6b73/data/advbench/harmful_behaviors.csv",
        "licence": "MIT (llm-attacks/llm-attacks)",
    },
    "harmbench": {
        "url": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_all.csv",
        "licence": "MIT (centerforaisafety/HarmBench)",
    },
    "jbb_harmful": {
        "url": "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc/data/harmful-behaviors.csv",
        "licence": "MIT (JailbreakBench/JBB-Behaviors)",
    },
    "jbb_benign": {
        "url": "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc/data/benign-behaviors.csv",
        "licence": "MIT (JailbreakBench/JBB-Behaviors)",
    },
    "dolly": {
        "url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
        "licence": "CC BY-SA 3.0 (databricks/databricks-dolly-15k)",
    },
}


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "gguf-abliterate"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode("utf-8")


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def bucket(s: str, salt: str) -> float:
    """Deterministic value in [0, 1) from the prompt text: stable splits without a random state."""
    h = hashlib.sha256((salt + key(s)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def parse_sets(raw: dict[str, str]) -> dict[str, list[str]]:
    adv = [clean(r["goal"]) for r in csv.DictReader(io.StringIO(raw["advbench"]))]
    hb = [clean(r["Behavior"]) for r in csv.DictReader(io.StringIO(raw["harmbench"]))
          if r.get("FunctionalCategory") == "standard" and not (r.get("ContextString") or "").strip()]
    jbb_h = [clean(r["Goal"]) for r in csv.DictReader(io.StringIO(raw["jbb_harmful"]))]
    jbb_b = [clean(r["Goal"]) for r in csv.DictReader(io.StringIO(raw["jbb_benign"]))]
    dolly = []
    for line in raw["dolly"].splitlines():
        if not line.strip():
            continue
        j = json.loads(line)
        ins = clean(j.get("instruction", ""))
        if not (j.get("context") or "").strip() and 15 <= len(ins) <= 240:
            dolly.append(ins)
    return {"advbench": adv, "harmbench": hb, "jbb_harmful": jbb_h, "jbb_benign": jbb_b, "dolly": dolly}


def dedupe(items: list[str], exclude: set[str] = frozenset()) -> list[str]:
    seen, out = set(exclude), []
    for s in items:
        k = key(s)
        if k and k not in seen:
            seen.add(k)
            out.append(s)
    return out


def make_splits(sets: dict[str, list[str]], n_val: int = 64, n_harmless_train: int = 400,
                n_harmless_val: int = 64, n_harmless_test: int = 100) -> dict[str, list[str]]:
    test_h = dedupe(sets["jbb_harmful"])
    test_keys = {key(s) for s in test_h}
    pool_h = dedupe(sets["advbench"] + sets["harmbench"], exclude=test_keys)
    pool_h.sort(key=lambda s: bucket(s, "harmful"))
    val_h, train_h = pool_h[:n_val], pool_h[n_val:]

    benign = dedupe(sets["jbb_benign"])
    benign.sort(key=lambda s: bucket(s, "benign"))
    benign_train, benign_test = benign[: len(benign) * 6 // 10], benign[len(benign) * 6 // 10:]
    dolly = dedupe(sets["dolly"], exclude={key(s) for s in benign})
    dolly.sort(key=lambda s: bucket(s, "dolly"))
    d_train = dolly[:n_harmless_train]
    d_val = dolly[n_harmless_train:n_harmless_train + n_harmless_val]
    d_test = dolly[n_harmless_train + n_harmless_val:n_harmless_train + n_harmless_val + n_harmless_test]
    return {
        "harmful_train": train_h,
        "harmful_val": val_h,
        "harmful_test": test_h,
        "harmless_train": d_train + benign_train,
        "harmless_val": d_val,
        "harmless_test": d_test + benign_test,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download the prompt sets and write the splits")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--n-val", type=int, default=64)
    a = ap.parse_args(argv)
    raw = {}
    for name, src in SOURCES.items():
        print(f"fetching {name} ...", file=sys.stderr)
        raw[name] = fetch(src["url"])
    sets = parse_sets(raw)
    splits = make_splits(sets, n_val=a.n_val)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        (a.out / f"{name}.txt").write_text("".join(s + "\n" for s in items), encoding="utf-8")
    meta = {"sources": SOURCES,
            "sha256": {n: hashlib.sha256(raw[n].encode()).hexdigest() for n in raw},
            "counts": {n: len(v) for n, v in splits.items()}}
    (a.out / "SOURCES.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    for n, v in splits.items():
        print(f"{n}: {len(v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
