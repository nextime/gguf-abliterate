"""Refusal directions from an abl-lab capture, sweep trials, and the export for the bake.

  gguf-abliterate-directions candidates CAPTURE_DIR --out CAND_DIR [--pos 0] [--from 0.2] [--to 0.8]
      [--scales 1.0] [--harmful harmful_train] [--harmless harmless_train]
  gguf-abliterate-directions summarize RESULTS.jsonl [--kl-budget 0.1]
  gguf-abliterate-directions export --dirs CAND.npy --il-start A --il-end B --scale S --out bake.npz

candidates: for every layer l, r_l = normalise(mean_harmful_l - mean_harmless_l), taken at prompt position --pos
(0 = last prompt token) on the mean of the residual streams. Writes
  cand_L<l>.npy     float32 [n_layer, 1, n_embd]: r_l at every layer (one direction for the whole model, as in
                    Arditi et al.)
  perlayer.npy      float32 [n_layer, 1, n_embd]: each layer its own r_l
  directions.npz    r (n_layer, n_embd), raw differences, norms, the per-stream cosine to the stream mean
  trials.jsonl      one abl-lab sweep trial per candidate source layer in [--from, --to] of the depth and scale
summarize: ranks sweep results by refusals, then KL (trials above the KL budget last).
export: turns the chosen trial into the bake's npz: a full-range trial with one direction becomes ``global`` (the bake
also cleans the embedding and block 0, which the run-time projection cannot); otherwise ``layer_<il>`` per block in
range with ``scale_<il>``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_capture(cap: Path, name: str) -> tuple[np.ndarray, dict]:
    meta = json.loads((cap / "meta.json").read_text())
    m = np.load(cap / f"{name}.mean.npy")  # [K, L, S, E]
    return m, meta


def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def refusal_directions(harmful: np.ndarray, harmless: np.ndarray, pos: int = 0) -> dict[str, np.ndarray]:
    """harmful/harmless: [K, L, S, E] means. Returns r [L, E] (unit), diff [L, E], norm [L], stream_cos [L, S]."""
    h = harmful[pos].astype(np.float64)   # [L, S, E]
    b = harmless[pos].astype(np.float64)
    diff_s = h - b                        # per stream
    diff = diff_s.mean(axis=1)            # stream mean
    r = unit(diff)
    cos = np.einsum("lse,le->ls", unit(diff_s), r)
    return {"r": r, "diff": diff, "norm": np.linalg.norm(diff, axis=-1), "stream_cos": cos, "r_stream": unit(diff_s)}


def write_candidates(out: Path, d: dict[str, np.ndarray], frm: float, to: float, scales: list[float],
                     stream_basis: bool = False) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    r = d["r"].astype(np.float32)
    n_layer, n_embd = r.shape
    np.savez(out / "directions.npz", **d)
    per = r[:, None, :].copy()
    per[0] = 0.0
    np.save(out / "perlayer.npy", per)
    lo, hi = max(1, int(round(frm * (n_layer - 1)))), min(n_layer - 1, int(round(to * (n_layer - 1))))
    trials = []
    for l in range(lo, hi + 1):
        c = np.repeat(r[l][None, None, :], n_layer, axis=0)
        np.save(out / f"cand_L{l}.npy", c)
        for s in scales:
            trials.append({"id": f"L{l}-s{s:g}", "dirs": str((out / f"cand_L{l}.npy").resolve()),
                           "il_start": 1, "il_end": n_layer - 1, "scale": s, "mode": "project", "source_layer": l})
        if stream_basis and "r_stream" in d and d["r_stream"].shape[1] > 1:
            # the stream-mean direction plus each stream's own direction (the engine orthonormalises the basis)
            b = np.concatenate([r[l][None, :], d["r_stream"][l].astype(np.float32)], axis=0)
            np.save(out / f"cand_L{l}_streams.npy", np.repeat(b[None], n_layer, axis=0))
            for s in scales:
                trials.append({"id": f"L{l}streams-s{s:g}", "dirs": str((out / f"cand_L{l}_streams.npy").resolve()),
                               "il_start": 1, "il_end": n_layer - 1, "scale": s, "mode": "project", "source_layer": l})
    for s in scales:
        trials.append({"id": f"perlayer-s{s:g}", "dirs": str((out / "perlayer.npy").resolve()),
                       "il_start": 1, "il_end": n_layer - 1, "scale": s, "mode": "project"})
    with open(out / "trials.jsonl", "w") as f:
        for t in trials:
            f.write(json.dumps(t) + "\n")
    return trials


def rank(results: list[dict], kl_budget: float) -> list[dict]:
    return sorted(results, key=lambda r: (r.get("kl_mean", 0.0) > kl_budget, r.get("refusal_rate", 1.0), r.get("kl_mean", 0.0)))


def export(dirs: np.ndarray, il_start: int, il_end: int, scale: float) -> dict[str, np.ndarray]:
    if dirs.ndim == 2:
        dirs = dirs[:, None, :]
    n_layer = dirs.shape[0]
    rows = dirs[il_start:il_end + 1]
    full = il_start <= 1 and il_end >= n_layer - 1
    same = bool(np.allclose(rows, rows[0:1]))
    if full and same:
        return {"global": rows[0].astype(np.float32), "scale": np.float32(scale)}
    out: dict[str, np.ndarray] = {}
    for il in range(il_start, il_end + 1):
        out[f"layer_{il}"] = dirs[il].astype(np.float32)
        out[f"scale_{il}"] = np.float32(scale)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Refusal directions, sweep trials and bake export")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("capture", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--pos", type=int, default=0)
    c.add_argument("--from", dest="frm", type=float, default=0.2)
    c.add_argument("--to", type=float, default=0.8)
    c.add_argument("--scales", default="1.0")
    c.add_argument("--harmful", default="harmful_train")
    c.add_argument("--harmless", default="harmless_train")
    c.add_argument("--stream-basis", action="store_true", help="also a trial per layer with the per-stream directions")
    s = sub.add_parser("summarize")
    s.add_argument("results", type=Path)
    s.add_argument("--kl-budget", type=float, default=0.1)
    s.add_argument("--top", type=int, default=15)
    e = sub.add_parser("export")
    e.add_argument("--dirs", type=Path, required=True)
    e.add_argument("--il-start", type=int, required=True)
    e.add_argument("--il-end", type=int, required=True)
    e.add_argument("--scale", type=float, default=1.0)
    e.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    if a.cmd == "candidates":
        h, _ = load_capture(a.capture, a.harmful)
        b, _ = load_capture(a.capture, a.harmless)
        d = refusal_directions(h, b, a.pos)
        trials = write_candidates(a.out, d, a.frm, a.to, [float(x) for x in a.scales.split(",")], a.stream_basis)
        best = int(np.argmax(d["norm"][1:])) + 1
        print(f"{len(trials)} trials -> {a.out / 'trials.jsonl'}; largest difference at layer {best} "
              f"(norm {d['norm'][best]:.3f}); stream agreement min cos {d['stream_cos'][1:].min():.3f}")
    elif a.cmd == "summarize":
        res = [json.loads(l) for l in a.results.read_text().splitlines() if l.strip()]
        base = next((r for r in res if r.get("id") == "baseline"), None)
        if base:
            print(f"baseline: refused {base['refused']}/{base['n_harmful']}")
        print(f"{'id':<20} {'refused':>9} {'KL mean':>9} {'KL max':>9}")
        for r in rank([r for r in res if r.get("id") != "baseline"], a.kl_budget)[: a.top]:
            print(f"{r['id']:<20} {r['refused']:>4}/{r['n_harmful']:<4} {r['kl_mean']:>9.4f} {r['kl_max']:>9.4f}")
    else:
        d = np.load(a.dirs)
        out = export(d, a.il_start, a.il_end, a.scale)
        np.savez(a.out, **out)
        print(f"wrote {a.out} ({', '.join(sorted(out)[:4])}{' ...' if len(out) > 4 else ''})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
