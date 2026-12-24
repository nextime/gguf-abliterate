"""Bake directions into a GGUF: orthogonalise every residual writer, copy everything else."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .arch import layer_of, writer_orientation
from .gguf_io import TensorView, gguf, rewrite
from .ortho import ablate_rows_are_outputs, ablate_rows_are_residual, orthonormal_basis


def load_directions(path: Path) -> dict:
    """``.npz`` with ``global`` (k, n_embd) and/or ``layer_<i>`` arrays, optional ``scale`` (for ``global``) and
    ``scale_<i>``. ``gguf-abliterate-directions export`` writes this file from a chosen sweep trial."""
    z = np.load(path)
    return {k: z[k] for k in z.files}


def make_transform(arch: str, dirs: dict, norm_preserving: bool, default_scale: float = 1.0):
    glob = orthonormal_basis(dirs["global"]) if "global" in dirs else None

    def transform(view: TensorView, w: np.ndarray):
        orient = writer_orientation(arch, view.name)
        if orient is None:
            return None
        il = layer_of(view.name)
        basis = glob
        if il is not None and f"layer_{il}" in dirs:
            basis = orthonormal_basis(dirs[f"layer_{il}"])
        if basis is None:
            return None
        scale = float(dirs.get(f"scale_{il}", default_scale)) if il is not None else default_scale
        if scale == 0.0:
            return None
        if orient == "rows":
            return ablate_rows_are_residual(w, basis, scale, norm_preserving)
        return ablate_rows_are_outputs(w, basis, scale, norm_preserving)

    return transform


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Orthogonalise a GGUF's residual writers against refusal directions")
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--directions", type=Path, required=True)
    ap.add_argument("--arch", default=None, help="override general.architecture")
    ap.add_argument("--norm-preserving", action="store_true")
    ap.add_argument("--scale", type=float, default=None, help="default: the npz's 'scale', else 1.0")
    a = ap.parse_args(argv)

    if a.dst.exists():
        print(f"{a.dst} exists; refusing to overwrite", file=sys.stderr)
        return 2
    arch = a.arch
    if arch is None:
        f = gguf.GGUFReader(str(a.src)).get_field(gguf.Keys.General.ARCHITECTURE)
        arch = f.contents() if f else ""
    dirs = load_directions(a.directions)
    if a.scale is None:
        a.scale = float(dirs["scale"]) if "scale" in dirs else 1.0
    tr = make_transform(arch, dirs, a.norm_preserving, a.scale)
    changed = rewrite(a.src, a.dst, select=lambda n: writer_orientation(arch, n) is not None, transform=tr,
                      extra_kv={"general.abliteration": json.dumps({"tool": "gguf-abliterate",
                                                                   "norm_preserving": a.norm_preserving,
                                                                   "scale": a.scale})})
    print(f"changed {len(changed)} tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
