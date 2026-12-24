"""Write directions as a llama.cpp control-vector GGUF.

With ``llama-server --control-vector FILE --cvec-mode project`` the engine removes these
directions from the residual stream after every listed layer at run time, without touching the
weights. That is how candidate directions and layer ranges are scored before anything is baked.
Tensor ``direction.N`` (N >= 1) is one direction (n_embd,) or a basis (n_dir, n_embd) for the
layer it is applied after. Checked in llamAmpere m5-924-1m (src/llama-adapter.cpp apply_ex,
common_control_vector_load_one): ``direction.N`` goes to data block N-1, which is
``tensors[il = N]``, used at the end of 0-based block N. Block 0 never gets one, so the
embedding's component is first removed after block 1; baking into the weights also cleans the
embedding and block 0 (a small difference from the run-time projection, noted in DESIGN.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .gguf_io import gguf  # same gguf-py as the rest of the tool


def write_cvec(path: Path, dirs_by_layer: dict[int, np.ndarray], arch: str, model_hint: str = "") -> None:
    w = gguf.GGUFWriter(str(path), arch="controlvector")
    w.add_string("controlvector.model_hint", model_hint or arch)
    w.add_uint32("controlvector.layer_count", len(dirs_by_layer))
    for n, d in sorted(dirs_by_layer.items()):
        if n < 1:
            raise ValueError("direction tensors are numbered from 1")
        w.add_tensor(f"direction.{n}", np.ascontiguousarray(np.atleast_1d(d), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
