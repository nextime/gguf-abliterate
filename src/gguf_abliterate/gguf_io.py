"""Rewrite a GGUF file tensor by tensor, changing only the tensors a callback asks for.

Every other tensor is copied as its raw bytes (byte-identical), and every metadata field is
copied unchanged, so a model whose experts are not touched keeps them exactly. The input is
memory-mapped and the output written in tensor order, so RAM use stays around the size of the
largest tensor being changed, not the model.

``gguf`` must be the gguf-py of a llama.cpp tree that knows the file's quant types (for the
Mistral 5 Nano files: llamAmpere's gguf-py; set GGUF_PY to its directory or install it).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

if os.environ.get("GGUF_PY"):
    sys.path.insert(0, os.environ["GGUF_PY"])

import gguf  # noqa: E402
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter  # noqa: E402
from gguf.quants import dequantize, quantize  # noqa: E402

#: Types this tool can write back (dequantise -> change -> quantise). Others must be
#: re-quantised with llama-quantize, or written as Q8_0 with ``requant_as``.
WRITABLE = {
    GGMLQuantizationType.F32,
    GGMLQuantizationType.F16,
    GGMLQuantizationType.BF16,
    GGMLQuantizationType.Q8_0,
    GGMLQuantizationType.MXFP4,
}


@dataclass
class TensorView:
    name: str
    qtype: GGMLQuantizationType
    shape: tuple[int, ...]           # ggml order: ne0 (row length) first

    def numpy_shape(self) -> tuple[int, ...]:
        # GGUFReader can report trailing unit dims (e.g. [3072, 768, 1, 1]); drop them
        dims = list(self.shape)
        while len(dims) > 1 and dims[-1] == 1:
            dims.pop()
        return tuple(reversed(dims))


#: callback(view, dequantised float32 array in numpy order) -> new float32 array, or None to keep
Transform = Callable[[TensorView, np.ndarray], Optional[np.ndarray]]


def read_float(reader_tensor, qtype: GGMLQuantizationType) -> np.ndarray:
    data = np.asarray(reader_tensor.data)
    if qtype == GGMLQuantizationType.F32:
        return data.astype(np.float32, copy=True)
    return dequantize(data, qtype).astype(np.float32, copy=False)


def to_type(values: np.ndarray, qtype: GGMLQuantizationType) -> np.ndarray:
    if qtype not in WRITABLE:
        raise ValueError(f"cannot write {qtype.name}: requantise with llama-quantize or use a writable type")
    if qtype == GGMLQuantizationType.F32:
        return np.ascontiguousarray(values, dtype=np.float32)
    if qtype == GGMLQuantizationType.F16:
        return np.ascontiguousarray(values, dtype=np.float16)
    return quantize(np.ascontiguousarray(values, dtype=np.float32), qtype)


def rewrite(src: Path, dst: Path, select: Callable[[str], bool], transform: Transform,
            extra_kv: Optional[dict[str, str]] = None, progress: Optional[Callable[[str, bool], None]] = None) -> list[str]:
    """Copy ``src`` to ``dst``; tensors whose name passes ``select`` go through ``transform``.

    Returns the names of the tensors that were changed. A changed tensor keeps its type and shape,
    so the tensor table and offsets do not move.
    """
    reader = GGUFReader(str(src), "r")
    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = arch_field.contents() if arch_field else "llama"
    writer = GGUFWriter(str(dst), arch=arch, endianess=reader.endianess)

    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vtype, sub_type=sub)
    for k, v in (extra_kv or {}).items():
        writer.add_key_value(k, v, gguf.GGUFValueType.STRING)

    for t in reader.tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    changed: list[str] = []
    for t in reader.tensors:
        out = t.data
        if select(t.name):
            view = TensorView(t.name, t.tensor_type, tuple(int(x) for x in t.shape))
            vals = read_float(t, t.tensor_type).reshape(view.numpy_shape())
            new = transform(view, vals)
            if new is not None:
                q = to_type(new.reshape(view.numpy_shape()), t.tensor_type)
                if q.nbytes != t.data.nbytes:
                    raise RuntimeError(f"{t.name}: size changed {t.data.nbytes} -> {q.nbytes}")
                out = q.reshape(t.data.shape) if q.size == t.data.size else q
                changed.append(t.name)
        writer.write_tensor_data(np.asarray(out), tensor_endianess=reader.endianess)
        if progress:
            progress(t.name, bool(changed and changed[-1] == t.name))
    writer.close()
    return changed
