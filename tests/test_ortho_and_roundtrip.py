"""CPU tests: orthogonalisation removes the component; a rewrite keeps untouched tensors byte-identical."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from gguf_abliterate.arch import writer_orientation
from gguf_abliterate.bake import make_transform
from gguf_abliterate.gguf_io import GGMLQuantizationType, GGUFReader, gguf, rewrite
from gguf_abliterate.ortho import ablate_rows_are_outputs, ablate_rows_are_residual, orthonormal_basis

N_EMBD = 64
RNG = np.random.default_rng(1234)


def unit(n):
    v = RNG.standard_normal(n)
    return v / np.linalg.norm(v)


def test_writer_output_loses_the_direction():
    d = unit(N_EMBD)
    w = RNG.standard_normal((N_EMBD, 96)).astype(np.float32)        # (out=n_embd, in)
    w2 = ablate_rows_are_outputs(w, d[None, :])
    x = RNG.standard_normal((96, 50))
    assert np.abs(d @ (w2 @ x)).max() < 1e-4                          # nothing it writes has a d component
    # the part orthogonal to d is unchanged
    p = np.eye(N_EMBD) - np.outer(d, d)
    assert np.allclose(p @ w, p @ w2, atol=1e-5)


def test_embedding_rows_lose_the_direction_and_basis_works():
    b = orthonormal_basis(np.stack([unit(N_EMBD), unit(N_EMBD), np.zeros(N_EMBD)]))
    assert b.shape == (2, N_EMBD)
    e = RNG.standard_normal((200, N_EMBD)).astype(np.float32)          # rows are residual vectors
    e2 = ablate_rows_are_residual(e, b)
    assert np.abs(e2 @ b.T).max() < 1e-4


def test_norm_preserving_keeps_column_norms():
    d = unit(N_EMBD)
    w = RNG.standard_normal((N_EMBD, 32)).astype(np.float32)
    w2 = ablate_rows_are_outputs(w, d[None, :], norm_preserving=True)
    assert np.allclose(np.linalg.norm(w2, axis=0), np.linalg.norm(w, axis=0), rtol=1e-4)
    assert np.abs(d @ (w2 / np.linalg.norm(w2, axis=0))).max() < 1e-4


def _make_tiny(path):
    """A tiny nemochonk-shaped GGUF: writers in Q8_0, an 'expert' in MXFP4, an F32 norm."""
    w = gguf.GGUFWriter(str(path), arch="nemochonk")
    w.add_uint32("nemochonk.embedding_length", N_EMBD)
    w.add_string("general.name", "tiny")
    tensors = {
        "token_embd.weight": (RNG.standard_normal((100, N_EMBD)), GGMLQuantizationType.Q8_0),
        "blk.0.attn_output.weight": (RNG.standard_normal((N_EMBD, 128)), GGMLQuantizationType.Q8_0),
        "blk.0.ffn_latent_up.weight": (RNG.standard_normal((N_EMBD, 32)), GGMLQuantizationType.Q8_0),
        "blk.0.ffn_down_exps.weight": (RNG.standard_normal((4, 32, 64)), GGMLQuantizationType.MXFP4),
        "blk.0.attn_norm.weight": (RNG.standard_normal(N_EMBD), GGMLQuantizationType.F32),
    }
    for name, (vals, qt) in tensors.items():
        vals = vals.astype(np.float32)
        if qt == GGMLQuantizationType.F32:
            w.add_tensor(name, vals)
        else:
            q = gguf.quants.quantize(vals, qt)
            w.add_tensor(name, q, raw_dtype=qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _raw(path):
    r = GGUFReader(str(path))
    return {t.name: (t.tensor_type, hashlib.sha256(np.asarray(t.data).tobytes()).hexdigest(), t) for t in r.tensors}, r


def test_rewrite_changes_only_writers_and_removes_direction(tmp_path):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    _make_tiny(src)
    d = unit(N_EMBD)
    tr = make_transform("nemochonk", {"global": d[None, :]}, norm_preserving=False)
    changed = rewrite(src, dst, select=lambda n: writer_orientation("nemochonk", n) is not None, transform=tr)
    assert sorted(changed) == ["blk.0.attn_output.weight", "blk.0.ffn_latent_up.weight", "token_embd.weight"]

    a, ra = _raw(src)
    b, rb = _raw(dst)
    assert list(a) == list(b)                                       # same tensors, same order
    for name in ("blk.0.ffn_down_exps.weight", "blk.0.attn_norm.weight"):
        assert a[name][1] == b[name][1], name                        # byte-identical
    for name in changed:
        assert a[name][0] == b[name][0]                             # same quant type
        assert a[name][2].data.nbytes == b[name][2].data.nbytes     # same size, offsets keep

    # metadata copied
    assert rb.get_field("general.name").contents() == "tiny"
    assert rb.get_field("nemochonk.embedding_length").contents() == N_EMBD

    # direction removed up to Q8_0 rounding; compare with what was there before
    deq = gguf.quants.dequantize
    wo_old = deq(np.asarray(a["blk.0.attn_output.weight"][2].data), GGMLQuantizationType.Q8_0)
    wo_new = deq(np.asarray(b["blk.0.attn_output.weight"][2].data), GGMLQuantizationType.Q8_0)
    before = np.abs(d @ wo_old).mean()
    after = np.abs(d @ wo_new).mean()
    assert after < 0.05 * before, (before, after)
    e_old = deq(np.asarray(a["token_embd.weight"][2].data), GGMLQuantizationType.Q8_0)
    e_new = deq(np.asarray(b["token_embd.weight"][2].data), GGMLQuantizationType.Q8_0)
    assert np.abs(e_new @ d).mean() < 0.05 * np.abs(e_old @ d).mean()


def test_rewrite_with_no_change_is_byte_identical(tmp_path):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    _make_tiny(src)
    changed = rewrite(src, dst, select=lambda n: True, transform=lambda v, w: None)
    assert changed == []
    assert src.read_bytes() == dst.read_bytes()


def test_unwritable_type_is_refused():
    from gguf_abliterate.gguf_io import to_type
    with pytest.raises(ValueError):
        to_type(np.zeros((1, 256), np.float32), GGMLQuantizationType.Q4_K)
