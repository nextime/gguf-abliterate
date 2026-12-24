"""Which tensors write into the residual stream, per architecture.

For each architecture: a list of (regex, orientation). ``"out"`` means the tensor is a writer
stored as (out=n_embd, in) in numpy order (ggml {in, n_embd}); ``"rows"`` means its rows are
residual vectors (ggml {n_embd, n_rows}), e.g. the token embedding.

nemochonk (Mistral 5 Nano): three hyper-connection residual streams. Each block reads a
weighted sum of the streams and writes ``mix @ streams + w_s * update``; the mix acts across the
streams only, so a direction absent from the embedding and from every ``update`` stays absent
from all three streams. The routed experts work in a 768-wide latent and reach the residual only
through ``ffn_latent_up``, so the 512 MXFP4 experts are never changed.
"""

from __future__ import annotations

import re

WRITERS: dict[str, list[tuple[str, str]]] = {
    "nemochonk": [
        (r"^token_embd\.weight$", "rows"),
        (r"^blk\.\d+\.attn_output\.weight$", "out"),       # attention and gated-delta layers
        (r"^blk\.\d+\.ffn_down\.weight$", "out"),          # dense FFN layers
        (r"^blk\.\d+\.ffn_down_shexp\.weight$", "out"),    # shared expert
        (r"^blk\.\d+\.ffn_latent_up\.weight$", "out"),     # routed experts, after the latent
        (r"^blk\.\d+\.nextn\.eh_proj\.weight$", "out"),    # MTP file only
    ],
}

# plain pre-norm decoders: the embedding, attention output and FFN down projection write the residual
# (used for the small models of the end-to-end test; MoE variants have their own expert tensors)
_DENSE = [
    (r"^token_embd\.weight$", "rows"),
    (r"^blk\.\d+\.attn_output\.weight$", "out"),
    (r"^blk\.\d+\.ffn_down\.weight$", "out"),
]
for _a in ("llama", "qwen2", "qwen3"):
    WRITERS[_a] = list(_DENSE)


def layer_of(name: str) -> int | None:
    m = re.match(r"^blk\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def writer_orientation(arch: str, name: str) -> str | None:
    for pat, orient in WRITERS.get(arch, []):
        if re.match(pat, name):
            return orient
    return None
