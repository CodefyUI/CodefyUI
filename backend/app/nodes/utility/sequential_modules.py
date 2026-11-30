"""Sequential-compatible wrappers for modules ``nn.Sequential`` can't chain.

Some torch layers do not fit a plain feed-forward chain: ``nn.LSTM`` returns
``(output, hidden)``, ``nn.MultiheadAttention`` wants three tensors, and there
is no stock layer for "reshape" or "take the CLS token". Each class here wraps
one of those into the single-tensor-in, single-tensor-out shape the layer
editor's graph builder assumes.

**Why these are here rather than in ``sequential_node.py`` (#283).** They used
to be *function-local* classes, defined inside a ``__new__`` on a private
wrapper in that module and all confusingly named ``Mod``. That made
``ModelSaver(save_mode="full_model")`` impossible for any graph using one:

    AttributeError: Can't pickle local object 'Reshape.__new__.<locals>.Mod'

Pickle stores a class by NAME -- module plus qualified name -- and a class
created inside a function has no name anyone can import it back by. So the
mode failed by construction on exactly these layers, with an internal message
naming an implementation detail, which is the same complaint #222 made about
the loader.

The closure turned out to be incidental. Nothing was captured from the
enclosing scope: every one of them already took its configuration through
``__init__`` arguments, and the only enclosing name they used was ``nn``
itself. The classes were nested to keep ``import torch`` off
``sequential_node``'s import path, which matters -- torch is seconds of
startup cost and the node registry imports every node module to read its
metadata. A separate module preserves that exactly: ``torch`` is imported at
the top HERE, and ``_build_layer`` imports this module inside the function
body, so nothing pays for torch until a model is actually built. That is the
same arrangement ``graph_model`` already uses.

For a while this bought only half a round trip: the SAVE succeeded, and
``ModelLoader(load_mode="full_model")`` then refused the file, because that
path reads under torch's restricted unpickler widened to ``torch.nn``'s own
classes only (#222) and these are not torch's -- neither is
``GraphModelModule``, which every layer-editor model is. #288 decided the other
way and closed the loop: all seven classes here are named in
``_CODEFYUI_MODULE_CLASSES`` (``model_loader_node``) and load back. Being
module-scope is what makes that possible at all -- an allowlist admits a class
by NAME, and a function-local class has none.

The two transformer blocks needed one more thing, added in #288's 2026-08-12
follow-up: ``nn.TransformerEncoderLayer`` stores its activation as a plain
``F.relu`` ATTRIBUTE, and while the allowlist held classes only, these two were
admitted and still refused for something a level below them. The two activation
functions are named in ``_TORCH_FUNCTION_NAMES`` now, so "all seven load back"
is finally true of all seven.

Which means the audit recorded next to that list applies to this file, and it
has two halves. A ``__reduce__`` or a ``__setstate__`` added to any class here
would turn a name on an allowlist into a code path. And because torch's
restricted unpickler implements REDUCE as ``func(*args)`` for an allowed global,
a crafted file can call these CONSTRUCTORS with arguments it chose -- so an
``__init__`` here must stay free of filesystem, network and global-state effects
(the ``shape`` string ``Reshape`` parses is file-controlled). A test in
``test_model_saver_loader_node.py`` fails if either half breaks; read the
comment above ``_CODEFYUI_MODULE_CLASSES`` before changing an ``__init__``.

Attribute names are load-bearing: they are the ``state_dict`` key prefixes
(``encoder.``, ``lstm.``, ``attn.`` ...). Renaming one silently invalidates
every checkpoint saved before the rename.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


#: Recurrent wrappers default to ``batch_first``. Inside a layer-editor model
#: the input always arrives from a DataLoader, which yields ``(batch, seq,
#: feature)`` -- torch's ``batch_first=False`` default would read that as
#: ``(seq, batch, feature)`` and silently transpose the two, training a model
#: on nonsense with no error anywhere. The layer editor's param form is
#: int/float only, so this cannot be a checkbox; it is the default instead,
#: and an explicit ``batch_first`` in the layer spec still wins.
def _batch_first(kwargs: dict) -> dict:
    return {"batch_first": True, **kwargs}


class Reshape(nn.Module):
    """Reshape a tensor, excluding the batch dimension.

    *shape* is the comma-separated spelling the layer editor stores, e.g.
    ``"64,7,7"``. Parsed here rather than by the caller so the module keeps
    the exact configuration it was given.
    """

    def __init__(self, shape: str):
        super().__init__()
        self._shape = [int(d) for d in shape.split(",")]

    def forward(self, x):
        return x.view(x.size(0), *self._shape)


class SelectIndex(nn.Module):
    """Select a single index along a dimension (e.g. the CLS token)."""

    def __init__(self, dim: int = 1, index: int = 0):
        super().__init__()
        self._dim = dim
        self._index = index

    def forward(self, x):
        return x.select(self._dim, self._index)


class TransformerEncoderBlock(nn.Module):
    """``nn.TransformerEncoder``, batch-first, as a one-in/one-out layer."""

    def __init__(self, d_model: int, nhead: int, num_layers: int = 1, dim_feedforward: int = 2048):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x):
        return self.encoder(x)


class TransformerDecoderBlock(nn.Module):
    """``nn.TransformerDecoder`` in self-attention mode (memory is the input).

    With ``causal`` (the default) position ``i`` reads only positions ``<= i``,
    in self-attention and in the cross-attention over its own input, so the
    block can sit in a next-token language model without seeing the token it
    is asked to predict.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int = 1,
        dim_feedforward: int = 2048,
        causal: bool = True,
    ):
        super().__init__()
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self._causal = bool(causal)

    def forward(self, x):
        # A block pickled before ``causal`` existed has no ``_causal``; it
        # loads as causal, like a new one.
        if not getattr(self, "_causal", True):
            return self.decoder(x, x)
        mask = nn.Transformer.generate_square_subsequent_mask(
            x.shape[-2], device=x.device, dtype=x.dtype,
        )
        return self.decoder(
            x, x, tgt_mask=mask, memory_mask=mask, tgt_is_causal=True, memory_is_causal=True,
        )


class RMSNormFallback(nn.Module):
    """``nn.RMSNorm`` for a torch that lacks it (it arrived in 2.4).

    Written to give the same numbers as ``nn.RMSNorm`` in torch 2.11 and
    2.14 (the tests compare them bit for bit): ``x / sqrt(mean(x^2) + eps)``
    over the trailing ``normalized_shape`` dims, computed in float32 for
    float16 and bfloat16 input (squaring 300 in float16 overflows) and cast
    back before ``* weight``; ``eps=None`` means the machine epsilon of that
    computation dtype; an input whose trailing dims differ from
    ``normalized_shape`` is refused with torch's message. The parameter is
    named ``weight`` as in ``nn.RMSNorm``, so a state dict moves between
    the two unchanged.
    """

    def __init__(self, normalized_shape, eps: float | None = None,
                 elementwise_affine: bool = True):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(int(d) for d in normalized_shape)
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        else:
            self.register_parameter("weight", None)

    def forward(self, x):
        shape = self.normalized_shape
        if x.dim() < len(shape) or tuple(x.shape[x.dim() - len(shape):]) != shape:
            raise RuntimeError(
                f"Given normalized_shape={list(shape)}, expected input with shape "
                f"[*{', '.join(str(d) for d in shape)}], but got input of size{list(x.shape)}")
        dims = tuple(range(-len(shape), 0))
        compute = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        xc = x.to(compute)
        eps = self.eps if self.eps is not None else torch.finfo(compute).eps
        y = xc * torch.rsqrt(xc.pow(2).mean(dim=dims, keepdim=True) + eps)
        if self.weight is not None:
            y = y * self.weight
        return y.to(x.dtype)


def make_rms_norm(normalized_shape, eps: float | None = None,
                  elementwise_affine: bool = True) -> nn.Module:
    """``nn.RMSNorm`` when this torch has it, else :class:`RMSNormFallback`."""
    cls = getattr(nn, "RMSNorm", None) or RMSNormFallback
    return cls(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)


class LSTMBlock(nn.Module):
    """``nn.LSTM`` returning only the output tensor (drops the hidden state)."""

    def __init__(self, **kwargs):
        super().__init__()
        self.lstm = nn.LSTM(**_batch_first(kwargs))

    def forward(self, x):
        out, _ = self.lstm(x)
        return out


class RNNBlock(nn.Module):
    """``nn.RNN`` returning only the output tensor (drops the hidden state).

    The plain-tanh recurrent layer, the sibling ``LSTMBlock`` and ``GRUBlock``
    were missing. Without it a layer-editor model could use the two *gated*
    cells and not the ungated one they exist to improve on -- so the
    controlled comparison that motivates gating at all (same graph, same
    data, same seed, swap the recurrent layer) could not be built here.
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.rnn = nn.RNN(**_batch_first(kwargs))

    def forward(self, x):
        out, _ = self.rnn(x)
        return out


class GRUBlock(nn.Module):
    """``nn.GRU`` returning only the output tensor (drops the hidden state)."""

    def __init__(self, **kwargs):
        super().__init__()
        self.gru = nn.GRU(**_batch_first(kwargs))

    def forward(self, x):
        out, _ = self.gru(x)
        return out


class MultiHeadAttentionBlock(nn.Module):
    """``nn.MultiheadAttention`` in self-attention mode, weights discarded.

    ``causal`` (off by default, since an encoder-style block wants every
    position) masks position ``i`` to positions ``<= i``.
    """

    def __init__(self, embed_dim: int, num_heads: int, causal: bool = False):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self._causal = bool(causal)

    def forward(self, x):
        # A block pickled before ``causal`` existed has no ``_causal`` and
        # was not causal, so it loads that way.
        if not getattr(self, "_causal", False):
            out, _ = self.attn(x, x, x)
            return out
        mask = nn.Transformer.generate_square_subsequent_mask(
            x.shape[-2], device=x.device, dtype=x.dtype,
        )
        out, _ = self.attn(x, x, x, attn_mask=mask, is_causal=True, need_weights=False)
        return out


def _sinusoidal_table(max_len: int, d_model: int) -> torch.Tensor:
    """``PE(pos, 2i) = sin(pos / 10000^(2i/d))``, ``PE(pos, 2i+1) = cos(...)``.

    The formula ``PositionalEncodingNode._sinusoidal_pe`` uses; a test holds
    the two equal. Not imported from there so this module's constructors
    stay free of import side effects (see the audit note above).
    """
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term[: pe[:, 0::2].shape[1]])
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe


class PositionalEncodingBlock(nn.Module):
    """Add a position code to ``(batch, seq, d_model)`` or ``(seq, d_model)``.

    Sinusoidal by default (Vaswani et al. 2017), kept as a non-persistent buffer so it
    follows the module across devices without entering the state dict.
    ``learned`` swaps it for a trainable ``(max_len, d_model)`` table.
    """

    def __init__(self, d_model: int, max_len: int = 512, learned: bool = False):
        super().__init__()
        self._max_len = int(max_len)
        if learned:
            self.pe = nn.Parameter(torch.randn(self._max_len, d_model) * 0.02)
        else:
            self.register_buffer("pe", _sinusoidal_table(self._max_len, d_model), persistent=False)

    def forward(self, x):
        seq = x.shape[-2]
        if seq > self._max_len:
            raise ValueError(
                f"PositionalEncoding: sequence length {seq} exceeds max_len={self._max_len}; "
                f"raise max_len on the layer."
            )
        return x + self.pe[:seq].to(dtype=x.dtype)
