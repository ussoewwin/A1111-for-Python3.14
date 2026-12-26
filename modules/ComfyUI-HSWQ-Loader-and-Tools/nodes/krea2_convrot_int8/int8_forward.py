"""Krea2 ConvRot INT8 Linear forward (INT8-only).

Krea2 ConvRot INT8 layers run the stock MixedPrecision forward (comfy_kitchen
``int8_linear`` with online ConvRot activation rotation). The only Krea2-
specific part is the low-rank LoRA residual: INT8 8-bit requant rounds away
small LoRA deltas (step ~amax/127 vs delta ~0.1-0.8% amax), so the baked
residual is re-added on top of the stock forward output.

The convert_weight/set_weight ConvRot wraps that used to live here only ever
fired for ``_hswq_nvfp4_convrot``-armed layers (the retired Krea2 NVFP4 load
path); for INT8 layers they were pass-through, so they are removed - INT8
behaviour is unchanged (the old condition is False on every INT8 instance).

Never edits ComfyUI-master; installed via monkey-patch on MixedPrecision Linear.
"""
from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

_RESIDUAL_APPLIED = 0
_RESIDUAL_LOGGED_NAMES = set()
_RESIDUAL_LOG_MAX = 6
_RESIDUAL_COUNT_LOGGED = 0


def reset_int8_forward_stats() -> None:
    global _RESIDUAL_APPLIED, _RESIDUAL_LOGGED_NAMES, _RESIDUAL_COUNT_LOGGED
    _RESIDUAL_APPLIED = 0
    _RESIDUAL_LOGGED_NAMES = set()
    _RESIDUAL_COUNT_LOGGED = 0


# Back-compat alias (comfy_quant_int8 imports this name).
reset_int8_lora_log_counters = reset_int8_forward_stats


def int8_forward_stats() -> dict:
    return {
        "residual_applied": _RESIDUAL_APPLIED,
        "residual_layers_logged": len(_RESIDUAL_LOGGED_NAMES),
    }


def _add_krea2_lora_residual(module, inp, out):
    """Add the baked low-rank LoRA residual to a stock-path output.

    Residual terms are stored in the ORIGINAL weight basis (LoRA file basis).
    Layer output is always in the original basis (ConvRot rotation is internal
    and Hadamard-orthogonal), so the add is valid on every path (stock forward).
    Cheap: ~2*rank/out_features extra FLOPs.

    The residual is accumulated in token chunks: for a long-context edit
    (krea2edit: ~41k tokens, mlp out 16384 -> 1.28 GB per term) a full
    (tokens, out) term plus the accumulated residual plus the stock output
    exhausted the cudaMallocAsync pool and aborted the process. Chunking keeps
    only (CHUNK, out) terms alive; per-chunk norms are used for the log line
    (the ratio is the same quantity, up to float rounding in the summary).
    """
    global _RESIDUAL_APPLIED, _RESIDUAL_LOGGED_NAMES, _RESIDUAL_COUNT_LOGGED
    res = getattr(module, "_hswq_krea2_lora_res", None)
    if res is None or out is None:
        return out
    _RESIDUAL_APPLIED += 1
    dev = inp.device
    dt = getattr(inp, "dtype", None)
    if dt is None:
        return out
    cache = getattr(module, "_hswq_krea2_lora_res_gpu", None)
    if cache is None or cache[0] != dev or cache[1] != dt:
        cache = (
            dev,
            dt,
            [
                (
                    item[0].to(device=dev, dtype=dt),
                    item[1].to(device=dev, dtype=dt),
                    item[2],
                    item[3] if len(item) > 3 else None,
                    item[4] if len(item) > 4 else "lora",
                )
                for item in res
            ],
        )
        module._hswq_krea2_lora_res_gpu = cache
    in_dim = int(inp.shape[-1])
    # terms that can actually run (same skip rules as before, applied up front)
    terms = []
    for md, mu, sc, off, kind in cache[2]:
        if sc == 0.0:
            continue
        if kind == "lokr" or (
            int(md.shape[1]) != in_dim
            and int(mu.shape[1]) * int(md.shape[1]) == in_dim
        ):
            if int(mu.shape[1]) * int(md.shape[1]) != in_dim:
                continue
            terms.append((md, mu, sc, off, kind))
        else:
            if int(md.shape[1]) != in_dim or int(mu.shape[1]) != int(md.shape[0]):
                continue
            terms.append((md, mu, sc, off, kind))
    if not terms:
        return out

    inp2 = inp.reshape(-1, inp.shape[-1])
    out2 = out.reshape(-1, out.shape[-1])
    n_tok = int(inp2.shape[0])
    # keep (CHUNK, out) at ~64 MiB for out=16384 bf16
    _CHUNK = 2048
    _chunk = max(1, min(n_tok, _CHUNK))

    _name = getattr(module, "_hswq_krea2_lora_name", None) or "?"
    _do_log = (
        len(_RESIDUAL_LOGGED_NAMES) < _RESIDUAL_LOG_MAX
        and _name not in _RESIDUAL_LOGGED_NAMES
    )
    _res_norm2 = 0.0
    _out_norm2 = 0.0
    for s in range(0, n_tok, _chunk):
        e = min(s + _chunk, n_tok)
        xi = inp2[s:e]
        acc = None
        for md, mu, sc, off, kind in terms:
            if kind == "lokr" or (
                int(md.shape[1]) != in_dim
                and int(mu.shape[1]) * int(md.shape[1]) == in_dim
            ):
                p, q = int(mu.shape[0]), int(mu.shape[1])
                r, ss = int(md.shape[0]), int(md.shape[1])
                x_g = xi.reshape(xi.shape[0], q, ss)
                hb = torch.matmul(x_g, md.t())
                hc = torch.matmul(hb.transpose(-1, -2), mu.t()).transpose(-1, -2)
                term = hc.reshape(xi.shape[0], p * r)
            else:
                term = torch.matmul(torch.matmul(xi, md.t()), mu.t())
            if sc != 1.0:
                term = term * sc
            if off is not None:
                o_start, o_len = off
                if acc is None:
                    acc = torch.zeros(xi.shape[0], out2.shape[-1], dtype=out2.dtype, device=out2.device)
                if term.shape != acc.shape:
                    term = term.reshape(acc.shape[0], o_len)
                acc[:, o_start : o_start + o_len] = (
                    acc[:, o_start : o_start + o_len] + term
                )
            else:
                if acc is not None and term.shape != acc.shape:
                    term = term.reshape(acc.shape)
                if acc is None:
                    acc = term
                else:
                    acc.add_(term)
        if acc is None:
            continue
        if _do_log:
            _res_norm2 += float(acc.float().norm()) ** 2
            _out_norm2 += float(out2[s:e].float().norm()) ** 2
        out2[s:e].add_(acc)
    if _do_log:
        _RESIDUAL_LOGGED_NAMES.add(_name)
        try:
            _rn = _res_norm2 ** 0.5
            _on = _out_norm2 ** 0.5
            _ratio = (_rn / _on) if _on > 0.0 else -1.0
            _sc = cache[2][0][2] if cache[2] else -1.0
            print(
                f"[HSWQ Krea2 INT8 LoRA] RESIDUAL FORWARD-APPLIED "
                f"name={_name} terms={len(cache[2])} scale={_sc} "
                f"|res|/|out|={_ratio:.6f}",
                flush=True,
            )
        except Exception as _e:
            print(f"[HSWQ Krea2 INT8 LoRA] RESIDUAL log error: {_e!r}", flush=True)
    if _RESIDUAL_APPLIED >= _RESIDUAL_COUNT_LOGGED + 256:
        _RESIDUAL_COUNT_LOGGED = _RESIDUAL_APPLIED
        print(
            f"[HSWQ Krea2 INT8 LoRA] RESIDUAL count={_RESIDUAL_APPLIED} "
            f"(distinct_layers_so_far={len(_RESIDUAL_LOGGED_NAMES)})",
            flush=True,
        )
    return out


def make_int8_linear_forward(stock_forward):
    """Return a Linear.forward replacement for Krea2 ConvRot INT8.

    Every layer runs the stock forward (comfy_kitchen int8_linear + online
    ConvRot rotation); only the baked low-rank LoRA residual is re-added.
    """
    def forward_int8(self, input, *args, **kwargs):
        return _add_krea2_lora_residual(
            self, input, stock_forward(self, input, *args, **kwargs)
        )

    # Shared-convention stamps (read by SDXL / Z Image peel walkers and by
    # patches/hswq_purge_rearm): keep these names and the stack_ver contract.
    forward_int8._hswq_nvfp4_full_forward = True  # type: ignore[attr-defined]
    forward_int8._hswq_krea2_int8 = True  # type: ignore[attr-defined]
    return forward_int8
