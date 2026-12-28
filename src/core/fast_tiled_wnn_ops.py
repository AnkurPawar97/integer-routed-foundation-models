"""
Fast Tiled WNN Native Operations (C + AVX2 + OpenMP)
====================================================
Exposes high-speed compiled C kernels to PyTorch via ctypes:
  - Eliminates indirect memory gathering stalls.
  - Employs 256-bit AVX2 FMA contiguous vectorization.
  - Maintains strict numerical equivalence (Max Diff < 1e-6 vs Hamilton WNN).
"""

import os
import sys
import ctypes
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "libfast_tiled_wnn.so"

_LIB = None
if _SO_PATH.exists():
    try:
        _LIB = ctypes.CDLL(str(_SO_PATH))

        # void fast_tiled_wnn_proj_forward(const float* x, const int8_t* W_int, const float* alpha, float* y, int B, int n_out, int n_in, float denom, int act_type)
        _LIB.fast_tiled_wnn_proj_forward.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int
        ]
        _LIB.fast_tiled_wnn_proj_forward.restype = None

        # void fast_tiled_wnn_int8_proj_forward(...)
        _LIB.fast_tiled_wnn_int8_proj_forward.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int
        ]
        _LIB.fast_tiled_wnn_int8_proj_forward.restype = None
    except Exception as e:
        print(f"[fast_tiled_wnn_ops] Warning: Failed to load libfast_tiled_wnn.so: {e}", file=sys.stderr)
        _LIB = None

ACT_MAP = {
    "linear": 0,
    "none": 0,
    "relu": 1,
    "gelu": 2,
    "silu": 3,
    "tanh": 4
}


def fast_tiled_wnn_forward(
    x: torch.Tensor,
    w_int: torch.Tensor,
    alpha: torch.Tensor,
    denom: float,
    act_fn: str = "linear",
    backend: str = "avx2"
) -> torch.Tensor:
    """
    Executes compiled C AVX2 contiguous weightless projection.
    x: [..., n_in] (float32)
    w_int: [n_out, n_in] (int8 or float32 containing discrete integer counts)
    alpha: [n_out] (float32 1D scalar per neuron)
    """
    orig_shape = x.shape
    n_in = orig_shape[-1]
    n_out = alpha.shape[0]

    flat_x = x.contiguous().reshape(-1, n_in).float()
    B = flat_x.shape[0]

    if _LIB is not None and flat_x.is_cpu and alpha.is_cpu and w_int.is_cpu:
        w_int_8 = w_int.to(dtype=torch.int8, copy=False).contiguous()
        alpha_f = alpha.float().contiguous()
        y = torch.empty((B, n_out), dtype=torch.float32, device="cpu")

        act_type = ACT_MAP.get(act_fn.lower(), 0)

        x_ptr = ctypes.c_void_p(flat_x.data_ptr())
        w_ptr = ctypes.c_void_p(w_int_8.data_ptr())
        a_ptr = ctypes.c_void_p(alpha_f.data_ptr())
        y_ptr = ctypes.c_void_p(y.data_ptr())

        if backend == "int8_simd":
            _LIB.fast_tiled_wnn_int8_proj_forward(
                x_ptr, w_ptr, a_ptr, y_ptr,
                B, n_out, n_in, float(denom), act_type
            )
        else:
            _LIB.fast_tiled_wnn_proj_forward(
                x_ptr, w_ptr, a_ptr, y_ptr,
                B, n_out, n_in, float(denom), act_type
            )

        return y.reshape(list(orig_shape[:-1]) + [n_out])

    # Fallback to PyTorch native
    raw = torch.matmul(flat_x, (w_int.float() / denom).T) * alpha
    if act_fn == "relu":
        raw = F.relu(raw)
    elif act_fn == "gelu":
        raw = F.gelu(raw)
    elif act_fn == "silu":
        raw = F.silu(raw)
    elif act_fn == "tanh":
        raw = torch.tanh(raw)
    return raw.reshape(list(orig_shape[:-1]) + [n_out])
