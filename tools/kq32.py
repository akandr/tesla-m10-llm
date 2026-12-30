#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Artur Andrzejczak
"""Rewrite K-quant tensors of a GGUF file as types with blocks of 32 weights.

usage: kq32.py IN.gguf OUT.gguf [NAME_REGEX]      (needs gguf-py on the Python path)

-sm tensor cuts a weight matrix between devices at block borders. A row of 512 weights in Q4_K or
Q6_K is 2 blocks of 256, so 4 devices get 0, 256, 0 and 256 columns. The tensors matched by
NAME_REGEX (default: ffn_down_exps.weight) are rewritten:

  Q4_K -> Q4_1  A Q4_K block holds 8 groups of 32 weights, each with a 6-bit scale and offset on
                top of two F16 values. Each group becomes one Q4_1 block with the same 4-bit
                values. Scale and offset are the products, rounded to F16.
  Q5_K -> Q5_1  The same with 5-bit values.
  Q6_K -> Q8_0  Q6_K has a scale per 16 weights and Q8_0 one per 32, so the 6-bit values are
                requantized to 8 bits.

The tool prints the largest and the RMS difference between the old and the new weights, in units
of the quantization step of the source group.
"""
import re
import sys

import numpy as np

import gguf

src, dst = sys.argv[1], sys.argv[2]
name_re = re.compile(sys.argv[3] if len(sys.argv) > 3 else r"ffn_down_exps\.weight$")
T = gguf.GGMLQuantizationType


def scales_k4(blk):
    """Group scales and offsets of a Q4_K or Q5_K block as float32: d * sc and -dmin * m, [nb, 8] each."""
    d = blk[:, 0:2].copy().view(np.float16).astype(np.float32)       # [nb, 1]
    dmin = blk[:, 2:4].copy().view(np.float16).astype(np.float32)
    s = blk[:, 4:16].astype(np.uint16)
    sc = np.empty((blk.shape[0], 8), np.float32)
    mn = np.empty((blk.shape[0], 8), np.float32)
    sc[:, :4] = s[:, 0:4] & 63
    mn[:, :4] = s[:, 4:8] & 63
    sc[:, 4:] = (s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return d * sc, -dmin * mn


def scale_error(d_true, m_true, d16, m16, vmax):
    # the difference is largest at the value 0 or at the largest value
    err = np.maximum(np.abs(m16.astype(np.float32) - m_true),
                     np.abs(vmax * (d16.astype(np.float32) - d_true) + m16.astype(np.float32) - m_true))
    step = np.where(d_true != 0, np.abs(d_true), 1)
    return (err / step)[d_true != 0]


def q4k_to_q41(data):
    blk = np.ascontiguousarray(data).reshape(-1, 144)
    d_true, m_true = scales_k4(blk)
    qs = blk[:, 16:144].reshape(-1, 4, 32)
    v = np.empty((blk.shape[0], 8, 32), np.uint8)                     # group 2k: low nibbles, 2k + 1: high nibbles
    v[:, 0::2] = qs & 0xF
    v[:, 1::2] = qs >> 4
    out = np.empty((blk.shape[0], 8, 20), np.uint8)
    d16 = d_true.astype(np.float16)
    m16 = m_true.astype(np.float16)
    out[:, :, 0:2] = d16.reshape(-1, 8, 1).view(np.uint8)
    out[:, :, 2:4] = m16.reshape(-1, 8, 1).view(np.uint8)
    out[:, :, 4:20] = v[:, :, :16] | (v[:, :, 16:] << 4)
    return out.reshape(data.shape[:-1] + (-1,)), scale_error(d_true, m_true, d16, m16, 15)


def q5k_to_q51(data):
    blk = np.ascontiguousarray(data).reshape(-1, 176)
    d_true, m_true = scales_k4(blk)
    qh = blk[:, 16:48]                                                # bit g of byte l: fifth bit of weight l in group g
    ql = blk[:, 48:176].reshape(-1, 4, 32)
    lo = np.empty((blk.shape[0], 8, 32), np.uint8)
    lo[:, 0::2] = ql & 0xF
    lo[:, 1::2] = ql >> 4
    hi = (qh[:, None, :] >> np.arange(8, dtype=np.uint8)[None, :, None]) & 1   # [nb, 8, 32]
    out = np.empty((blk.shape[0], 8, 24), np.uint8)
    d16 = d_true.astype(np.float16)
    m16 = m_true.astype(np.float16)
    out[:, :, 0:2] = d16.reshape(-1, 8, 1).view(np.uint8)
    out[:, :, 2:4] = m16.reshape(-1, 8, 1).view(np.uint8)
    out[:, :, 4:8] = np.packbits(hi, axis=2, bitorder="little")       # bit i of the 32-bit word: fifth bit of weight i
    out[:, :, 8:24] = lo[:, :, :16] | (lo[:, :, 16:] << 4)
    return out.reshape(data.shape[:-1] + (-1,)), scale_error(d_true, m_true, d16, m16, 31)


def q6k_to_q80(data):
    blk = np.ascontiguousarray(data).reshape(-1, 210)
    nb = blk.shape[0]
    ql = blk[:, 0:128].reshape(nb, 2, 64)
    qh = blk[:, 128:192].reshape(nb, 2, 32)
    sc = blk[:, 192:208].copy().view(np.int8).astype(np.int32).reshape(nb, 2, 8)
    q = np.empty((nb, 2, 128), np.int32)
    q[:, :, 0:32] = (ql[:, :, 0:32] & 0xF) | ((qh & 3) << 4)
    q[:, :, 32:64] = (ql[:, :, 32:64] & 0xF) | (((qh >> 2) & 3) << 4)
    q[:, :, 64:96] = (ql[:, :, 0:32] >> 4) | (((qh >> 4) & 3) << 4)
    q[:, :, 96:128] = (ql[:, :, 32:64] >> 4) | (((qh >> 6) & 3) << 4)
    n = (q - 32) * np.repeat(sc, 16, axis=2)                          # weight = d * n, n is an integer
    d = blk[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(nb, 1, 1)
    n = n.reshape(nb, 8, 32)
    amax = np.abs(n).max(axis=2, keepdims=True).astype(np.float32)
    d16 = (d * amax / 127).astype(np.float16)
    d8 = d16.astype(np.float32)
    w = d * n
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(d8 != 0, np.rint(w / d8), 0)
    v = np.clip(v, -127, 127).astype(np.int8)
    out = np.empty((nb, 8, 34), np.uint8)
    out[:, :, 0:2] = d16.view(np.uint8)
    out[:, :, 2:34] = v.view(np.uint8)
    step = np.abs(d * np.repeat(sc, 16, axis=2).reshape(nb, 8, 32))   # source step per weight
    ok = step != 0
    rel = (np.abs(v * d8 - w)[ok] / step[ok])
    return out.reshape(data.shape[:-1] + (-1,)), rel


convert = {T.Q4_K: (T.Q4_1, q4k_to_q41), T.Q5_K: (T.Q5_1, q5k_to_q51), T.Q6_K: (T.Q8_0, q6k_to_q80)}

reader = gguf.GGUFReader(src, "r")
arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
align = reader.get_field(gguf.Keys.General.ALIGNMENT)
if align is not None:
    writer.data_alignment = align.contents()
for field in reader.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    val_type = field.types[0]
    sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
    writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

plans = []
for t in reader.tensors:
    if name_re.search(t.name) and t.tensor_type in convert:
        new_type, fn = convert[t.tensor_type]
        old_bs, old_ts = gguf.GGML_QUANT_SIZES[t.tensor_type]
        new_bs, new_ts = gguf.GGML_QUANT_SIZES[new_type]
        shape = tuple(t.data.shape[:-1]) + (t.data.shape[-1] // old_ts * (old_bs // new_bs) * new_ts,)
        plans.append((t, fn))
        writer.add_tensor_info(t.name, shape, np.dtype(np.uint8), int(np.prod(shape)), new_type)
    else:
        plans.append((t, None))
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
stats = {}
for t, fn in plans:
    data = t.data
    if fn is not None:
        data, rel = fn(data)
        st = stats.setdefault(t.tensor_type.name, [0, 0.0, 0.0, 0, 0, 0])
        st[0] += 1
        st[1] = max(st[1], float(rel.max()))
        st[2] += float(np.square(rel, dtype=np.float64).sum())
        st[3] += rel.size
        st[4] += t.data.nbytes
        st[5] += data.nbytes
    writer.write_tensor_data(np.ascontiguousarray(data), tensor_endianess=reader.endianess)
writer.close()
for name, (n, emax, esq, cnt, old, new) in stats.items():
    print(f"{name} -> {convert[T[name]][0].name}: {n} tensors, {old / 2**20:.0f} -> {new / 2**20:.0f} MiB, "
          f"difference in source steps: max {emax:.4f}, RMS {(esq / cnt) ** 0.5:.5f}")
print(f"{sum(1 for _, fn in plans if fn is None)} tensors copied")
