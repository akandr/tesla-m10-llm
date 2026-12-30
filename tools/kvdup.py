#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Artur Andrzejczak
"""Rewrite a GGUF file so that each KV head of the attention is stored FACTOR times.

usage: kvdup.py IN.gguf OUT.gguf [FACTOR]      (needs gguf-py on the Python path)

With grouped-query attention, -sm tensor gives each device whole groups: one KV head with its Q
heads. A model with 2 KV heads runs its attention on 2 devices, however many there are. The
output file holds FACTOR (default 2) copies of each KV head next to each other and FACTOR times
the head_count_kv, so each copy serves 1/FACTOR of the Q heads of its group. The rows of
attn_k.weight and attn_v.weight are copied as stored, without requantization, so the model
computes the same function. The KV cache grows by FACTOR.
"""
import re
import sys

import numpy as np

import gguf

src, dst = sys.argv[1], sys.argv[2]
factor = int(sys.argv[3]) if len(sys.argv) > 3 else 2

reader = gguf.GGUFReader(src, "r")
arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
key_kv = f"{arch}.attention.head_count_kv"
key_q = f"{arch}.attention.head_count"
n_kv = reader.get_field(key_kv).contents()
n_q = reader.get_field(key_q).contents()
kv_list = n_kv if isinstance(n_kv, list) else None
q_list = n_q if isinstance(n_q, list) else None


def per_layer(val, lst, il):
    return lst[il] if lst is not None else val


writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
align = reader.get_field(gguf.Keys.General.ALIGNMENT)
if align is not None:
    writer.data_alignment = align.contents()

for field in reader.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    val_type = field.types[0]
    sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
    val = field.contents()
    if field.name == key_kv:
        val = [v * factor for v in val] if isinstance(val, list) else val * factor
        print(f"{key_kv}: {n_kv} -> {val}")
    writer.add_key_value(field.name, val, val_type, sub_type=sub_type)

kv_re = re.compile(r"blk\.(\d+)\.attn_[kv]\.(weight|bias)$")
plans = []
n_dup = 0
for t in reader.tensors:
    m = kv_re.match(t.name)
    if not m:
        plans.append((t, None))
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        continue
    il = int(m.group(1))
    heads = per_layer(n_kv, kv_list, il)
    q_heads = per_layer(n_q, q_list, il)
    # the rows are the last but one axis of the stored data: some files keep weights as [n_in, n_out, 1, 1]
    axis = max(t.data.ndim - 2, 0)
    rows = t.data.shape[axis]
    if rows % heads != 0 or q_heads % (heads * factor) != 0 or any(d != 1 for d in t.data.shape[:axis]):
        sys.exit(f"{t.name}: stored shape {tuple(t.data.shape)}, {heads} KV heads and {q_heads} Q heads do not allow factor {factor}")
    shape = tuple(t.data.shape[:axis]) + (rows * factor,) + tuple(t.data.shape[axis + 1:])
    plans.append((t, (heads, axis, shape)))
    writer.add_tensor_info(t.name, shape, t.data.dtype, t.data.nbytes * factor, t.tensor_type)
    n_dup += 1
    if n_dup <= 2:
        print(f"{t.name}: {t.tensor_type.name} stored shape {tuple(t.data.shape)} -> {shape}")

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
for t, plan in plans:
    data = t.data
    if plan is not None:
        heads, axis, shape = plan
        rows = data.shape[axis]
        by_head = tuple(data.shape[:axis]) + (heads, rows // heads) + tuple(data.shape[axis + 1:])
        data = np.ascontiguousarray(np.repeat(data.reshape(by_head), factor, axis=axis).reshape(shape))
    writer.write_tensor_data(data, tensor_endianess=reader.endianess)
writer.close()
print(f"{n_dup} tensors rewritten, {len(plans) - n_dup} copied")
