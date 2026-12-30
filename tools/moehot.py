#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Artur Andrzejczak
"""Pick the experts to keep on the devices from routing traces (LLAMA_MOE_CACHE_TRACE).

usage: moehot.py --slots N [--out FILE] [--holdout TRACE] TRACE [TRACE ...]
The N most used (layer, expert) pairs over all traces are written as lines "layer e e e ...",
the format of LLAMA_MOE_HOT. Prints the share of expert calls the set covers, per layer and in total,
and for --holdout the coverage on a trace that was not used to pick the set.
"""
import argparse, os, struct, sys
from collections import Counter, defaultdict

def read_trace(path):
    data = open(path, 'rb').read()
    if data[:4] != b'MCT1':
        sys.exit('%s: not a MoE cache trace' % path)
    pos = 4

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from('<' + fmt, data, pos)
        pos += struct.calcsize('<' + fmt)
        return v

    n_layer, n_used, n_group = take('3I')
    n_expert = 0
    for _ in range(n_group):
        _, n_expert, n_layers = take('3I')
        take('%dI' % n_layers)
        take('2d')
        take('3Q')
        (n_tensors,) = take('I')
        take('%dQ' % n_tensors)
    gen, prompt = [], []          # records (layer, ids) of one token ubatches and of larger ones
    while pos < len(data):
        il, used, n_ids = struct.unpack_from('<3i', data, pos)
        pos += 12
        ids = struct.unpack_from('<%di' % n_ids, data, pos)
        pos += 4*n_ids
        (gen if n_ids == used else prompt).append((il, ids))
    return n_used, n_expert, gen, prompt


ap = argparse.ArgumentParser()
ap.add_argument("--slots", type=int, required=True)
ap.add_argument("--out")
ap.add_argument("--holdout", action="append", default=[])
ap.add_argument("--use", default="gen", help="records to pick from: gen, prompt or gen+prompt")
ap.add_argument("--min-layer", type=int, default=0, help="least experts per layer")
ap.add_argument("traces", nargs="+")
a = ap.parse_args()

def counts(paths, kinds):
    c = defaultdict(Counter); n_expert = 0; n = 0
    for p in paths:
        n_used, n_expert, gen, prompt = read_trace(p)
        for il, ids in (gen if "gen" in kinds else []) + (prompt if "prompt" in kinds else []):
            c[il].update(ids); n += len(ids)
    return c, n_expert, n

c, n_expert, n_calls = counts(a.traces, a.use)
print(f"{n_calls} expert calls from {a.use} records")
layers = sorted(c)
hot = {il: [e for e, _ in c[il].most_common(a.min_layer)] for il in layers}
left = a.slots - sum(len(v) for v in hot.values())
ranked = sorted(((cnt, il, e) for il in layers for e, cnt in c[il].items() if e not in hot[il]), reverse=True)
for cnt, il, e in ranked[:max(left, 0)]:
    hot[il].append(e)

def cover(c, hot):
    tot = sum(sum(v.values()) for v in c.values())
    hit = sum(cnt for il, v in c.items() for e, cnt in v.items() if e in set(hot.get(il, ())))
    return hit / tot if tot else 0.0

print(f"{len(layers)} layers, {n_expert} experts, {sum(len(v) for v in hot.values())} slots "
      f"({sum(len(v) for v in hot.values())/(len(layers)*n_expert):.1%} of the experts), covers {cover(c, hot):.1%} of the calls in the traces")
print("experts per layer: " + " ".join(f"{il}:{len(hot[il])}" for il in layers))
for h in a.holdout:
    for kind in ("gen", "prompt"):
        ch, _, n = counts([h], kind)
        if n:
            print(f"holdout {os.path.basename(h)} {kind}: {cover(ch, hot):.1%} of {n} calls")
if a.out:
    with open(a.out, "w") as f:
        for il in layers:
            if hot[il]:
                f.write(f"{il} " + " ".join(str(e) for e in hot[il]) + "\n")
