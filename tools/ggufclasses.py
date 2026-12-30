#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Artur Andrzejczak
# usage: ggufclasses.py GGML_H FILE.gguf [FILE.gguf ...]
# Prints the tensors of one model (all parts of a split GGUF) grouped by name with the block number
# removed: tensor count, type, shape of the first one and size in MiB. Sizes come from the data
# offsets in the header, the weights are not read. Shows which weights a token reads on every
# step (attention, shared expert, output) and which only in part (routed experts).
import os, re, struct, sys
from collections import defaultdict

names = {}
# a model file passed as GGML_H would be read into memory whole
if len(sys.argv) < 3 or os.path.getsize(sys.argv[1]) > 16 << 20:
    sys.exit('usage: %s GGML_H FILE.gguf [FILE.gguf ...]' % os.path.basename(sys.argv[0]))
for m in re.finditer(r'GGML_TYPE_(\w+)\s*=\s*(\d+)', open(sys.argv[1]).read()):
    names[int(m.group(2))] = m.group(1)

SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

def rd(f, fmt):
    return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]

def rstr(f):
    return f.read(rd(f, 'Q')).decode('utf-8', 'replace')

def rval(f, t):
    if t in SCALAR:
        return rd(f, SCALAR[t])
    if t == 8:
        return rstr(f)
    if t == 9:
        et, n = rd(f, 'I'), rd(f, 'Q')
        if et in SCALAR:
            size = struct.calcsize('<' + SCALAR[et])
            f.seek(size * n, 1)
            return '[%d values]' % n
        return [rval(f, et) for _ in range(n)][:0] or '[%d values]' % n
    raise ValueError('unknown metadata type %d' % t)


groups = defaultdict(lambda: [0, 0, None, set()])
total = 0
for path in sys.argv[2:]:
    with open(path, 'rb') as f:
        if f.read(4) != b'GGUF':
            sys.exit('%s: no GGUF header' % path)
        version, n_tensors, n_kv = rd(f, 'I'), rd(f, 'Q'), rd(f, 'Q')
        align = 32
        for _ in range(n_kv):
            key = rstr(f)
            val = rval(f, rd(f, 'I'))
            if key == 'general.alignment':
                align = val
        infos = []
        for _ in range(n_tensors):
            name = rstr(f)
            dims = [rd(f, 'Q') for _ in range(rd(f, 'I'))]
            t = rd(f, 'I')
            infos.append((name, dims, t, rd(f, 'Q')))
        data = (f.tell() + align - 1) // align * align
        end = os.path.getsize(path) - data
    infos.sort(key=lambda x: x[3])
    for i, (name, dims, t, off) in enumerate(infos):
        size = (infos[i + 1][3] if i + 1 < len(infos) else end) - off
        g = groups[re.sub(r'^blk\.\d+\.', 'blk.N.', name)]
        g[0] += 1
        g[1] += size
        g[2] = g[2] or dims
        g[3].add(names.get(t, 'type%d' % t))
        total += size
for name, (n, size, dims, types) in sorted(groups.items(), key=lambda x: -x[1][1]):
    if size >= 1 << 20:
        print('%-34s %4d x %-22s %-14s %9.1f MiB %5.1f%%' % (name, n, 'x'.join(map(str, dims)), ','.join(sorted(types)), size / 2**20, 100.0 * size / total))
print('total %.1f MiB, groups under 1 MiB not listed' % (total / 2**20))
