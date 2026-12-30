#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Artur Andrzejczak
"""Least-squares fit of the token time to the hit rate and the replacements per token.

usage: hotpolfit.py FILE.csv [TOKENS CALLS_PER_TOKEN]   (data/*-hot-policies.csv; columns: label,adapt,margin,decay,hit_percent,swaps,ms_per_token)
Defaults: 1004 tokens, 280.28 expert calls per token (NemoChonk on the replay text).
Model: ms = a - b*hit_percent + c*swaps_per_token.
"""
import csv, sys
rows = [r for r in csv.reader(l for l in open(sys.argv[1]) if not l.startswith('#'))][1:]
ntok = float(sys.argv[2]) if len(sys.argv) > 2 else 1004.0
calls = float(sys.argv[3]) if len(sys.argv) > 3 else 280.28
X = [(1.0, -float(r[4]), float(r[5])/ntok) for r in rows]
y = [float(r[6]) for r in rows]
# normal equations, 3 unknowns
A = [[sum(x[i]*x[j] for x in X) for j in range(3)] for i in range(3)]
b = [sum(x[i]*v for x, v in zip(X, y)) for i in range(3)]
for i in range(3):
    p = A[i][i]
    A[i] = [v/p for v in A[i]]; b[i] /= p
    for k in range(3):
        if k != i:
            f = A[k][i]
            A[k] = [u - f*v for u, v in zip(A[k], A[i])]; b[k] -= f*b[i]
a, h, s = b
print('a = %.2f ms, %.4f ms per percent of hits, %.4f ms per replacement per token' % (a, h, s))
print('break-even: one replacement must bring %.2f hits (%.1f calls per token)' % (s/(h*100/calls), calls))
for r, x, v in zip(rows, X, y):
    m = a + h*x[1] + s*x[2]
    print('%-12s measured %6.2f  model %6.2f  residual %+5.2f' % (r[0], v, m, v - m))
