#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Artur Andrzejczak
"""Picks the tokens for the short output head of the MTP block (LLAMA_MTP_HEAD_IDS).

usage: draftids.py OUT.txt N [WEIGHT=]CORPUS... [-- HELDOUT...]
A corpus is a file of token ids from llama-tokenize --ids. The score of a token is the sum of its shares over the
corpora, so a small corpus counts as much as a large one. Unused places go to the lowest ids. The share of the tokens of
every HELDOUT file that the list covers is printed for several sizes.
config/nemochonk-draft-ids.txt comes from C, C++, CUDA, Python, build files, Markdown, English and Polish text, answers
of the model with weight 2 and its control tokens with weight 5.
"""
import collections
import re
import sys


def ids(path):
    return [int(x) for x in re.findall(r"\d+", open(path).read())]


def main():
    out, n = sys.argv[1], int(sys.argv[2])
    end = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    score = collections.Counter()
    for arg in sys.argv[3:end]:
        weight, path = arg.split("=", 1) if "=" in arg else ("1", arg)
        tokens = ids(path)
        for token, count in collections.Counter(tokens).items():
            score[token] += float(weight) * count / len(tokens)
    order = sorted(score, key=lambda t: (-score[t], t))
    order += [t for t in range(n) if t not in score]
    heldout = {path: ids(path) for path in sys.argv[end + 1:]}
    for size in sorted({n // 4, n // 2, n, 2 * n}):
        chosen = set(order[:size])
        print(f"{size:7d}", *(f"{path}: {100 * sum(t in chosen for t in tokens) / len(tokens):.2f}%" for path, tokens in heldout.items()))
    with open(out, "w") as f:
        f.write("\n".join(map(str, sorted(order[:n]))) + "\n")


main()
