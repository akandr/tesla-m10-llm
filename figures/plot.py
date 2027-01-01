#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Artur Andrzejczak
"""Draws the figures from ../data, a light and a dark version of each. Needs matplotlib and numpy.

usage: plot.py [NAME...]
"""
import csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
THEMES = {
    "light": dict(bg="#ffffff", text="#191919", value="#404040", muted="#5c5c5c", grid="#e4e4e4", edge="#ffffff",
                  c=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"],
                  ramp=["#b6d5f8", "#338ced", "#6a4ce2", "#ee4f8b", "#f47230"]),
    "dark": dict(bg="#0d1117", text="#f0f3f6", value="#d0d4d9", muted="#b1b8c0", grid="#2b3036", edge="#0d1117",
                 c=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"],
                 ramp=["#2a6cba", "#338ced", "#9887ef", "#e24d8b", "#f58a4b"]),
}
T = THEMES["light"]


def rows(name):
    lines = [l for l in (DATA / name).read_text().splitlines() if l and not l.startswith("#")]
    out = []
    for r in csv.DictReader(lines):
        out.append({k: float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v for k, v in r.items()})
    return out


def axes(w, h, *args, **kw):
    fig, ax = plt.subplots(*args, figsize=(w, h), facecolor=T["bg"], **kw)
    for a in np.atleast_1d(ax).flat:
        a.set_facecolor(T["bg"])
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color(T["grid"])
        a.tick_params(colors=T["muted"], length=0)
        a.set_axisbelow(True)
    return fig, ax


def title(a, text):
    a.set_title(text, loc="left", color=T["text"], fontsize=11, fontweight="semibold", pad=10)


def names(a, x=None, y=None):
    if x:
        a.set_xlabel(x, color=T["muted"], fontsize=9)
    if y:
        a.set_ylabel(y, color=T["muted"], fontsize=9)


def value(**kw):
    """Style of the numbers at the marks. The background keeps grid lines out of the digits."""
    return dict(color=T["value"], fontsize=9, bbox=dict(facecolor=T["bg"], edgecolor="none", pad=1.2), **kw)


def legend(a, **kw):
    a.legend(frameon=False, labelcolor=T["text"], fontsize=9, **kw)


def ramp():
    return LinearSegmentedColormap.from_list("m10", T["ramp"])


def solid(ax):
    """Recessive panes and grid for the 3D figures."""
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(matplotlib.colors.to_rgba(T["grid"], 0.35))
        axis.line.set_color(T["grid"])
        axis._axinfo["grid"].update(color=T["grid"], linewidth=0.6)
        axis.label.set_color(T["text"])
    ax.tick_params(colors=T["muted"], labelsize=9)
    ax.set_facecolor(T["bg"])


def kernel_shape():
    data = {(int(r["warps"]), int(r["rows"])): r["gb_per_s"] for r in rows("mmvq-shape.csv")}
    side = [1, 2, 4, 8]
    fig = plt.figure(figsize=(7.6, 5.4), facecolor=T["bg"])
    ax = fig.add_axes([-0.04, -0.04, 1.08, 1.06], projection="3d", computed_zorder=False)
    solid(ax)
    norm = plt.Normalize(min(data.values()), max(data.values()))
    # far bars first, so that near bars cover them
    for i, w in reversed(list(enumerate(side))):
        for j, r in enumerate(side):
            v = data[w, r]
            ax.bar3d(i - 0.32, j - 0.32, 0, 0.64, 0.64, v, color=ramp()(norm(v)), edgecolor=T["bg"], linewidth=0.5,
                     shade=True, zorder=(4 - i) * 10 + (3 - j))
    for (w, r), v in data.items():
        rgb = ramp()(norm(v))[:3]
        ink = "#191919" if np.dot(rgb, (0.3, 0.59, 0.11)) > 0.7 else "#ffffff"
        # the bar in the back corner shows only the right part of its top
        shift = 0.16 if (w, r) == (8, 8) else 0
        ax.text(side.index(w) + shift, side.index(r), v, f"{v:.0f}", ha="center", va="center", color=ink, fontsize=9, zorder=90)
    for (w, r), name in {(4, 1): "upstream: 4 warps, 1 row", (1, 4): "patch: 1 warp, 4 rows"}.items():
        x, y = side.index(w), side.index(r)
        ax.plot([x, x], [y, y], [data[w, r] + 5, 94], color=T["text"], linewidth=1.2, zorder=95)
        ax.text(x, y, 95, name, ha="center", va="bottom", color=T["text"], fontsize=10, fontweight="bold", zorder=100)
    ax.set_xticks(range(4), side)
    ax.set_yticks(range(4), side)
    ax.set_zlim(0, 76)
    ax.set_zticks([0, 20, 40, 60, 76])
    ax.set_xlabel("warps per block", labelpad=6)
    ax.set_ylabel("matrix rows per block", labelpad=6)
    ax.set_zlabel("weights read, GB/s", labelpad=4)
    ax.view_init(elev=26, azim=-128)
    ax.set_box_aspect((1.15, 1.15, 0.8))
    fig.text(0.03, 0.95, "Q8_0 matrix-vector product by launch shape, one GPU", color=T["text"], fontsize=11, fontweight="semibold")
    return fig


def quant_types():
    data = rows("quant-types.csv")
    fig, ax = axes(8.6, 3.6)
    x = np.arange(len(data))
    for k, (key, name, col) in enumerate((("master_tps", "upstream", T["c"][1]), ("patch_tps", "1 warp, 4 rows per block", T["c"][0]))):
        v = [r[key] for r in data]
        bars = ax.bar(x + (k - 0.5) * 0.4, v, 0.37, color=col, label=name)
        ax.bar_label(bars, [f"{i:.1f}" for i in v], padding=3, **value())
    ax.set_xticks(x, [r["quant"] for r in data], color=T["text"], fontsize=9)
    ax.set_yticks([0, 4, 8, 12])
    ax.set_ylim(0, 14)
    ax.grid(axis="y", color=T["grid"], linewidth=0.8)
    names(ax, "quantization of the file", "tokens per second")
    title(ax, "Qwen2.5-Coder-7B on one GPU, generation speed by quantization")
    legend(ax, loc="upper right", ncols=2)
    fig.tight_layout()
    return fig


def policies():
    data = rows("hot-policies.csv")
    fig, ax = axes(8.6, 4.6)
    share, swaps = np.meshgrid(np.linspace(64, 88, 60), np.linspace(-1.5, 45, 60))
    levels = [48, 50, 52, 54, 56, 58, 60]
    lines = ax.contour(share, swaps, 70.6 - 0.294 * share + 0.325 * swaps, levels, colors=T["grid"], linewidths=1.2)
    ax.clabel(lines, fmt="%d ms", fontsize=8.5, colors=T["muted"],
              manual=[(x, (ms - 70.6 + 0.294 * x) / 0.325) for ms in levels for x in [66 if ms > 58 else 86.6]])
    ms = [r["ms_per_token"] for r in data]
    dots = ax.scatter([r["hit_percent"] for r in data], [r["swaps"] / 1004 for r in data], c=ms, cmap=ramp(), s=95,
                      edgecolors=T["bg"], linewidths=1.5, zorder=5)
    margin = [r for r in data if r["adapt"] and r["margin"]]
    lru = [r for r in data if r["label"].startswith("lru-all")]
    for group, name, dx, dy in (([r for r in data if r["label"] == "static"], "fixed list", 9, 5), (lru, "least recently used, every miss (2 settings)", -14, -5),
                                ([r for r in data if r["label"] == "lru-one"], "least recently used, one per layer", -11, -1),
                                ([r for r in data if r["label"] == "freq-m0"], "call counts, no margin", -11, -1),
                                (margin, f"call counts with a margin ({len(margin)} settings)\n", 10, -14)):
        low, high = (f(r["ms_per_token"] for r in group) for f in (min, max))
        took = f"{low:.1f} ms" if f"{low:.1f}" == f"{high:.1f}" else f"{low:.1f} to {high:.1f} ms"
        at = group[-1] if group is not margin else next(r for r in data if r["label"] == "m3d98")
        ax.annotate(f"{name}{'' if group is margin else '  '}{took}", (at["hit_percent"], at["swaps"] / 1004), (dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right", va="center", color=T["text"], fontsize=9,
                    bbox=dict(facecolor=T["bg"], edgecolor="none", pad=1.2), zorder=4)
    ax.set_xlim(64, 88)
    ax.set_ylim(-1.5, 45)
    names(ax, "expert calls computed on the GPUs, %", "experts uploaded per token")
    ax.text(64.4, 43.6, "lines: fitted time per token", color=T["muted"], fontsize=8.5, va="center",
            bbox=dict(facecolor=T["bg"], edgecolor="none", pad=1.2))
    title(ax, "Token time of 15 replacement policies, 4608 experts on the GPUs")
    bar = fig.colorbar(dots, ax=ax, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=T["muted"], length=0, labelsize=9)
    bar.set_label("measured time per token, ms", color=T["muted"], fontsize=9)
    fig.tight_layout()
    return fig


def prompt_path():
    data = rows("prompt-path.csv")
    fig, ax = axes(8.6, 3.7)
    y = np.arange(len(data))[::-1]
    for k, (key, name, col) in enumerate((("tokens_15927", "prompt of 15927 tokens", T["c"][0]), ("tokens_54751", "prompt of 54751 tokens", T["c"][2]))):
        v = [r[key] for r in data]
        bars = ax.barh(y + (0.5 - k) * 0.38, v, 0.35, color=col, label=name)
        ax.bar_label(bars, [f"{i:.0f}" for i in v], padding=4, **value())
    ax.set_yticks(y, [("" if i == 0 else "+ ") + r["step"] for i, r in enumerate(data)], color=T["text"], fontsize=9)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_xlim(0, 160)
    ax.grid(axis="x", color=T["grid"], linewidth=0.8)
    names(ax, "tokens per second")
    title(ax, "Prompt speed of NemoChonk 95B")
    ax.legend(frameon=False, labelcolor=T["text"], fontsize=9, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncols=2)
    fig.tight_layout()
    return fig


def indexer():
    data = rows("indexer.csv")
    fig, ax = axes(8.6, 3.6)
    x = [r["tokens"] for r in data]
    for key, name, col in (("upstream", "upstream", T["c"][1]), ("pr33993", "pull request 33993", T["c"][2]), ("key", "one thread per key (this repo)", T["c"][0])):
        v = [r[key] / 1000 for r in data]
        ax.plot(x, v, color=col, linewidth=2, marker="o", markersize=7, markeredgecolor=T["bg"], markeredgewidth=1.5)
        ax.annotate(f"{name}  {v[-1]:.1f} ms", (x[-1], v[-1]), (10, 0), textcoords="offset points", va="center", color=T["text"], fontsize=9)
    ax.set_xlim(0.8, 9.6)
    ax.set_xticks(range(1, 8))
    ax.set_ylim(0, 32)
    ax.set_yticks([0, 10, 20, 30])
    ax.hlines([10, 20, 30], 0.8, 7.1, color=T["grid"], linewidth=0.8, zorder=0)
    names(ax, y="ms per call")
    ax.set_xlabel("tokens in the batch", color=T["muted"], fontsize=9, x=0.35)
    title(ax, "Scoring 232000 context positions in the lightning indexer")
    fig.tight_layout()
    return fig


def hot_set():
    data = rows("hot-set.csv")
    fig, ax = axes(8.6, 4.0)
    x = np.arange(len(data))
    series = (("layers_tps", "layers_share", "whole layers", T["c"][1]), ("static_tps", "static_share", "hot set, fixed list", T["c"][2]),
              ("adaptive_tps", "adaptive_share", "hot set, adaptive", T["c"][0]))
    for k, (key, share, name, col) in enumerate(series):
        v = [r[key] for r in data]
        bars = ax.bar(x + (k - 1) * 0.27, v, 0.25, color=col, label=name)
        ax.bar_label(bars, [f"{r[key]:.1f}\n{r[share]:.0f}% of calls" for r in data], padding=2, **{**value(), "fontsize": 8.2})
    ax.set_xticks(x, [f"{int(r['experts_on_gpus'])} experts on the GPUs\n{r['hot_vram'] / 1024:.1f} GiB per GPU" for r in data], color=T["text"], fontsize=9)
    ax.set_ylim(0, 27)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.grid(axis="y", color=T["grid"], linewidth=0.8)
    names(ax, y="tokens per second")
    title(ax, "Generation speed of NemoChonk 95B and share of expert calls on the GPUs")
    legend(ax, loc="upper right", ncols=3, bbox_to_anchor=(1.0, 1.02))
    fig.tight_layout()
    return fig


MODELS = (("cascade-3", "Cascade-3 30B-A3B"), ("flint", "Flint 1.1 40B-A2.5B"), ("qwen4", "Qwen4 35B-A3B"),
          ("nemochonk", "NemoChonk 95B-A7B"), ("bonsai", "Bonsai 2.5 27B"), ("muse", "Muse Glimmer 1.5 30B"),
          ("coder390", "Qwen3.8 27B Coder390"), ("inkling", "Inkling 2 Mini 26B-A5B"), ("laguna", "Laguna S 2.1 118B-A8B"))


def speed(data, name):
    """Generation speed over the three 512 token answers and speed of the long prompt."""
    short = [r for r in data if r["name"] == name and r["step"] in ("gen", "edit", "tests")]
    if not short:
        return None
    long = next((r for r in data if r["name"] == name and r["step"] == "long"), short[0])
    return sum(r["gen_tokens"] for r in short) / sum(r["gen_tokens"] / r["gen_tps"] for r in short), long["prompt_tps"]


def best(data, model, mode):
    """The faster of the runs with and without the MTP head."""
    runs = [s for s in (speed(data, f"{model}/{mode}"), speed(data, f"{model}/{mode}-mtp")) if s]
    return max(runs) if runs else None


def models():
    data = rows("models.csv")
    fig, axs = axes(9.6, 6.6, 1, 2, sharey=True)
    series = (("stock-layer", "upstream, layer split", T["c"][1]), ("stock-tensor", "upstream, tensor split", T["c"][2]), ("m10", "this repository", T["c"][0]))
    table = [(label, [best(data, key, mode) for mode, _, _ in series]) for key, label in MODELS]
    table = sorted((t for t in table if t[1][2]), key=lambda t: t[1][2][0])
    for a, col, head in zip(axs, (0, 1), ("Generation", "Prompt of 4000 tokens")):
        top = max(v[col] for _, vs in table for v in vs if v)
        for i, (_, vs) in enumerate(table):
            for k in range(3):
                y = i + (1 - k) * 0.27
                if vs[k]:
                    a.barh(y, vs[k][col], 0.24, color=series[k][2], label=series[k][1])
                    a.text(vs[k][col] + top * 0.014, y, f"{vs[k][col]:.1f}" if col == 0 else f"{vs[k][col]:.0f}", va="center", **value())
                else:
                    a.text(top * 0.014, y, "tensor split not supported", va="center", color=T["muted"], fontsize=8,
                           bbox=dict(facecolor=T["bg"], edgecolor="none", pad=0.6))
        a.set_xlim(0, top * 1.12)
        a.set_ylim(-0.55, len(table) - 0.45)
        a.grid(axis="x", color=T["grid"], linewidth=0.8)
        a.set_yticks(range(len(table)), [t[0] for t in table], color=T["text"], fontsize=9)
        names(a, "tokens per second")
        title(a, head)
    seen = {}
    for a in axs:
        for h, l in zip(*a.get_legend_handles_labels()):
            seen.setdefault(l, h)
    order = [n for _, n, _ in series if n in seen]
    fig.legend([seen[n] for n in order], order, loc="lower center", ncols=3, frameon=False, labelcolor=T["text"], fontsize=9)
    fig.subplots_adjust(left=0.185, right=0.985, top=0.945, bottom=0.115, wspace=0.07)
    return fig


def conversation(file, name):
    out = [r for r in rows(file) if r["name"] == name]
    return [r["cached_tokens"] + r["prompt_tokens"] for r in out], out


def depth():
    # file, run, label, colour, label position in the two panels
    lines = (("nemochonk-depth.csv", "nemochonk/m10", "64k context", T["c"][0], (60, 32.0), (60, 142)),
             ("nemochonk-long.csv", "nemochonk/m10-128k", "128k", T["c"][2], (128, 26.6), (128, 98)),
             ("nemochonk-long.csv", "nemochonk/m10-256k", "256k", T["c"][6], (186, 23.8), (185, 87)),
             ("nemochonk-depth.csv", "nemochonk/stock-layer", "upstream, 64k", T["c"][1], (60, 5.9), (60, 22)))
    fig, axs = axes(9.6, 3.9, 1, 2)
    for i, (a, key, tok, head) in enumerate(zip(axs, ("gen_tps", "prompt_tps"), ("gen_tokens", "prompt_tokens"),
                                                ("Generation of NemoChonk 95B", "Prompt speed of NemoChonk 95B"))):
        for file, name, label, col, *at in lines:
            x, out = conversation(file, name)
            if not x:
                continue
            a.plot([v / 1000 for v in x], [r[key] for r in out], color=col, linewidth=2.2, solid_capstyle="round")
            mean = sum(r[tok] for r in out) / sum(r[tok] / r[key] for r in out)
            a.annotate(f"{label}, mean {mean:.{1 if i == 0 else 0}f}", at[i], (9, 0), textcoords="offset points", va="center", color=T["text"],
                       fontsize=9, bbox=dict(facecolor=T["bg"], edgecolor="none", pad=1.5))
            a.plot(*at[i], marker="s", markersize=7, color=col, markeredgecolor=T["bg"], markeredgewidth=1)
        a.set_ylim(0, (35, 170)[i])
        a.set_xlim(0, 258)
        a.grid(axis="y", color=T["grid"], linewidth=0.8)
        names(a, "thousand tokens in the conversation", "tokens per second")
        title(a, head)
    fig.tight_layout()
    return fig


STEPS = ("upstream, layer split", "+ kernels for Maxwell", "+ tensor split", "+ prompt experts on the GPUs", "+ adaptive hot set",
         "+ faster prompt path", "+ indexer kernel", "+ smaller buffers, more experts", "+ less work between kernels",
         "+ BF16 routers, draft experts", "+ zeros skipped, longer queue", "+ fewer launches, cheap drafts", "+ drafts of 1 to 3 tokens")


def steps():
    data = rows("nemochonk-steps.csv")
    order = list(dict.fromkeys(r["name"] for r in data))
    fig, axs = axes(9.6, 6.8, 1, 2, sharey=True)
    cols = [ramp()(i / max(1, len(order) - 1)) for i in range(len(order))]
    y = np.arange(len(order))[::-1]
    for a, tok, key, head in ((axs[0], "gen_tokens", "gen_tps", "Generation of NemoChonk 95B"), (axs[1], "prompt_tokens", "prompt_tps", "Prompt speed of NemoChonk 95B")):
        v = [sum(r[tok] for r in data if r["name"] == n) / sum(r[tok] / r[key] for r in data if r["name"] == n) for n in order]
        bars = a.barh(y, v, 0.66, color=cols)
        a.bar_label(bars, [f"{i:.1f}" for i in v], padding=4, **value())
        names(a, "tokens per second")
        a.set_xlim(0, max(v) * 1.13)
        a.set_yticks(y, [STEPS[int(n.split()[0]) - 1] for n in order], color=T["text"], fontsize=9)
        a.xaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
        a.grid(axis="x", color=T["grid"], linewidth=0.8)
        title(a, head)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.94, bottom=0.091, wspace=0.07)
    return fig


def step_time():
    data = rows("step-time.csv")
    fig, axs = axes(9.6, 6.9, 1, 2, sharey=True)
    cols = [ramp()(i / (len(data) - 1)) for i in range(len(data))]
    y = np.arange(len(data))[::-1]
    for a, key, head in ((axs[0], "rewrite", "Rewriting a file"), (axs[1], "explain", "Explaining code")):
        v = [r[key] for r in data]
        bars = a.barh(y, v, 0.66, color=cols)
        a.bar_label(bars, [f"{i:.1f}" for i in v], padding=4, **value())
        names(a, "ms per step of NemoChonk 95B")
        a.set_xlim(0, max(v) * 1.13)
        a.set_yticks(y, [r["change"] for r in data], color=T["text"], fontsize=9)
        a.xaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
        a.grid(axis="x", color=T["grid"], linewidth=0.8)
        title(a, head)
    fig.subplots_adjust(left=0.325, right=0.985, top=0.93, bottom=0.097, wspace=0.07)
    return fig


FIGURES = {"models": models, "depth": depth, "steps": steps, "step-time": step_time, "kernel-shape": kernel_shape, "quant-types": quant_types, "policies": policies, "prompt-path": prompt_path,
           "indexer": indexer, "hot-set": hot_set}


def main():
    global T
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "svg.hashsalt": "m10", "axes.unicode_minus": False})
    for name in sys.argv[1:] or FIGURES:
        for theme, T in THEMES.items():
            fig = FIGURES[name]()
            fig.savefig(HERE / f"{name}-{theme}.png", dpi=170, facecolor=T["bg"])
            plt.close(fig)


if __name__ == "__main__":
    main()
