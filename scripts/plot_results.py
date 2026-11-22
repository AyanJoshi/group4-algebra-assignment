import csv
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.5,
    "savefig.dpi": 300,
})

OUT = "figures"
os.makedirs(OUT, exist_ok=True)


def new_axes():
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def plain_log_axis(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points",
                va="center", ha="left", fontsize=7, color=INK)


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)


# ---------- sweep data ----------
sweep = {}
with open("results/sweep/summary.csv") as f:
    for r in csv.DictReader(f):
        det = (float(r["detA_s"]) + float(r["detB_s"]) + float(r["detC_s"])) / 3
        sweep.setdefault(r["version"], []).append({
            "n": int(r["n"]),
            "total": float(r["total_s"]),
            "product": float(r["product_s"]),
            "det": det,
            "mem_mb": float(r["max_rss_kb"]) / 1024,
        })
for v in sweep:
    sweep[v].sort(key=lambda r: r["n"])

versions = [
    ("original", "Original", ORANGE, "s", "--"),
    ("v1", "v1 lazy cache", AQUA, "^", ":"),
    ("v2", "v2 eager tables", BLUE, "o", "-"),
]
ns = [r["n"] for r in sweep["original"]]

# Figure 1: total runtime vs n
fig, ax = new_axes()
for key, label, color, marker, ls in versions:
    xs = [r["n"] for r in sweep[key]]
    ys = [r["total"] for r in sweep[key]]
    ax.plot(xs, ys, color=color, marker=marker, linestyle=ls, label=label)
ax.set_xscale("log")
ax.set_yscale("log")
plain_log_axis(ax.xaxis, ns)
plain_log_axis(ax.yaxis, [0.5, 1, 5, 10, 50, 100, 500])
ax.set_xlabel("Matrix size n")
ax.set_ylabel("Total runtime (s, log scale)")
ax.legend(loc="upper left")
end_label(ax, 1000, sweep["original"][-1]["total"], "508 s", dy=5)
end_label(ax, 1000, sweep["v1"][-1]["total"], "480 s", dy=-5)
end_label(ax, 1000, sweep["v2"][-1]["total"], "23 s")
ax.set_xlim(180, 1350)
save(fig, "fig_runtime_vs_n")

# Figure 2: peak memory vs n
fig, ax = new_axes()
for key, label, color, marker, ls in versions:
    xs = [r["n"] for r in sweep[key]]
    ys = [r["mem_mb"] for r in sweep[key]]
    ax.plot(xs, ys, color=color, marker=marker, linestyle=ls, label=label)
ax.set_xlabel("Matrix size n")
ax.set_ylabel("Peak memory (MB)")
ax.set_ylim(0, 420)
ax.set_xticks(ns)
ax.legend(loc="upper left")
for key in ("original", "v1", "v2"):
    last = sweep[key][-1]
    end_label(ax, 1000, last["mem_mb"], f"{last['mem_mb']:.0f} MB")
ax.set_xlim(150, 1150)
save(fig, "fig_memory_vs_n")

# Figure 3: v2 speedup over the original, by stage
stages = [
    ("det", "Determinant (avg of 3)", BLUE, "o", "-"),
    ("total", "Whole program", ORANGE, "s", "--"),
    ("product", "Product C = A x B", AQUA, "^", ":"),
]
fig, ax = new_axes()
for key, label, color, marker, ls in stages:
    ys = [o[key] / v[key] for o, v in zip(sweep["original"], sweep["v2"])]
    ax.plot(ns, ys, color=color, marker=marker, linestyle=ls, label=label)
    end_label(ax, 1000, ys[-1], f"{ys[-1]:.0f}x")
ax.set_xlabel("Matrix size n")
ax.set_ylabel("Speedup of v2 over original")
ax.set_ylim(0, 40)
ax.set_xticks(ns)
ax.set_xlim(150, 1120)
ax.legend(loc="lower right")
save(fig, "fig_v2_speedup_by_stage")

# ---------- cluster data ----------
pattern = re.compile(r"n=(\d+)\s+(\w+)\s+product\s+([\d.]+)\s+\|\s+detA detB detC:\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
cluster = {}
with open("results/cluster/summary.txt") as f:
    for line in f:
        m = pattern.search(line)
        if not m:
            continue
        n, prog = int(m.group(1)), m.group(2)
        det = sum(float(m.group(i)) for i in (4, 5, 6)) / 3
        cluster.setdefault(prog, {})[n] = det
cns = sorted(cluster["sequential"])

programs = [
    ("sequential", "Sequential v2 (1 process)", BLUE, "o", "-"),
    ("efficient", "MPI efficient (8 ranks)", ORANGE, "s", "--"),
    ("inefficient", "MPI inefficient (8 ranks)", AQUA, "^", ":"),
]

# Figure 4: cluster determinant time vs n
fig, ax = new_axes()
for key, label, color, marker, ls in programs:
    ax.plot(cns, [cluster[key][n] for n in cns], color=color, marker=marker,
            linestyle=ls, label=label)
ax.set_xscale("log")
ax.set_yscale("log")
plain_log_axis(ax.xaxis, [200, 256, 384, 512, 768, 1024])
plain_log_axis(ax.yaxis, [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5])
ax.set_xlabel("Matrix size n")
ax.set_ylabel("Determinant time (s, log scale)")
ax.legend(loc="upper left")
save(fig, "fig_mpi_det_time")

# Figure 5: cluster speedup vs n with the break-even line
fig, ax = new_axes()
ax.axhline(1.0, color=INK2, linewidth=0.8)
ax.annotate("break-even", (210, 1.0), xytext=(0, 3), textcoords="offset points",
            fontsize=7, color=INK2)
for key, label, color, marker, ls in programs[1:]:
    ys = [cluster["sequential"][n] / cluster[key][n] for n in cns]
    ax.plot(cns, ys, color=color, marker=marker, linestyle=ls, label=label)
    end_label(ax, cns[-1], ys[-1], f"{ys[-1]:.2f}x")
first_win = next(n for n in cns if cluster["sequential"][n] > cluster["efficient"][n])
win_y = cluster["sequential"][first_win] / cluster["efficient"][first_win]
ax.annotate(f"first win: n = {first_win}", (first_win, win_y), xytext=(-62, 14),
            textcoords="offset points", fontsize=7, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6))
ax.set_xlabel("Matrix size n")
ax.set_ylabel("Speedup over sequential v2")
ax.set_xticks([256, 512, 768, 1024])
ax.set_ylim(0, 2.3)
ax.set_xlim(170, 1180)
ax.legend(loc="upper left")
save(fig, "fig_mpi_speedup")

print("figures written to", OUT)
