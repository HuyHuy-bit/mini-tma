#!/usr/bin/env python3
"""Render IEEE publication figures from analysis/data/*.csv to paper/figures/."""

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "analysis" / "data"
OUT_DIR = REPO / "paper" / "figures"

# Okabe-Ito colorblind-safe palette
C_AP = "#8C8C8C"
C_B = "#E69F00"
C_C = "#56B4E9"
C_D = "#0072B2"
C_E = "#009E73"
C_REF = "#D55E00"
C_SS = "#CC79A7"

SETTINGS = ["default", "L8", "BW05", "L8_BW025", "L32_BW025"]
SETTING_LABELS = ["default", "L8", "BW0.5", "L8 BW0.25", "L32 BW0.25"]
KERNELS = ["Ap", "B", "C", "D", "E"]
KERNEL_LABELS = ["A′ (coarse)", "B (SW tiled)", "C (SW DB)", "D (TMA)", "E (TMA DB)"]
K_COLORS = [C_AP, C_B, C_C, C_D, C_E]


def _read_csv(name):
    with (DATA_DIR / name).open() as f:
        return list(csv.DictReader(f))


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_fig(fig, name):
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1_dram_sweep(grid):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), sharey=True)
    x = np.arange(len(SETTINGS))
    w = 0.16

    for idx, warps in enumerate((1, 2)):
        ax = axes[idx]
        for k_idx, (k, lbl, col) in enumerate(zip(KERNELS, KERNEL_LABELS, K_COLORS)):
            vals = [grid[(4, warps, s, k)]["cycles"] / 1000.0 for s in SETTINGS]
            ax.bar(x + (k_idx - 2) * w, vals, width=w, color=col, label=lbl if idx == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels(SETTING_LABELS, rotation=16, ha="right")
        ax.set_title(f"({'a' if warps == 1 else 'b'}) {warps} Warp{'s' if warps == 2 else ''} per Core")
        ax.set_ylim(0, 66)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Execution Cycles (× 10³)")
    axes[0].annotate(
        "C (40.6k) < D (43.4k)",
        xy=(4 - 0.16, 40.62),
        xytext=(2.15, 50.5),
        fontsize=7.3,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#333333"},
    )
    axes[1].annotate(
        "E beats C by 13.6–15.0%",
        xy=(4 + 0.32, 32.90),
        xytext=(1.70, 45.5),
        fontsize=7.3,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_E},
        color="#00664B",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "fig1_dram_sweep_b4")


def fig2_stall_breakdown(grid):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75))
    short_k = ["A′", "B", "C", "D", "E"]
    x = np.arange(len(KERNELS))

    for b_idx, bs in enumerate((2, 4, 8)):
        ax = axes[b_idx]
        active, g_st, t_st = [], [], []
        for k in KERNELS:
            r = grid[(bs, 1, "L32_BW025", k)]
            c = r["cycles"] / 1000.0
            g = c * r["global_stall"]
            t = c * r["tma_stall"]
            active.append(c - g - t)
            g_st.append(g)
            t_st.append(t)
        active = np.array(active)
        g_st = np.array(g_st)
        t_st = np.array(t_st)

        ax.bar(x, active, color="#C8D2DC", label="Active / Fetch / Div" if b_idx == 0 else None)
        ax.bar(x, g_st, bottom=active, color=C_REF, label="Global Mem Stall" if b_idx == 0 else None)
        ax.bar(x, t_st, bottom=active + g_st, color=C_E, label="TMA Stall" if b_idx == 0 else None)
        for xi, tot in enumerate(active + g_st + t_st):
            ax.text(xi, tot + 1.5, f"{tot:.1f}k", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(x)
        ax.set_xticklabels(short_k)
        ax.set_title(f"({'abc'[b_idx]}) THREADS_PER_BLOCK = {bs}")
        ax.set_ylim(0, max(active + g_st + t_st) * 1.15)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Cycles at L32, BW=0.25 (× 10³)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    save_fig(fig, "fig2_stall_breakdown")


def fig3_h2_threads(grid):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))
    bs_list = [2, 4, 8]
    x = np.arange(len(bs_list))

    series = [
        (1, "default", "1w default", C_D, "-o"),
        (1, "L32_BW025", "1w L32 BW0.25", C_E, "-s"),
        (2, "L32_BW025", "2w L32 BW0.25", C_REF, "-^"),
    ]
    for w, st, lbl, col, fmt in series:
        pcts = []
        for bs in bs_list:
            best_sw = min(grid[(bs, w, st, "B")]["cycles"], grid[(bs, w, st, "C")]["cycles"])
            e_cyc = grid[(bs, w, st, "E")]["cycles"]
            pcts.append(100.0 * (best_sw - e_cyc) / best_sw)
        ax1.plot(x, pcts, fmt, color=col, lw=1.8, markersize=5.5, label=lbl)
        for xi, yi in zip(x, pcts):
            dx, dy = 0.0, 1.4
            if w == 1 and st == "default":
                if xi == 0:
                    dx, dy = -0.05, -2.9
                elif xi == 1:
                    dx, dy = 0.25, -0.3
                elif xi == 2:
                    dx, dy = 0.0, -3.0
            elif w == 1 and st == "L32_BW025":
                if xi == 0:
                    dx, dy = 0.08, 1.7
                elif xi == 1:
                    dx, dy = 0.0, -3.0
                elif xi == 2:
                    dx, dy = 0.22, 0.3
            elif w == 2 and st == "L32_BW025" and xi == 0:
                dx, dy = 0.24, -0.2
            ax1.text(xi + dx, yi + dy, f"{yi:.1f}%", ha="center", fontsize=7.2, color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["2\n(8 B/lane)", "4\n(4 B/lane)", "8\n(2 B/lane)"])
    ax1.set_xlabel("THREADS_PER_BLOCK")
    ax1.set_ylabel("E Cycle Reduction vs. Best SW (%)")
    ax1.set_title("(a) TMA Speedup vs. Block Width")
    ax1.set_ylim(0, 38)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(frameon=False, loc="upper right")

    bar_k = ["B", "C", "D", "E"]
    bar_lbl = ["B (SW tiled)", "C (SW DB)", "D (TMA)", "E (TMA DB)"]
    bar_col = [C_B, C_C, C_D, C_E]
    bw = 0.19
    for idx, (k, lbl, col) in enumerate(zip(bar_k, bar_lbl, bar_col)):
        vals = [grid[(bs, 1, "default", k)]["instructions"] / 1000.0 for bs in bs_list]
        bars = ax2.bar(x + (idx - 1.5) * bw, vals, width=bw, color=col, label=lbl)
        if k in ("C", "E"):
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}k", ha="center", fontsize=6.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["2", "4", "8"])
    ax2.set_xlabel("THREADS_PER_BLOCK")
    ax2.set_ylabel("Dynamic Instructions (× 10³)")
    ax2.set_title("(b) 1-Warp Instruction Count")
    ax2.set_ylim(0, 20)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig3_h2_threads_sweep")


def fig4_setup_crossover(grid, setup_rows, bisect_map):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85))

    curves = [
        ("D", 1, "1w D (TMA)", C_D, "--o"),
        ("E", 1, "1w E (TMA DB)", C_E, "-o"),
        ("D", 2, "2w D (TMA)", C_B, "--s"),
        ("E", 2, "2w E (TMA DB)", C_REF, "-s"),
    ]
    for k, w, lbl, col, fmt in curves:
        pts = sorted(
            (int(r["setup_cycles"]), int(r["cycles"]) / 1000.0)
            for r in setup_rows
            if r["kernel"] == k and int(r["warps"]) == w and r["setting"] == "L32_BW025"
        )
        xs, ys = zip(*pts)
        ax1.plot(xs, ys, fmt, color=col, lw=1.5, markersize=4, label=lbl)

    ax1.axhline(40.618, linestyle=":", color="#444444", lw=1.1, label="1w C (40.6k)")
    ax1.axhline(38.068, linestyle="-.", color="#111111", lw=1.1, label="2w C (38.1k)")
    ax1.axvline(170, linestyle=":", color="#991111", lw=1.2)
    ax1.text(188, 29.3, "Hopper ~170 cyc", fontsize=7.2, color="#991111")
    ax1.set_xlabel("TMA_SETUP_CYCLES")
    ax1.set_ylabel("Execution Cycles (× 10³)")
    ax1.set_title("(a) Setup Delay Sweep (B_T=4, L32 BW0.25)")
    ax1.set_xlim(-20, 1060)
    ax1.set_ylim(28, 80)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, loc="upper left", fontsize=7.0)

    regimes = [
        (2, 1, "default", "2L 1w\ndef"),
        (2, 1, "L32_BW025", "2L 1w\nL32"),
        (4, 1, "default", "4L 1w\ndef"),
        (4, 1, "L32_BW025", "4L 1w\nL32"),
        (8, 1, "default", "8L 1w\ndef"),
        (8, 1, "L32_BW025", "8L 1w\nL32"),
        (4, 2, "default", "4L 2w\ndef"),
        (4, 2, "L32_BW025", "4L 2w\nL32"),
    ]
    d_vals, e_vals = [], []
    for bs, w, st, _ in regimes:
        cB = grid[(bs, w, st, "B")]["cycles"]
        cC = grid[(bs, w, st, "C")]["cycles"]
        ref = "B" if cB <= cC else "C"
        for k, out in (("D", d_vals), ("E", e_vals)):
            row = bisect_map[(bs, w, st, k, ref)]
            if row["status"] == "bracketed":
                out.append(int(row["win_setup"]))
            elif row["status"] == "wins_through_1024":
                out.append(1024)
            else:
                out.append(0)

    x = np.arange(len(regimes))
    bw = 0.36
    b1 = ax2.bar(x - bw / 2, d_vals, width=bw, color=C_D, label="D vs. best SW")
    b2 = ax2.bar(x + bw / 2, e_vals, width=bw, color=C_E, label="E vs. best SW")
    ax2.axhline(170, linestyle=":", color="#991111", lw=1.2, label="Hopper ~170 cyc")
    for idx, (rect1, rect2, dv, ev) in enumerate(zip(b1, b2, d_vals, e_vals)):
        lbl1 = "0*" if (idx == 3 and dv == 0) else str(dv)
        ax2.text(rect1.get_x() + rect1.get_width() / 2, dv + 18, lbl1, ha="center", fontsize=6.5, color=C_D)
        ax2.text(rect2.get_x() + rect2.get_width() / 2, ev + 18, str(ev), ha="center", fontsize=6.5, color="#00664B")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r[3] for r in regimes], fontsize=7.0)
    ax2.set_ylabel("Bisection Boundary (cycles)")
    ax2.set_title("(b) Bisection Boundary vs. Best SW")
    ax2.set_ylim(0, 1300)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.8)

    fig.tight_layout()
    save_fig(fig, "fig4_setup_crossover")


def fig5_sky130(synth_rows):
    order = [
        "baseline16_itdiv",
        "shared64",
        "tma_sb_w1",
        "tma_sb_banked_w1",
        "tma_sb_w2",
        "tma_sb_banked_w2",
    ]
    labels = [
        "16b\nitdiv",
        "+Shared\n64",
        "+TMA\n1w flat",
        "+TMA\n1w bank",
        "+TMA\n2w flat",
        "+TMA\n2w bank",
    ]
    by_tag = {r["tag"]: r for r in synth_rows}
    areas = [float(by_tag[t]["cell_area_um2"]) / 1000.0 for t in order]
    flops = [int(by_tag[t]["flops"]) for t in order]
    f_tt = [float(by_tag[t]["tt_mhz"]) for t in order]
    f_ss = [float(by_tag[t]["ss_mhz"]) for t in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))
    x = np.arange(len(order))

    colors = [C_AP, C_C, "#7EC4B2", C_E, "#E79D6D", C_REF]
    bars = ax1.bar(x, areas, width=0.62, color=colors)
    for xi, (b, ar, fl) in enumerate(zip(bars, areas, flops)):
        ax1.text(xi, ar + 16, f"{ar:.0f}k\n({fl/1000:.1f}k FF)", ha="center", va="bottom", fontsize=6.4)
    ax1.annotate(
        "-4.4%\n(-27.4k)",
        xy=(3, areas[3] + 125),
        xytext=(1.75, 895),
        ha="center",
        fontsize=6.9,
        color="#00664B",
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_E},
    )
    ax1.annotate(
        "-7.1% (-58.6k)",
        xy=(5, areas[5] + 125),
        xytext=(4.3, 1035),
        ha="center",
        fontsize=6.9,
        color="#993D00",
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_REF},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.9)
    ax1.set_ylabel("Synthesized Cell Area (× 10³ µm²)")
    ax1.set_title("(a) sky130A Area and Sequential Cells")
    ax1.set_ylim(0, 1175)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)

    bw = 0.36
    b1 = ax2.bar(x - bw / 2, f_tt, width=bw, color=C_D, label="tt (25°C, 1.80V)")
    b2 = ax2.bar(x + bw / 2, f_ss, width=bw, color=C_SS, label="ss (100°C, 1.60V)")
    for b, v in zip(b1, f_tt):
        ax2.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.0f}", ha="center", fontsize=6.7)
    for b, v in zip(b2, f_ss):
        ax2.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.0f}", ha="center", fontsize=6.7)
    ax2.annotate(
        "Banked arbiter\n(156 → 220 MHz)",
        xy=(3 - bw / 2, f_tt[3] + 22),
        xytext=(2.05, 255),
        ha="center",
        fontsize=6.8,
        color="#005580",
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_D},
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.9)
    ax2.set_ylabel("Pre-Route r2r Frequency (MHz)")
    ax2.set_title("(b) Pre-Route Static Timing")
    ax2.set_ylim(0, 315)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "fig5_sky130_area_fmax")


def fig6_multi_workload(grid, bisect_map, w_sweep, w_bisect):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85))
    workloads = ["matmul16", "matmul32", "conv2d", "transpose32"]
    w_labels = ["MatMul\n16×16", "MatMul\n32×32", "Conv2D\n3×3 (8ch)", "Transpose\n32×32"]
    configs = [
        ("1w default", 1, "default", "default", C_D),
        ("1w L32 BW0.25", 1, "L32_BW025", "L32_BW0.25", C_C),
        ("2w default", 2, "default", "default", C_E),
        ("2w L32 BW0.25", 2, "L32_BW025", "L32_BW0.25", C_B),
    ]

    w_lookup = {}
    for r in w_sweep:
        w_lookup[(r["workload"], int(r["warps"]), r["dram"], r["kernel"])] = int(r["cycles"])
    wb_lookup = {}
    for r in w_bisect:
        wb_lookup[(r["workload"], int(r["warps"]), r["dram"], r["kernel"])] = int(r["win_setup"])

    x = np.arange(len(workloads))
    bw = 0.185

    for c_idx, (clbl, warps, m16_set, mw_set, col) in enumerate(configs):
        speedups = []
        crossovers = []
        for wl in workloads:
            if wl == "matmul16":
                best_sw = min(grid[(4, warps, m16_set, "B")]["cycles"], grid[(4, warps, m16_set, "C")]["cycles"])
                e_cyc = grid[(4, warps, m16_set, "E")]["cycles"]
                ref_k = "B" if grid[(4, warps, m16_set, "B")]["cycles"] <= grid[(4, warps, m16_set, "C")]["cycles"] else "C"
                co = int(bisect_map[(4, warps, m16_set, "E", ref_k)]["win_setup"])
            else:
                best_sw = min(w_lookup[(wl, warps, mw_set, "B")], w_lookup[(wl, warps, mw_set, "C")])
                e_cyc = w_lookup[(wl, warps, mw_set, "E")]
                co = wb_lookup[(wl, warps, mw_set, "E")]
            speedups.append(100.0 * (best_sw - e_cyc) / best_sw)
            crossovers.append(co)

        offs = (c_idx - 1.5) * bw
        bars1 = ax1.bar(x + offs, speedups, width=bw, color=col, label=clbl)
        for b, v in zip(bars1, speedups):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, rotation=35)

        bars2 = ax2.bar(x + offs, crossovers, width=bw, color=col)
        for b, v in zip(bars2, crossovers):
            ax2.text(b.get_x() + b.get_width() / 2, v + 14, f"{v}", ha="center", va="bottom", fontsize=6.0, rotation=45)

    ax1.set_xticks(x)
    ax1.set_xticklabels(w_labels, fontsize=7.5)
    ax1.set_ylabel("Cycle Reduction of E vs. Best SW (%)")
    ax1.set_title("(a) E Speedup Across Workloads")
    ax1.set_ylim(0, 31.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)

    ax2.axhline(170, color=C_REF, linestyle="--", linewidth=1.1, label="Hopper ~170-cyc gap")
    ax2.set_xticks(x)
    ax2.set_xticklabels(w_labels, fontsize=7.5)
    ax2.set_ylabel("Max Winning Setup (Cycles)")
    ax2.set_title("(b) E vs. Best SW Setup Crossover")
    ax2.set_ylim(0, 1180)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=7.3,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    save_fig(fig, "fig6_multi_workload")


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grid = {}
    for r in _read_csv("matmul16_grid.csv"):
        key = (int(r["block_size"]), int(r["warps"]), r["setting"], r["kernel"])
        grid[key] = {
            "cycles": int(r["cycles"]),
            "instructions": int(r["instructions"]),
            "requests": int(r["requests"]),
            "global_stall": float(r["global_stall"]),
            "shared_stall": float(r["shared_stall"]),
            "tma_stall": float(r["tma_stall"]),
        }
    setup_rows = _read_csv("tma_setup_sweep.csv")
    bisect_map = {
        (int(r["block_size"]), int(r["warps"]), r["setting"], r["kernel"], r["ref"]): r
        for r in _read_csv("tma_bisections.csv")
    }
    synth_rows = _read_csv("sky130_synthesis.csv")
    w_sweep = _read_csv("workloads_sweep.csv")
    w_bisect = _read_csv("workloads_bisection.csv")

    fig1_dram_sweep(grid)
    fig2_stall_breakdown(grid)
    fig3_h2_threads(grid)
    fig4_setup_crossover(grid, setup_rows, bisect_map)
    fig5_sky130(synth_rows)
    fig6_multi_workload(grid, bisect_map, w_sweep, w_bisect)
    print(f"Rendered 6 figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
