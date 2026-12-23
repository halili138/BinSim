"""Plot complete N2/6-31G products on a dual-socket EPYC 9755 node."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


ANCILLARY = Path(__file__).resolve().parent
SERIES = {
    "PySCF": ("#BC4C14", "s", "white"),
    "BinSim": ("#006994", "o", "#006994"),
}
PANELS = (
    ("mean_s", "(a)  Wall time per $Hv$ (s)", (0.032, 160), (0.05, 0.1, 0.3, 1, 3, 10, 30, 100)),
    ("efficiency_pct", "(b)  Parallel efficiency (%)", (-3, 105), range(0, 101, 20)),
    ("peak_rss_gib", "(c)  Peak RSS (GiB)", (1.8, 5.1), (2, 2.5, 3, 3.5, 4, 4.5, 5)),
    ("speedup_vs_pyscf", "(d)  Speedup over PySCF", (0.74, 1800), (1, 3, 10, 30, 100, 300, 1000)),
)


def time_label(seconds):
    if seconds < 1:
        return f"{1000 * seconds:.2f} ms"
    return f"{seconds:.4g} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ANCILLARY.parent / "figures/cpu-scaling.pdf")
    args = parser.parse_args()

    with (ANCILLARY / "cpu-hv.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["system"] == "N2"]
    threads = [1, 2, 4, *range(8, 257, 8)]
    matplotlib.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
        "font.size": 9, "axes.linewidth": 0.65, "axes.edgecolor": "#384652",
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    })
    ticks_x = [2**i for i in range(9)]
    fig, axes = plt.subplots(2, 2, figsize=(6.45, 4.7))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.855, bottom=0.115,
                        hspace=0.44, wspace=0.22)
    for ax, (field, title, limits, ticks) in zip(axes.flat, PANELS):
        ax.set_title(title, loc="left", fontsize=10.5, pad=6)
        ax.axvspan(128, 278, color="#EFF3F6", lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.92, 278)
        ax.set_xticks(ticks_x, [str(p) for p in ticks_x])
        if field in ("mean_s", "speedup_vs_pyscf"):
            ax.set_yscale("log")
            ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(*limits)
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.tick_params(length=2.6, width=0.6)
        ax.grid(axis="y", color="#D5DDE2", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        for name, (color, marker, fill) in SERIES.items():
            points = sorted((r for r in rows if r["method"] == name), key=lambda r: int(r["threads"]))
            if [int(r["threads"]) for r in points] != threads:
                raise ValueError(f"Incomplete N2 series for {name}")
            values = [float(r[field]) for r in points]
            ax.plot(threads, values, color=color, marker=marker, markersize=3.0,
                    markevery=[i for i, p in enumerate(threads) if p <= 32 or p == 48 or p % 32 == 0],
                    markeredgewidth=0.75, markerfacecolor=fill, linewidth=1.15, label=name)
            if field == "mean_s":
                ax.annotate(time_label(values[0]), (threads[0], values[0]), xytext=(4, 2),
                            textcoords="offset points", fontsize=8.5, color=color,
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
                label = time_label(values[-1])
            elif field == "speedup_vs_pyscf":
                if name == "BinSim":
                    ax.annotate(f"{values[0]:.2f}×", (threads[0], values[0]), xytext=(1, 6),
                                textcoords="offset points", fontsize=8.5, color=color)
                label = f"{values[-1]:.2f}×"
            elif field == "efficiency_pct":
                label = f"{values[-1]:.2f}%"
            else:
                label = f"{values[-1]:.3f}"
            offset = 7
            if name == "BinSim":
                if field == "peak_rss_gib":
                    offset = -12
                elif field in ("mean_s", "efficiency_pct"):
                    offset = 14
            ax.annotate(label, (threads[-1], values[-1]), xytext=(-1, offset),
                        textcoords="offset points", ha="right", fontsize=8.5, color=color)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.005),
               ncols=2, frameon=False, handlelength=2.3, columnspacing=2.0, fontsize=10)
    fig.supxlabel("OpenMP threads", x=0.53, y=0.017, fontsize=10.5)
    fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
