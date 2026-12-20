#!/usr/bin/env python3
"""Draw Figures 2 to 6 of the paper from the files in results/.

  python paper/figures.py --out figures [--fonts DIR]

--fonts is a directory with the Linux Biolinum .ttf files used in the paper. Without it the figures use the
default font of matplotlib.
"""
import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from tables import DIRECTIONS, LINE, crispri, pick, published, read

INK, MUTE, GRID = "#1E232B", "#5F6771", "#C9CED4"
MODEL = {  # colour, marker, label
    "mean": ("#7E8690", "D", "Mean"),
    "affine": ("#2F6690", "o", "Affine"),
    "rbf": ("#C8553D", "s", "RBF"),
    "expression": ("#1F8A80", "^", "Expression ridge"),
    "state": ("#8C5296", "v", "STATE ridge"),
    "tahoe": ("#D68C1E", "P", "Tahoe ridge"),
    "tabicl": ("#1E232B", "*", "TabICL"),
}
PAIRS = ("A549-K562", "A549-MCF7", "K562-MCF7")
ANCHORS = (4, 8, 16, 32, 64)


def setup(fonts, size=7.6):
    if fonts:
        for f in sorted(fonts.glob("*.ttf")):
            font_manager.fontManager.addfont(str(f))
        name = "Linux Biolinum O"
        plt.rcParams.update({"font.family": name, "mathtext.fontset": "custom", "mathtext.rm": name,
                             "mathtext.it": f"{name}:italic", "mathtext.bf": name})
    plt.rcParams.update({
        "font.size": size, "axes.labelsize": size, "axes.titlesize": size,
        "xtick.labelsize": size - 0.6, "ytick.labelsize": size - 0.6, "legend.fontsize": size - 0.4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": INK,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "legend.frameon": False, "axes.unicode_minus": True})


def values(row):
    return {k: float(v) for k, v in row.items() if k in ("no_change", "mean", "G", "G_shuffled", "U", "U_low", "U_high", "I") and v}


def sciplex(pair, model, anchors=32, draws=1):
    return values(pick(read("sciplex3"), pair=pair, model=model, anchors=anchors, draws=draws, loss="weighted", shuffle="stratified"))


def ridge(dataset, model, **where):
    return values(pick(read("crispri_ridge"), dataset=dataset, direction="both", loss="weighted", shuffle="stratified",
                       model=model, **where))


def drugmatrix(model):
    return values(pick(read("drugmatrix"), direction="both", model=model, loss="weighted", shuffle="global"))


def frangieh():
    return values(pick(read("published_methods"), dataset="frangieh"))


# ---------------- Figure 2: what the gain over source copy consists of ----------------
def fig_parts():
    rows = []  # label, no change, Mean, {model: gain}
    for dataset, direction in DIRECTIONS:
        r = {m: values(crispri(m, dataset, direction)) for m in ("affine", "rbf", "expression")}
        rows.append((" → ".join(LINE[x] for x in direction.split("_to_")), r["affine"]["no_change"], r["affine"]["mean"],
                     {m: v["G"] for m, v in r.items()}))
    for pair in PAIRS:
        rbf = sciplex(pair, "rbf", draws=3)
        rows.append((pair.replace("-", "–"), rbf["no_change"], rbf["mean"], {"affine": sciplex(pair, "affine")["G"], "rbf": rbf["G"]}))
    r = {m: drugmatrix(m) for m in ("affine", "rbf")}
    rows.append(("DrugMatrix", r["affine"]["no_change"], r["affine"]["mean"], {m: v["G"] for m, v in r.items()}))
    rows.append(("Frangieh et al.", frangieh()["no_change"], frangieh()["mean"], {"tabicl": frangieh()["G"]}))
    ys = [0, 1, 2.35, 3.35, 4.7, 5.7, 6.7, 8.05, 9.4]
    fig, ax = plt.subplots(figsize=(3.34, 2.75))
    fig.subplots_adjust(left=0.345, right=0.985, top=0.865, bottom=0.125)
    for y, (name, nc, mu, models) in zip(ys, rows):
        ax.barh(y, nc, height=0.62, color="#D5DADF", linewidth=0)
        if mu > nc: ax.barh(y, mu - nc, left=nc, height=0.62, color="#9AA2AB", linewidth=0)
        for m, v in models.items():
            c, mk, _ = MODEL[m]
            ax.plot(v, y, mk, color=c, markersize=5.6 if mk == "*" else 4.4, markeredgecolor="white", markeredgewidth=0.45, zorder=4)
    ax.set_yticks(ys, [x[0] for x in rows]); ax.set_ylim(10.0, -0.6); ax.set_xlim(0, 61); ax.tick_params(axis="y", length=0)
    for y, n in ((0.5, "Replogle"), (2.85, "Nadig"), (5.7, "sci-Plex 3")):
        ax.text(-0.525, y, n, transform=ax.get_yaxis_transform(), rotation=0, ha="left", va="center", color=MUTE)
    ax.set_xlabel("Gain over source copy (%)", labelpad=2)
    h = [Line2D([], [], linestyle="none", marker="s", markersize=5.5, color=c, label=l) for c, l in (("#D5DADF", "No change"), ("#9AA2AB", "added by Mean"))]
    h += [Line2D([], [], linestyle="none", marker=MODEL[m][1], color=MODEL[m][0], markersize=4.6, label=MODEL[m][2]) for m in ("affine", "expression", "rbf", "tabicl")]
    fig.legend(handles=h, loc="upper center", ncol=3, handletextpad=0.2, columnspacing=1.6, labelspacing=0.3, bbox_to_anchor=(0.53, 1.02), borderpad=0.1)
    return fig


# ---------------- Figure 3: gain over Mean against dependence ----------------
def fig_map():
    pts = [(m, dataset, values(crispri(m, dataset, "both"))) for dataset in ("replogle", "nadig")
           for m in ("affine", "rbf", "expression", "tahoe", "state")]
    pts += [("rbf", "sciplex", sciplex(pair, "rbf", draws=3)) for pair in PAIRS]
    pts += [("affine", "sciplex", sciplex(pair, "affine")) for pair in PAIRS]
    pts += [(m, "drugmatrix", drugmatrix(m)) for m in ("affine", "rbf")] + [("tabicl", "frangieh", frangieh())]
    fig, ax = plt.subplots(figsize=(3.34, 2.45))
    fig.subplots_adjust(left=0.125, right=0.985, top=0.985, bottom=0.135)
    ax.axhspan(0, 9, color="#E7F1EF", zorder=0, linewidth=0)
    ax.axhline(0, color=INK, linewidth=0.7, zorder=1)
    for m, d, v in pts:  # shape and colour: model; fill: Replogle filled, Nadig open; the other datasets are small and labelled
        c, mk, _ = MODEL[m]; small = d not in ("replogle", "nadig"); s = {"*": 1.5, "P": 1.15}.get(mk, 1.0)
        ax.plot(v["I"], v["U"], mk, color=c, markersize=(3.4 if small else 5.2) * s, markerfacecolor="white" if d == "nadig" else c,
                markeredgecolor=c if d == "nadig" else "white", markeredgewidth=1.0 if d == "nadig" else 0.4, zorder=3)
    ax.set_xlim(-0.4, 16.2); ax.set_ylim(-46, 9)
    ax.set_xlabel("Dependence on the correspondence $I$ (points)", labelpad=2)
    ax.set_ylabel("Gain over Mean $U$ (points)", labelpad=1)
    ax.text(16.0, 8.1, "better than Mean", ha="right", va="top", color=MUTE)
    ax.text(16.0, -1.2, "worse than Mean", ha="right", va="top", color=MUTE)
    for m, x, y, ha in (("affine", 2.5, 4.0, "left"), ("rbf", 4.9, -20.4, "left"), ("expression", 8.6, 6.0, "center"),
                        ("state", 8.5, -4.6, "center"), ("tahoe", 13.0, -34.2, "center")):
        ax.text(x, y, MODEL[m][2], color=MODEL[m][0], ha=ha, va="center")
    for x, y, n in ((0.6, -16.4, "sci-Plex 3"), (8.9, -13.2, "sci-Plex 3"), (1.85, -4.4, "DrugMatrix"), (4.9, -27.6, "DrugMatrix"), (1.75, -8.2, "TabICL, Frangieh et al.")):
        ax.text(x, y, n, color=MUTE, ha="left", va="center", fontsize=6.6)
    ax.legend(handles=[Line2D([], [], linestyle="none", marker="o", color=MUTE, markersize=4.4, label="Replogle"),
                       Line2D([], [], linestyle="none", marker="o", color=MUTE, markerfacecolor="white", markeredgewidth=1.0, markersize=4.4, label="Nadig")],
              loc="lower left", bbox_to_anchor=(0.0, -0.01), handletextpad=0.1, labelspacing=0.28, borderpad=0.2)
    return fig


# ---------------- Figure 4: ridge penalty ----------------
def fig_penalty():
    fig, axes = plt.subplots(1, 3, figsize=(3.34, 1.72), gridspec_kw={"width_ratios": [1.15, 0.8, 1.15]})
    fig.subplots_adjust(left=0.115, right=0.995, top=0.775, bottom=0.205, wspace=0.36)
    for study, (style, fill) in {"replogle": ("-", True), "nadig": ((0, (3, 1.5)), False)}.items():
        for m in ("expression", "tahoe"):
            rows = sorted((r for r in read("crispri_ridge") if (r["experiment"], r["dataset"], r["direction"], r["loss"], r["model"], r["shuffle"])
                           == ("penalty_path", study, "both", "weighted", m, "stratified")), key=lambda r: float(r["penalty"]))
            alpha = [float(r["penalty"]) for r in rows]
            row = {k: [float(r[k]) for r in rows] for k in ("U", "U_low", "U_high", "I")}
            c, mk, _ = MODEL[m]; n = alpha.index(1000)
            for ax, k, s in ((axes[0], "U", 0), (axes[1], "U", n), (axes[2], "I", 0)):
                if k == "U": ax.fill_between(alpha[s:], row["U_low"][s:], row["U_high"][s:], color=c, alpha=0.15, linewidth=0)
                ax.plot(alpha[s:], row[k][s:], linestyle=style, color=c, marker=mk, markersize=3.2, linewidth=1.0,
                        markerfacecolor=c if fill else "white", markeredgewidth=0.7)
    for ax, title, ticks, lab in zip(axes, ("$U$", "$U$, enlarged", "$I$"), ([0.1, 10, 1000], [1000, 10000], [0.1, 10, 1000]), (["0.1", "10", "1k"], ["1k", "10k"], ["0.1", "10", "1k"])):
        ax.set_title(title, pad=3); ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_major_formatter(FixedFormatter(lab))
    for ax in axes[:2]:
        ax.axhline(0, color=INK, linewidth=0.6, zorder=1)
    axes[0].set_ylim(-46, 12); axes[1].set_ylim(-6, 10); axes[2].set_ylim(0, 16); axes[0].set_ylabel("Points", labelpad=0)
    fig.text(0.555, 0.005, "Ridge penalty", ha="center", va="bottom")
    h = [Line2D([], [], color=MODEL[m][0], marker=MODEL[m][1], markersize=3.4, linewidth=1.0, label=MODEL[m][2]) for m in ("expression", "tahoe")]
    h += [Line2D([], [], color=MUTE, linewidth=1.0, label="Replogle"), Line2D([], [], color=MUTE, linewidth=1.0, linestyle=(0, (3, 1.5)), label="Nadig")]
    fig.legend(handles=h, loc="upper center", ncol=4, handlelength=1.9, columnspacing=0.9, handletextpad=0.35, bbox_to_anchor=(0.53, 1.035))
    return fig


# ---------------- Figure 6: TabICL at two anchor numbers ----------------
def tabicl_errors(destination, anchors, genes):
    """Error of each fold divided by the error of Mean."""
    rows = published("tabicl", destination, anchors, genes)
    of_mean = [1 - float(r["mean"]) / 100 for r in rows]
    return {"copy": [1 / m for m in of_mean],
            **{name: [(1 - float(r[k]) / 100) / m for r, m in zip(rows, of_mean)]
               for name, k in (("zero", "no_change"), ("tabicl", "G"), ("shuffled", "G_shuffled"))}}


def fig_tabicl():
    series = [("copy", "#7D8B2F", "p", True, "Source copy"), ("zero", "#A3ABB4", "s", True, "No change"),
              ("tabicl", INK, "*", True, "TabICL"), ("shuffled", INK, "*", False, "TabICL, shuffled")]
    fig, axes = plt.subplots(1, 2, figsize=(3.34, 2.15), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.99, top=0.80, bottom=0.21, wspace=0.07)
    for ax, (endpoint, title) in zip(axes, (("all", "All genes"), ("20_de", "20 DE genes"))):
        for x0, line in ((0, "hepg2"), (2.35, "jurkat")):
            errors = [tabicl_errors(line, k, endpoint) for k in (32, 312)]
            for key, c, mk, fill, _ in series:
                ys = [e[key] for e in errors]
                for dx, v in zip((0, 1), ys):
                    ax.plot([x0 + dx + (0.13 if dx else -0.13)] * 5, v, "o", color=c, markersize=2.1, markeredgewidth=0, alpha=0.7, zorder=2)
                ax.plot([x0, x0 + 1], [mean(v) for v in ys], color=c, linewidth=1.0, marker=mk, markersize=6.4 if mk == "*" else 4.0,
                        linestyle="-" if fill else (0, (2, 1.4)), markerfacecolor=c if fill else "white", markeredgewidth=0.8, zorder=3)
        ax.axhline(1, color=MUTE, linewidth=0.6, linestyle=(0, (4, 2)), zorder=0)
        ax.set_xticks([0, 1, 2.35, 3.35], ["32", "312", "32", "312"]); ax.set_xlim(-0.45, 3.8)
        ax.set_title(title, pad=3)
        for x, n in ((0.5, "HepG2"), (2.85, "Jurkat")):
            ax.text(x, -0.165, n, transform=ax.get_xaxis_transform(), ha="center", va="top")
    axes[0].set_ylim(0.45, 1.70)
    axes[0].set_ylabel("Error (Mean = 1)", labelpad=1)
    fig.text(0.555, 0.005, "Number of anchors and new cell line", ha="center", va="bottom")
    fig.legend(handles=[Line2D([], [], color=c, marker=mk, markersize=6.0 if mk == "*" else 4.0, linewidth=1.0, linestyle="-" if f else (0, (2, 1.4)),
                               markerfacecolor=c if f else "white", label=l) for _, c, mk, f, l in series],
               loc="upper center", ncol=4, handlelength=1.6, columnspacing=0.8, handletextpad=0.35, bbox_to_anchor=(0.53, 1.03))
    return fig


# ---------------- Figure 5: number of anchors ----------------
def fig_anchors():
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.72), sharey=True)
    fig.subplots_adjust(left=0.058, right=0.995, top=0.80, bottom=0.20, wspace=0.09)
    def line(ax, m, v, shuffled=False):
        c, mk, _ = MODEL[m]
        ax.plot(range(5), v, color=c, marker=mk, markersize=3.6, linewidth=1.0, linestyle=(0, (2, 1.4)) if shuffled else "-",
                markerfacecolor="white" if shuffled else c, markeredgewidth=0.8)
    for ax, (study, title) in zip(axes, (("replogle", "Replogle"), ("nadig", "Nadig"))):
        f = [ridge(study, "expression", experiment="anchors", anchors=k) for k in ANCHORS]
        line(ax, "mean", [x["mean"] for x in f])
        line(ax, "expression", [x["G"] for x in f])
        line(ax, "expression", [x["G_shuffled"] for x in f], True)
        no_change = values(crispri("affine", study, "both"))["no_change"]
        ax.axhline(no_change, color=MUTE, linewidth=0.8, linestyle=(0, (4, 2)), zorder=1); ax.set_title(title, pad=3)
    for ax, pair in zip(axes[2:], PAIRS):
        affine, rbf = ([sciplex(pair, m, k) for k in ANCHORS] for m in ("affine", "rbf"))
        line(ax, "mean", [x["mean"] for x in rbf]); line(ax, "affine", [x["G"] for x in affine])
        line(ax, "rbf", [x["G"] for x in rbf]); line(ax, "rbf", [x["G_shuffled"] for x in rbf], True)
        ax.axhline(rbf[0]["no_change"], color=MUTE, linewidth=0.8, linestyle=(0, (4, 2)), zorder=1); ax.set_title("sci-Plex 3, " + pair.replace("-", "–"), pad=3)
    for ax in axes:
        ax.axhline(0, color=GRID, linewidth=0.7, zorder=0); ax.set_xticks(range(5), ANCHORS); ax.set_xlim(-0.3, 4.3)
    axes[0].set_ylabel("Gain over source copy (%)", labelpad=1)
    fig.text(0.527, 0.0, "Number of anchors", ha="center", va="bottom")
    def h(m, s=False):
        c, mk, l = MODEL[m]
        return Line2D([], [], color=c, marker=mk, markersize=3.6, linewidth=1.0, linestyle=(0, (2, 1.4)) if s else "-",
                      markerfacecolor="white" if s else c, label=l + (", shuffled" if s else ""))
    fig.legend(handles=[Line2D([], [], color=MUTE, linewidth=0.8, linestyle=(0, (4, 2)), label="No change"), h("mean"), h("expression"), h("expression", True), h("affine"), h("rbf"), h("rbf", True)], loc="upper center",
               ncol=7, handlelength=1.9, columnspacing=1.2, handletextpad=0.4, bbox_to_anchor=(0.527, 1.035))
    return fig


FIGURES = {"figure2_parts": fig_parts, "figure3_map": fig_map, "figure4_penalty": fig_penalty,
           "figure5_anchors": fig_anchors, "figure6_tabicl": fig_tabicl}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--fonts", type=Path)
    args = parser.parse_args()
    setup(args.fonts)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        draw().savefig(args.out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        print("wrote", args.out / f"{name}.pdf")
