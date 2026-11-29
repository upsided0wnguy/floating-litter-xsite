"""Result plots for the paper, straight from results/*.csv.
Usage: python make_plots.py <results_dir> <out_dir>"""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R, OUT = (Path(sys.argv[1]), Path(sys.argv[2])) if len(sys.argv) > 2 else (Path(__file__).resolve().parent / "results", Path(__file__).resolve().parent / "paper_figs")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
})
TEXT, GRID, ZERO = "#191919", "#e3e3e3", "#666666"
# categorical slots 1-3 of the validated reference palette, fixed order: arm -> colour + marker
ARMS = [("imagenet", "ImageNet", "#257de0", "o"),
        ("imagenet_neg", "ImageNet+neg", "#f47230", "s"),
        ("swav", "SwAV", "#00b894", "^")]
SITE = {"tudgv": "TUD-GV", "oostpoort": "Oostpoort", "jakarta": "Jakarta",
        "groningen": "Groningen", "amsterdam": "Amsterdam", "hcmc": "HCMC"}

def read(name):
    return list(csv.DictReader(open(R / name)))

def tidy(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors=TEXT)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.6)

# ---------- Fig. RQ1: in-domain vs cross-city AP50 on the same test images ----------
gap = read("rq1_gap.csv")
fig, axes = plt.subplots(3, 1, figsize=(3.45, 2.75), sharex=True, gridspec_kw={"hspace": 0.55})
for ax, site in zip(axes, ["tudgv", "oostpoort", "jakarta"]):
    for k, (arm, label, col, mk) in enumerate(ARMS):
        g = [x for x in gap if x["site"] == site and x["arm"] == arm][0]
        y = -k
        ind, crs = float(g["AP50_in_domain"]), float(g["AP50_cross_site"])
        ax.plot([crs, ind], [y, y], color=col, linewidth=1.6, solid_capstyle="round", zorder=2)
        ax.plot(crs, y, marker=mk, ms=5.2, mfc="white", mec=col, mew=1.2, zorder=3)
        ax.plot(ind, y, marker=mk, ms=5.6, color=col, mec="white", mew=0.6, zorder=4)
    ax.set_yticks([0, -1, -2])
    ax.set_yticklabels([a[1] for a in ARMS])
    ax.set_ylim(-2.6, 0.6)
    ax.set_title(SITE[site], loc="left", fontweight="bold", pad=2, color=TEXT)
    tidy(ax)
axes[-1].set_xlim(0, 1)
axes[-1].set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axes[-1].set_xlabel("AP50 on the same test images", color=TEXT)
handles = [Line2D([], [], marker="o", ls="", ms=5, color="#555555", label="city in training (in-domain)"),
           Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec="#555555", mew=1.1, label="city held out (cross-city)")]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02),
           handletextpad=0.3, columnspacing=1.2)
fig.savefig(OUT / "fig_rq1.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT / "fig_rq1.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

# ---------- Fig. RQ2: forest plot of AP50 differences with 95% CIs ----------
comp = read("comparisons.csv")
SERIES = [("imagenet_neg-F2", "ImageNet+neg $-$ ImageNet", ARMS[1][2], ARMS[1][3], +0.17),
          ("swav-F4", "SwAV $-$ ImageNet", ARMS[2][2], ARMS[2][3], -0.17)]
order = ["tudgv", "oostpoort", "jakarta", "groningen", "amsterdam", "hcmc"]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), sharex=True, gridspec_kw={"wspace": 0.42})
for ax, fold, title in zip(axes, ["delft", "jakarta"],
                           ["Trained on Delft (Delft$\\rightarrow$Jakarta)", "Trained on Jakarta (Jakarta$\\rightarrow$Delft)"]):
    labels = []
    for i, site in enumerate(order):
        y = -i
        rows = {x["A"]: x for x in comp if x["fold"] == fold and x["B"] == "imagenet-F2" and x["test_site"] == site}
        role = rows["swav-F4"]["role"]
        if role == "in-domain":
            ax.axhspan(y - 0.45, y + 0.45, color="#f2f2f2", zorder=0, linewidth=0)
        labels.append(SITE[site] + (" (in-domain)" if role == "in-domain" else ""))
        for a, lab, col, mk, off in SERIES:
            r = rows[a]
            d, lo, hi = float(r["dAP50"]), float(r["dAP50_lo"]), float(r["dAP50_hi"])
            ax.plot([lo, hi], [y + off, y + off], color=col, linewidth=1.4, solid_capstyle="round", zorder=2)
            ax.plot(d, y + off, marker=mk, ms=4.6, color=col, mec="white", mew=0.5, zorder=3)
    ax.axvline(0, color=ZERO, linewidth=0.8, zorder=1)
    ax.set_yticks([-i for i in range(len(order))])
    ax.set_yticklabels(labels)
    ax.set_ylim(-len(order) + 0.45, 0.55)
    ax.set_title(title, loc="left", fontweight="bold", pad=3, color=TEXT)
    ax.set_xlim(-0.36, 0.20)
    ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2])
    ax.set_xlabel("Difference in AP50 (95% CI)", color=TEXT)
    tidy(ax)
handles = [Line2D([], [], color=c, marker=m, ms=4.6, linewidth=1.4, label=l) for _, l, c, m, _ in SERIES]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05),
           handletextpad=0.4, columnspacing=1.6)
fig.savefig(OUT / "fig_rq2.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT / "fig_rq2.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.iterdir()))
