"""Draw the system architecture figure used in the paper and slides.

    python scripts/make_architecture_figure.py   ->  reports/figures/fig_architecture.{pdf,png}
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
INK, INK2 = "#1f2330", "#5b6170"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00a37a"
NL = "\n"


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                linewidth=1.1, edgecolor=color, facecolor="white"))
    ax.add_patch(FancyBboxPatch((x + 0.01, y + h - 0.025), w - 0.02, 0.012, boxstyle="square,pad=0",
                                linewidth=0, facecolor=color))
    ax.text(x + w / 2, y + h * 0.6, title, ha="center", va="center", fontsize=6.0, color=INK, weight="bold")
    ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center", fontsize=5.0, color=INK2, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, color=INK2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, shrinkA=0, shrinkB=0))


def main():
    fig = plt.figure(figsize=(7.6, 3.0))
    ax = fig.add_axes([0.005, 0.0, 0.99, 1.0])
    ax.set_xlim(-0.012, 1.012)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h, gap = 0.142, 0.27, 0.026
    xs = [i * (w + gap) for i in range(5)]
    top, bot = 0.6, 0.12
    ax.text(xs[0], 0.93, "Data (versioned, checksummed)", fontsize=6.5, color=INK2, style="italic")
    ax.text(xs[2], 0.93, "Vietnamese Text-to-Pandas", fontsize=6.5, color=BLUE, style="italic")
    ax.text(xs[0], bot + h / 2, NL.join(["Industry-aware", "emerging sequential", "patterns for", "early warning"]), fontsize=6.5, color=ORANGE, style="italic", va="center")
    row1 = [("CafeF + VNDirect", NL.join(["quarterly statements", "ICB L1-L4, listings"]), INK2),
            ("Features", NL.join(["519 firms, 9,489 firm-qtrs", "ratios, YoY, availability"]), INK2),
            ("Semantic parser", NL.join(["lexicon, typo / abbrev. repair,", "periods, tickers -> QueryFrame"]), BLUE),
            ("Code generation", NL.join(["rules, or LLM (Gemini) with", "schema / dict / few-shot"]), BLUE),
            ("Safe execution", NL.join(["AST allow-list, sandbox", "process, timeout"]), BLUE)]
    row2 = [("4-quarter windows", NL.join(["label: NI<0 & CFO<0 in t+1", "temporal splits, embargo"]), ORANGE),
            ("3-bit state encoder", NL.join(["CFO<0, debt>Q75, margin<Q25", "thresholds per ICB industry"]), ORANGE),
            ("Emerging patterns", NL.join(["GR = supp(risk)/supp(normal)", "GR >= 2, >= 3 firms"]), ORANGE),
            ("Logistic regression", NL.join(["history H + patterns", "selected on val. PR-AUC"]), ORANGE)]
    for x, (t, sub, c) in zip(xs, row1):
        box(ax, x, top, w, h, t, sub, c)
    for x, (t, sub, c) in zip(xs[1:], row2):
        box(ax, x, bot, w, h, t, sub, c)
    for i in range(4):
        arrow(ax, xs[i] + w, top + h / 2, xs[i + 1], top + h / 2, BLUE if i >= 1 else INK2)
    for i in range(1, 4):
        arrow(ax, xs[i] + w, bot + h / 2, xs[i + 1], bot + h / 2, ORANGE)
    arrow(ax, xs[1] + w / 2, top, xs[1] + w / 2, bot + h, INK2)
    px = xs[4] + w + 0.03
    ax.add_patch(FancyBboxPatch((px, bot), 1 - px - 0.005, top + h - bot,
                                boxstyle="round,pad=0.008,rounding_size=0.015",
                                linewidth=1.1, edgecolor=GREEN, facecolor="#eefaf5"))
    ax.text(px + (1 - px) / 2, (bot + top + h) / 2,
            NL.join(["Assistant", "service", "+ web app", "", "table", "chart", "Pandas code", "interpretation",
                     "sources", "risk card"]),
            ha="center", va="center", fontsize=6.0, color=INK, linespacing=1.35)
    arrow(ax, xs[4] + w, top + h / 2, px, top + h / 2, GREEN)
    arrow(ax, xs[4] + w, bot + h / 2, px, bot + h / 2, GREEN)
    out = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_architecture.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_architecture.png", dpi=220, bbox_inches="tight")
    print(out / "fig_architecture.png")


if __name__ == "__main__":
    main()
