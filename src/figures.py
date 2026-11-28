"""Architecture diagram (reports/figures/architecture.png).   python -m src.figures"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.common import path


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                fc=color, ec="#33415c", lw=1.2))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10.5, weight="bold")
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=8.2, color="#333")


def arrow(ax, a, b, text=""):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#33415c"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.22, text, ha="center", fontsize=7.8, color="#555")


def main():
    fig, ax = plt.subplots(figsize=(14, 6.4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    box(ax, 0.2, 4.6, 2.4, 1.3, "Yahoo Finance", "005930.KS, ^KS11,\n^SOX (t-1), KRW=X (t-1)", "#e8eef9")
    box(ax, 3.0, 4.6, 2.4, 1.3, "Data + features", "cleaning, adjusted prices,\npast-only indicators", "#e8eef9")
    box(ax, 5.8, 4.6, 2.6, 1.3, "DL model (frozen)", "seed ensemble,\ntrained on past data only", "#e8eef9")
    box(ax, 0.6, 2.2, 2.7, 1.4, "1. Forecast agent", "predicted return\n+ uncertainty", "#dbe6ff")
    box(ax, 3.8, 2.2, 2.7, 1.4, "2. Strategy agent", "BUY / SELL / HOLD,\ntrend filter + downtrend guard", "#ece0fb")
    box(ax, 7.0, 2.2, 2.7, 1.4, "3. Risk agent", "exposure, cash, stop-loss,\ndrawdown stop: approve/reduce/reject", "#fdebd0")
    box(ax, 10.2, 2.2, 3.0, 1.4, "4. Execution agent", "virtual fill at next open,\ncosts, portfolio, writes blocks", "#d8f0e3")
    box(ax, 9.0, 4.6, 4.6, 1.3, "Blockchain ledger (JSON lines)",
        "SHA-256 links + Ed25519 signatures, 1 block per agent action\nbacktest / replay / live kept separate",
        "#fff4c2")
    box(ax, 0.6, 0.2, 3.6, 1.2, "Modes (same agent code)", "backtest (last 12 months), replay,\nlive daily (GitHub Actions)", "#f1f1f1")
    box(ax, 9.2, 0.2, 4.4, 1.2, "Readable views", "ledger.html / CSV, Streamlit dashboard,\nverify_chain.py", "#f1f1f1")
    box(ax, 4.8, 0.2, 3.8, 1.2, "Orchestrator", "runs agents 1 -> 4 after each Seoul close;\nstate persisted between runs", "#f1f1f1")
    arrow(ax, (2.6, 5.25), (3.0, 5.25))
    arrow(ax, (5.4, 5.25), (5.8, 5.25))
    arrow(ax, (7.1, 4.6), (2.0, 3.6), "forecast")
    arrow(ax, (3.3, 2.9), (3.8, 2.9), "message")
    arrow(ax, (6.5, 2.9), (7.0, 2.9), "signal")
    arrow(ax, (9.7, 2.9), (10.2, 2.9), "order")
    arrow(ax, (11.8, 3.6), (11.3, 4.6), "blocks")
    arrow(ax, (13.75, 4.6), (13.75, 1.4), "")
    ax.set_title("Architecture: Deep Learning forecasts -> four autonomous agents -> signed blockchain ledger",
                 fontsize=12.5, weight="bold")
    fig.tight_layout()
    fig.savefig(path("reports/figures/architecture.png"), dpi=130)


if __name__ == "__main__":
    main()
