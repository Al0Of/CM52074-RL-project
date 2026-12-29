"""Plot the falling-price scenario from a missing_data output directory."""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

folder = Path(sys.argv[1])
if (folder / "valuation.png").exists():
    raise FileExistsError("Use a new output directory to preserve the existing plot.")
p = pd.read_csv(folder / "paths.csv")
s = pd.read_csv(folder / "sensitivity.csv")
gap = int(s.gap.max())
count_max = int(s.assets.max())
navy, teal, red = "#18304d", "#007d71", "#c05025"
plt.rcParams.update(
    {
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.titlecolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "font.size": 11,
    }
)
fig, axs = plt.subplots(1, 2, figsize=(12, 5.6))
fig.subplots_adjust(top=0.72, bottom=0.23, left=0.08, right=0.97, wspace=0.31)
fig.text(
    0.045,
    0.895,
    "How missing prices distort portfolio value",
    fontsize=22,
    weight="bold",
)
fig.text(
    0.045,
    0.815,
    "Synthetic decline of 0.5% per day   /   10 initially equal holdings   /   No trades",
    fontsize=12,
)
a, b = axs
for ax in axs:
    ax.grid(axis="y", color="#dce4e9")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
x = p.query("path=='fall' and -5<=offset<=@gap+6")
a.axvspan(0, gap - 1, color="#f9eae2")
for col, label, color in [
    ("complete", "Complete", teal),
    ("filled", "Forward-filled", red),
]:
    a.plot(x.offset, x[col], label=label, color=color, lw=2.7)
a.set(
    title=f"{gap}-day gap affecting {count_max} of 10 assets",
    xlabel="Trading days from first missing price",
    ylabel="Portfolio value (initial = 100)",
)
a.legend(frameon=False, loc="lower left", fontsize=9)
for count in sorted(s.assets.unique(), reverse=True):
    color = {8: red, 3: navy, 1: teal}.get(count, plt.cm.tab10(int(count) - 1))
    y = s.query("path=='fall' and assets==@count")
    b.plot(y.gap, y.peak_abs_error_pct, "o-", color=color, lw=2, ms=5)
    b.lines[-1].set_label(f"{count} asset(s)")
b.set(
    title="Peak overstatement by assets affected",
    ylim=(0, None),
    xlabel="Missing trading days",
    ylabel="Error vs complete value (%)",
)
b.legend(frameon=False, ncol=2, fontsize=8)
fig.text(
    0.045,
    0.055,
    f"Prices resume on day {gap}. The portfolio values converge immediately, concentrating the missed decline into one return.",
    fontsize=10,
)
fig.savefig(folder / "valuation.png", dpi=170)
