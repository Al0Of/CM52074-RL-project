"""Render the report panel from archived occupancy counts only."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

root = Path(__file__).parent / "results/EXP-011"
rows = list(csv.reader((root / "counts.csv").read_text().splitlines()))
fig, axes = plt.subplots(1, 3, figsize=(8.3, 3.1), layout="constrained")
for ax, arm, title in zip(axes, "ABC", ["Gaussian", "Constant replacement", "Annealed replacement"]):
    x = np.array([r[2:] for r in rows if r[1] == arm], int)
    assert x.shape == (3, 100) and np.all(x.sum(1) == 20000)
    n = (x > 0).sum(1)
    label = str(n.min()) if n.min() == n.max() else f"{n.min()}-{n.max()}"
    im = ax.imshow(x.mean(0).reshape(10, 10)/20000, cmap="viridis",
                   norm=LogNorm(1/60000, 1), interpolation="nearest")
    ax.set(xticks=[], yticks=[])
    ax.set_title(f"{title}\n{label} of 100 cells", fontsize=11)
bar = fig.colorbar(im, ax=axes, ticks=[.0001, .001, .01, .1, 1], shrink=.82)
bar.ax.set_yticklabels(["0.01%", "0.1%", "1%", "10%", "100%"])
bar.ax.set_title("Share", fontsize=10)
fig.suptitle("Portfolio draws on one shared map at fixed equal actor logits", fontsize=13)
fig.supxlabel("20,000 draws per seed  /  mean of three seeds  /  white cells received no draws", fontsize=10)
fig.savefig(root / "report.png", dpi=320)
