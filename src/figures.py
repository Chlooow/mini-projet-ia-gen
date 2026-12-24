"""Graphiques du rapport, à partir de runs/results.json et runs/split.csv."""
import csv, json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, INDIGO, TEAL = "#0F1B4C", "#4648F4", "#12856D"
out = Path("assets"); out.mkdir(exist_ok=True)
res = json.loads(Path("runs/results.json").read_text())["scenarios"]
names = list(res)

fig, axes = plt.subplots(1, 4, figsize=(10, 3), sharey=True)
for ax, m, title in zip(axes, ["precision", "recall", "f1", "auroc"], ["Précision", "Rappel", "F1", "AUROC"]):
    for i, n in enumerate(names):
        v, sd = res[n][m]
        ax.errorbar(i, v, yerr=sd, fmt="o", color=[NAVY, TEAL, INDIGO][i], capsize=4)
        ax.annotate(f"{v:.3f}", (i, v), xytext=(6, -10), textcoords="offset points", fontsize=8)
    ax.set(title=title, xlim=(-.4, len(names) - .3), ylim=(.8, 1.05))
    ax.set_xticks(range(len(names)), names, rotation=30, fontsize=8)
fig.suptitle("Test réel, moyenne ± écart-type (axe tronqué à 0,8)", fontsize=10)
fig.tight_layout(); fig.savefig(out / "resultats.png", dpi=180)

with open("runs/split.csv") as f:
    count = Counter((r["type"], r["split"]) for r in csv.DictReader(f))
types, left = ["good", "broken_large", "broken_small", "contamination"], [0] * 4
fig, ax = plt.subplots(figsize=(8, 2.8))
for split, color in zip(["train", "val", "test"], [NAVY, INDIGO, TEAL]):
    values = [count[t, split] for t in types]
    ax.barh(types, values, left=left, color=color, label=split)
    left = [a + b for a, b in zip(left, values)]
for i, total in enumerate(left):
    ax.text(total + 2, i, str(total), va="center", fontsize=9)
ax.invert_yaxis(); ax.legend(); ax.set_title("Images par type et par partition", fontsize=10)
fig.tight_layout(); fig.savefig(out / "donnees.png", dpi=180)