import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from probing import wilson

LOCS = ["shelf", "table", "bed", "floor", "desk", "counter"]
ap = argparse.ArgumentParser()
ap.add_argument("--results_dir", default="outputs")
ap.add_argument("--plots_dir", default="plots")
args = ap.parse_args()
os.makedirs(args.plots_dir, exist_ok=True)

fig, ax = plt.subplots(figsize=(6.2, 3.8))
print("MARGIN CHECK: mean gap between the top two location log-probs (test split)")
print(f"{'model':<12}{'group':<10}" + "".join(f"{f'{t} moves':>14}" for t in range(0, 5)))
for i, path in enumerate(sorted(glob.glob(os.path.join(args.results_dir, "results_*.json")))):
    name = os.path.basename(path)[len("results_"):-len(".json")]
    if "limit" in name:
        continue
    R = [r for r in json.load(open(path)) if r["split"] == "test"]
    xs, ys, lo, hi = [], [], [], []
    for t in range(0, 5):
        sub = [r for r in R if r["num_transfers"] == t and not r["parse_failed"]]
        if sub:
            k, n = sum(r["is_correct"] for r in sub), len(sub)
            l, h = wilson(k, n)
            xs.append(t); ys.append(k / n); lo.append(max(0.0, k / n - l)); hi.append(max(0.0, h - k / n))
    ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", ms=4, capsize=2, color=plt.get_cmap("tab10")(i), label=name)
    for grp, want in [("failures", False), ("successes", True)]:
        cells = []
        for t in range(0, 5):
            m = []
            for r in R:
                if r["num_transfers"] == t and bool(r["logit_correct"]) == want:
                    lp = sorted(r["loc_logprobs"][l] for l in LOCS)
                    m.append(lp[-1] - lp[-2])
            cells.append(f"{np.mean(m):.2f} (n={len(m)})" if len(m) >= 5 else "-")
        print(f"{name:<12}{grp:<10}" + "".join(f"{c:>14}" for c in cells))
ax.axhline(1 / 6, color="gray", ls=":")
ax.set_xlabel("number of moves"); ax.set_ylabel("model accuracy (test)"); ax.set_ylim(0, 1.02)
ax.set_xticks(range(5)); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig(os.path.join(args.plots_dir, "accuracy_by_transfers.png"), dpi=170)
print(f"\nSaved {args.plots_dir}/accuracy_by_transfers.png")