import argparse
import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import steering_analysis as SA

LOCS = ["shelf", "table", "bed", "floor", "desk", "counter"]
KIND_NAMES = ["on the object's path", "only in an extra sentence", "never mentioned"]
KIND_SHORT = ["path", "extra", "none"]


def kind_of(item, loc):
    if loc in item["trajectory"]:
        return 0
    extra = {m["location"] for m in item.get("inserted", []) if "location" in m}
    return 1 if loc in extra else 2


def adjusted_shrink(vals, kind, short, long_, weights, min_cell=3):
    """mean(vals | short) - mean(vals | long), standardized to a fixed kind mix (only kinds present in both groups)."""
    ok = [k for k in weights if (short & (kind == k)).sum() >= min_cell and (long_ & (kind == k)).sum() >= min_cell]
    if not ok:
        return np.nan
    wsum = sum(weights[k] for k in ok)
    out = []
    for grp in (short, long_):
        out.append(sum(weights[k] / wsum * vals[grp & (kind == k)].mean() for k in ok))
    return out[0] - out[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steer_dir", default="steer_out")
    ap.add_argument("--dataset", default="dataset.json")
    ap.add_argument("--plots_dir", default="plots")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.plots_dir, exist_ok=True)
    items = {it["id"]: it for it in json.load(open(args.dataset))}
    rng = np.random.default_rng(0)

    summary, plot_data = {}, {}
    for path in sorted(glob.glob(os.path.join(args.steer_dir, "steer_*.csv"))):
        name = os.path.basename(path)[len("steer_"):-len(".csv")]
        D = SA.load_csv(path)
        A = SA.analyze(D)
        summary[name] = {}
        for tc, wc, label in [("oracle", "wrong", "STEERING"), ("patch", "patch_wrong", "PATCHING")]:
            cfg = SA.best_gap_config(A, tc, wc)
            if cfg is None:
                continue
            layer, alpha = cfg
            base = (D["split"] == "test") & (D["base_correct"] == 0) & (D["layer"] == layer) & (D["alpha"] == alpha) & (D["ntr"] >= 1)
            tmask, wmask = base & (D["cond"] == tc), base & (D["cond"] == wc) & D["keep"]
            true_hit = {int(i): int(f) for i, f in zip(D["id"][tmask], D["flip"][tmask])}
            ids, wr_hit, ntr, kind, gap = [], [], [], [], []
            for i in np.where(wmask)[0]:
                sid = int(D["id"][i])
                if sid not in true_hit or sid not in items:
                    continue
                ids.append(sid)
                wr_hit.append(int(D["flip"][i]))
                ntr.append(int(D["ntr"][i]))
                kind.append(kind_of(items[sid], LOCS[int(D["target"][i])]))
                gap.append(true_hit[sid] - int(D["flip"][i]))
            if len(ids) < 40:
                continue
            wr_hit, ntr, kind, gap = map(np.array, (wr_hit, ntr, kind, gap))
            short, long_ = ntr <= 2, ntr >= 3
            weights = {k: float((kind == k).mean()) for k in range(3)}

            print("\n" + "=" * 100)
            print(f"{name}  {label}  (layer {layer}" + (f", alpha {alpha:g}" if alpha >= 0 else "") + f";  {len(ids)} test failures with a valid wrong target)")
            print("=" * 100)
            print("Which kind of location is the wrong target?  (share of wrong targets, by number of moves)")
            print(f"  {'moves':>6}" + "".join(f"{k:>14}" for k in KIND_SHORT) + f"{'n':>6}")
            comp = {}
            for t in range(1, 5):
                m = ntr == t
                if m.sum():
                    comp[t] = [float((kind[m] == k).mean()) for k in range(3)]
                    print(f"  {t:>6}" + "".join(f"{comp[t][k]:>14.2f}" for k in range(3)) + f"{int(m.sum()):>6}")
            print("Wrong-target hit rate by kind and number of moves  (rate (n); '-' if fewer than 5 stories)")
            print(f"  {'moves':>6}" + "".join(f"{k:>14}" for k in KIND_SHORT) + f"{'all':>14}")
            byk = {k: {} for k in range(3)}
            for t in range(1, 5):
                row = ""
                for k in range(3):
                    m = (ntr == t) & (kind == k)
                    if m.sum() >= 5:
                        byk[k][t] = float(wr_hit[m].mean())
                        row += f"{wr_hit[m].mean():>8.2f} ({int(m.sum()):>3})"
                    else:
                        row += f"{'-':>14}"
                m = ntr == t
                print(f"  {t:>6}{row}" + (f"{wr_hit[m].mean():>8.2f} ({int(m.sum()):>3})" if m.sum() else ""))

            raw_wr = float(wr_hit[long_].mean() - wr_hit[short].mean()) if short.sum() and long_.sum() else np.nan
            raw_gap = float(gap[short].mean() - gap[long_].mean()) if short.sum() and long_.sum() else np.nan
            adj_gap = adjusted_shrink(gap.astype(float), kind, short, long_, weights)
            adj_wr = -adjusted_shrink(wr_hit.astype(float), kind, short, long_, weights)
            boots_gap, boots_wr = [], []
            for _ in range(args.n_boot):
                ix = rng.integers(0, len(gap), len(gap))
                g = adjusted_shrink(gap[ix].astype(float), kind[ix], short[ix], long_[ix], weights)
                w_ = -adjusted_shrink(wr_hit[ix].astype(float), kind[ix], short[ix], long_[ix], weights)
                if not np.isnan(g):
                    boots_gap.append(g)
                if not np.isnan(w_):
                    boots_wr.append(w_)
            ci = lambda b: (np.percentile(b, 2.5), np.percentile(b, 97.5)) if b else (np.nan, np.nan)
            cg, cw = ci(boots_gap), ci(boots_wr)
            print("\nDoes the effect survive holding the kind of wrong target fixed?  (1-2 moves vs 3-4 moves)")
            print(f"  wrong-target hit rate rises by   raw {raw_wr:+.2f}   kind-adjusted {adj_wr:+.2f}  [95% CI {cw[0]:+.2f}, {cw[1]:+.2f}]")
            print(f"  true-minus-wrong gap shrinks by  raw {raw_gap:+.2f}   kind-adjusted {adj_gap:+.2f}  [95% CI {cg[0]:+.2f}, {cg[1]:+.2f}]")
            summary[name][label] = {"layer": layer, "alpha": alpha, "n": len(ids), "composition": comp,
                                    "raw_wrong_rise": raw_wr, "adj_wrong_rise": adj_wr, "adj_wrong_ci": cw,
                                    "raw_gap_shrink": raw_gap, "adj_gap_shrink": adj_gap, "adj_gap_ci": cg}
            plot_data.setdefault(label, {})[name] = byk

    # one figure per condition: wrong-target hit rate by number of moves, one line per kind
    for label, models in plot_data.items():
        n = len(models)
        cols = min(4, n)
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.2 * rows + 0.6), sharey=True, squeeze=False)
        for ax, (name, byk) in zip(axes.flat, models.items()):
            for k, col in zip(range(3), ["tab:red", "tab:orange", "tab:blue"]):
                pts = sorted(byk[k].items())
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=4, color=col, label=KIND_NAMES[k])
            ax.set_title(name, fontsize=9)
            ax.set_xticks([1, 2, 3, 4])
            ax.set_xlabel("number of moves")
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3)
        axes.flat[0].set_ylabel("wrong-target hit rate")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        if handles:
            fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
        fig.suptitle(f"{label}: wrong-target hit rate by where that location appears in the story", fontsize=10)
        plt.tight_layout(rect=(0, 0.06, 1, 0.95))
        plt.savefig(os.path.join(args.plots_dir, f"wrong_target_kinds_{label.lower()}.png"), dpi=150)

    with open(os.path.join(args.steer_dir, "wrong_target_kinds.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nSaved {args.steer_dir}/wrong_target_kinds.json and plots in {args.plots_dir}/")


if __name__ == "__main__":
    main()