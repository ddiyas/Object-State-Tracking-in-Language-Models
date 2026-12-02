import argparse
import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CONDS = ["patch", "patch_wrong", "oracle", "wrong", "probe", "random"]
COLORS = {"patch": "tab:purple", "patch_wrong": "plum", "oracle": "tab:green", "wrong": "tab:orange",
          "probe": "tab:blue", "random": "tab:gray", "zero": "black"}
DESC = {
    "patch": "patch: replace with a correct story's state (upper bound)",
    "oracle": "oracle: steer toward the TRUE answer",
    "probe": "probe-target: steer toward the probe's guess; flip = answer becomes CORRECT (deployable)",
    "random": "random direction, same norm (null)",
    "wrong": "steer toward a WRONG location (specificity control)",
    "patch_wrong": "patch from a correct story with a WRONG answer (control)",
}


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def load_csv(path):
    cols = {k: [] for k in ["id", "split", "ntr", "y", "base_correct", "layer", "cond", "alpha", "rseed", "pred"]}
    with open(path) as f:
        reader = csv.DictReader(f)
        has_target = "target" in reader.fieldnames
        if has_target:
            cols["target"] = []
        for r in reader:
            for k in cols:
                cols[k].append(r[k])
    D = {k: np.array(v) for k, v in cols.items()}
    for k in ["id", "ntr", "y", "base_correct", "layer", "rseed", "pred"] + (["target"] if has_target else []):
        D[k] = D[k].astype(int)
    D["alpha"] = np.nan_to_num(D["alpha"].astype(float), nan=-1.0)
    if not has_target:
        D["target"] = D["y"].copy()
    D["hit"] = D["pred"] == D["target"]      # reached the location the intervention was aiming at
    D["right"] = D["pred"] == D["y"]         # equals the true answer
    # 'flip' = what each condition is scored on. The probe-target condition aims at the probe's GUESS, so it is
    # scored on whether the answer became CORRECT; every other condition on reaching its own target.
    D["flip"] = np.where(D["cond"] == "probe", D["right"], D["hit"])
    # A randomly chosen WRONG target sometimes equals the answer the model already gave (a free 'hit' with no
    # intervention). Drop those rows for the two wrong-target controls.
    zero_pred = {(int(i), int(l)): int(pr) for i, l, pr in zip(D["id"][D["cond"] == "zero"], D["layer"][D["cond"] == "zero"],
                                                              D["pred"][D["cond"] == "zero"])}
    keep = np.ones(len(D["id"]), dtype=bool)
    for k in np.where(np.isin(D["cond"], ["wrong", "patch_wrong"]))[0]:
        if zero_pred.get((int(D["id"][k]), int(D["layer"][k]))) == int(D["target"][k]):
            keep[k] = False
    D["keep"] = keep
    return D


def stats_for(D, mask):
    mask = mask & D["keep"]
    fail = mask & (D["base_correct"] == 0)
    succ = mask & (D["base_correct"] == 1)
    return {"nf": int(fail.sum()), "kf": int((fail & D["flip"]).sum()),
            "ns": int(succ.sum()), "kd": int((succ & ~D["right"]).sum())}


def fmt_rate(k, n):
    if n == 0:
        return "   -   "
    lo, hi = wilson(k, n)
    return f"{k / n:.2f} [{lo:.2f},{hi:.2f}]"


def analyze(D):
    out = {"configs": {}, "selected": {}}
    for sp in ["val", "test"]:
        m_sp = D["split"] == sp
        for cond in sorted(set(D["cond"])):
            m_c = m_sp & (D["cond"] == cond)
            for l in sorted(set(D["layer"][m_c])):
                for a in sorted(set(D["alpha"][m_c & (D["layer"] == l)])):
                    out["configs"][(sp, cond, int(l), float(a))] = stats_for(D, m_c & (D["layer"] == l) & (D["alpha"] == a))

    for cond in CONDS:
        best, best_score = None, -9
        for (sp, c, l, a), s in out["configs"].items():
            if sp != "val" or c != cond or s["nf"] == 0:
                continue
            flip = s["kf"] / s["nf"]
            dmg = s["kd"] / s["ns"] if s["ns"] else 0.0
            score = flip - dmg if cond == "probe" else flip       # probe-target must also not break correct stories
            key = (score, -a, -l)                                  # ties -> weaker alpha, earlier layer
            if best is None or key > best_score:
                best, best_score = (l, a), key
        out["selected"][cond] = best
    return out


def best_gap_config(A, true_cond, wrong_cond):
    """(layer, alpha) maximizing [true-target flip - wrong-target hit] on VAL."""
    best, best_key = None, None
    for (sp, c, l, a), s1 in A["configs"].items():
        if sp != "val" or c != true_cond or s1["nf"] == 0:
            continue
        s2 = A["configs"].get(("val", wrong_cond, l, a))
        if not s2 or s2["nf"] == 0:
            continue
        key = (s1["kf"] / s1["nf"] - s2["kf"] / s2["nf"], -l, -a)
        if best_key is None or key > best_key:
            best, best_key = (l, a), key
    return best


def gap_trend(D, A, tc, wc, n_boot=2000, seed=0):
    """Does the true-minus-wrong gap shrink with chain length?  (gap at 1-2 moves) - (gap at 3-4 moves), with a
    bootstrap CI over stories, on TEST failures at the layer/strength chosen on VAL.  Paired: the same story is
    scored under the true and the wrong condition."""
    cfg = best_gap_config(A, tc, wc)
    if cfg is None:
        return None
    layer, alpha = cfg
    base = (D["split"] == "test") & (D["base_correct"] == 0) & (D["layer"] == layer) & (D["alpha"] == alpha) & D["keep"]

    def per_id(cond):
        m = base & (D["cond"] == cond)
        return {int(i): (int(f), int(t)) for i, f, t in zip(D["id"][m], D["flip"][m], D["ntr"][m])}

    T, W = per_id(tc), per_id(wc)
    common = [i for i in sorted(set(T) & set(W)) if T[i][1] >= 1]
    if len(common) < 20:
        return None
    gap = np.array([T[i][0] - W[i][0] for i in common], float)
    ntr = np.array([T[i][1] for i in common])
    short, long_ = ntr <= 2, ntr >= 3
    if short.sum() < 5 or long_.sum() < 5:
        return None
    est = float(gap[short].mean() - gap[long_].mean())
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(gap), len(gap))
        g, sh, lg = gap[ix], short[ix], long_[ix]
        if sh.sum() and lg.sum():
            vals.append(g[sh].mean() - g[lg].mean())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"layer": layer, "alpha": alpha, "n": len(common), "n_short": int(short.sum()), "n_long": int(long_.sum()),
            "gap_short": float(gap[short].mean()), "gap_long": float(gap[long_].mean()),
            "est": est, "lo": float(lo), "hi": float(hi)}


def by_transfers(D, cond, layer, alpha, sp="test"):
    m = (D["split"] == sp) & (D["cond"] == cond) & (D["layer"] == layer) & (D["alpha"] == alpha)
    res = {}
    for t in sorted(set(D["ntr"][m])):
        mt = m & (D["ntr"] == t)
        s = stats_for(D, mt)
        res[int(t)] = s
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="steer_out")
    ap.add_argument("--plots_dir", default="plots")
    args = ap.parse_args()
    os.makedirs(args.plots_dir, exist_ok=True)

    models = {}
    for p in sorted(glob.glob(os.path.join(args.in_dir, "steer_*.csv"))):
        name = os.path.basename(p)[len("steer_"):-len(".csv")]
        models[name] = load_csv(p)
    if not models:
        raise SystemExit(f"no steer_*.csv in {args.in_dir}")

    summary, analyses = {}, {}
    for name, D in models.items():
        A = analyze(D)
        analyses[name] = A
        print("\n" + "=" * 112)
        print(f"{name}   (config for each condition chosen on VAL; everything below is TEST)")
        print("=" * 112)
        print(f"{'condition':<13}{'layer':>6}{'alpha':>7}{'flip rate on LLM failures':>30}{'damage on LLM successes':>30}")
        print("-" * 112)
        summary[name] = {}
        for cond in CONDS:
            sel = A["selected"].get(cond)
            if sel is None:
                continue
            l, a = sel
            s = A["configs"].get(("test", cond, l, a))
            if not s:
                continue
            print(f"{cond:<13}{l:>6}{(a if a >= 0 else float('nan')):>7.1f}{fmt_rate(s['kf'], s['nf']):>30}{fmt_rate(s['kd'], s['ns']):>30}")
            summary[name][cond] = {"layer": l, "alpha": a, **s}
        # sanity row: zero-delta at the oracle's layer
        if A["selected"].get("oracle"):
            l = A["selected"]["oracle"][0]
            z = [v for (sp, c, ll, aa), v in A["configs"].items() if sp == "test" and c == "zero" and ll == l]
            if z:
                print(f"{'zero':<13}{l:>6}{'-':>7}{fmt_rate(z[0]['kf'], z[0]['nf']):>30}{fmt_rate(z[0]['kd'], z[0]['ns']):>30}   <- sanity: should be ~0 flips, ~0 damage")
        print("\nFlip rate on TEST failures by number of transfers (n failures in parentheses):")
        for cond in CONDS:
            sel = A["selected"].get(cond)
            if sel is None:
                continue
            bt = by_transfers(D, cond, *sel)
            parts = [f"{t}: {s['kf'] / s['nf']:.2f} (n={s['nf']})" for t, s in bt.items() if s["nf"]]
            print(f"  {cond:<8} " + "   ".join(parts))
        if A["selected"].get("oracle"):
            lo_ = A["selected"]["oracle"][0]
            print(f"\nSPECIFICITY at layer {lo_} (TEST failures): does steering toward the TRUE answer beat steering toward a WRONG one?")
            print(f"  {'alpha':>6}{'true target':>22}{'wrong target':>22}{'random (hits true)':>22}")
            for al in sorted({k[3] for k in A["configs"] if k[0] == "test" and k[1] == "oracle" and k[2] == lo_}):
                row = []
                for c in ["oracle", "wrong", "random"]:
                    s_ = A["configs"].get(("test", c, lo_, al))
                    row.append(fmt_rate(s_["kf"], s_["nf"]) if s_ else "   -   ")
                print(f"  {al:>6.2f}{row[0]:>22}{row[1]:>22}{row[2]:>22}")
            print(f"\nPATCHING by layer (TEST failures): true-answer donor vs wrong-answer donor")
            print(f"  {'layer':>6}{'true donor':>22}{'wrong donor':>22}")
            for l_ in sorted({k[2] for k in A["configs"] if k[0] == "test" and k[1] == "patch"}):
                r1 = A["configs"].get(("test", "patch", l_, -1.0))
                r2 = A["configs"].get(("test", "patch_wrong", l_, -1.0))
                print(f"  {l_:>6}{fmt_rate(r1['kf'], r1['nf']) if r1 else '   -   ':>22}{fmt_rate(r2['kf'], r2['nf']) if r2 else '   -   ':>22}")
        for tc, wc, label in [("oracle", "wrong", "STEERING"), ("patch", "patch_wrong", "PATCHING")]:
            cfg = best_gap_config(A, tc, wc)
            if cfg is None:
                continue
            l_, a_ = cfg
            print(f"\nSPECIFICITY BY TRANSFERS, {label} (layer {l_}" + (f", alpha {a_}" if a_ >= 0 else "") +
                  "; config = largest true-minus-wrong gap on VAL; numbers are TEST failures)")
            bt_t, bt_w = by_transfers(D, tc, l_, a_), by_transfers(D, wc, l_, a_)
            print(f"  {'transfers':>9}{'true target':>22}{'wrong target':>22}{'gap':>8}")
            for t in sorted(bt_t):
                st, sw = bt_t[t], bt_w.get(t)
                if st["nf"] and sw and sw["nf"]:
                    gap = st["kf"] / st["nf"] - sw["kf"] / sw["nf"]
                    print(f"  {t:>9}{fmt_rate(st['kf'], st['nf']):>22}{fmt_rate(sw['kf'], sw['nf']):>22}{gap:>+8.2f}")
        for tc, wc, label in [("patch", "patch_wrong", "PATCHING"), ("oracle", "wrong", "STEERING")]:
            r = gap_trend(D, A, tc, wc)
            summary[name][f"trend_{tc}"] = r
            if r:
                print(f"\nTREND TEST, {label}: gap at 1-2 moves ({r['gap_short']:.2f}, n={r['n_short']}) minus gap at 3-4 moves "
                      f"({r['gap_long']:.2f}, n={r['n_long']}) = {r['est']:+.2f}  95% CI [{r['lo']:+.2f}, {r['hi']:+.2f}]")
                print("  (CI entirely above 0 = the true-vs-wrong gap really does shrink as chains get longer)")
            else:
                print(f"\nTREND TEST, {label}: not enough failures to test")
        print("\n(Wrong-target rows exclude stories where the randomly chosen wrong location equals the answer the model already gave.)")
        print("\nHow to read: if steering/patching toward a WRONG target works about as well as toward the true one, the edit")
        print("just writes whatever location you choose into the output; it says nothing about what the model had stored.")
        print("(For the 'wrong' and 'patch_wrong' rows, high damage on successes is expected: they push toward a wrong location.)")
        print("What would be informative: the true target winning at SMALL alpha / EARLY layers, and clearly beating the wrong target.")
        print("oracle/patch well above random => the representation can be edited, but not yet that it was a readout failure.")
        print("probe-target < oracle => the deployable version is limited by how well the probe picks the target.")
        print("Prediction to check: flips should be higher at 1-2 transfers (decodable) than at 3-4 (degraded).")

    # ------------------------------------------------------------------ plots
    n = len(models)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    for fig_name, kind in [("steer_by_layer.png", "layer"), ("steer_by_transfers.png", "transfers")]:
        fig, axes = plt.subplots(rows, cols, figsize=(max(8.0, 5.2 * cols), 3.8 * rows + 1.5), sharey=True, squeeze=False)
        for ax, (name, D) in zip(axes.flat, models.items()):
            A = analyses[name]
            drawn = False
            for cond in CONDS:
                sel = A["selected"].get(cond)
                if sel is None:
                    continue
                l_sel, a_sel = sel
                if kind == "layer":
                    pts = []
                    for l in sorted(set(D["layer"])):
                        s = A["configs"].get(("test", cond, int(l), float(a_sel)))
                        if s and s["nf"]:
                            lo, hi = wilson(s["kf"], s["nf"])
                            pts.append((l, s["kf"] / s["nf"], lo, hi))
                else:
                    bt = by_transfers(D, cond, l_sel, a_sel)
                    pts = []
                    for t, s in bt.items():
                        if s["nf"]:
                            lo, hi = wilson(s["kf"], s["nf"])
                            pts.append((t, s["kf"] / s["nf"], lo, hi))
                if pts:
                    drawn = True
                    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                    ax.errorbar(xs, ys, yerr=[[max(0, p[1] - p[2]) for p in pts], [max(0, p[3] - p[1]) for p in pts]],
                                marker="o", ms=4, capsize=2, color=COLORS[cond], label=DESC[cond])
            ax.set_title(name + ("  (alpha fixed at each condition's val-selected value)" if kind == "layer" else "  (val-selected layer/alpha)"), fontsize=9)
            if not drawn:
                ax.text(0.5, 0.5, "no data: no failures in val/test,\nor the run did not finish", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9)
            ax.set_xlabel("layer" if kind == "layer" else "transfers")
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3)
        axes.flat[0].set_ylabel("flip rate on LLM failures (test)")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        fig.legend(handles, labels, loc="lower center", ncol=1, fontsize=8, frameon=False)
        plt.tight_layout(rect=(0, 1.5 / (3.8 * rows + 1.5), 1, 1))
        plt.savefig(os.path.join(args.plots_dir, fig_name), dpi=150)

    for tc, wc, fname, title in [("oracle", "wrong", "steer_specificity_steering.png", "STEERING: true target vs wrong target"),
                                 ("patch", "patch_wrong", "steer_specificity_patching.png", "PATCHING: true donor vs wrong-answer donor")]:
        fig, axes = plt.subplots(rows, cols, figsize=(max(8.0, 4.4 * cols), 3.8 * rows + 1.0), sharey=True, squeeze=False)
        for ax, (name, D) in zip(axes.flat, models.items()):
            cfg = best_gap_config(analyses[name], tc, wc)
            drawn = False
            if cfg is not None:
                l_, a_ = cfg
                for cond, lab in [(tc, "true"), (wc, "wrong")]:
                    bt = by_transfers(D, cond, l_, a_)
                    pts = [(t, st["kf"] / st["nf"], *wilson(st["kf"], st["nf"])) for t, st in bt.items() if st["nf"] and t >= 1]
                    if pts:
                        drawn = True
                        ax.errorbar([q[0] for q in pts], [q[1] for q in pts],
                                    yerr=[[max(0, q[1] - q[2]) for q in pts], [max(0, q[3] - q[1]) for q in pts]],
                                    marker="o", ms=4, capsize=2, color=COLORS[cond], label=lab + (" target" if tc == "oracle" else " donor"))
                ax.set_title(f"{name}  (layer {l_}" + (f", alpha {a_:g}" if a_ >= 0 else "") + ")", fontsize=9)
            else:
                ax.set_title(name, fontsize=9)
            if not drawn:
                ax.text(0.5, 0.5, "no data: no failures in val/test,\nor the run did not finish", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9)
            ax.set_xticks([1, 2, 3, 4])
            ax.set_xlabel("transfers")
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3)
        axes.flat[0].set_ylabel("flip rate on LLM failures (test)")
        axes.flat[0].legend(fontsize=8)
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        fig.suptitle(title + "  (layer/strength = largest true-minus-wrong gap on val)", fontsize=11)
        plt.tight_layout(rect=(0, 0, 1, 0.96))
        plt.savefig(os.path.join(args.plots_dir, fname), dpi=150)

    # compact summary figure for the paper: true-minus-wrong gap by number of moves, one line per model
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    gaps = {}
    for ax, (tc, wc, ttl) in zip(axes, [("patch", "patch_wrong", "Patching: true donor minus wrong donor"),
                                       ("oracle", "wrong", "Steering: true target minus wrong target")]):
        for i, (name, D) in enumerate(models.items()):
            cfg = best_gap_config(analyses[name], tc, wc)
            if cfg is None:
                continue
            l_, a_ = cfg
            bt_t, bt_w = by_transfers(D, tc, l_, a_), by_transfers(D, wc, l_, a_)
            pts = [(t, bt_t[t]["kf"] / bt_t[t]["nf"] - bt_w[t]["kf"] / bt_w[t]["nf"])
                   for t in sorted(bt_t) if t >= 1 and bt_t[t]["nf"] >= 5 and t in bt_w and bt_w[t]["nf"] >= 5]
            if pts:
                gaps.setdefault(tc, {})[name] = {int(t): round(float(g), 3) for t, g in pts}
                ax.plot([q[0] for q in pts], [q[1] for q in pts], marker="o", ms=4, color=plt.get_cmap("tab10")(i), label=name)
        ax.axhline(0, color="gray", ls=":")
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("number of moves")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_ylim(-0.2, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("flip rate gap on LLM failures (test)")
    axes[1].legend(fontsize=7, ncol=2, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(args.plots_dir, "steer_gap_summary.png"), dpi=170)
    print("\nGap (true minus wrong) by number of moves, at each model's val-selected config:")
    for tc, d_ in gaps.items():
        print(f"  {tc}: " + "; ".join(f"{m}: " + ", ".join(f"{t}:{g:+.2f}" for t, g in v.items()) for m, v in d_.items()))

    with open(os.path.join(args.in_dir, "steer_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved plots to {args.plots_dir}/ and {args.in_dir}/steer_summary.json")


if __name__ == "__main__":
    main()