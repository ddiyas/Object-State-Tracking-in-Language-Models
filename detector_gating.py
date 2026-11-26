import argparse
import csv
import json
import os
import time
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import probing as P

warnings.filterwarnings("ignore")
LOCS = P.LOCS


# ----------------------------------------------------------------------------- helpers
def choose_layers(n_layers, n=6):
    pts = np.linspace(0.25, 0.9, n) * n_layers
    return sorted({min(n_layers - 1, int(round(p))) for p in pts})


def linear_clf(C=0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500, tol=1e-3, class_weight="balanced"))


def mlp_clf(hidden, alpha, seed):
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(hidden,), alpha=alpha, max_iter=300,
                                                         early_stopping=True, validation_fraction=0.15,
                                                         n_iter_no_change=10, random_state=seed))


def subset_acc(correct, mask):
    return P.acc_ci(correct[mask])


def softmax(a):
    e = np.exp(a - a.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def auroc_ci(score, label, n_boot, rng):
    base = float(roc_auc_score(label, score))
    vals, n = [], len(label)
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        if label[ix].min() != label[ix].max():
            vals.append(roc_auc_score(label[ix], score[ix]))
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (None, None)
    return base, (None if lo is None else float(lo)), (None if hi is None else float(hi))


def wacc(c, w):
    return float((w * c).sum() / w.sum())


def boot_ci(c, w, n_boot, rng):
    n, vals = len(c), []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        vals.append(wacc(c[ix], w[ix]))
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def best_threshold(score, c_if_flag, c_if_not, w):
    """threshold on a failure score that maximizes weighted accuracy on the given (val) stories"""
    cands = np.unique(np.quantile(score, np.linspace(0, 1, 41)))
    best, best_acc = None, -1
    for t in cands:
        flag = score >= t
        a = wacc(np.where(flag, c_if_flag, c_if_not), w)
        if a > best_acc + 1e-12 or (abs(a - best_acc) <= 1e-12 and best is not None and t > best):
            best, best_acc = float(t), a
    return best


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--results_dir", default="outputs")
    ap.add_argument("--steer_dir", default="steer_out")
    ap.add_argument("--out_dir", default="detector_out")
    ap.add_argument("--layers", default="auto", help="'auto' (6 layers) or comma list")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    results, ids, acts = P.load_inputs(args.model, args.results_dir)
    row_of = {i: k for k, i in enumerate(ids)}
    order = np.array([row_of[r["id"]] for r in results])
    N, n_layers = len(results), int(acts.shape[1])
    layers = choose_layers(n_layers) if args.layers == "auto" else sorted(int(x) for x in args.layers.split(","))

    y = np.array([P.LOC2I[r["answer"]] for r in results])
    split = np.array([r["split"] for r in results])
    ntr = np.array([r["num_transfers"] for r in results])
    base_ok = np.array([bool(r["logit_correct"]) for r in results])
    fail = ~base_ok
    lp6 = np.array([[r["loc_logprobs"][l] for l in LOCS] for r in results])
    llm_pred = lp6.argmax(1)
    conf = softmax(lp6).max(1)
    meta = np.array([[r["num_transfers"], r.get("num_location_distractors", 0), r.get("num_random_distractors", 0),
                      r["type"] == "distractor", r["type"] == "red_herring"] for r in results], dtype=float)
    F = np.stack([P.shallow_features(r["story"]) for r in results])
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    print(f"{args.model}: N={N}, layers probed {layers}; failures: train {int((tr & fail).sum())}, "
          f"val {int((va & fail).sum())}, test {int((te & fail).sum())}", flush=True)

    out = {"model": args.model, "layers": layers, "hidden": args.hidden}

    # ======================================================= PART 1: linear vs non-linear tracker
    print("\nPART 1: linear vs non-linear tracker (predict the answer from activations)", flush=True)
    t0 = time.time()
    track = {"linear": {}, "mlp": {}}
    for l in layers:
        X = P.layer_matrix(acts, l)[order]
        for kind, clf in [("linear", linear_clf()), ("mlp", mlp_clf(args.hidden, 0.1, args.seed))]:
            clf.fit(X[tr], y[tr])
            pred = clf.predict(X)
            track[kind][l] = {"val_acc": float((pred[va] == y[va]).mean()), "pred": pred.astype(np.int16)}
        print(f"  layer {l}: val acc  linear {track['linear'][l]['val_acc']:.3f}   mlp {track['mlp'][l]['val_acc']:.3f}   "
              f"({time.time() - t0:.0f}s)", flush=True)
    part1 = {}
    for kind in ["linear", "mlp"]:
        lb = max(track[kind], key=lambda l: track[kind][l]["val_acc"])
        pred = track[kind][lb]["pred"]
        ok = pred == y
        part1[kind] = {"layer": lb, "test_all": subset_acc(ok, te), "test_on_LLM_failures": subset_acc(ok, te & fail),
                       "test_on_LLM_successes": subset_acc(ok, te & base_ok)}
    for kind, mk in [("text_only_linear", lambda: linear_clf(1.0)), ("text_only_mlp", lambda: mlp_clf(args.hidden, 0.1, args.seed))]:
        clf = mk().fit(F[tr], y[tr])
        ok = clf.predict(F) == y
        part1[kind] = {"layer": None, "test_all": subset_acc(ok, te), "test_on_LLM_failures": subset_acc(ok, te & fail),
                       "test_on_LLM_successes": subset_acc(ok, te & base_ok)}
    out["part1_tracker"] = part1
    probe_pred_best = track["linear"][part1["linear"]["layer"]]["pred"]   # answer-probe prediction for every story
    print(f"\n  {'model':<18}{'layer':>6}{'test, all stories':>24}{'test, LLM failures':>24}{'test, LLM successes':>24}")
    for kind, v in part1.items():
        f = lambda d: f"{d['acc']:.2f} [{d['lo']:.2f},{d['hi']:.2f}]" if d["n"] else "   -   "
        print(f"  {kind:<18}{str(v['layer'] or '-'):>6}{f(v['test_all']):>24}{f(v['test_on_LLM_failures']):>24}{f(v['test_on_LLM_successes']):>24}")
    print("  If linear ~= mlp on the failures, the simple (linear) representation captures what is decodable.")

    # ======================================================= PART 2: failure detectors
    print("\nPART 2: failure detectors (predict 'LLM will answer wrongly')", flush=True)
    det = {}
    for l in layers:
        X = P.layer_matrix(acts, l)[order]
        clf = mlp_clf(args.hidden, 0.1, args.seed).fit(X[tr], fail[tr].astype(int))
        s = clf.predict_proba(X)[:, 1]
        det[l] = {"val_auc": float(roc_auc_score(fail[va], s[va]))}
        print(f"  layer {l}: val AUROC {det[l]['val_auc']:.3f}", flush=True)
    Ld = max(det, key=lambda l: det[l]["val_auc"])
    X = P.layer_matrix(acts, Ld)[order]
    best = None
    for a in [0.01, 0.1, 1.0, 10.0]:
        clf = mlp_clf(args.hidden, a, args.seed).fit(X[tr], fail[tr].astype(int))
        s = clf.predict_proba(X)[:, 1]
        v = roc_auc_score(fail[va], s[va])
        if best is None or v > best[0]:
            best = (v, a, s)
    s_mlp = best[2]
    lin = linear_clf().fit(X[tr], fail[tr].astype(int))
    s_lin = lin.predict_proba(X)[:, 1]
    meta_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(meta[tr], fail[tr].astype(int))
    s_meta = meta_clf.predict_proba(meta)[:, 1]
    s_conf = 1.0 - conf
    ans_probe = linear_clf().fit(X[tr], y[tr])
    flag_disagree = ans_probe.predict(X) != llm_pred          # the answer-probe disagrees with the LLM's own answer
    scores = {"mlp_detector": s_mlp, "linear_detector": s_lin, "metadata (transfers, distractors)": s_meta,
              "model confidence": s_conf, "probe-vs-LLM disagreement": flag_disagree.astype(float)}
    part2 = {"detector_layer": Ld, "mlp_alpha": best[1], "test_n_failures": int((te & fail).sum()), "auroc": {}}
    print(f"\n  detector layer {Ld} (MLP L2 alpha {best[1]});   TEST AUROC / average precision (base rate of failures = "
          f"{fail[te].mean():.2f})")
    for name, s in scores.items():
        a, lo, hi = auroc_ci(s[te], fail[te].astype(int), args.n_boot, rng)
        ap_ = float(average_precision_score(fail[te], s[te]))
        part2["auroc"][name] = {"auroc": a, "lo": lo, "hi": hi, "avg_precision": ap_}
        print(f"  {name:<36} AUROC {a:.3f} [{lo:.3f},{hi:.3f}]   AP {ap_:.3f}")
    out["part2_detector"] = part2

    # ======================================================= PART 3: gated correction
    steer_csv = os.path.join(args.steer_dir, f"steer_{args.model}.csv")
    if not os.path.exists(steer_csv):
        print(f"\nPART 3 skipped: {steer_csv} not found (run steering_pilot.py first).")
    else:
        print("\nPART 3: gated correction (correction = probe-target steering at the config chosen on val)", flush=True)
        cfgs = {}
        with open(steer_csv) as f:
            for r in csv.DictReader(f):
                if r["cond"] == "probe":
                    cfgs.setdefault((int(r["layer"]), float(r["alpha"])), []).append(
                        (int(r["id"]), r["split"], int(r["y"]), int(r["pred"]), int(r["base_correct"])))
        bestc, bests = None, -9
        for key, rows in cfgs.items():
            fl = [p == yy for (_, sp, yy, p, bc) in rows if sp == "val" and bc == 0]
            dm = [p != yy for (_, sp, yy, p, bc) in rows if sp == "val" and bc == 1]
            if fl:
                sc = np.mean(fl) - (np.mean(dm) if dm else 0.0)
                if sc > bests:
                    bestc, bests = key, sc
        rows = cfgs[bestc]
        print(f"  correction config chosen on val: layer {bestc[0]}, alpha {bestc[1]}  (val flip-minus-damage {bests:.2f})")
        idx_of = {r["id"]: i for i, r in enumerate(results)}
        corr_ok_all = np.full(N, np.nan)
        in_eval = np.zeros(N, bool)
        for (i_, sp, yy, p, bc) in rows:
            corr_ok_all[idx_of[i_]] = float(p == yy)
            in_eval[idx_of[i_]] = True
        w_all = np.zeros(N)
        for sp_mask in (va, te):
            n_succ_total = int((sp_mask & base_ok).sum())
            n_succ_eval = int((sp_mask & base_ok & in_eval).sum())
            w_all[sp_mask & fail & in_eval] = 1.0
            if n_succ_eval:
                w_all[sp_mask & base_ok & in_eval] = n_succ_total / n_succ_eval

        def pack(mask):
            m = mask & in_eval
            return (np.where(m)[0], w_all[m], base_ok[m].astype(float), corr_ok_all[m], fail[m])

        iv, wv, bv, cv, fv = pack(va)
        it, wt, bt, ct, ft = pack(te)

        flags_test, thr = {}, {}
        for name, s in scores.items():
            if name == "probe-vs-LLM disagreement":
                flags_test[name] = s[it] > 0.5
                thr[name] = None
            else:
                t_ = best_threshold(s[iv], cv, bv, wv)
                thr[name] = t_
                flags_test[name] = s[it] >= t_
        policies = {"no correction": np.zeros(len(it), bool), "always-on correction": np.ones(len(it), bool),
                    "oracle gate (knows which stories fail)": ft.copy()}
        for name in scores:
            policies[f"gate: {name}"] = flags_test[name]
        cvec = {k: np.where(v, ct, bt) for k, v in policies.items()}
        # baseline that skips steering altogether: replace the LLM's answer with the probe's answer
        pc_v = (probe_pred_best[iv] == y[iv]).astype(float)
        pc_t = (probe_pred_best[it] == y[it]).astype(float)
        t_ro = best_threshold(s_mlp[iv], pc_v, bv, wv)
        flag_ro = s_mlp[it] >= t_ro
        ro_all, ro_gate = "probe's answer on every story (no steering)", "probe's answer only when MLP detector flags (no steering)"
        policies[ro_all] = np.ones(len(it), bool)
        policies[ro_gate] = flag_ro
        cvec[ro_all] = pc_t
        cvec[ro_gate] = np.where(flag_ro, pc_t, bt)
        r_flag = float((wt * policies["gate: mlp_detector"]).sum() / wt.sum())
        cvec[f"random gate, same flag rate as mlp ({r_flag:.2f})"] = r_flag * ct + (1 - r_flag) * bt
        part3 = {"correction_config": {"layer": bestc[0], "alpha": bestc[1]}, "thresholds": thr, "policies": {}}
        print(f"\n  TEST (re-weighted to the whole test split; gate thresholds chosen on val)")
        print(f"  {'policy':<48}{'flag rate':>10}{'accuracy [95% CI]':>24}{'failures fixed':>16}{'correct broken':>16}")
        for name, c in cvec.items():
            flag_rate = float((wt * (policies[name] if name in policies else np.full(len(it), r_flag))).sum() / wt.sum())
            acc = wacc(c, wt)
            lo, hi = boot_ci(c, wt, args.n_boot, rng)
            fixed = float((wt * ft * c).sum() / (wt * ft).sum()) if (wt * ft).sum() else float("nan")
            broken = float((wt * (~ft) * (1 - c)).sum() / (wt * (~ft)).sum()) if (wt * (~ft)).sum() else float("nan")
            part3["policies"][name] = {"flag_rate": flag_rate, "accuracy": acc, "lo": lo, "hi": hi, "fixed": fixed, "broken": broken}
            print(f"  {name:<48}{flag_rate:>10.2f}{f'{acc:.3f} [{lo:.3f},{hi:.3f}]':>24}{fixed:>16.2f}{broken:>16.2f}")
        print("  The two 'no steering' rows show how much of the correction is just reading the probe's answer.")
        print("  'failures fixed' = share of LLM-failure stories that become correct; 'correct broken' = share of already-correct stories made wrong.")
        out["part3_gating"] = part3

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            names = list(part3["policies"])
            accs = [part3["policies"][k]["accuracy"] for k in names]
            err = [[max(0, part3["policies"][k]["accuracy"] - part3["policies"][k]["lo"]) for k in names],
                   [max(0, part3["policies"][k]["hi"] - part3["policies"][k]["accuracy"]) for k in names]]
            fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.5))
            ypos = np.arange(len(names))[::-1]
            ax.barh(ypos, accs, xerr=err, capsize=3, color="steelblue", alpha=0.85)
            ax.set_yticks(ypos)
            ax.set_yticklabels(names, fontsize=8)
            ax.set_xlim(0, 1.0)
            ax.set_xlabel("accuracy on the test split (95% CI)")
            ax.set_title(f"{args.model}: when should the correction be applied?")
            ax.grid(alpha=0.3, axis="x")
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, f"gating_{args.model}.png"), dpi=150)
        except Exception as e:                                     # plotting must never lose the numbers
            print("  (plot skipped:", e, ")")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o

    with open(os.path.join(args.out_dir, f"detector_{args.model}.json"), "w") as f:
        json.dump(clean(out), f, indent=2)
    print(f"\nSaved {args.out_dir}/detector_{args.model}.json")


if __name__ == "__main__":
    main()