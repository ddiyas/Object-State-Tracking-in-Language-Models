import argparse
import json
import os
import re
import time
import warnings
from collections import Counter

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

LOCS = ["shelf", "table", "bed", "floor", "desk", "counter"]
LOC2I = {l: i for i, l in enumerate(LOCS)}
CHANCE = 1 / len(LOCS)


# ----------------------------- small utilities -------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def acc_ci(correct):
    n = int(len(correct))
    k = int(np.sum(correct))
    lo, hi = wilson(k, n)
    return {"n": n, "k": k, "acc": (k / n if n else None), "lo": lo, "hi": hi}


def make_probe(C, max_iter):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=max_iter, tol=1e-3, class_weight="balanced"),
    )


def layer_matrix(acts, l):
    a = acts[:, l, :]
    return a.float().numpy() if hasattr(a, "float") else np.asarray(a, dtype=np.float32)


def load_inputs(model, results_dir):
    import torch

    with open(os.path.join(results_dir, f"results_{model}.json")) as f:
        results = json.load(f)
    blob = torch.load(os.path.join(results_dir, f"activations_{model}.pt"), weights_only=True)
    return results, blob["ids"], blob["acts"]


# ----------------------------- data preparation ------------------------------
def prepare(results, failure_def):
    d = {
        "y": np.array([LOC2I[r["answer"]] for r in results]),
        "split": np.array([r["split"] for r in results]),
        "group": np.array([r["traj_key"] for r in results]),
        "ntr": np.array([r["num_transfers"] for r in results]),
        "story": [r["story"] for r in results],
    }
    if failure_def == "gen":
        valid = np.array([not r["parse_failed"] for r in results])
        success = np.array([bool(r["is_correct"]) for r in results]) & valid
    else:
        valid = np.ones(len(results), dtype=bool)
        success = np.array([bool(r["logit_correct"]) for r in results])
    d["valid"] = valid
    d["success"] = success
    d["failure"] = valid & ~success
    return d


def shallow_features(story):
    words = [w for w in re.findall(r"[a-z]+", story.lower()) if w in LOC2I]
    counts, first, last, lastpos = np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6)
    for i, w in enumerate(words):
        counts[LOC2I[w]] += 1
        lastpos[LOC2I[w]] = (i + 1) / len(words)
    if words:
        first[LOC2I[words[0]]] = 1
        last[LOC2I[words[-1]]] = 1
    return np.concatenate([counts, first, last, lastpos, [len(words)]])


def last_mention_pred(story):
    words = [w for w in re.findall(r"[a-z]+", story.lower()) if w in LOC2I]
    return LOC2I[words[-1]] if words else 0


def fewest_mentions_pred(story):
    """Strongest text-only shortcut we found on v2 data: the location mentioned the fewest times
    (ties -> the later one)."""
    words = [w for w in re.findall(r"[a-z]+", story.lower()) if w in LOC2I]
    if not words:
        return 0
    cnt = {w: words.count(w) for w in set(words)}
    mn = min(cnt.values())
    return LOC2I[[w for w in words if cnt[w] == mn][-1]]


# ----------------------------- evaluation ------------------------------------
def evaluate(pred, d):
    """Accuracy (with Wilson CIs) on val and test: all / failures / successes, plus by transfer count."""
    correct = pred == d["y"]
    out = {}
    for sp in ["val", "test"]:
        m = (d["split"] == sp) & d["valid"]
        sub = {}
        for name, mask in [("all", m), ("failures", m & d["failure"]), ("successes", m & d["success"])]:
            sub[name] = acc_ci(correct[mask])
        sub["all"]["balanced_acc"] = float(balanced_accuracy_score(d["y"][m], pred[m])) if m.any() else None
        by_t = {}
        for t in sorted(set(d["ntr"][m].tolist())):
            mt = m & (d["ntr"] == t)
            by_t[int(t)] = {
                "failures": acc_ci(correct[mt & d["failure"]]),
                "successes": acc_ci(correct[mt & d["success"]]),
            }
        sub["by_transfers"] = by_t
        out[sp] = sub
    return out


def paired_tests(pred, d, refs):
    """Exact one-sided tests on held-out LLM-FAILURE stories.
    (1) probe accuracy vs the best constant guess;
    (2) probe vs each text-only reference predictor on the SAME failure stories (exact McNemar):
        b = probe right & reference wrong, c = probe wrong & reference right.
    NOTE: there is deliberately no 'probe vs LLM output' test: when the stories are selected because the LLM
    got them wrong, a probe that is merely at chance already 'beats' the LLM, so that test is uninformative."""
    correct = pred == d["y"]
    out = {}
    for sp in ["val", "test"]:
        m = (d["split"] == sp) & d["valid"]
        fail = m & d["failure"]
        res = {"failures_vs_best_constant_guess": None, "vs_text_only": {}}
        if fail.sum() > 0:
            labels = d["y"][fail]
            maj = float(np.bincount(labels, minlength=6).max() / len(labels))
            p0 = max(CHANCE, maj)
            k = int(correct[fail].sum())
            tst = stats.binomtest(k, int(fail.sum()), p0, alternative="greater")
            res["failures_vs_best_constant_guess"] = {"k": k, "n": int(fail.sum()), "null_p": p0, "p_value": float(tst.pvalue)}
            for name, ref in refs.items():
                rc = ref == d["y"]
                b = int((correct & ~rc & fail).sum())
                c = int((~correct & rc & fail).sum())
                res["vs_text_only"][name] = {
                    "probe_right_ref_wrong": b, "probe_wrong_ref_right": c,
                    "p_value_probe_better": float(stats.binomtest(b, b + c, 0.5, alternative="greater").pvalue) if b + c else None,
                }
        out[sp] = res
    return out


def quick(pred, d, sp, subset):
    m = (d["split"] == sp) & d["valid"]
    if subset == "failures":
        m = m & d["failure"]
    if not m.any():
        return None
    return float((pred[m] == d["y"][m]).mean())


# ----------------------------- main ------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--results_dir", default="outputs")
    ap.add_argument("--out_dir", default="probe_out")
    ap.add_argument("--failure_def", choices=["gen", "logit"], default="gen",
                    help="gen = paper definition (parsed generation wrong); logit = restricted first-token argmax wrong")
    ap.add_argument("--train_on", choices=["all", "correct", "both"], default="both")
    ap.add_argument("--cv_folds", type=int, default=4)
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--max_iter", type=int, default=500)
    ap.add_argument("--layer_stride", type=int, default=1)
    ap.add_argument("--permute_n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    results, ids, acts = load_inputs(args.model, args.results_dir)
    row_of = {i: k for k, i in enumerate(ids)}
    rows = np.array([row_of[r["id"]] for r in results])
    d = prepare(results, args.failure_def)
    N = len(results)
    n_layers = int(acts.shape[1])
    layers = sorted(set(range(0, n_layers, args.layer_stride)) | {n_layers - 1})

    print(f"{args.model}: {N} stories, {n_layers} layers (probing {len(layers)}), failure_def={args.failure_def}")
    for sp in ["train", "val", "test"]:
        m = (d["split"] == sp) & d["valid"]
        print(f"  {sp}: n={m.sum()}, failures={(m & d['failure']).sum()}, successes={(m & d['success']).sum()}")

    variants = ["all", "correct"] if args.train_on == "both" else [args.train_on]
    train_masks = {
        "all": (d["split"] == "train") & d["valid"],
        "correct": (d["split"] == "train") & d["success"],
    }
    ev = np.where(((d["split"] == "val") | (d["split"] == "test")) & d["valid"])[0]

    state = {}
    for v in variants:
        tr = np.where(train_masks[v])[0]
        folds = list(GroupKFold(n_splits=args.cv_folds).split(tr, d["y"][tr], groups=d["group"][tr]))
        state[v] = {"tr": tr, "folds": folds, "preds": np.full((n_layers, N), -1, dtype=np.int16),
                    "cv": [], "train_fit": []}

    t0 = time.time()
    for li, l in enumerate(layers):
        X = layer_matrix(acts, l)[rows]
        for v in variants:
            s = state[v]
            tr, ytr = s["tr"], d["y"][s["tr"]]
            scores = []
            for a, b in s["folds"]:
                clf = make_probe(args.C, args.max_iter).fit(X[tr[a]], ytr[a])
                scores.append(balanced_accuracy_score(ytr[b], clf.predict(X[tr[b]])))
            s["cv"].append(float(np.mean(scores)))
            clf = make_probe(args.C, args.max_iter).fit(X[tr], ytr)
            s["train_fit"].append(float((clf.predict(X[tr]) == ytr).mean()))
            s["preds"][l, ev] = clf.predict(X[ev])
        if li % 4 == 0:
            print(f"  layer {l} ({li + 1}/{len(layers)}) done, {time.time() - t0:.0f}s elapsed", flush=True)

    out = {
        "model": args.model, "failure_def": args.failure_def, "n_layers": n_layers, "layers_probed": layers,
        "config": {k: getattr(args, k) for k in ["cv_folds", "C", "max_iter", "layer_stride", "permute_n", "seed"]},
        "counts": {sp: {"n": int(((d["split"] == sp) & d["valid"]).sum()),
                        "failures": int(((d["split"] == sp) & d["valid"] & d["failure"]).sum()),
                        "successes": int(((d["split"] == sp) & d["valid"] & d["success"]).sum())}
                   for sp in ["train", "val", "test"]},
        "model_accuracy": {sp: acc_ci(d["success"][(d["split"] == sp) & d["valid"]]) for sp in ["val", "test"]},
        "runs": {},
    }

    # baselines that don't look at the LLM at all
    tr_all = np.where(train_masks["all"])[0]
    F = np.stack([shallow_features(s) for s in d["story"]])
    clf = make_probe(1.0, args.max_iter).fit(F[tr_all], d["y"][tr_all])
    sh_pred = np.full(N, -1, dtype=np.int16)
    sh_pred[ev] = clf.predict(F[ev])
    lm_pred = np.array([last_mention_pred(s) for s in d["story"]], dtype=np.int16)
    fm_pred = np.array([fewest_mentions_pred(s) for s in d["story"]], dtype=np.int16)
    refs = {"shallow_text_probe": sh_pred, "fewest_mentions_rule": fm_pred}
    out["baselines"] = {
        "shallow_text_probe": evaluate(sh_pred, d),
        "last_mentioned_location_rule": evaluate(lm_pred, d),
        "fewest_mentions_rule": evaluate(fm_pred, d),
    }


    for v in variants:
        s = state[v]
        sel = layers[int(np.argmax(s["cv"]))]
        preds = s["preds"]
        curve = {
            "layers": layers, "cv_balanced_acc": s["cv"], "train_fit_acc": s["train_fit"],
            **{f"{sp}_{sub}": [quick(preds[l], d, sp, sub) for l in layers]
               for sp in ["val", "test"] for sub in ["all", "failures"]},
        }
        run = {
            "selected_layer": sel,
            "selection_rule": "argmax of grouped-CV balanced accuracy inside the train split (val/test never used)",
            "curve": curve,
            "selected": evaluate(preds[sel], d),
            "selected_tests": paired_tests(preds[sel], d, refs),
            "layer0": evaluate(preds[0], d),
        }

        # permutation control at the selected layer: train on shuffled labels, test on TRUE labels
        if args.permute_n > 0:
            X = layer_matrix(acts, sel)[rows]
            tr, ytr = s["tr"], d["y"][s["tr"]]
            rng = np.random.default_rng(args.seed + 1)
            tmask = (d["split"] == "test") & d["valid"]
            tfm = tmask & d["failure"]
            fits, test_all, test_fail = [], [], []
            for _ in range(args.permute_n):
                yperm = rng.permutation(ytr)
                clf = make_probe(args.C, args.max_iter).fit(X[tr], yperm)
                fits.append(float((clf.predict(X[tr]) == yperm).mean()))
                p = clf.predict(X[np.where(tmask)[0]])
                test_all.append(float((p == d["y"][tmask]).mean()))
                test_fail.append(float((clf.predict(X[np.where(tfm)[0]]) == d["y"][tfm]).mean()) if tfm.any() else None)
            run["permutation_control"] = {
                "n": args.permute_n,
                "train_fit_mean": float(np.mean(fits)),
                "test_acc_all_mean": float(np.mean(test_all)), "test_acc_all_std": float(np.std(test_all)),
                "test_acc_failures_mean": float(np.mean([x for x in test_fail if x is not None])) if tfm.any() else None,
                "real_probe_train_fit": s["train_fit"][layers.index(sel)],
                "note": "if the shuffled-label probe fits train near-perfectly but is at chance on test, "
                        "probe capacity is high and only held-out accuracy is meaningful",
            }
        out["runs"][v] = run

    path = os.path.join(args.out_dir, f"probe_{args.model}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {path}")

    # short human-readable summary
    for v in variants:
        r = out["runs"][v]
        t = r["selected"]["test"]
        pt = r["selected_tests"]["test"]
        print(f"\n[train_on={v}] selected layer {r['selected_layer']} (chosen by grouped CV on train)")
        print(f"  test all:      {t['all']['acc']:.3f}   model output acc: {out['model_accuracy']['test']['acc']:.3f}")
        if t["failures"]["n"]:
            f_ = t["failures"]
            print(f"  test failures: {f_['acc']:.3f} [{f_['lo']:.3f}, {f_['hi']:.3f}] (n={f_['n']}), "
                  f"p vs best constant guess = {pt['failures_vs_best_constant_guess']['p_value']:.2g}")
        print(f"  layer-0 probe on test failures: {r['layer0']['test']['failures']['acc']}")
    sb = out["baselines"]["shallow_text_probe"]["test"]["failures"]
    lb = out["baselines"]["last_mentioned_location_rule"]["test"]["failures"]
    fb = out["baselines"]["fewest_mentions_rule"]["test"]["failures"]
    print(f"\nText-only baselines on test failures: shallow probe = {sb['acc']}, last-mention rule = {lb['acc']}, "
          f"fewest-mentions rule = {fb['acc']}")


if __name__ == "__main__":
    main()