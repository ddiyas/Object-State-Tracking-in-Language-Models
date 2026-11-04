import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformer_lens.model_bridge import TransformerBridge

from inference import MODEL_CONFIGS, VALID_LOCATIONS, build_prompt_ids, location_token_ids

LOC2I = {l: i for i, l in enumerate(VALID_LOCATIONS)}


# ------------------------- numpy-only helpers (unit-testable) ------------------------------
def choose_layers(n_layers, spec):
    if spec != "auto":
        return sorted({int(x) for x in spec.split(",")})
    pts = np.linspace(0.25, 0.9, 8) * n_layers
    return sorted({min(n_layers - 1, int(round(p))) for p in pts})


def diff_of_means(X, y, mask):
    """V[k] = mean(X[mask & y==k]) - mean(X[mask & y!=k])"""
    V = np.zeros((len(VALID_LOCATIONS), X.shape[1]), dtype=np.float32)
    for k in range(len(VALID_LOCATIONS)):
        inn, out = mask & (y == k), mask & (y != k)
        V[k] = X[inn].mean(0) - X[out].mean(0)
    return V


def pick_eval_indices(split, base_correct, splits, max_success, rng):
    out = []
    for sp in splits:
        f = np.where((split == sp) & ~base_correct)[0]
        s = np.where((split == sp) & base_correct)[0]
        if len(s) > max_success:
            s = rng.choice(s, max_success, replace=False)
        out += [int(i) for i in f] + [int(i) for i in s]
    return out


def build_rows(V, y_i, pt_i, wt_i, alphas, n_random, donor_vec, donor_wrong_vec, randu):
    """All interventions for ONE story at ONE layer, as a batch.
    Returns meta [(cond, alpha, rseed, target)], deltas [B,d], repls [B,d], is_patch [B].
    'target' is the location each intervention is trying to make the LLM say (flip = prediction == target)."""
    d = V.shape[1]
    meta, deltas, repls, flags = [], [], [], []

    def add(cond, alpha, rs, target, delta=None, repl=None, patch=False):
        meta.append((cond, alpha, rs, int(target)))
        deltas.append(np.zeros(d, np.float32) if delta is None else delta.astype(np.float32))
        repls.append(np.zeros(d, np.float32) if repl is None else repl.astype(np.float32))
        flags.append(patch)

    add("zero", float("nan"), -1, y_i)
    if donor_vec is not None:
        add("patch", float("nan"), -1, y_i, repl=donor_vec, patch=True)
    if donor_wrong_vec is not None:
        add("patch_wrong", float("nan"), -1, wt_i, repl=donor_wrong_vec, patch=True)
    vnorm = float(np.linalg.norm(V[y_i]))
    for a in alphas:
        add("oracle", a, -1, y_i, delta=a * V[y_i])
        add("probe", a, -1, pt_i, delta=a * V[pt_i])
        add("wrong", a, -1, wt_i, delta=a * V[wt_i])
        for r in range(n_random):
            add("random", a, r, y_i, delta=a * vnorm * randu[r])
    return meta, np.stack(deltas), np.stack(repls), np.array(flags, dtype=bool)


# ------------------------- torch part -------------------------------------------------------
def run_scores(model, tokens, layer, deltas, repls, flags, loc_id_tensors, device):
    """First-token log-probs (logsumexp over token variants) for the 6 locations, one row per intervention.
    tokens: [1, T] prompt ids. layer=None -> no hook (single baseline row).
    >>> If your TransformerLens version changes the hook API, this is the only function to adapt. <<<"""
    B = 1 if layer is None else len(flags)
    toks = tokens.expand(B, -1).contiguous()
    fwd_hooks = []
    if layer is not None:
        delta_t = torch.tensor(deltas, device=device).to(torch.bfloat16)
        repl_t = torch.tensor(repls, device=device).to(torch.bfloat16)
        flag_t = torch.tensor(flags, device=device)

        def hook_fn(value, hook):
            out = value.clone()
            out[:, -1, :] = torch.where(flag_t[:, None], repl_t, out[:, -1, :] + delta_t)
            return out

        fwd_hooks = [(f"blocks.{layer}.hook_resid_post", hook_fn)]
    with torch.inference_mode():
        logits = model.run_with_hooks(toks, fwd_hooks=fwd_hooks)
        logits = logits.logits if hasattr(logits, "logits") else logits
        lp = torch.log_softmax(logits[:, -1, :].float(), dim=-1)
        sc = torch.stack([torch.logsumexp(lp[:, loc_id_tensors[loc]], dim=1) for loc in VALID_LOCATIONS], dim=1)
    return sc.cpu().numpy()


def self_test(model, prompts, results, ids, mid_layer, d, loc_id_tensors, device):
    """Fail fast if hooks / batching / prompts don't behave."""
    print("\nSelf-test ...", flush=True)
    base_rows = []
    for i in ids:
        sc = run_scores(model, prompts[i], None, None, None, None, loc_id_tensors, device)[0]
        saved = np.array([results[i]["loc_logprobs"][l] for l in VALID_LOCATIONS])
        base_rows.append((sc, saved))
    diff = max(float(np.abs(a - b).max()) for a, b in base_rows)
    agree = np.mean([a.argmax() == b.argmax() for a, b in base_rows])
    print(f"  1. unsteered pass vs saved inference run: max |logprob diff| = {diff:.3f}, same prediction on {agree:.0%}")
    ok = agree >= 0.8 and diff < 1.0
    sc0 = base_rows[0][0]

    z = np.zeros((3, d), np.float32)
    sc = run_scores(model, prompts[ids[0]], mid_layer, z, z, np.zeros(3, bool), loc_id_tensors, device)
    d2 = float(np.abs(sc - sc0[None]).max())
    print(f"  2. zero-delta hook in a batch of 3 vs unhooked: max |diff| = {d2:.3f}")
    ok &= d2 < 0.75

    rng = np.random.default_rng(0)
    big = (50 * rng.normal(size=(1, d))).astype(np.float32)
    sc = run_scores(model, prompts[ids[0]], mid_layer, np.zeros((1, d), np.float32), big, np.ones(1, bool), loc_id_tensors, device)
    d3 = float(np.abs(sc - sc0[None]).max())
    print(f"  3. patching in a huge random vector changes the logits by {d3:.2f} (should be clearly > 1)")
    ok &= d3 > 1.0
    if not ok:
        print("\nSELF-TEST FAILED: see the three numbers above. Likely causes: prompt/BOS mismatch with inference.py (1),"
              "\nbatching numerics (2), or hooks not firing / wrong hook name (3) -> adapt run_scores().", flush=True)
        sys.exit(2)
    print("  self-test passed.\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_size", choices=list(MODEL_CONFIGS))
    ap.add_argument("--results_dir", default="outputs")
    ap.add_argument("--dataset", default="dataset.json")
    ap.add_argument("--out_dir", default="steer_out")
    ap.add_argument("--layers", default="auto", help="'auto' or comma list, e.g. 12,16,20")
    ap.add_argument("--alphas", default="0.25,0.5,1,2,4")
    ap.add_argument("--eval_splits", default="val,test")
    ap.add_argument("--max_success", type=int, default=150, help="successes sampled per split (for damage rates)")
    ap.add_argument("--n_random", type=int, default=1)
    ap.add_argument("--vec_from", choices=["all", "correct"], default="all",
                    help="steering vectors from all train stories, or only train stories the LLM got right")
    ap.add_argument("--limit_stories", type=int, default=None, help="smoke test: random subset of N eval stories")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- saved inference outputs ----
    with open(os.path.join(args.results_dir, f"results_{args.model_size}.json")) as f:
        results = json.load(f)
    blob = torch.load(os.path.join(args.results_dir, f"activations_{args.model_size}.pt"), weights_only=True)
    row_of = {i: k for k, i in enumerate(blob["ids"])}
    order = np.array([row_of[r["id"]] for r in results])
    acts = blob["acts"]
    n_layers = int(acts.shape[1])

    y = np.array([LOC2I[r["answer"]] for r in results])
    split = np.array([r["split"] for r in results])
    ntr = np.array([r["num_transfers"] for r in results])
    base_correct = np.array([bool(r["logit_correct"]) for r in results])
    layers = choose_layers(n_layers, args.layers)
    alphas = [float(a) for a in args.alphas.split(",")]
    eval_splits = args.eval_splits.split(",")
    print(f"{args.model_size}: {len(results)} stories, {n_layers} layers; sweeping layers {layers}, alphas {alphas}")

    ids = pick_eval_indices(split, base_correct, eval_splits, args.max_success, rng)
    if args.limit_stories:
        ids = [int(i) for i in rng.choice(ids, min(args.limit_stories, len(ids)), replace=False)]
    for sp in eval_splits:
        m = np.isin(np.arange(len(results)), ids) & (split == sp)
        print(f"  eval {sp}: {int((m & ~base_correct).sum())} failures, {int((m & base_correct).sum())} successes (logit-based)")

    # ---- per-layer vectors, probes, donors (from saved TRAIN activations) ----
    train = split == "train"
    vec_mask = train & (base_correct if args.vec_from == "correct" else np.ones(len(results), bool))
    donors = {}
    for i in np.where(train & base_correct)[0]:
        donors.setdefault((y[i], ntr[i]), []).append(int(i))
        donors.setdefault((y[i], None), []).append(int(i))

    art = {}
    for l in layers:
        X = acts[:, l, :].float().numpy()[order]
        V = diff_of_means(X, y, vec_mask)
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500, tol=1e-3, class_weight="balanced"))
        probe.fit(X[train], y[train])
        pt = probe.predict(X)
        art[l] = {"X": X, "V": V, "pt": pt,
                  "randu": [(lambda r: r / np.linalg.norm(r))(np.random.default_rng(args.seed * 1000 + l * 10 + r).normal(size=X.shape[1]))
                            for r in range(args.n_random)]}
        ef = [i for i in ids if not base_correct[i]]
        print(f"  layer {l}: ||resid||~{np.linalg.norm(X, axis=1).mean():.0f}, ||v||~{np.linalg.norm(V, axis=1).mean():.1f}, "
              f"probe-target acc on eval failures = {np.mean([pt[i] == y[i] for i in ef]) if ef else float('nan'):.2f}", flush=True)

    # ---- model ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_CONFIGS[args.model_size]} on {device}", flush=True)
    model = TransformerBridge.boot_transformers(MODEL_CONFIGS[args.model_size], device=device, dtype=torch.bfloat16)
    loc_ids = location_token_ids(model.tokenizer)
    loc_id_tensors = {loc: torch.tensor(v, device=device) for loc, v in loc_ids.items()}
    dataset = {it["id"]: it for it in json.load(open(args.dataset))}
    prompts = {int(i): build_prompt_ids(model, dataset[results[int(i)]["id"]], device) for i in ids}

    self_test(model, prompts, results, ids[: min(6, len(ids))], layers[len(layers) // 2], art[layers[0]]["X"].shape[1],
              loc_id_tensors, device)

    # ---- main loop ----
    csv_path = os.path.join(args.out_dir, f"steer_{args.model_size}.csv")
    t0 = time.time()
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "ntr", "y", "base_correct", "layer", "cond", "alpha", "rseed", "target", "pred", "p_target"])
        for n, i in enumerate(ids):
            donor_pool = donors.get((y[i], ntr[i])) or donors.get((y[i], None)) or []
            donor_i = int(rng.choice(donor_pool)) if donor_pool else None
            wt = int(rng.choice([k for k in range(len(VALID_LOCATIONS)) if k != y[i]]))
            wpool = donors.get((wt, ntr[i])) or donors.get((wt, None)) or []
            donor_w = int(rng.choice(wpool)) if wpool else None
            for l in layers:
                a = art[l]
                donor_vec = a["X"][donor_i] if donor_i is not None else None
                donor_w_vec = a["X"][donor_w] if donor_w is not None else None
                meta, deltas, repls, flags = build_rows(a["V"], y[i], a["pt"][i], wt, alphas, args.n_random,
                                                        donor_vec, donor_w_vec, a["randu"])
                sc = run_scores(model, prompts[i], l, deltas, repls, flags, loc_id_tensors, device)
                p = np.exp(sc - sc.max(1, keepdims=True))
                p = p / p.sum(1, keepdims=True)
                for (cond, alpha, rs, tgt), srow, prow in zip(meta, sc, p):
                    w.writerow([results[i]["id"], split[i], ntr[i], y[i], int(base_correct[i]), l, cond,
                                alpha, rs, tgt, int(srow.argmax()), f"{prow[tgt]:.4f}"])
            f.flush()
            if n % 10 == 0:
                print(f"  [{n + 1}/{len(ids)}] {(n + 1) / (time.time() - t0):.2f} stories/s", flush=True)

    with open(os.path.join(args.out_dir, f"steer_{args.model_size}_meta.json"), "w") as f:
        json.dump({"model": args.model_size, "layers": layers, "alphas": alphas, "n_random": args.n_random,
                   "vec_from": args.vec_from, "eval_splits": eval_splits, "max_success": args.max_success,
                   "n_eval_stories": len(ids), "seed": args.seed}, f, indent=2)
    print(f"Saved {csv_path}. Next: python3 steering_analysis.py --in_dir {args.out_dir}")


if __name__ == "__main__":
    main()