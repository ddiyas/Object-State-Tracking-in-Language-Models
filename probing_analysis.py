import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = {
    "Gemma 2B": "gemma2b", "Gemma 9B": "gemma9b", "Gemma 27B": "gemma27b",
    "Llama 3B": "llama3b", "Llama 8B": "llama8b", "Llama 70B": "llama70b",
    "Qwen 3B": "qwen3b", "Qwen 7B": "qwen7b", "Qwen 14B": "qwen14b", "Qwen 32B": "qwen32b",
    "Phi-4": "phi4", "Mistral 7B": "mistral7b",
}
FAMILIES = {
    "Gemma": ["Gemma 2B", "Gemma 9B", "Gemma 27B"],
    "Llama": ["Llama 3B", "Llama 8B", "Llama 70B"],
    "Qwen": ["Qwen 3B", "Qwen 7B", "Qwen 14B", "Qwen 32B"],
    "Phi-4 / Mistral": ["Phi-4", "Mistral 7B"],
}
COLORS = plt.get_cmap("tab10")
CHANCE = 1 / 6


def fmt(x, nd=3):
    return "  -  " if x is None else f"{x:.{nd}f}"


def ci_str(d):
    if d is None or d["n"] == 0:
        return "   -   "
    return f"{d['acc']:.2f} [{d['lo']:.2f},{d['hi']:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="probe_out")
    ap.add_argument("--plots_dir", default="plots")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    os.makedirs(args.plots_dir, exist_ok=True)
    sp = args.split

    data = {}
    for name, key in MODELS.items():
        p = os.path.join(args.in_dir, f"probe_{key}.json")
        if os.path.exists(p):
            with open(p) as f:
                data[name] = json.load(f)
    if not data:
        raise SystemExit(f"no probe_*.json files found in {args.in_dir}")
    print(f"Loaded: {', '.join(data)}   (reporting split = {sp})")

    variants = sorted({v for d in data.values() for v in d["runs"]})
    for v in variants:
        title = {"all": "probe trained on ALL train stories",
                 "correct": "probe trained ONLY on train stories the model got right (storage check)"}[v]
        print("\n" + "=" * 146)
        print(f"{title}  |  split={sp}  |  layer chosen by grouped CV on train")
        print("=" * 146)
        print(f"{'Model':<11}{'layer':>6}{'model acc':>20}{'probe all':>20}{'probe FAIL':>20}{'probe SUCC':>20}{'p(fail>null)':>14}"
              f"{'L0 fail':>9}{'shallow':>9}{'last-ment':>10}{'fewest':>8}")
        print("-" * 146)
        for name, d in data.items():
            if v not in d["runs"]:
                continue
            r = d["runs"][v]
            s = r["selected"][sp]
            tests = r["selected_tests"][sp]["failures_vs_best_constant_guess"]
            pval = "-" if tests is None else f"{tests['p_value']:.2g}"
            base = d["baselines"]
            print(f"{name:<11}{r['selected_layer']:>6}"
                  f"{ci_str(d['model_accuracy'][sp]):>20}{ci_str(s['all']):>20}{ci_str(s['failures']):>20}{ci_str(s['successes']):>20}{pval:>14}"
                  f"{fmt(r['layer0'][sp]['failures']['acc'], 2):>9}"
                  f"{fmt(base['shallow_text_probe'][sp]['failures']['acc'], 2):>9}"
                  f"{fmt(base['last_mentioned_location_rule'][sp]['failures']['acc'], 2):>10}"
                  f"{fmt(base['fewest_mentions_rule'][sp]['failures']['acc'], 2):>8}")
        print("\nModel acc = the LLM's own output accuracy on the same split. 'probe FAIL' = probe accuracy on stories")
        print("the LLM got wrong (chance 0.17). L0/shallow/last-ment are baselines on the same failure stories.")
        print("A claim of 'the model knows the answer' needs probe FAIL clearly above L0, shallow, last-ment and fewest.")

        print("\nProbe vs text-only baselines on the SAME LLM-failure stories (exact paired test; b = probe right & baseline wrong,")
        print("c = probe wrong & baseline right). This is the test that matters: does the LLM's residual stream know more than the text alone?")
        for name, d in data.items():
            if v not in d["runs"]:
                continue
            vt = d["runs"][v]["selected_tests"][sp]["vs_text_only"]
            parts = []
            for ref, label in [("shallow_text_probe", "shallow probe"), ("fewest_mentions_rule", "fewest-mentions")]:
                x = vt.get(ref)
                if x:
                    parts.append(f"vs {label}: b={x['probe_right_ref_wrong']:>3} c={x['probe_wrong_ref_right']:>3} p={fmt(x['p_value_probe_better'], 4)}")
            print(f"  {name:<11} " + " | ".join(parts))

        pc = [(n, d["runs"][v].get("permutation_control")) for n, d in data.items() if v in d["runs"]]
        if any(p for _, p in pc):
            print("\nPermutation control (train on shuffled labels, test on true labels, at the selected layer):")
            for n, p in pc:
                if p:
                    print(f"  {n:<11} shuffled-label probe: train fit = {p['train_fit_mean']:.2f} "
                          f"(real probe train fit = {p['real_probe_train_fit']:.2f}), "
                          f"test acc = {p['test_acc_all_mean']:.2f} +/- {p['test_acc_all_std']:.2f}")

    v0 = "all" if "all" in variants else variants[0]

    # 1. layer curves on held-out failure stories
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    fig.suptitle(f"Probe accuracy on LLM-failure stories by layer ({sp}; probe trained on '{v0}')", fontsize=13)
    for ax, (fam, members) in zip(axes.flat, FAMILIES.items()):
        for i, name in enumerate(m for m in members if m in data):
            d = data[name]
            r = d["runs"][v0]
            c = r["curve"]
            ys = [np.nan if y is None else y for y in c[f"{sp}_failures"]]
            col = COLORS(i)
            ax.plot(c["layers"], ys, marker="o", ms=3, color=col, label=name)
            ax.axvline(r["selected_layer"], color=col, alpha=0.3, ls="--")
            sh = d["baselines"]["shallow_text_probe"][sp]["failures"]["acc"]
            if sh is not None:
                ax.axhline(sh, color=col, ls=":", alpha=0.7)
        ax.axhline(CHANCE, color="gray", ls=":", label="chance")
        ax.set_title(fam)
        ax.set_xlabel("layer")
        ax.set_ylabel("accuracy on failures")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.text(0.5, 0.005, "dashed vertical = layer chosen on train; dotted horizontal (same color) = shallow-text baseline",
             ha="center", fontsize=9)
    plt.tight_layout(rect=(0, 0.02, 1, 0.97))
    plt.savefig(os.path.join(args.plots_dir, "probe_failures_by_layer.png"), dpi=150)

    # 2. summary bars with Wilson CIs
    names = list(data)
    series = [
        ("LLM output accuracy", lambda d: d["model_accuracy"][sp], "steelblue"),
        ("probe, all stories", lambda d: d["runs"][v0]["selected"][sp]["all"], "darkorange"),
        ("probe, LLM-failure stories", lambda d: d["runs"][v0]["selected"][sp]["failures"], "seagreen"),
        ("layer-0 probe, failures", lambda d: d["runs"][v0]["layer0"][sp]["failures"], "lightgreen"),
        ("shallow text probe, failures", lambda d: d["baselines"]["shallow_text_probe"][sp]["failures"], "gray"),
    ]
    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(names)), 5.5))
    w = 0.16
    x = np.arange(len(names))
    for j, (label, getter, col) in enumerate(series):
        vals = [getter(data[n]) for n in names]
        acc = [np.nan if v["acc"] is None else v["acc"] for v in vals]
        lo = [0 if v["acc"] is None else max(0.0, v["acc"] - v["lo"]) for v in vals]
        hi = [0 if v["acc"] is None else max(0.0, v["hi"] - v["acc"]) for v in vals]
        ax.bar(x + (j - 2) * w, acc, w, yerr=[lo, hi], capsize=2, label=label, color=col, alpha=0.9)
    ax.axhline(CHANCE, color="gray", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy (95% Wilson CI)")
    ax.set_title(f"Held-out {sp} split: LLM vs probes vs baselines (probe trained on '{v0}')")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(args.plots_dir, "probe_summary_bars.png"), dpi=150)

    # 3. failures vs successes by transfer count
    n = len(names)
    cols = min(4, n)
    rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(4.2 * cols, 3.4 * rows_), sharey=True, squeeze=False)
    for ax, name in zip(axes.flat, names):
        bt = data[name]["runs"][v0]["selected"][sp]["by_transfers"]
        ts = sorted(int(t) for t in bt)
        for kind, col in [("failures", "seagreen"), ("successes", "steelblue")]:
            pts = [(t, bt[str(t)][kind]) for t in ts if bt[str(t)][kind]["n"] > 0]
            if pts:
                ax.errorbar([p[0] for p in pts], [p[1]["acc"] for p in pts],
                            yerr=[[max(0.0, p[1]["acc"] - p[1]["lo"]) for p in pts], [max(0.0, p[1]["hi"] - p[1]["acc"]) for p in pts]],
                            marker="o", ms=4, capsize=2, color=col, label=f"probe on LLM {kind}")
        base = data[name]["baselines"]
        for key, col, lab in [("shallow_text_probe", "gray", "shallow text probe, failures"),
                              ("fewest_mentions_rule", "darkorange", "fewest-mentions rule, failures")]:
            bt_b = base[key][sp]["by_transfers"]
            pts = [(t, bt_b[str(t)]["failures"]) for t in ts if str(t) in bt_b and bt_b[str(t)]["failures"]["n"] > 0]
            if pts:
                ax.plot([q[0] for q in pts], [q[1]["acc"] for q in pts], ls="--", marker="s", ms=3,
                        color=col, alpha=0.85, label=lab)
        ax.axhline(CHANCE, color="gray", ls=":")
        ax.set_title(name)
        ax.set_xlabel("transfers")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    axes.flat[0].set_ylabel("probe accuracy")
    axes.flat[0].legend(fontsize=6)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"Probe accuracy by transfer count: stories the LLM got wrong vs right ({sp})", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(os.path.join(args.plots_dir, "probe_by_transfers.png"), dpi=150)
    print(f"\nSaved plots to {args.plots_dir}/")


if __name__ == "__main__":
    main()