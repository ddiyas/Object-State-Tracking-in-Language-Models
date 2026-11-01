import argparse
import json
import os
import re
import sys
import time

import torch
from transformer_lens.model_bridge import TransformerBridge

MODEL_CONFIGS = {
    "gemma2b": "google/gemma-2-2b-it",
    "gemma9b": "google/gemma-2-9b-it",
    "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
    "llama8b": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen14b": "Qwen/Qwen2.5-14B-Instruct",
    "phi4": "microsoft/Phi-4-mini-instruct",
    "mistral7b": "mistralai/Mistral-7B-Instruct-v0.3",
}

VALID_LOCATIONS = ["shelf", "table", "bed", "floor", "desk", "counter"]
INSTRUCTION = "\nAnswer with only the location word, nothing else."


def parse_location(text):
    """First valid location word in the generated text, else None."""
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in VALID_LOCATIONS:
            return word
    return None


def location_token_ids(tokenizer):
    """For each location word, the single-token variants (bare / capitalized / leading space)."""
    ids = {}
    for loc in VALID_LOCATIONS:
        found = set()
        for v in [loc, loc.capitalize(), " " + loc, " " + loc.capitalize()]:
            toks = tokenizer.encode(v, add_special_tokens=False)
            if len(toks) == 1:
                found.add(toks[0])
        if not found:
            raise RuntimeError(f"No single-token variant found for '{loc}'")
        ids[loc] = sorted(found)
    return ids


def build_prompt_ids(model, item, device):
    messages = [{"role": "user", "content": item["story"] + INSTRUCTION}]
    enc = model.tokenizer.apply_chat_template(
        messages, tokenize=True, return_tensors="pt", add_generation_prompt=True
    )
    # newer transformers versions return a BatchEncoding instead of a tensor
    if not torch.is_tensor(enc):
        enc = enc["input_ids"]
    return enc.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_size", choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--dataset", default="dataset.json")
    parser.add_argument("--out_dir", default=".")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N stories (smoke test)")
    args = parser.parse_args()

    model_name = MODEL_CONFIGS[args.model_size]
    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.model_size + (f"_limit{args.limit}" if args.limit else "")
    results_file = os.path.join(args.out_dir, f"results_{tag}.json")
    activations_file = os.path.join(args.out_dir, f"activations_{tag}.pt")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {model_name} on {device}", flush=True)
    model = TransformerBridge.boot_transformers(model_name, device=device, dtype=torch.bfloat16)
    n_layers = model.cfg.n_layers
    print(f"Model loaded. n_layers={n_layers}", flush=True)

    with open(args.dataset) as f:
        dataset = json.load(f)
    if args.limit:
        dataset = dataset[: args.limit]

    loc_ids = location_token_ids(model.tokenizer)
    for loc, ids in loc_ids.items():
        print(f"  {loc}: {[(i, model.tokenizer.decode([i])) for i in ids]}")
    loc_id_tensors = {loc: torch.tensor(ids, device=device) for loc, ids in loc_ids.items()}

    def cache_filter(name):
        return name.endswith("resid_post")

    results, acts, ids_in_order = [], [], []
    t0 = time.time()

    for k, item in enumerate(dataset):
        correct_answer = item["answer"]
        prompt_ids = build_prompt_ids(model, item, device)
        prompt_len = prompt_ids.shape[1]

        with torch.inference_mode():
            output_ids = model.generate(prompt_ids, max_new_tokens=20, temperature=0.0, prepend_bos=False)
            out, cache = model.run_with_cache(prompt_ids, names_filter=cache_filter)

            logits = out.logits if hasattr(out, "logits") else out
            last_logprobs = torch.log_softmax(logits[0, -1].float(), dim=-1)
            loc_logprobs = [
                torch.logsumexp(last_logprobs[loc_id_tensors[loc]], dim=0).item() for loc in VALID_LOCATIONS
            ]
            cache_top1 = int(last_logprobs.argmax().item())
            top1_prob = float(last_logprobs.max().exp().item())

            layer_acts = torch.stack(
                [cache["resid_post", l][0, -1, :] for l in range(n_layers)]
            ).cpu()

        generated_ids = output_ids[0, prompt_len:]
        generated = model.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        first_gen_token = int(generated_ids[0].item()) if len(generated_ids) > 0 else None

        predicted = parse_location(generated)          # None if no valid location word
        logit_pred = VALID_LOCATIONS[max(range(6), key=lambda i: loc_logprobs[i])]

        record = dict(item)  # copies story, answer, split, trajectory, template ids, ...
        record.update({
            "predicted": predicted,
            "parse_failed": predicted is None,
            "is_correct": predicted == correct_answer,          # same definition as the paper
            "generated_text": generated,
            "logit_pred": logit_pred,
            "logit_correct": logit_pred == correct_answer,
            "loc_logprobs": dict(zip(VALID_LOCATIONS, loc_logprobs)),
            "top1_token_id": cache_top1,
            "top1_token": model.tokenizer.decode([cache_top1]),
            "top1_prob": top1_prob,
            "gen_first_token_matches_cache": first_gen_token == cache_top1,
            "n_prompt_tokens": prompt_len,
            "final_prompt_token": model.tokenizer.decode(prompt_ids[0, -1:]),
            "prompt": model.tokenizer.decode(prompt_ids[0], skip_special_tokens=False),
        })
        results.append(record)
        acts.append(layer_acts)
        ids_in_order.append(item["id"])

        if k % 25 == 0:
            rate = (k + 1) / (time.time() - t0)
            print(f"[{k}/{len(dataset)}] id={item['id']} type={item['type']} transfers={item['num_transfers']} "
                  f"correct={correct_answer} predicted={predicted} logit_pred={logit_pred} "
                  f"({rate:.2f} stories/s) | generated: {generated[:60]!r}", flush=True)

    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Behavioral results saved to {results_file}")

    torch.save(
        {
            "ids": ids_in_order,
            "acts": torch.stack(acts),   # [num_stories, n_layers, d_model], bfloat16
            "model": model_name,
            "hook": "resid_post",
            "position": "last prompt token (position that predicts the first answer token)",
        },
        activations_file,
    )
    print(f"Activations saved to {activations_file}")

    # ----------------------------- summary -----------------------------------
    total = len(results)
    if total == 0:
        return

    def acc(rs, key="is_correct"):
        return 100 * sum(r[key] for r in rs) / len(rs) if rs else float("nan")

    print(f"\n---- Summary for {model_name} ----")
    print(f"Total stories: {total}")
    print(f"Correct (generation): {acc(results):.1f}%   Correct (logit-restricted): {acc(results, 'logit_correct'):.1f}%")
    print(f"Unparseable outputs: {sum(r['parse_failed'] for r in results)} "
          f"({100 * sum(r['parse_failed'] for r in results) / total:.1f}%)")
    mism = sum(not r["gen_first_token_matches_cache"] for r in results)
    print(f"Generation first token != cached-pass argmax: {mism} stories "
          f"({'OK' if mism == 0 else 'CHECK: cached pass may not match generation context / not greedy'})")

    for t in ["distractor", "red_herring", "control"]:
        sub = [r for r in results if r["type"] == t]
        if sub:
            print(f"  {t}: {acc(sub):.1f}% ({len(sub)})")
    for sp in ["train", "val", "test"]:
        sub = [r for r in results if r.get("split") == sp]
        if sub:
            print(f"  split={sp}: {acc(sub):.1f}% ({len(sub)}), failures (parseable wrong): "
                  f"{sum((not r['is_correct']) and (not r['parse_failed']) for r in sub)}")
    print("Accuracy by num_transfers:")
    for n in sorted({r["num_transfers"] for r in results}):
        sub = [r for r in results if r["num_transfers"] == n]
        print(f"  {n} transfers: {acc(sub):.1f}% ({len(sub)})")


if __name__ == "__main__":
    main()