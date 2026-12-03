
# Reading, Writing, and Repairing Object State in Language Models

When an instruction-tuned LLM loses track of an object that moved several times in a short story, is the right answer still inside it? This repo tests that with probing, activation patching, and steering.

## Key points

- **Data:** synthetic stories (one object, 6 locations, 0–4 moves, distractor and red-herring sentences). 3,030 stories: 1,817 train / 456 val / 757 test. The test split uses unseen names, wordings, and object paths.
- **Shortcut audit:** a text-only "fewest mentions" rule scored 91% on the first dataset, so the generator was rebuilt. It scores 66% now.
- **Probes** can read the answer (0.81–0.93 accuracy) but on failures only roughly match text-only baselines.
- **Patching:** from the middle layers on, a true-answer donor fixes far more failures than a wrong-answer donor, in all 7 models.
- **Chain length:** the raw "gap shrinks with more moves" trend is mostly a wrong-target confound. Treated as not established.
- **Repair:** probe-guided steering lifts accuracy by 15–20 points, but using the probe's answer directly does the same, and a trained gate does no better than correcting every story.

Models: Gemma 2B/9B, Llama 3B/8B, Qwen 3B, Mistral 7B, Phi-4-mini. Probing covers 6 (not Phi-4). The detector and correction cover Llama 3B and Qwen 3B only.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # torch, transformer_lens, scikit-learn, numpy, pandas, matplotlib
mkdir -p logs outputs probe_out steer_out detector_out plots
huggingface-cli login                  # Gemma and Llama are gated; never commit or paste your token
```

GPU steps need a 24–48 GB card for the 7–9B models. Probing and detector steps are CPU only.
Scripts run from the repo root. SLURM scripts are in `slurm_scripts/`.

## Run order

Model keys: `gemma2b gemma9b llama3b llama8b qwen3b mistral7b phi4`

| Step | Command | Output |
|---|---|---|
| 1. Make the data | `python3 story_generation_v3.py` | `dataset.json` + shortcut audit |
| 2. Run the models | `sbatch slurm_scripts/run_inference.sh <model>` (smoke test: add `--limit 20`) | `outputs/results_<model>.json`, `outputs/activations_<model>.pt` |
| 3. Probe | `sbatch slurm_scripts/run_probing.sh <model>` then `python3 probing_analysis.py` | `probe_out/`, `plots/` |
| 4. Patch and steer | `sbatch slurm_scripts/run_steering.sh <model>` then `python3 steering_analysis.py` | `steer_out/`, `plots/` |
| 5. Wrong-target check | `python3 wrong_target_kinds.py` | `plots/wrong_target_kinds_*.png` |
| 6. Detector and gating | `sbatch slurm_scripts/run_detector.sh llama3b` (and `qwen3b`) | `detector_out/` |
| 7. Extra checks | `python3 extra_checks.py` | accuracy by moves, margin check |

Steps 3–4 need step 2 first, and step 6 needs step 4 for the gated-correction part. Loop over models with `for m in gemma2b gemma9b llama3b llama8b qwen3b mistral7b phi4; do sbatch slurm_scripts/run_inference.sh $m; done`.

## Files

- `story_generation_v3.py`: dataset and shortcut audit
- `inference.py`: answers and last-token activations
- `probing.py`, `probing_analysis.py`: probes and baselines
- `steering_pilot.py`, `steering_analysis.py`: patching and steering
- `wrong_target_kinds.py`: wrong-target confound check
- `detector_gating.py`: detectors and gated correction
- `extra_checks.py`: accuracy by moves and margin check
- `paper/`: LaTeX source

## Notes

- Layer and strength are picked on validation data and results are reported on test. Seeds default to 0, and no multi-seed runs were done.
- Final results come from commit `<hash>`.
- Earlier prototype work (HackPrinceton Spring 2026) is not part of this repo.
