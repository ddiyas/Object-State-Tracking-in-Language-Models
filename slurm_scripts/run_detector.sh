#!/bin/bash
# One model per job:   sbatch slurm_scripts/run_detector.sh llama3b
# Quick look:          sbatch slurm_scripts/run_detector.sh llama3b --layers 14,20 --hidden 64
# Needs (all in the repo root): detector_gating.py, probing.py, outputs/results_<model>.json,
#   outputs/activations_<model>.pt, and (for the gated-correction part) steer_out/steer_<model>.csv
# BEFORE submitting:   mkdir -p logs detector_out
# CPU only, so no GPU is requested.
#SBATCH --job-name=detect
#SBATCH --nodes=1
#SBATCH --mem=32g
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

if [ -z "$1" ]; then
    echo "ERROR: give a model key, e.g. sbatch slurm_scripts/run_detector.sh llama3b"
    exit 1
fi
MODEL=$1
shift

cd "$SLURM_SUBMIT_DIR"
[ -d venv ] || { echo "ERROR: run sbatch from the repo root (no venv/ here: $PWD)"; exit 1; }
source venv/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS

echo "Model: $MODEL | Job: $SLURM_JOB_ID | Node: $SLURMD_NODENAME | Start: $(date)"
python3 -u detector_gating.py "$MODEL" --results_dir outputs --steer_dir steer_out --out_dir detector_out "$@"
echo "Done: $(date)"
