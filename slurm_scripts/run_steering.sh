#!/bin/bash
# Smoke test FIRST:   sbatch run_steering.sh llama3b --limit_stories 12 --layers 14 --alphas 2
# Full pilot:         sbatch run_steering.sh llama3b
# Then:               python3 steering_analysis.py --in_dir steer_out
#
# BEFORE submitting:  mkdir -p logs steer_out
#SBATCH --job-name=steer
#SBATCH --nodes=1
#SBATCH -G 1
#SBATCH --mem=64g
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

if [ -z "$1" ]; then
    echo "ERROR: give a model key, e.g. sbatch run_steering.sh llama3b"
    exit 1
fi
MODEL=$1
shift

cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate
export HF_HOME="/common/users/$USER/hf_cache"

echo "Model: $MODEL | Job: $SLURM_JOB_ID | Node: $SLURMD_NODENAME | Start: $(date)"
python3 -u steering_pilot.py "$MODEL" --results_dir outputs --dataset dataset.json --out_dir steer_out "$@"
echo "Done: $(date)"