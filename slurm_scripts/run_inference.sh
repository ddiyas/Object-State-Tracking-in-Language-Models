#!/bin/bash -l
#SBATCH --job-name=inference
#SBATCH --nodes=1
#SBATCH -G 1
#SBATCH --mem=64g
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

MODEL=$1
shift

cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate
export HF_HOME="/common/users/$USER/hf_cache"

echo "Starting: $MODEL $@"
python3 inference.py "$MODEL" --dataset dataset.json --out_dir outputs "$@"
echo "Done: $MODEL"

rm -rf "$HF_HOME"/hub/models--*