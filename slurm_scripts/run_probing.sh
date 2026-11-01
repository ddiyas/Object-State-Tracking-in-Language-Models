#!/bin/bash
# One model per job:   sbatch run_probing.sh llama8b
# Faster first pass:   sbatch run_probing.sh llama8b --layer_stride 2 --train_on all
# Several at once:     for m in llama8b qwen7b gemma9b; do sbatch run_probing.sh $m; done
# Probing is CPU-only (scikit-learn), so no GPU is requested.
#SBATCH --job-name=probe
#SBATCH --nodes=1
#SBATCH --mem=32g
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

if [ -z "$1" ]; then
    echo "ERROR: give a model key, e.g. sbatch run_probing.sh llama8b"
    exit 1
fi
MODEL=$1
shift

cd "$SLURM_SUBMIT_DIR"
source venv/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS

echo "Model: $MODEL | Job: $SLURM_JOB_ID | Node: $SLURMD_NODENAME | Start: $(date)"
python3 -u probing.py "$MODEL" --results_dir outputs --out_dir probe_out "$@"
echo "Done: $(date)"