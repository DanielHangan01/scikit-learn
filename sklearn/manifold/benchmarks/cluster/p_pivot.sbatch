#!/bin/bash
# Pivot MDS on P's 8 sources over the ladder (MaxMin, 200 pivots, seeds 42-46),
# re-timed with the other methods. Fits take seconds; exact scoring of the
# final embeddings dominates, and uses the job's other cores.
#SBATCH -J sgd-p-pivot
#SBATCH -p compute
#SBATCH --exclude=gpu-nvidia-h100,gpu-nvidia-h200-1-studvm-[1-3]
#SBATCH -a 0-7%4
#SBATCH -c 8
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o logs/%x-%A_%a.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env.sh"
NAME=$(python -c "import run_experiment_p as P; print(P.DATASETS[$SLURM_ARRAY_TASK_ID])")
srun --cpu-bind=cores --cpus-per-task="$SLURM_CPUS_PER_TASK" python run_experiment_p_pivot.py "$NAME"
