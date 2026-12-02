#!/bin/bash
# Pivot MDS on O's 17 datasets at full N (MaxMin, 200 pivots, seeds 42-51), timed
# with the other methods. Fits take well under a second and exact scoring a few
# seconds per dataset, so one short job runs them all in turn.
#SBATCH -J sgd-o-pivot
#SBATCH -p compute
#SBATCH --exclude=gpu-nvidia-h100,gpu-nvidia-h200-1-studvm-[1-3]
#SBATCH -c 8
#SBATCH --hint=nomultithread
# 8 cores, as in O: the fit uses one, scoring the rest.
#SBATCH --mem=8G
#SBATCH -t 1:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env.sh"
srun --cpu-bind=cores python run_experiment_o_pivot.py
