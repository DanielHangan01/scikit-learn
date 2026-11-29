"""
Pivot MDS (Brandes & Pich, 2007) on Experiment P's large suite, timed under
the paper's protocol.

The paper's Pivot MDS numbers come from Experiment L (``research/history``),
which ran on a different machine, so its runtimes can't be set beside P's.
This runs the setting the paper reports, MaxMin selection with 200 pivots, as
one more arm of P: the same 8 sources, ladder, fixed subsamples, seeds 42-46
and scoring, on one thread, with pivot selection inside the timed region.

The selection and the solve are Experiment L's code (``_pivot_mds.py``) with
the same seeding, so each fit reproduces L's embedding, and its stress, on the
same subsample. Compare ``stress_scaled``: a classical-MDS embedding sits at a
stress-suboptimal scale. ``histories.jsonl`` records the split into pivot
selection and spectral solve. ``k`` holds the pivot count here.

Results go to ``experiment_p_pivot/``, to be read next to ``experiment_p/``.

Usage:
    python run_experiment_p_pivot.py                  # all 8 sources
    python run_experiment_p_pivot.py cifar10_raw      # one source
    python run_experiment_p_pivot.py california_housing --ladder 10000 --seeds 1
    python run_experiment_p_pivot.py --list
"""

from __future__ import annotations

import sys

import numpy as np

import paper_config as C
import paper_harness as H
import run_experiment_p as P

EXPERIMENT = "experiment_p_pivot"
N_PIVOTS = 200
SEEDS = P.SEEDS


def arms(seeds):
    """(config id, "pivot", parameters, seeds): the paper's single setting."""
    return [(f"pivot-maxmin-k{N_PIVOTS}", "pivot", dict(n_pivots=N_PIVOTS),
             seeds)]


def run_dataset(name, seeds, ladder_override, n_score_pairs, out_root):
    out_dir = out_root / EXPERIMENT / name
    if H.is_complete(out_dir):
        print(f"Skipping {name} (complete).")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    H.check_provenance(out_dir)
    X_full, _ = P.load_input(name, np.inf)
    N_full, D = X_full.shape
    del X_full
    ladder = ladder_override or [n for n in C.make_ladder(N_full)
                                 if n <= P.MAX_N]
    store = H.ResultStore(out_dir)
    H.write_meta(out_dir, dict(
        experiment="P-pivot", dataset=name, n_samples=N_full, n_features=D,
        ladder=ladder, seeds=seeds, arms={cid: p for cid, _, p, _ in arms(seeds)},
        n_score_pairs=n_score_pairs, subsample_seed=C.SUBSAMPLE_SEED,
        dataset_sha256=H.dataset_checksum(name), complete=False))
    print(f"\n=== Experiment P (Pivot MDS): {name}  N_full={N_full:,}  D={D}  "
          f"ladder={ladder}  ({len(store)} fits on disk) ===")
    canary = H.Canary(out_dir)

    for N in ladder:
        X, sub_seed = P.load_input(name, N)
        P.run_rung(name, X, N, D, sub_seed, arms(seeds), store, canary,
                   top_rung=(N == ladder[-1]), n_score_pairs=n_score_pairs)
    H.write_meta(out_dir, dict(complete=not ladder_override))
    print(f"Saved: {store.csv}")


def main():
    args, opts = H.parse_args(sys.argv[1:], {
        "--seeds": int, "--list": bool, "--ladder": H.int_list,
        "--score-pairs": int})
    if opts.get("--list"):
        print("sources:", ", ".join(P.DATASETS))
        print(f"max N={P.MAX_N:,}  seeds={SEEDS}  arms:",
              [cid for cid, *_ in arms(SEEDS)])
        return
    seeds = SEEDS[: opts.get("--seeds", len(SEEDS))]
    print(f"Results root: {H.RESULTS_ROOT}")
    for name in args or P.DATASETS:
        run_dataset(name, seeds, opts.get("--ladder"),
                    opts.get("--score-pairs", P.N_SCORE_PAIRS), H.RESULTS_ROOT)


if __name__ == "__main__":
    main()
