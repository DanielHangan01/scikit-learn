"""
Pivot MDS (Brandes & Pich, 2007) on Experiment O's small suite, timed and
scored under the paper's protocol.

The paper's small-suite Pivot MDS numbers come from Experiment L's j18 suite
(``research/history``): another machine, five seeds, and Bank and HIVA at
subsamples of 2,000 and 3,000 points. This runs the setting the paper reports,
MaxMin selection with 200 pivots, as one more arm of O: the same 17 datasets at
full N, seeds 42-51, one thread, pivot selection inside the timed region, and
exact stress. The large suite has its own runner, ``run_experiment_p_pivot.py``.

The selection and the solve are Experiment L's code (``_pivot_mds.py``) with
the same seeding. Compare ``stress_scaled``: a classical-MDS embedding sits at a
stress-suboptimal scale. ``histories.jsonl`` records the split into pivot
selection and spectral solve. ``k`` holds the pivot count here. Final
embeddings are saved for seed 42.

Results go to ``experiment_o_pivot/``, to be read next to ``experiment_o/``.

Usage:
    python run_experiment_o_pivot.py                  # all 17 datasets
    python run_experiment_o_pivot.py coil20 hiva      # subset
    python run_experiment_o_pivot.py coil20 --seeds 1 # smoke test
    python run_experiment_o_pivot.py --list
"""

from __future__ import annotations

import sys

import paper_harness as H
import run_experiment_o as O
from run_experiment_p_pivot import N_PIVOTS, arms

EXPERIMENT = "experiment_o_pivot"
SEEDS = O.SEEDS


def run_dataset(name, seeds, out_root):
    out_dir = out_root / EXPERIMENT / name
    if H.is_complete(out_dir):
        print(f"Skipping {name} (complete).")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    H.check_provenance(out_dir)
    X, _ = O.load_input(name)
    N, D = X.shape
    store = H.ResultStore(out_dir)
    H.write_meta(out_dir, dict(
        experiment="O-pivot", dataset=name, n_samples=N, n_features=D,
        seeds=seeds, arms={cid: p for cid, _, p, _ in arms(seeds)},
        dataset_sha256=H.dataset_checksum(name), complete=False))
    print(f"\n=== Experiment O (Pivot MDS): {name}  N={N}  D={D}  "
          f"({len(store)} fits on disk) ===")
    scorer = H.ExactScorer(X)
    canary = H.Canary(out_dir)

    base = dict(dataset=name, n_samples=N, n_features=D, subsample_seed=None)
    for cid, algo, params, seed in H.seed_major(arms(seeds)):
        if store.done(N, cid, seed):
            continue
        timing = canary.maybe_run()
        fit, fields = H.run_fit(algo, X, params, seed)
        history = H.score_history(fit, scorer)
        final = scorer(fit["embedding"])
        row = H.make_row(fit, history, final, algo=algo, config=cid,
                         seed=seed, time_scoring=None, **base, **fields,
                         **timing)
        store.add(row, history,
                  fit["embedding"] if seed == O.SAVE_SEED else None)
        print(f"  {cid:<20} seed={seed}  {fit['time_fit']:8.3f}s  "
              f"stress={final[1]:.6g} (scaled)")

    H.write_meta(out_dir, dict(complete=True))
    print(f"Saved: {store.csv}")


def main():
    args, opts = H.parse_args(sys.argv[1:], {"--seeds": int, "--list": bool})
    if opts.get("--list"):
        print("datasets:", ", ".join(O.DATASETS))
        print(f"seeds={SEEDS}  pivots={N_PIVOTS}  arms:",
              [cid for cid, *_ in arms(SEEDS)])
        return
    seeds = SEEDS[: opts.get("--seeds", len(SEEDS))]
    print(f"Results root: {H.RESULTS_ROOT}")
    for name in args or O.DATASETS:
        run_dataset(name, seeds, H.RESULTS_ROOT)


if __name__ == "__main__":
    main()
