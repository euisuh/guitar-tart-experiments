Validation = held-out musician P2 (trained on P1). Mean ± sample std over seeds.
`final` = last epoch; `best` = epoch with highest val accuracy (selected on val, optimistic).

| Model | Epochs | Seeds | n_train / n_val | Final acc | Final macro F1 | Best acc | Macro F1 at best-acc epoch |
|---|---|---|---|---|---|---|---|
| MLP (mel, global avg pool) | 20 | 0,1,2 | 4436 / 4594 | 0.449 ± 0.016 | 0.415 ± 0.017 | 0.516 ± 0.026 | 0.369 ± 0.026 |

Per-class F1, final epoch:

| Model | bend | harmonic | palm_mute | pinch_harmonic | vibrato | clean |
|---|---|---|---|---|---|---|
| MLP (mel, global avg pool) | 0.001 ± 0.002 | 0.730 ± 0.009 | 0.884 ± 0.021 | 0.462 ± 0.005 | 0.265 ± 0.040 | 0.145 ± 0.076 |

Pending (not run): MERT-95M seeds 0,1,2 (`bash scripts/run_seeds.sh mert 0 1 2`). The model loads locally on MPS,
but the machine had under 2 GB free memory at run time, and the default protocol (20 epochs, ~4.4k train /
~4.6k val 10 s segments, on-the-fly pitch-shift/time-stretch augmentation) is many hours per seed on MPS.
No MERT number is reported until those runs finish.

Provenance: the MLP runs were made from the branch working tree before it was committed, so each
`metrics.json` records `git_hash` 2bb686c (the parent commit). The code that produced them is the
first commit on `feat/portfolio-seeded-runs` (training/train.py with --seed and metrics.json export).
