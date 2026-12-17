"""
Aggregates per-seed metrics.json files (written by training/train.py) into a
markdown table: mean +/- sample std over seeds.

  python scripts/aggregate_results.py results/runs > results/results.md
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PER_RUN_KEYS = {"seed", "checkpoint_dir", "run_name"}
TECHNIQUE_CLASSES = ["bend", "harmonic", "palm_mute", "pinch_harmonic", "vibrato", "clean"]


def fmt(xs):
    m = statistics.mean(xs)
    s = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{m:.3f} ± {s:.3f}"


def main(run_dir: str) -> None:
    groups = defaultdict(list)
    for p in sorted(Path(run_dir).glob("*.json")):
        r = json.loads(p.read_text())
        c = r["config"]
        name = c["model_name"] if c["model_type"] == "mert" else "MLP (mel, global avg pool)"
        # Only seeds of an otherwise identical run may be pooled.
        key = {k: v for k, v in c.items() if k not in PER_RUN_KEYS}
        key.update(n_train=r["n_train"], n_val=r["n_val"])
        groups[(name, c["epochs"], json.dumps(key, sort_keys=True))].append(r)
    for (name, epochs, _), rs in groups.items():
        seeds = [r["config"]["seed"] for r in rs]
        if len(seeds) != len(set(seeds)):
            sys.exit(f"duplicate seeds {seeds} for {name}")
    if len({k[:2] for k in groups}) != len(groups):
        sys.exit("runs of the same model/epochs differ in config or data size; aggregate them separately")

    print("Validation = held-out musician P2 (trained on P1). Mean ± sample std over seeds.")
    print("`final` = last epoch; `best` = epoch with highest val accuracy (selected on val, optimistic).\n")
    print("| Model | Epochs | Seeds | n_train / n_val | Final acc | Final macro F1 | Best acc | Macro F1 at best-acc epoch |")
    print("|---|---|---|---|---|---|---|---|")
    for (name, epochs, _), rs in groups.items():
        seeds = ",".join(str(r["config"]["seed"]) for r in rs)
        n = f"{rs[0]['n_train']} / {rs[0]['n_val']}"
        print(f"| {name} | {epochs} | {seeds} | {n} | "
              f"{fmt([r['final']['val_acc'] for r in rs])} | {fmt([r['final']['val_macro_f1'] for r in rs])} | "
              f"{fmt([r['best']['val_acc'] for r in rs])} | {fmt([r['best']['val_macro_f1'] for r in rs])} |")

    print("\nPer-class F1, final epoch:\n")
    print("| Model | " + " | ".join(TECHNIQUE_CLASSES) + " |")
    print("|---|" + "---|" * len(TECHNIQUE_CLASSES))
    for (name, _, _), rs in groups.items():
        cells = [fmt([r["final"]["val_per_class_f1"][c] for r in rs]) for c in TECHNIQUE_CLASSES]
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
