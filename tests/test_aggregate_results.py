import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "aggregate_results.py"
CLASSES = ["bend", "harmonic", "palm_mute", "pinch_harmonic", "vibrato", "clean"]


def _run(tmp_path, name, seed, lr=1e-4):
    ep = {"val_acc": 0.5, "val_macro_f1": 0.4, "val_per_class_f1": dict.fromkeys(CLASSES, 0.1)}
    cfg = {"model_type": "mlp", "model_name": "x", "epochs": 20, "lr": lr, "seed": seed,
           "checkpoint_dir": f"checkpoints/{name}", "run_name": ""}
    (tmp_path / f"{name}.json").write_text(json.dumps(
        {"config": cfg, "n_train": 10, "n_val": 10, "final": ep, "best": ep}))


def _agg(tmp_path):
    return subprocess.run([sys.executable, str(SCRIPT), str(tmp_path)], capture_output=True, text=True, check=False)


def test_pools_seeds(tmp_path):
    _run(tmp_path, "a", 0)
    _run(tmp_path, "b", 1)
    out = _agg(tmp_path)
    assert out.returncode == 0 and "| 20 | 0,1 |" in out.stdout


def test_rejects_duplicate_seed(tmp_path):
    _run(tmp_path, "a", 0)
    _run(tmp_path, "b", 0)
    assert _agg(tmp_path).returncode != 0


def test_rejects_mismatched_config(tmp_path):
    _run(tmp_path, "a", 0)
    _run(tmp_path, "b", 1, lr=1e-3)
    assert _agg(tmp_path).returncode != 0
