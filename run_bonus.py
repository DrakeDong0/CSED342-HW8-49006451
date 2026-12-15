"""Run three controlled optional experiments using the supplied training scripts.

python run_bonus.py
Completed experiments can be reused when resuming this runner. A failed partial
run is left intact and must be inspected before choosing a fresh output path.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "report" / "experiments"
EXPERIMENTS = (
    ("prenorm", "Pre-LN", "model_prenorm", "configs/small.json"),
    ("rotary", "Pre-LN + RoPE", "model_refined", "configs/small.json"),
    ("rotary_lr", "Pre-LN + RoPE, LR 0.0006", "model_refined", "configs/refined_lr.json"),
)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def run(script, arguments, output):
    command = [sys.executable, str(ROOT / script), *arguments]
    print("Running:", " ".join(command), flush=True)
    with output.open("w") as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    artifacts = args.artifacts.resolve()
    out_root = args.out_root.resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    files = ("model.py", "model_refined.py", "model_refined_config.py", "model_prenorm.py",
             "train.py", "evaluate.py", "data.py", "configs/small.json", "configs/refined_lr.json")
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    write(artifacts / "source_hashes.json", hashes)
    records = []
    for name, label, module, config_path in EXPERIMENTS:
        run_dir = out_root / name
        checkpoint_path = run_dir / "best.pt"
        checkpoint = str(checkpoint_path.relative_to(ROOT) if checkpoint_path.is_relative_to(ROOT)
                         else checkpoint_path)
        destination = artifacts / name
        destination.mkdir(exist_ok=True)
        if not (run_dir / "summary.json").exists():
            run("train.py", ["--module", module, "--config", config_path,
                             "--out", str(run_dir), "--device", "auto"],
                destination / "training_output.txt")
        run("evaluate.py", ["--module", module, "--checkpoint", checkpoint, "--split", "val"],
            destination / "evaluation_output.txt")
        for filename in ("summary.json", "history.json", "val_metrics.json"):
            shutil.copy2(run_dir / filename, destination / filename)
        summary = read(run_dir / "summary.json")
        config = read(run_dir / "run_config.json")
        metrics = read(run_dir / "val_metrics.json")
        assert summary["steps"] == 5000 and summary["batch_size"] == 16
        assert summary["parameters"] <= 5_000_000
        records.append({"id": name, "label": label, "module": module, "config": config_path,
                        "checkpoint": checkpoint, "model_config": config["model"],
                        "train_config": config["train"], "validation": metrics})
        write(artifacts / "results.json", records)
        print(f"Completed {label}: validation PPL {metrics['perplexity']:.4f}", flush=True)

    # Select exclusively by validation PPL, then evaluate test only for that model.
    best = min(records, key=lambda row: row["validation"]["perplexity"])
    run("evaluate.py", ["--checkpoint", best["checkpoint"], "--split", "test"],
        artifacts / "best_test_output.txt")
    best["test"] = read((ROOT / best["checkpoint"]).parent / "test_metrics.json")
    run("sample.py", ["--checkpoint", best["checkpoint"], "--prompt", "Once upon a time"],
        artifacts / "best_generated.txt")
    write(artifacts / "best.json", best)
    print(f"Selected {best['label']}: validation PPL {best['validation']['perplexity']:.4f}; "
          f"test PPL {best['test']['perplexity']:.4f}", flush=True)


if __name__ == "__main__":
    main()
