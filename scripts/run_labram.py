"""Run the external-encoder (LaBraM-Base) rows of Experiment 1 sequentially through ``scripts/run_decoder.py``. Resumable.

Grid (SSL-26, SSL-33): hybrid input, proposed head, ``configs/decoder/external_labram.yaml``;
- frozen, pretrained weights, decoder seeds 1-3;
- frozen, random weights (random-weight control), decoder seeds 1-3;
- fine-tune, pretrained weights, decoder seed 1 (fine-tune random weights not run, SSL-33).
Frozen runs first (fast), fine-tune last. A run counts as finished when its run directory has metrics.json.

Usage (from repo root):
    .venv\\Scripts\\python scripts\\run_labram.py --dry-run
    .venv\\Scripts\\python scripts\\run_labram.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

CONFIG = Path("configs/decoder/external_labram.yaml")
OUTPUT = Path("output/proposed-model/decoder")
NAME = "external_labram"
# (setting, weights, seeds)
GRID = (("frozen", "pretrained", (1, 2, 3)), ("frozen", "random", (1, 2, 3)), ("finetune", "pretrained", (1,)))


def folder(setting: str, weights: str) -> str:
    return f"{NAME}__proposed_hybrid_{setting}_external-labram{'-random0' if weights == 'random' else ''}"


def done(setting: str, weights: str, seed: int) -> bool:
    return any((OUTPUT / folder(setting, weights)).glob(f"*_seed{seed}/metrics.json"))


def command(setting: str, weights: str, seed: int, smoke: bool = False) -> list[str]:
    cmd = [sys.executable, "scripts/run_decoder.py", "--config", str(CONFIG), "--head", "proposed",
           "--branches", "hybrid", "--setting", setting, "--external-weights", weights, "--seed", str(seed)]
    return cmd + (["--smoke"] if smoke else [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list the runs and their status, run nothing")
    parser.add_argument("--smoke", action="store_true", help="smoke run of each configuration, seed 1")
    args = parser.parse_args()
    if args.smoke:
        todo = [(st, w, 1) for st, w, _ in GRID]
        pending = todo
    else:
        todo = [(st, w, s) for st, w, seeds in GRID for s in seeds]
        pending = [x for x in todo if not done(*x)]
    print(f"{len(todo)} runs, {len(todo) - len(pending)} finished, {len(pending)} to run")
    for x in todo:
        print(f"  [{'todo' if x in pending else 'done'}] {folder(x[0], x[1])} seed{x[2]}")
    if args.dry_run:
        return
    for i, (st, w, s) in enumerate(pending, 1):
        cmd = command(st, w, s, args.smoke)
        print(f"\n=== {i}/{len(pending)}: {folder(st, w)} seed{s} ===", flush=True)
        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise SystemExit(f"run failed ({result.returncode}): {' '.join(cmd)}")
    print("LaBraM runs complete")


if __name__ == "__main__":
    main()
