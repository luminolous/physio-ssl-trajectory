"""Run Experiment 4 (RQ4, label efficiency) sequentially through ``scripts/run_decoder.py``. Resumable.

Grid (design.md "Experiment 4", SSL-33): encoders scratch (random init, fine-tune) and lejepa_guided; hybrid input;
fine-tune; proposed head; label fractions 5 / 10 / 25 / 50 % of each training subject's lifts (nested, stratified by
weight condition, same subsets for every encoder and seed; ``eegtraj.data.label_fraction``); decoder seeds 1-3. The 100 %
point reuses the Experiment 1 runs ``exp1__proposed_hybrid_finetune_{lejepa_guided,random0}`` (same config apart from
whole-stream saving). 24 runs, ordered by fraction so the small, fast runs finish first.

Every label-derived part of a fold (templates, template_cue, phase prior, tau0 / s0, training lifts) uses the subset;
validation and test subjects keep all lifts (user decision 2026-12-04).

Usage (from repo root):
    .venv\\Scripts\\python scripts\\run_experiment4.py --dry-run
    .venv\\Scripts\\python scripts\\run_experiment4.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

CHECKPOINT = Path("output/proposed-model/pretrain/lejepa_guided/20261115-123041/checkpoints/encoder_final.pt")
CONFIG = Path("configs/decoder/proposed.yaml")
OUTPUT = Path("output/proposed-model/decoder")
NAME = "exp4"
FRACTIONS = (0.05, 0.10, 0.25, 0.50)
ENCODERS = ("lejepa_guided", "random")


def folder(enc: str) -> str:
    return f"{NAME}__proposed_hybrid_finetune_{'random0' if enc == 'random' else enc}"


def tag(seed: int, frac: float) -> str:
    return f"seed{seed}_frac{round(100 * frac):03d}"


def done(enc: str, seed: int, frac: float) -> bool:
    return any((OUTPUT / folder(enc)).glob(f"*_{tag(seed, frac)}/metrics.json"))


def command(enc: str, seed: int, frac: float, smoke: bool = False) -> list[str]:
    cmd = [sys.executable, "scripts/run_decoder.py", "--config", str(CONFIG), "--name", NAME, "--head", "proposed",
           "--setting", "finetune", "--branches", "hybrid", "--seed", str(seed), "--folds", "loso",
           "--label-fraction", str(frac)]
    if enc == "random":
        cmd += ["--encoder-source", "random"]
    else:
        cmd += ["--encoder-source", "checkpoint", "--checkpoint", CHECKPOINT.as_posix()]
    return cmd + (["--smoke"] if smoke else [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--dry-run", action="store_true", help="list the runs and their status, run nothing")
    parser.add_argument("--smoke", action="store_true", help="smoke run per encoder at the smallest fraction only")
    args = parser.parse_args()
    if not CHECKPOINT.exists():
        raise SystemExit(f"missing checkpoint: {CHECKPOINT}")
    if args.smoke:
        todo = [(e, 1, FRACTIONS[0]) for e in ENCODERS]
        pending = todo
    else:
        todo = [(e, s, f) for f in FRACTIONS for s in args.seeds for e in ENCODERS]
        pending = [x for x in todo if not done(*x)]
    print(f"{len(todo)} runs, {len(todo) - len(pending)} finished, {len(pending)} to run")
    for x in todo:
        print(f"  [{'todo' if x in pending else 'done'}] {folder(x[0])} {tag(x[1], x[2])}")
    if args.dry_run:
        return
    for i, (e, s, f) in enumerate(pending, 1):
        cmd = command(e, s, f, args.smoke)
        print(f"\n=== {i}/{len(pending)}: {folder(e)} {tag(s, f)} ===", flush=True)
        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise SystemExit(f"run failed ({result.returncode}): {' '.join(cmd)}")
    print("Experiment 4 complete")


if __name__ == "__main__":
    main()
