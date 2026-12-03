"""Run Experiment 3 (RQ3, output head) sequentially through ``scripts/run_decoder.py``. Resumable.

Setting (design.md SSL-21, SSL-24, SSL-33): fine-tune, hybrid input, lejepa_guided encoder, whole-stream predictions
and fold models saved (``configs/decoder/proposed.yaml``).

Stage ``heads``: direct, residual, global_warp, proposed x seeds 1-3 (12 runs, name ``exp3``). The Experiment 1
proposed-head runs are not reused: they predate ``save_full_stream`` (flexibility metrics need it).
Stage ``ablation``: proposed head with one change each, seed 1 only by default (SSL-33; ``--seeds 2 3`` adds seeds
later if time allows):
  - ``exp3-abl-nophase``: no phase uncertainty (``model.phase_prior=false``, deterministic phase);
  - ``exp3-abl-noaux``: no auxiliary phase head (loss weight ``aux=0``);
  - ``exp3-abl-single``: one template from all weight conditions (``templates.pooled=true``).

A run is skipped when a finished (non-smoke) run directory with metrics.json exists for its folder and seed, so an
interrupted stage restarts with the same command.

Usage (from repo root):
    .venv\\Scripts\\python scripts\\run_experiment3.py --stage heads --dry-run
    .venv\\Scripts\\python scripts\\run_experiment3.py --stage heads
    .venv\\Scripts\\python scripts\\run_experiment3.py --stage ablation
    .venv\\Scripts\\python scripts\\run_experiment3.py --stage ablation --seeds 2 3
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

CHECKPOINT = Path("output/proposed-model/pretrain/lejepa_guided/20261115-123041/checkpoints/encoder_final.pt")
CONFIG = Path("configs/decoder/proposed.yaml")
OUTPUT = Path("output/proposed-model/decoder")
HEADS = ("direct", "residual", "global_warp", "proposed")
ABLATIONS = {  # name -> extra run_decoder arguments
    "exp3-abl-nophase": ["--set", "model.phase_prior=false"],
    "exp3-abl-noaux": ["--loss", "aux=0"],
    "exp3-abl-single": ["--set", "templates.pooled=true"],
}


def grid(stage: str) -> list[dict]:
    if stage == "heads":
        return [{"name": "exp3", "head": h, "extra": []} for h in HEADS]
    if stage == "ablation":
        return [{"name": n, "head": "proposed", "extra": e} for n, e in ABLATIONS.items()]
    raise SystemExit("stage must be heads or ablation")


def folder(c: dict) -> str:
    return f"{c['name']}__{c['head']}_hybrid_finetune_lejepa_guided"


def done(c: dict, seed: int) -> bool:
    return any(not p.parent.name.endswith("_smoke") for p in (OUTPUT / folder(c)).glob(f"*_seed{seed}/metrics.json"))


def command(c: dict, seed: int, smoke: bool = False) -> list[str]:
    cmd = [sys.executable, "scripts/run_decoder.py", "--config", str(CONFIG), "--name", c["name"], "--head", c["head"],
           "--setting", "finetune", "--branches", "hybrid", "--seed", str(seed), "--folds", "loso",
           "--encoder-source", "checkpoint", "--checkpoint", CHECKPOINT.as_posix(), *c["extra"]]
    return cmd + (["--smoke"] if smoke else [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True, choices=["heads", "ablation"])
    parser.add_argument("--seeds", type=int, nargs="+", help="default: 1 2 3 (heads), 1 (ablation)")
    parser.add_argument("--dry-run", action="store_true", help="list the runs and their status, run nothing")
    parser.add_argument("--smoke", action="store_true", help="one smoke run per configuration (seed 1), nothing skipped")
    args = parser.parse_args()
    if not CHECKPOINT.exists():
        raise SystemExit(f"missing checkpoint: {CHECKPOINT}")
    seeds = args.seeds or ([1, 2, 3] if args.stage == "heads" else [1])
    todo = [(c, s) for c in grid(args.stage) for s in ([1] if args.smoke else seeds)]
    pending = todo if args.smoke else [(c, s) for c, s in todo if not done(c, s)]
    print(f"stage {args.stage}: {len(todo)} runs, {len(todo) - len(pending)} finished, {len(pending)} to run")
    for c, s in todo:
        print(f"  [{'todo' if (c, s) in pending else 'done'}] {folder(c)} seed {s}")
    if args.dry_run:
        return
    for i, (c, s) in enumerate(pending, 1):
        cmd = command(c, s, args.smoke)
        print(f"\n=== {i}/{len(pending)}: {folder(c)} seed {s} ===", flush=True)
        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise SystemExit(f"run failed ({result.returncode}): {' '.join(cmd)}")
    print("stage complete")


if __name__ == "__main__":
    main()
