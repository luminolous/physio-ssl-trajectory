r"""Run a prior-work module (contributor code contract) over the LOSO folds (``eegtraj.prior.runner``).

Writes to a new output/proposed-model/prior/<paper>/<run-id>/ (smoke: output/smoke/prior/<paper>/<run-id>/):
config.yaml (resolved), env info, log, metrics.json (per subject: the module's own score and the repository scores,
template_cue under the same protocol, selections, aggregate) and predictions/<group>__<model>__<subject>.npz.

Usage (from repo root):
    .venv\Scripts\python scripts\run_prior.py --paper example --smoke
    .venv\Scripts\python scripts\run_prior.py --paper jain_kumar_2023 [--folds loso_all] [--seed 1]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from eegtraj.prior.registry import REGISTRY
from eegtraj.prior.runner import run
from eegtraj.utils.run import setup_run

OUTPUT = Path("output/proposed-model/prior")
SMOKE_OUTPUT = Path("output/smoke/prior")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper", required=True, choices=sorted(REGISTRY))
    parser.add_argument("--config", type=Path, help="default: configs/prior/<paper>.yaml")
    parser.add_argument("--smoke", action="store_true", help="real data, 2 folds, reduced subjects / lifts / epochs")
    parser.add_argument("--folds", choices=["loso_main", "loso_all"])
    parser.add_argument("--subjects", nargs="+", help="only folds whose test subject is listed")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tag")
    args = parser.parse_args()

    path = args.config or Path("configs/prior") / f"{args.paper}.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg["paper"] != args.paper:
        raise SystemExit(f"{path} is for {cfg['paper']!r}, not {args.paper!r}")
    cfg["smoke"] = args.smoke
    for key in ("folds", "subjects", "seed"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    root = SMOKE_OUTPUT if args.smoke else OUTPUT
    run_dir = setup_run(root / args.paper, cfg, tag=args.tag)
    print(f"Run directory: {run_dir}")
    run(cfg, run_dir)
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
