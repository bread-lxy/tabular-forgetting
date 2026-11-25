from __future__ import annotations

import argparse
from pathlib import Path

from .common import ROOT, load_config, write_json


def main():
    parser = argparse.ArgumentParser(description="nanoTabPFN pretraining preparation and execution")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pretrain.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-env")
    check.add_argument("--cuda", action="store_true")
    check.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare-eval")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--workers", type=int, help="CPU resource override; does not change table seeds or distribution")
    real = commands.add_parser("prepare-real")
    real.add_argument("--output", type=Path, required=True)
    real.add_argument("--cache", type=Path, required=True)
    real.add_argument("--task-ids", type=int, nargs="+")
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--output", type=Path, required=True)
    preflight.add_argument("--cuda", action="store_true")
    for name in ("train", "resume"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--eval-data", type=Path, required=True)
        command.add_argument("--acceptance", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--run-dir", type=Path, required=True)
    evaluate.add_argument("--eval-data", type=Path, required=True)
    evaluate.add_argument("--real-data", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "check-env":
        from .preflight import check_environment
        write_json(args.output, check_environment(cfg, args.cuda))
    elif args.command == "prepare-eval":
        from .data import prepare_tables
        if args.workers is not None:
            cfg["generation"]["workers"] = args.workers
        for stream in ("validation", "test"):
            prepare_tables(cfg, args.output / stream, stream, cfg["evaluation"][f"{stream}_tables"])
    elif args.command == "prepare-real":
        from .real_data import prepare_real
        print(prepare_real(cfg, args.output, args.cache, args.task_ids))
    elif args.command == "preflight":
        from .preflight import run_preflight
        run_preflight(cfg, args.output, args.cuda)
    elif args.command in ("train", "resume"):
        from .preflight import require_acceptance
        from .training import run_training
        require_acceptance(cfg, args.acceptance)
        run_training(cfg, args.run_dir, args.eval_data, resume=args.command == "resume")
    elif args.command == "evaluate":
        from .evaluation import evaluate_final
        evaluate_final(cfg, args.run_dir, args.eval_data, args.real_data, args.output, args.device)


if __name__ == "__main__":
    main()
