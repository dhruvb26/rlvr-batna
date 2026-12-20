import argparse
import sys

from dotenv import load_dotenv

load_dotenv(override=True)


def cli():
    parser = argparse.ArgumentParser(
        description="BATNA-aware RL for negotiation",
        usage="python main.py {train,eval,stats,analysis} [options]",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Train
    train_parser = subparsers.add_parser("train", help="Run GRPO training")
    train_parser.add_argument(
        "--config", type=str, default="configs/train.yaml", help="YAML config file"
    )

    train_parser.add_argument(
        "--seed", type=int, default=None, help="Override the training run seed"
    )
    train_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate training config and data without API calls",
    )
    train_parser.add_argument(
        "--run-steps",
        type=int,
        default=None,
        help="Run at most N additional steps this launch, then checkpoint and exit; retain the full YAML budget",
    )
    train_parser.add_argument(
        "--resume-run",
        type=str,
        default=None,
        help="Resume the named local run with its optimizer state (directory name only)",
    )

    # Eval
    eval_parser = subparsers.add_parser("eval", help="Run negotiation evaluation")
    eval_parser.add_argument(
        "--config",
        type=str,
        default="configs/eval.yaml",
        help="YAML or TOML config file",
    )
    eval_parser.add_argument(
        "--score-only",
        type=str,
        default=None,
        metavar="LOG_DIR",
        help="Re-score existing logs in LOG_DIR instead of running episodes",
    )
    eval_parser.add_argument(
        "--retry",
        type=str,
        default=None,
        metavar="LOG_DIR",
        help="Retry failed episodes in LOG_DIR and merge results back",
    )

    stats_parser = subparsers.add_parser(
        "stats", help="Paired statistical tests from saved evaluation logs (offline)"
    )
    stats_parser.add_argument(
        "--config",
        default="configs/stats.yaml",
        help="Model patterns, source folders, seeds and comparisons",
    )
    stats_parser.add_argument(
        "--log-dir",
        default="logs/eval",
        help="Root containing the saved evaluation logs",
    )
    stats_parser.add_argument(
        "--output-dir",
        default="logs/stats",
        help="Directory for reusable JSON results (tables print to the terminal)",
    )
    stats_parser.add_argument(
        "--family",
        action="append",
        metavar="NAME",
        help="Run only this family from the config (repeatable; default: all)",
    )
    stats_parser.add_argument("--permutations", type=int, default=20000)
    stats_parser.add_argument("--bootstrap-reps", type=int, default=4000)

    analysis_parser = subparsers.add_parser(
        "analysis",
        help="Replay saved conversations for behavior and JI diagnostics (offline)",
    )
    analysis_parser.add_argument("--config", default="configs/stats.yaml")
    analysis_parser.add_argument("--log-dir", default="logs/eval")
    analysis_parser.add_argument("--output-dir", default="logs/analysis")
    analysis_parser.add_argument(
        "--kind",
        choices=("all", "behavior", "ji"),
        default="all",
        help="Behavior counts, JI failures/conflict, or both",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "train":
        from src.train import main
        from src.wandb_tracking import reuse_wandb_run

        with reuse_wandb_run():
            main(
                args.config,
                seed=args.seed,
                dry_run=args.dry_run,
                run_steps=args.run_steps,
                resume_run=args.resume_run,
            )

    elif args.command == "eval":
        from src.eval.harness import main

        main(args.config, args.score_only, args.retry)

    elif args.command == "stats":
        from src.stats import run_statistics

        try:
            run_statistics(
                log_dir=args.log_dir,
                config_path=args.config,
                output_dir=args.output_dir,
                permutations=args.permutations,
                bootstrap_reps=args.bootstrap_reps,
                families=args.family,
            )
        except (ValueError, OSError) as exc:
            stats_parser.error(str(exc))

    elif args.command == "analysis":
        from src.analysis import run_analysis

        try:
            run_analysis(
                log_dir=args.log_dir,
                config_path=args.config,
                output_dir=args.output_dir,
                kind=args.kind,
            )
        except (ValueError, OSError) as exc:
            analysis_parser.error(str(exc))


if __name__ == "__main__":
    cli()
