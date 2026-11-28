
"""One-command reproduction of every CALIX experiment,
including genuine dynamic-environment evaluation.

Usage:
    # Full reproduction
    python experiments/run_all.py \
        --config configs/default.yaml \
        --dynamic-config configs/dynamic.yaml \
        --dynamic-plugin your_dynamic_plugin

    # Fast pipeline validation
    python experiments/run_all.py \
        --config configs/default.yaml \
        --dynamic-config configs/dynamic.yaml \
        --dynamic-plugin your_dynamic_plugin \
        --fast

The dynamic experiment is executed in both modes.
The dynamic plugin must implement:
    - build_environment(config)
    - run_calix_evaluation(env, config)

The dynamic environment must provide dynamic_signature().
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import os
from pathlib import Path


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.dirname(os.path.abspath(__file__))


def run(script: str, extra: list[str]) -> None:
    """Execute one experiment and stop immediately if it fails."""
    cmd = [
        sys.executable,
        "-u",
        os.path.join(EXP, script)
    ] + extra

    print(
        f"\n[run_all] ===== {' '.join(cmd)} =====",
        flush=True
    )

    subprocess.run(
        cmd,
        cwd=ROOT,
        check=True
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Run all CALIX experiments, including "
            "genuine dynamic-environment evaluation."
        )
    )

    # General experiment configuration
    ap.add_argument(
        "--config",
        default="configs/default.yaml",
        help="General CALIX experiment configuration."
    )

    # Dynamic experiment configuration
    ap.add_argument(
        "--dynamic-config",
        required=True,
        help="Configuration file for the dynamic environment."
    )

    ap.add_argument(
        "--dynamic-plugin",
        required=True,
        help=(
            "Python module implementing build_environment() "
            "and run_calix_evaluation()."
        )
    )

    ap.add_argument(
        "--dynamic-output",
        default="output/dynamic/results",
        help="Output prefix for dynamic task records and summary."
    )

    ap.add_argument(
        "--fast",
        action="store_true",
        help="Use reduced budgets for pipeline validation."
    )

    args = ap.parse_args()

    # Check dynamic configuration before starting the pipeline.
    dynamic_config = Path(args.dynamic_config)

    if not dynamic_config.is_absolute():
        dynamic_config = Path(ROOT) / dynamic_config

    if not dynamic_config.is_file():
        ap.error(
            f"Dynamic configuration file not found: "
            f"{dynamic_config}"
        )

    cfg_args = ["--config", args.config]

    dynamic_args = [
        "--config",
        str(dynamic_config),
        "--plugin",
        args.dynamic_plugin,
        "--output",
        args.dynamic_output,
    ]

    print("\n[run_all] Starting CALIX reproduction.", flush=True)
    print(
        f"[run_all] Dynamic plugin: {args.dynamic_plugin}",
        flush=True
    )

    # --------------------------------------------------
    # 1. Main experiments, ablations and sensitivity
    # --------------------------------------------------
    if args.fast:
        print(
            "\n[run_all] FAST MODE: reduced experimental budgets.",
            flush=True
        )

        run(
            "run_main.py",
            cfg_args + [
                "--episodes", "150",
                "--seeds", "2025", "2026",
                "--eval-tasks", "30"
            ]
        )

        run(
            "run_ablation.py",
            cfg_args + [
                "--episodes", "100",
                "--seeds", "2025", "2026",
                "--eval-tasks", "30"
            ]
        )

        run(
            "run_agent_ablation.py",
            cfg_args + [
                "--episodes", "80",
                "--seeds", "2025",
                "--eval-tasks", "30"
            ]
        )

        run(
            "run_sensitivity.py",
            cfg_args + [
                "--episodes", "60",
                "--seeds", "2025",
                "--eval-tasks", "20"
            ]
        )

        run(
            "run_scalability.py",
            cfg_args + [
                "--episodes", "60",
                "--seeds", "2025",
                "--eval-tasks", "20"
            ]
        )

    else:
        print(
            "\n[run_all] FULL MODE: paper experimental protocol.",
            flush=True
        )

        run("run_main.py", cfg_args)
        run("run_ablation.py", cfg_args)
        run("run_agent_ablation.py", cfg_args)
        run("run_sensitivity.py", cfg_args)
        run("run_scalability.py", cfg_args)

    # --------------------------------------------------
    # 2. Genuine dynamic-environment evaluation
    # --------------------------------------------------
    print(
        "\n[run_all] Starting genuine dynamic-environment "
        "evaluation...",
        flush=True
    )

    run(
        "run_dynamic.py",
        dynamic_args
    )

    # --------------------------------------------------
    # 3. Model-dependent analysis and figures
    # --------------------------------------------------
    run("run_rl_curve.py", cfg_args)
    run("run_provenance.py", cfg_args)
    run("run_failure.py", cfg_args)

    print(
        "\n[run_all] All experiments finished successfully.",
        flush=True
    )
    print(
        "[run_all] Dynamic task-level records and summary: "
        f"{args.dynamic_output}",
        flush=True
    )
    print(
        "[run_all] See output/ for the remaining results.",
        flush=True
    )


if __name__ == "__main__":
    main()
