"""Decision-provenance evaluation (paper Table: PC / DF / TS).

Loads the Q-network trained in run_main.py (seed 2025), runs repeated
provenance-recorded evaluations on the same task, and computes:
- Path Completeness (PC)
- Decision Fidelity (DF)
- Trace Stability (TS)
Also saves a representative provenance trace to output/traces/.
"""



from __future__ import annotations

import argparse
import copy
import json
import os
from typing import Any

import numpy as np

from common import (
    ensure_output_dirs,
    load_benchmark,
    load_model_params,
    make_env,
    write_table,
)
from calix.calix import CALIX
from calix.config import load_config
from calix.provenance import (
    ProvenanceRecorder,
    decision_fidelity,
    path_completeness,
)


def trace_fields(record: dict) -> frozenset:
    """
    Return the set of recorded fields in one decision-step record.

    The paper evaluates structural field consistency, not the
    semantic equivalence of field values.
    """
    if not isinstance(record, dict):
        raise TypeError(
            "Each provenance decision-step record must be a dictionary."
        )

    return frozenset(record.keys())


def is_trace_consistent(
    reference_trace: list[dict],
    repeated_trace: list[dict],
) -> bool:
    """
    Check whether a repeated provenance trace preserves the
    field schema of its corresponding reference trace.

    A trace is consistent only if:
    - neither trace is empty;
    - the numbers of decision steps are identical;
    - the field sets at all corresponding decision steps match.

    Field values are intentionally not compared.
    """

    if not reference_trace or not repeated_trace:
        return False

    if len(reference_trace) != len(repeated_trace):
        return False

    for reference_record, repeated_record in zip(
        reference_trace, repeated_trace
    ):
        if trace_fields(reference_record) != trace_fields(repeated_record):
            return False

    return True


def calculate_trace_stability(
    traces_by_task: dict[int, list[list[dict]]],
) -> tuple[float, dict]:
    """
    Calculate Trace Stability according to the paper.

    For each task:
        - The first execution is the reference trace.
        - Every subsequent execution is a repeated trace.
        - Each repeated trace is classified as consistent/inconsistent.

    Overall TS:
        N_consistent_traces / N_repeated_traces * 100%

    This is a pooled trace-level ratio, not a macro-average of
    decision-record-level similarity scores.
    """

    n_consistent_traces = 0
    n_repeated_traces = 0

    task_details = {}

    for task_index, traces in sorted(traces_by_task.items()):

        if len(traces) < 2:
            raise ValueError(
                f"Task {task_index} has fewer than two executions. "
                "At least one reference and one repeated trace are required."
            )

        reference_trace = traces[0]

        if not reference_trace:
            raise ValueError(
                f"Task {task_index} has an empty reference trace. "
                "Cannot evaluate trace consistency."
            )

        # Validate the reference trace.
        for record in reference_trace:
            trace_fields(record)

        task_consistent = 0
        task_repeated = 0

        # Compare each subsequent execution against the same
        # task's first execution.
        for repeated_trace in traces[1:]:

            task_repeated += 1
            n_repeated_traces += 1

            if is_trace_consistent(
                reference_trace,
                repeated_trace,
            ):
                task_consistent += 1
                n_consistent_traces += 1

        task_details[str(task_index)] = {
            "reference_decision_steps": len(reference_trace),
            "repeated_traces": task_repeated,
            "consistent_traces": task_consistent,
            "trace_stability": round(
                100.0 * task_consistent / task_repeated, 4
            ),
        }

    if n_repeated_traces == 0:
        raise ValueError(
            "No repeated traces were available for TS evaluation."
        )

    ts = (
        100.0
        * n_consistent_traces
        / n_repeated_traces
    )

    details = {
        "definition": (
            "N_consistent_traces / N_repeated_traces * 100. "
            "Each repeated trace is compared with the first execution "
            "of the same task. The trace is consistent when it has the "
            "same number of decision steps and identical field sets "
            "at every corresponding decision step."
        ),
        "n_consistent_traces": n_consistent_traces,
        "n_repeated_traces": n_repeated_traces,
        "trace_stability": round(ts, 4),
        "per_task": task_details,
    }

    return ts, details


def json_default(value: Any):
    """Convert NumPy objects into JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(
        f"Object of type {type(value).__name__} "
        "is not JSON serializable."
    )


def get_task_id(task: Any, index: int) -> str:
    """Get the task identifier when available."""

    if isinstance(task, dict):
        for key in ("task_id", "instance_id", "id"):
            if task.get(key) is not None:
                return str(task[key])

    return str(index)


def save_jsonl(path: str, rows: list[dict]) -> None:
    """Save one task execution per JSONL line."""

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    default=json_default,
                )
                + "\n"
            )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Evaluate decision-provenance metrics."
    )

    parser.add_argument("--config", default=None)

    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of complete executions per task.",
    )

    parser.add_argument(
        "--tasks",
        type=int,
        default=5,
        help="Number of tasks selected from AgentBench.",
    )

    args = parser.parse_args()

    if args.repeats < 2:
        raise ValueError("--repeats must be at least 2.")

    if args.tasks < 1:
        raise ValueError("--tasks must be at least 1.")

    cfg = load_config(args.config)
    dirs = ensure_output_dirs(cfg)

    # Load the Q-network trained in run_main.py with seed 2025.
    model_path = os.path.join(
        dirs["models"],
        "qnet_seed2025.npz",
    )

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Trained Q-network not found: {model_path}. "
            "Please run run_main.py first."
        )

    _, test = load_benchmark("agentbench")

    if args.tasks > len(test):
        raise ValueError(
            f"Requested {args.tasks} tasks, "
            f"but only {len(test)} tasks are available."
        )

    selected_tasks = test[:args.tasks]

    # Each task stores one provenance trace per complete execution.
    traces_by_task: dict[int, list[list[dict]]] = {
        task_index: []
        for task_index in range(args.tasks)
    }

    all_records: list[dict] = []
    execution_records: list[dict] = []

    representative_trace_saved = False

    for repeat_index in range(args.repeats):

        repeat_number = repeat_index + 1

        print(
            f"[run_provenance] "
            f"repeat {repeat_number}/{args.repeats}",
            flush=True,
        )

        # Create a fresh CALIX instance and load the same trained
        # Q-network for every repeated execution.
        model = CALIX(cfg, seed=2025)
        load_model_params(model, model_path)

        # Use the same task subset, with a distinct environment seed
        # for each repeated execution.
        env_seed = 3025 + repeat_index

        env = make_env(
            test,
            "agentbench",
            cfg,
            env_seed,
        )

        for task_index, task in enumerate(selected_tasks):

            task_id = get_task_id(task, task_index)

            recorder = ProvenanceRecorder()

            model.run_episode(
                env,
                task_index=task_index,
                training=False,
                recorder=recorder,
            )

            # Deep copy the trace to avoid later mutation.
            current_trace = copy.deepcopy(recorder.records)

            if not current_trace:
                print(
                    f"[WARNING] Empty trace: "
                    f"repeat={repeat_number}, task={task_id}",
                    flush=True,
                )

            # Store the trace under its corresponding task.
            traces_by_task[task_index].append(current_trace)

            # Retain all decision-step records for PC and DF.
            all_records.extend(current_trace)

            # Save one representative trace.
            if not representative_trace_saved and current_trace:

                example_path = os.path.join(
                    dirs["traces"],
                    "provenance_trace_example.json",
                )

                recorder.save(example_path)
                representative_trace_saved = True

            # Save the complete execution record.
            execution_records.append(
                {
                    "repeat": repeat_number,
                    "task_index": task_index,
                    "task_id": task_id,
                    "model_seed": 2025,
                    "environment_seed": env_seed,
                    "num_decision_steps": len(current_trace),
                    "records": current_trace,
                }
            )

    if not all_records:
        raise RuntimeError(
            "No provenance records were collected. "
            "Cannot calculate PC, DF or TS."
        )

    # -----------------------------------------------------
    # PC: Path Completeness
    # -----------------------------------------------------
    pc = float(path_completeness(all_records))

    # -----------------------------------------------------
    # DF: Decision Fidelity
    # -----------------------------------------------------
    df = float(decision_fidelity(all_records))

    # -----------------------------------------------------
    # TS: Trace Stability, following the paper definition
    # -----------------------------------------------------
    ts, ts_details = calculate_trace_stability(traces_by_task)

    # -----------------------------------------------------
    # Save all task-level repeated execution records
    # -----------------------------------------------------
    records_path = os.path.join(
        dirs["traces"],
        "provenance_runs.jsonl",
    )

    save_jsonl(records_path, execution_records)

    # -----------------------------------------------------
    # Save metrics and exact TS numerator/denominator
    # -----------------------------------------------------
    summary = {
        "benchmark": "AgentBench",
        "model_seed": 2025,
        "model_checkpoint": model_path,
        "unique_tasks": args.tasks,
        "repeats_per_task": args.repeats,
        "total_task_executions": args.tasks * args.repeats,
        "total_decision_records": len(all_records),
        "metrics": {
            "path_completeness": round(pc, 4),
            "decision_fidelity": round(df, 4),
            "trace_stability": round(ts, 4),
        },
        "trace_stability_details": ts_details,
    }

    summary_path = os.path.join(
        dirs["traces"],
        "provenance_metrics.json",
    )

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )

    # -----------------------------------------------------
    # Write Table 9 metrics
    # -----------------------------------------------------
    rows = [
        {
            "Metric": "Path Completeness (PC)",
            "Value (%)": f"{pc:.1f}",
        },
        {
            "Metric": "Decision Fidelity (DF)",
            "Value (%)": f"{df:.1f}",
        },
        {
            "Metric": "Trace Stability (TS)",
            "Value (%)": f"{ts:.1f}",
        },
    ]

    write_table(
        rows,
        os.path.join(dirs["tables"], "provenance"),
        ["Metric", "Value (%)"],
    )

    print(
        f"[run_provenance] "
        f"PC={pc:.1f} "
        f"DF={df:.1f} "
        f"TS={ts:.1f}",
        flush=True,
    )

    print(
        f"[run_provenance] "
        f"TS consistent traces: "
        f"{ts_details['n_consistent_traces']}/"
        f"{ts_details['n_repeated_traces']}",
        flush=True,
    )

    print(
        f"[run_provenance] "
        f"Saved execution records: {records_path}",
        flush=True,
    )

    print(
        f"[run_provenance] "
        f"Saved metric details: {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
