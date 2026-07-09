"""Evaluate the Phase 1 local_repl salvage fix against real RLM run logs.

Scans per-iteration RLM interaction logs (oolong_benchmark/results/synth/<run>/logs/*.jsonl)
for mid-block crashes where the salvage fix
(rlm/rlm/environments/local_repl.py::execute_code) fired, and classifies the
*next* iteration's code as having reused the salvaged state, recomputed from
scratch anyway, or not applicable (no sub-calls involved). Cross-references
each affected run against full_output.jsonl for cost/latency/score context.

Read-only: parses existing local log files, makes no API calls.

Usage:
    python analyze_repl_salvage.py [results_dir]
    # default results_dir: oolong_benchmark/results/synth/nb3-rlm-pruned-fork
"""

import json
import sys
from pathlib import Path

SALVAGE_MARKER = "(variables assigned before the error were preserved)"
SUBCALL_FNS = ("llm_query_batched", "llm_query", "rlm_query_batched", "rlm_query")
RETRY_HINTS = ("missing", "retry", "remaining", "still_missing", "leftover")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_full_output(results_dir: Path) -> dict[str, dict]:
    """Map full_answer text -> task row, for matching a log's final_answer back to its task."""
    path = results_dir / "full_output.jsonl"
    by_answer = {}
    if path.exists():
        for row in load_jsonl(path):
            by_answer[row.get("full_answer")] = row
    return by_answer


def classify_next_turn(code: str) -> str:
    """Heuristic classification of whether `code` (the turn after a crash) reuses
    salvaged state or recomputes from scratch."""
    calls_subcall_fn = any(fn + "(" in code for fn in SUBCALL_FNS)
    if not calls_subcall_fn:
        return "reused_no_new_subcalls"

    has_retry_hint = any(hint in code.lower() for hint in RETRY_HINTS)
    if has_retry_hint:
        return "reused_partial_retry"

    return "recomputed_anyway"


def find_salvage_events(records: list[dict]) -> list[dict]:
    """Find each crash+salvage event and the turn immediately following it."""
    by_iter = {r["iteration"]: r for r in records if r.get("type") == "iteration"}
    events = []
    for iteration_num in sorted(by_iter):
        record = by_iter[iteration_num]
        prompt = record.get("prompt") or []
        if len(prompt) < 2:
            continue
        repl_output_msg = prompt[-2]
        content = repl_output_msg.get("content", "") if isinstance(repl_output_msg, dict) else ""
        if SALVAGE_MARKER not in content:
            continue

        crashed_iteration = iteration_num - 1
        lines = content.splitlines()
        marker_idx = next(i for i, l in enumerate(lines) if SALVAGE_MARKER in l)
        error_line = next((lines[i] for i in range(marker_idx - 1, -1, -1) if lines[i].strip()), "")
        next_code = "\n".join(b.get("code", "") for b in record.get("code_blocks") or [])
        events.append(
            {
                "crashed_iteration": crashed_iteration,
                "recovery_iteration": iteration_num,
                "error": error_line.strip(),
                "classification": classify_next_turn(next_code),
            }
        )
    return events


def main(results_dir: str) -> None:
    results_path = Path(results_dir)
    logs_dir = results_path / "logs"
    full_output_by_answer = load_full_output(results_path)

    all_events = []
    for log_path in sorted(logs_dir.glob("*.jsonl")):
        records = load_jsonl(log_path)
        final_answer = next(
            (r.get("final_answer") for r in reversed(records) if r.get("final_answer")), None
        )
        task_row = full_output_by_answer.get(final_answer, {})

        events = find_salvage_events(records)
        if not events:
            continue

        print(f"\n=== {log_path.name} ===")
        print(f"  task_key: {task_row.get('task_key', '<unmatched>')}  score: {task_row.get('score')}")
        print(
            f"  sub_call_count: {task_row.get('sub_call_count')}  "
            f"duplicate_subcalls: {task_row.get('duplicate_subcalls')}  "
            f"total_cost_usd: {task_row.get('total_cost_usd')}  "
            f"latency_seconds: {task_row.get('latency_seconds')}"
        )
        for e in events:
            print(
                f"  iter {e['crashed_iteration']} crashed ({e['error']!r}) "
                f"-> iter {e['recovery_iteration']} classified as: {e['classification']}"
            )
        all_events.extend(events)

    if not all_events:
        print(f"No salvage events found under {logs_dir}")
        return

    print("\n=== Summary ===")
    print(f"Total salvage events: {len(all_events)}")
    counts: dict[str, int] = {}
    for e in all_events:
        counts[e["classification"]] = counts.get(e["classification"], 0) + 1
    for label, count in sorted(counts.items()):
        print(f"  {label}: {count}")
    print(
        "\nNote: duplicate_subcalls only counts exact (model, prompt) string repeats within one "
        "task's run - a 'recomputed_anyway' turn that rebuilds chunks with different boundaries "
        "sends different prompt text, so it won't show up there even though it re-spends cost. "
        "Use sub_call_count/total_cost_usd above alongside the classification, not "
        "duplicate_subcalls alone, to judge whether recompute was wasteful."
    )


if __name__ == "__main__":
    default_dir = Path(__file__).resolve().parents[3] / "results" / "synth" / "nb3-rlm-pruned-fork"
    main(sys.argv[1] if len(sys.argv) > 1 else str(default_dir))
