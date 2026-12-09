"""Local aggregate statistics. Hidden in the UI until the user asks for them.

The file stores scores and failure codes. It does not store the form, the
extracted values, the file name, or Azure credentials.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

_LOCK = threading.Lock()

ASSIGNMENT_ROOT = Path(__file__).resolve().parents[1]
STATS_PATH = ASSIGNMENT_ROOT / "local_stats" / "runs.json"
SHARE_EMAIL = "userStatisticsKPMG@gmail.com"
FUTURE_UPLOAD_NOTE = "Later versions will include a button to upload the data directly."

def record_run(summary: dict, path: Path = STATS_PATH) -> dict:
    clean = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_type": summary.get("file_type", ""),
        "detected_language": summary.get("detected_language", ""),
        "output_language": summary.get("output_language", ""),
        "completeness": round(float(summary.get("completeness", 0.0)), 4),
        "accuracy": round(float(summary.get("accuracy", 0.0)), 4),
        "ocr_calls": int(summary.get("ocr_calls", 0)),
        "failures": [
            {key: str(item.get(key, "")) for key in ("field", "source", "reason")}
            for item in summary.get("failures", [])
            if isinstance(item, dict)
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        runs = load_runs(path)
        runs.append(clean)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    return clean


def load_runs(path: Path = STATS_PATH) -> list[dict]:
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    runs = payload.get("runs", [])
    return runs if isinstance(runs, list) else []


def clear_runs(path: Path = STATS_PATH) -> None:
    if path.is_file():
        path.unlink()


def aggregate(runs: list[dict]) -> dict:
    if not runs:
        return {
            "runs": 0,
            "mean_completeness": 0.0,
            "mean_accuracy": 0.0,
            "failure_counts": {},
        }
    counts: dict[str, int] = {}
    for run in runs:
        for failure in run.get("failures", []):
            key = f"{failure.get('source', '')}:{failure.get('reason', '')}"
            counts[key] = counts.get(key, 0) + 1
    return {
        "runs": len(runs),
        "mean_completeness": sum(run.get("completeness", 0.0) for run in runs) / len(runs),
        "mean_accuracy": sum(run.get("accuracy", 0.0) for run in runs) / len(runs),
        "failure_counts": counts,
    }


def share_body(runs: list[dict]) -> str:
    summary = aggregate(runs)
    lines = [
        "Phase 1 local statistics",
        f"Runs: {summary['runs']}",
        f"Mean estimated completeness: {summary['mean_completeness']:.1%}",
        f"Mean estimated accuracy: {summary['mean_accuracy']:.1%}",
        "Failures:",
    ]
    if summary["failure_counts"]:
        for key, count in sorted(summary["failure_counts"].items()):
            lines.append(f"- {key}: {count}")
    else:
        lines.append("- none")
    lines.append("Aggregates only. Document contents are not included.")
    lines.append(FUTURE_UPLOAD_NOTE)
    return "\n".join(lines)


def mailto_link(runs: list[dict]) -> str:
    body = quote(share_body(runs))
    subject = quote("Phase 1 extraction statistics")
    return f"mailto:{SHARE_EMAIL}?subject={subject}&body={body}"
