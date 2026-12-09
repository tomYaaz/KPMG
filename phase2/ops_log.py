"""Two logs. The operational line has no dialogue. The interaction file keeps the question and the answer.

Health reads a small counter file written beside the log. The log rotates by size. Lines stay until the file holds 100 provider errors or 24 hours of lines, whichever limit is reached first. A rotated file older than 24 hours is removed. The counters are not reset.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
import urllib.request
from pathlib import Path

LOG_FIELDS = (
    "requestId",
    "phase",
    "outcome",
    "language",
    "fund",
    "tier",
    "latencyMs",
    "deployment",
    "file",
    "service",
    "errorClass",
    "rejectedField",
    "rejectedReason",
    "loggedAt",
)
INTERACTION_FIELDS = (
    "requestId",
    "question",
    "answer",
    "errorClass",
    "retrievalMode",
    "passageCount",
    "figureRefused",
    "loggedAt",
)
LOG_MAX_BYTES = 1_048_576
LOG_KEEP = 3
LOG_WINDOW_SECONDS = 24 * 60 * 60
ERROR_MESSAGE_KEEP = 100
ALERT_MIN_REQUESTS = 5
ALERT_ERROR_RATIO = 0.25
_COUNT_KEYS = ("requests", "refusals", "fallbacks", "errors", "latencyMsSum")
_KNOWN_ERROR_CLASSES = frozenset(
    {"network", "timeout", "forbidden", "authentication", "quota", "unavailable", "invalid_json", "upstream"}
)


def snapshot(path: Path | None) -> dict:
    """Count operational lines. The same counter file is the total for every worker."""
    full = _totals(path)
    return {key: full[key] for key in ("requests", "refusals", "fallbacks", "errors")}


def activity(path: Path | None) -> dict:
    """Totals plus the provider error classes. No profile and no dialogue."""
    full = _totals(path)
    errors = int(full.get("errors") or 0)
    classes = _aligned_error_classes(full.get("errorClasses"), errors)
    return {
        "requests": int(full.get("requests") or 0),
        "refusals": int(full.get("refusals") or 0),
        "fallbacks": int(full.get("fallbacks") or 0),
        "errors": errors,
        "latencyMsSum": int(full.get("latencyMsSum") or 0),
        "errorClasses": classes,
        "rejectedFields": _nested_counts(full.get("rejectedFields")),
        "alert": alert_label(full),
    }


def _error_bucket(label: str) -> str:
    """A blank or unknown provider failure is Other, so the categories add up to the error total."""
    if label in _KNOWN_ERROR_CLASSES:
        return label
    return "other"


def _aligned_error_classes(raw, errors: int) -> dict:
    classes = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            bucket = _error_bucket(str(key).strip())
            classes[bucket] = classes.get(bucket, 0) + int(value or 0)
    gap = errors - sum(classes.values())
    if gap > 0:
        classes["other"] = classes.get("other", 0) + gap
    return classes


def _nested_counts(raw) -> dict:
    if not isinstance(raw, dict):
        return {}
    cleaned = {}
    for field, reasons in raw.items():
        if not isinstance(reasons, dict):
            continue
        cleaned[str(field)] = {str(reason): int(count or 0) for reason, count in reasons.items()}
    return cleaned


def alert_label(counts: dict) -> str:
    """Empty unless errors are at least a quarter of five or more requests."""
    requests = int(counts.get("requests") or 0)
    errors = int(counts.get("errors") or 0)
    if requests >= ALERT_MIN_REQUESTS and errors / requests >= ALERT_ERROR_RATIO:
        return "high_error_rate"
    return ""


def metrics_text(path: Path | None, *, cells: int = 0) -> str:
    """Prometheus text. It repeats the counter file and contains no profile and no dialogue."""
    counts = _totals(path)
    alert = 1 if alert_label(counts) else 0
    rows = (
        ("phase2_requests_total", "Chat requests recorded in the operational log.", "counter", counts["requests"]),
        ("phase2_refusals_total", "Turns whose outcome was refused.", "counter", counts["refusals"]),
        ("phase2_fallbacks_total", "Turns whose outcome was fallback.", "counter", counts["fallbacks"]),
        ("phase2_errors_total", "Turns whose outcome was error.", "counter", counts["errors"]),
        ("phase2_latency_ms_sum", "Sum of recorded turn latency in milliseconds.", "counter", counts["latencyMsSum"]),
        (
            "phase2_alert_high_error_rate",
            "1 when errors are at least 25 percent of requests and at least 5 requests were recorded.",
            "gauge",
            alert,
        ),
        ("phase2_benefit_cells", "Benefit cells loaded from the HTML files.", "gauge", cells),
    )
    lines = []
    for name, help_text, kind, value in rows:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        lines.append(f"{name} {int(value)}")
    return "\n".join(lines) + "\n"


def record(outcome: str, entry: dict, path: Path | None, *, max_bytes: int = LOG_MAX_BYTES) -> None:
    if path is None:
        return
    line = {field: entry.get(field, "") for field in LOG_FIELDS}
    line["outcome"] = outcome or line["outcome"]
    line["loggedAt"] = _logged_at(entry) or int(time.time())
    _append(path, line, max_bytes=max_bytes)


def record_interaction(entry: dict, path: Path | None, *, max_bytes: int = LOG_MAX_BYTES) -> None:
    """Restricted dialogue log. The exception text is stored only as an error class."""
    if path is None:
        return
    safe = {
        "requestId": str(entry.get("requestId") or ""),
        "question": str(entry.get("question") or ""),
        "answer": str(entry.get("answer") or ""),
        "errorClass": str(entry.get("errorClass") or ""),
        "retrievalMode": str(entry.get("retrievalMode") or ""),
        "passageCount": int(entry.get("passageCount") or 0),
        "figureRefused": bool(entry.get("figureRefused")),
        "loggedAt": _logged_at(entry) or int(time.time()),
    }
    _append(path, {field: safe[field] for field in INTERACTION_FIELDS}, max_bytes=max_bytes)


def error_class(exc: BaseException) -> str:
    """Network, timeout, refused access, quota, or invalid JSON. The exception text is not returned."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        label = _label(current)
        if label:
            return label
        current = current.__cause__ or current.__context__
    return "upstream"


def _label(exc: BaseException) -> str:
    name = type(exc).__name__.casefold()
    text = str(exc).casefold()
    if isinstance(exc, TimeoutError) or "timeout" in name or "timed out" in text or "timeout" in text:
        return "timeout"
    if any(token in text for token in ("403", "forbidden", "access denied", "permission denied")):
        return "forbidden"
    if any(token in text for token in ("401", "unauthorized", "authentication", "credentials", "api key")):
        return "authentication"
    if any(token in text for token in ("429", "quota", "rate limit", "insufficient_quota", "context length", "token")):
        return "quota"
    if any(token in name or token in text for token in ("connection", "connecterror", "network", "unreachable", "dns", "reset by peer")):
        return "network"
    if any(token in text for token in ("500", "502", "503", "504", "service unavailable")):
        return "unavailable"
    if "not json" in text:
        return "invalid_json"
    return ""


def _append(path: Path, entry: dict, *, max_bytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(entry, ensure_ascii=False) + "\n"
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            _expire(path)
            if path.exists() and path.stat().st_size > 0 and path.stat().st_size + len(payload.encode("utf-8")) > max_bytes:
                _rotate(path)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
            if _counts_path(path).exists():
                counts = _read_counts_file(path)
                was_alerting = bool(counts.get("alertActive"))
                _bump(counts, entry)
            else:
                counts = _scan_logs(path)
                was_alerting = alert_label(_without_latest(counts, entry)) == "high_error_rate"
            if "outcome" in entry:
                active = alert_label(counts) == "high_error_rate"
                counts["alertActive"] = active
                if active and not was_alerting:
                    _emit_alert(path, counts)
            _write_counts(path, counts)
            _retain(path)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _totals(path: Path | None) -> dict:
    """Read the counter file. Scan the log only when that file is not there yet."""
    if path is None:
        return _empty_counts()
    if not path.exists() and not _counts_path(path).exists() and not any(item.exists() for item in _generations(path)):
        return _empty_counts()
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
        try:
            if _counts_path(path).exists():
                return _read_counts_file(path)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if _counts_path(path).exists():
                return _read_counts_file(path)
            counts = _scan_logs(path)
            counts["alertActive"] = alert_label(counts) == "high_error_rate"
            _write_counts(path, counts)
            return counts
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _counts_path(path: Path) -> Path:
    return path.with_name(path.name + ".counts.json")


def _generations(path: Path) -> list[Path]:
    return [path.with_name(f"{path.name}.{index}") for index in range(1, LOG_KEEP + 1)]


def _empty_counts() -> dict:
    counts = {key: 0 for key in _COUNT_KEYS}
    counts["errorClasses"] = {}
    counts["rejectedFields"] = {}
    return counts


def _read_counts_file(path: Path) -> dict:
    counts = _empty_counts()
    try:
        raw = json.loads(_counts_path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _scan_logs(path)
    if not isinstance(raw, dict):
        return _scan_logs(path)
    for key in _COUNT_KEYS:
        try:
            counts[key] = int(raw.get(key) or 0)
        except (TypeError, ValueError):
            counts[key] = 0
    if "alertActive" in raw:
        counts["alertActive"] = bool(raw.get("alertActive"))
    else:
        counts["alertActive"] = alert_label(counts) == "high_error_rate"
    classes = raw.get("errorClasses")
    if isinstance(classes, dict):
        counts["errorClasses"] = {str(key): int(value or 0) for key, value in classes.items()}
    counts["rejectedFields"] = _nested_counts(raw.get("rejectedFields"))
    return counts


def _write_counts(path: Path, counts: dict) -> None:
    payload = {key: int(counts.get(key) or 0) for key in _COUNT_KEYS}
    payload["alertActive"] = bool(counts.get("alertActive"))
    classes = counts.get("errorClasses") if isinstance(counts.get("errorClasses"), dict) else {}
    payload["errorClasses"] = {str(key): int(value or 0) for key, value in classes.items() if str(key).strip()}
    payload["rejectedFields"] = _nested_counts(counts.get("rejectedFields"))
    _counts_path(path).write_text(json.dumps(payload), encoding="utf-8")


def _without_latest(counts: dict, entry: dict) -> dict:
    """The scan already includes the line just written. Step back one line to see whether the alert just turned on."""
    prior = {key: int(counts.get(key) or 0) for key in _COUNT_KEYS}
    if "outcome" not in entry:
        return prior
    prior["requests"] = max(0, prior["requests"] - 1)
    outcome = entry.get("outcome")
    if outcome == "refused":
        prior["refusals"] = max(0, prior["refusals"] - 1)
    elif outcome == "fallback":
        prior["fallbacks"] = max(0, prior["fallbacks"] - 1)
    elif outcome == "error":
        prior["errors"] = max(0, prior["errors"] - 1)
    try:
        prior["latencyMsSum"] = max(0, prior["latencyMsSum"] - int(entry.get("latencyMs") or 0))
    except (TypeError, ValueError):
        pass
    return prior


def _emit_alert(path: Path, counts: dict) -> None:
    """One local line when the gauge turns on. A POST happens only when PHASE2_ALERT_URL is set."""
    line = {
        "alert": "high_error_rate",
        "requests": int(counts.get("requests") or 0),
        "errors": int(counts.get("errors") or 0),
    }
    alert_path = path.with_name(path.stem + "-alerts.log")
    with alert_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False) + "\n")
        handle.flush()
    url = os.environ.get("PHASE2_ALERT_URL", "").strip()
    if not url:
        return
    try:
        body = json.dumps(line).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=1):
            return
    except Exception:
        return


def _bump(counts: dict, entry: dict) -> None:
    counts["requests"] = int(counts.get("requests") or 0) + 1
    outcome = entry.get("outcome")
    if outcome == "refused":
        counts["refusals"] = int(counts.get("refusals") or 0) + 1
    elif outcome == "fallback":
        counts["fallbacks"] = int(counts.get("fallbacks") or 0) + 1
    elif outcome == "error":
        counts["errors"] = int(counts.get("errors") or 0) + 1
        label = _error_bucket(str(entry.get("errorClass") or "").strip())
        classes = counts.setdefault("errorClasses", {})
        if not isinstance(classes, dict):
            classes = {}
            counts["errorClasses"] = classes
        classes[label] = int(classes.get(label) or 0) + 1
    field_name = str(entry.get("rejectedField") or "").strip()
    reason = str(entry.get("rejectedReason") or "").strip()
    if field_name and reason:
        fields = counts.setdefault("rejectedFields", {})
        if not isinstance(fields, dict):
            fields = {}
            counts["rejectedFields"] = fields
        reasons = fields.setdefault(field_name, {})
        if not isinstance(reasons, dict):
            reasons = {}
            fields[field_name] = reasons
        reasons[reason] = int(reasons.get(reason) or 0) + 1
    try:
        counts["latencyMsSum"] = int(counts.get("latencyMsSum") or 0) + int(entry.get("latencyMs") or 0)
    except (TypeError, ValueError):
        pass


def _scan_logs(path: Path) -> dict:
    counts = _empty_counts()
    for candidate in (path, *_generations(path)):
        if not candidate.exists():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict):
                _bump(counts, entry)
    return counts


def _rotate(path: Path) -> None:
    oldest = path.with_name(f"{path.name}.{LOG_KEEP}")
    if oldest.exists():
        oldest.unlink()
    for index in range(LOG_KEEP - 1, 0, -1):
        source = path.with_name(f"{path.name}.{index}")
        if source.exists():
            source.replace(path.with_name(f"{path.name}.{index + 1}"))
    if path.exists():
        path.replace(path.with_name(f"{path.name}.1"))


def _expire(path: Path) -> None:
    cutoff = time.time() - LOG_WINDOW_SECONDS
    for candidate in _generations(path):
        if candidate.exists() and candidate.stat().st_mtime < cutoff:
            candidate.unlink()


def _logged_at(entry: dict) -> int:
    try:
        logged = int(entry.get("loggedAt") or 0)
    except (TypeError, ValueError):
        return 0
    return logged if logged > 0 else 0


def _is_retained_error(entry: dict) -> bool:
    """An operational error, or an interaction line that recorded a provider class."""
    if entry.get("outcome") == "error":
        return True
    return "outcome" not in entry and bool(str(entry.get("errorClass") or "").strip())


def _retain(path: Path) -> None:
    """Drop lines once 100 provider errors or 24 hours is reached, whichever comes first."""
    grouped: list[tuple[Path, list[dict], bool]] = []
    for candidate in (*reversed(_generations(path)), path):
        if not candidate.exists():
            continue
        stamped = int(candidate.stat().st_mtime)
        rows = []
        added_time = False
        for line in candidate.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            if not _logged_at(entry):
                entry["loggedAt"] = stamped
                added_time = True
            rows.append(entry)
        grouped.append((candidate, rows, added_time))
    flat = [entry for _, rows, _ in grouped for entry in rows]
    horizon = time.time() - LOG_WINDOW_SECONDS
    keep_from = 0
    errors = 0
    for index in range(len(flat) - 1, -1, -1):
        entry = flat[index]
        if _logged_at(entry) < horizon:
            keep_from = index + 1
            break
        if _is_retained_error(entry):
            if errors >= ERROR_MESSAGE_KEEP:
                keep_from = index + 1
                break
            errors += 1
    if keep_from == 0 and not any(added for _, _, added in grouped):
        return
    kept = {id(entry) for entry in flat[keep_from:]}
    for candidate, rows, _ in grouped:
        _write_lines(candidate, [entry for entry in rows if id(entry) in kept])


def _write_lines(path: Path, entries: list[dict]) -> None:
    if not entries:
        if path.exists() and path.name.split(".")[-1].isdigit():
            path.unlink()
        elif path.exists():
            path.write_text("", encoding="utf-8")
        return
    payload = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)
