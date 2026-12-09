"""Score frozen files. This command does not regenerate them.

`python -m phase1.samples` writes each PDF from a fields JSON, then saves that
JSON as `<name>.written.json` and the limited extraction as `<name>.gold.json`.
written.json is the correct data that was drawn. gold.json is what extraction
should return after the known reading limits. The live run reads both and
leaves them unchanged.

With --live it sends the files to Document Intelligence and Azure OpenAI.
--repeat 2 runs the clean forms twice and records fields that move.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from phase1.credentials import from_env
from phase1.pipeline import extract_document
from phase1.samples import GENERATED_DIR
from phase1.scenarios import run_offline
from phase1.schema import get_path, leaf_paths
from phase1.scoring import compare_to_expected

ASSIGNMENT_DIR = Path(__file__).resolve().parent / "assignment_gold"
ASSIGNMENT_PDFS = Path(__file__).resolve().parents[1] / "assignment" / "phase1_data"
RUNS_DIR = Path(__file__).resolve().parents[1] / "local_stats" / "phase1_eval"

CLEAN = (
    "blank_template",
    "hebrew_complete",
    "english_complete",
    "hebrew_partial",
    "signature_line_empty",
    "signature_check_on_x",
    "signature_name_on_line",
    "signature_other_name",
)
PLANTED = (
    "field_variants",
    "field_edge_cases",
    "field_mixed",
    "section5_blank",
    "checkboxes_two_selected",
    "checkboxes_none",
)
UNREADABLE = ("hebrew_degraded",)
GROUPS = (
    ("Clean forms", CLEAN),
    ("Planted errors", PLANTED),
    ("Unreadable scan", UNREADABLE),
)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Score phase 1 gold files, and optionally call Azure.")
    parser.add_argument("--live", action="store_true", help="Send the frozen files to Azure.")
    parser.add_argument("--repeat", type=int, default=1, help="How many times to read each clean form.")
    args = parser.parse_args()
    print("Pipeline behavior, without Azure:")
    for report in run_offline():
        print(f"  ok  {report['name']}")
    if not args.live:
        print("Live model run skipped. Export the Azure variables in this terminal, then re-run with --live.")
        print("  The gold files are not regenerated. Create them with: python -m phase1.samples")
        return
    if args.repeat < 1:
        print("Repeat must be at least 1.")
        return
    _live(args.repeat)


def _live(repeat: int) -> None:
    credentials = from_env()
    missing = credentials.missing()
    if missing:
        print("Live evaluation skipped. Export these in this terminal, then re-run: " + ", ".join(missing))
        return
    documents = _documents()
    if not documents:
        print("No gold files found. Run: python -m phase1.samples")
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RUNS_DIR / stamp
    out.mkdir(parents=True, exist_ok=True)
    saved: list[dict] = []
    for spec in documents:
        runs = []
        times = repeat if spec["group"] == "Clean forms" else 1
        for index in range(times):
            result = extract_document(spec["path"].read_bytes(), spec["path"].name, "en", credentials)
            expected_scores = compare_to_expected(result.canonical_fields, spec["gold"])
            golden_scores = None
            if spec["written"] is not None:
                golden_scores = compare_to_expected(result.canonical_fields, spec["written"])
            runs.append(
                {
                    "result": result,
                    "expected_scores": expected_scores,
                    "golden_scores": golden_scores,
                }
            )
            prediction = out / f"{spec['stem']}.{index + 1}.json"
            prediction.write_text(
                json.dumps(result.canonical_fields, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        saved.append({**spec, "runs": runs})
        _print_document(spec, runs)
    print()
    _print_field_table(saved)
    print(f"Predictions saved in {out}")


def _documents() -> list[dict]:
    found = []
    if GENERATED_DIR.is_dir():
        gold_paths = sorted(GENERATED_DIR.glob("*.gold.json"))
    else:
        gold_paths = []
    for gold_path in gold_paths:
        stem = gold_path.name.replace(".gold.json", "")
        document = _find_generated(stem)
        if document is None:
            print(f"Missing the file for {gold_path.name}")
            continue
        group = next((title for title, stems in GROUPS if stem in stems), "Other generated forms")
        found.append(_spec(stem, document, gold_path, group))
    for gold_path in sorted(ASSIGNMENT_DIR.glob("*.gold.json")):
        stem = gold_path.name.replace(".gold.json", "")
        document = ASSIGNMENT_PDFS / f"{stem}.pdf"
        if not document.is_file():
            print(f"Missing {document}")
            continue
        found.append(_spec(stem, document, gold_path, "Assignment forms"))
    order = [title for title, _stems in GROUPS] + ["Assignment forms", "Other generated forms"]
    return [item for title in order for item in found if item["group"] == title]


def _spec(stem: str, path: Path, gold_path: Path, group: str) -> dict:
    written_path = gold_path.with_name(stem + ".written.json")
    written = None
    if written_path.is_file():
        written = json.loads(written_path.read_text(encoding="utf-8"))
    return {
        "stem": stem,
        "path": path,
        "group": group,
        "gold": json.loads(gold_path.read_text(encoding="utf-8")),
        "written": written,
    }


def _find_generated(stem: str) -> Path | None:
    for suffix in (".pdf", ".jpg", ".jpeg"):
        candidate = GENERATED_DIR / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _print_document(spec: dict, runs: list[dict]) -> None:
    first = runs[0]
    result = first["result"]
    print(f"{spec['group']}  {spec['path'].name}")
    _print_comparison("expected, within model limits", first["expected_scores"], "expected")
    if first["golden_scores"] is not None:
        _print_comparison("golden, the correct data", first["golden_scores"], "correct")
    page = "n/a" if result.page_confidence is None else f"{result.page_confidence:.1%}"
    print(
        f"    page display: completeness={result.completeness:.1%}  "
        f"accuracy={result.accuracy:.1%}  ocr confidence={page}  "
        f"failures={len(result.failures)}"
    )
    if len(runs) > 1:
        moved = _unstable(runs)
        if moved:
            print("    unstable: " + ", ".join(moved))
        else:
            print("    unstable: none")


def _unstable(runs: list[dict]) -> list[str]:
    moved = []
    base = runs[0]["result"].canonical_fields
    for path in leaf_paths():
        if any(get_path(run["result"].canonical_fields, path) != get_path(base, path) for run in runs[1:]):
            moved.append(path)
    return moved


def _print_comparison(title: str, scores: dict, wanted_label: str) -> None:
    print(
        f"    {title}: accuracy={scores['accuracy']:.1%}  "
        f"precision={scores['precision']:.1%}  recall={scores['recall']:.1%}"
    )
    for item in scores["mismatches"]:
        print(f"      {item['field']}")
        print(f"        {wanted_label}: {item['expected']!r}")
        print(f"        predicted: {item['predicted']!r}")


def _print_field_table(saved: list[dict]) -> None:
    _print_miss_counts(
        "Fields missed against the expected output:",
        saved,
        "expected_scores",
    )
    print()
    _print_miss_counts(
        "Fields missed against the correct data:",
        saved,
        "golden_scores",
    )


def _print_miss_counts(title: str, saved: list[dict], key: str) -> None:
    counts: Counter[str] = Counter()
    for spec in saved:
        scores = spec["runs"][0][key]
        if scores is None:
            continue
        for item in scores["mismatches"]:
            counts[item["field"]] += 1
    print(title)
    if not counts:
        print("  none")
        return
    width = max(len(name) for name in counts)
    for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        print(f"  {name.ljust(width)}  {count}")


if __name__ == "__main__":
    main()
