"""CLI entry point for Grounded or Not — AI Answer Groundedness Checker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from checker import check_groundedness


def format_report(result: dict) -> str:
    """Format a groundedness evaluation dictionary as a readable text report."""
    lines: list[str] = []
    claims = result.get("claims", [])

    if not claims:
        lines.append("No claims found in the answer.")
    else:
        for idx, item in enumerate(claims, start=1):
            evidence = item.get("evidence")
            evidence_str = f'"{evidence}"' if evidence else "No sufficient supporting evidence found."
            lines.append(f"Claim {idx}: {item['claim']}")
            lines.append(f"Verdict: {item['verdict']}")
            lines.append(f"Evidence: {evidence_str}")
            lines.append(f"Explanation: {item['explanation']}")
            lines.append(f"Score: {item['score']:.2f}")
            lines.append("")

    summary = result.get("summary", {})
    lines.append(f"Overall Verdict: {result['overall_verdict']}")
    lines.append(
        "Summary: "
        f"{summary.get('total_claims', 0)} total | "
        f"{summary.get('supported', 0)} supported | "
        f"{summary.get('partially_supported', 0)} partially_supported | "
        f"{summary.get('unsupported', 0)} unsupported"
    )
    if summary.get("contradictions"):
        lines.append(f"Contradictions detected: {summary['contradictions']}")
    if summary.get("off_topic"):
        lines.append(f"Off-topic claims: {summary['off_topic']}")
    missing = summary.get("missing_reference_facts") or []
    if missing:
        lines.append("Missing reference facts:")
        for fact in missing:
            lines.append(f"  - {fact}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Check whether claims in an AI answer are grounded in a reference document."
    )
    parser.add_argument(
        "--reference",
        required=True,
        help="Path to the reference policy text file.",
    )
    parser.add_argument(
        "--answer",
        required=True,
        help="Path to the AI-generated answer text file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the structured evaluation result as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the groundedness checker CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    ref_path = Path(args.reference)
    ans_path = Path(args.answer)

    if not ref_path.is_file():
        print(f"Error: reference file not found: {ref_path}", file=sys.stderr)
        return 2
    if not ans_path.is_file():
        print(f"Error: answer file not found: {ans_path}", file=sys.stderr)
        return 2

    reference = ref_path.read_text(encoding="utf-8")
    answer = ans_path.read_text(encoding="utf-8")

    result = check_groundedness(reference, answer)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
