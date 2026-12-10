"""Merge human answer reviews with generated outputs and summarize per retriever."""

import argparse
import json
from pathlib import Path

try:
    from .evaluate_answers import validate_evaluation_citations
except ImportError:
    from evaluate_answers import validate_evaluation_citations


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "evaluation" / "answer_results"
DEFAULT_REVIEWS = REPO_ROOT / "evaluation" / "answer_reviews.json"
METRICS = (
    "factual_correct",
    "claims_supported_by_cited_evidence",
    "citation_validity",
    "appropriate_abstention",
)


def score_answer_result(
    result: dict[str, object], reviews: dict[str, dict[str, object]]
) -> dict[str, object]:
    """Attach human review scores and calculate overall/answerability aggregates."""
    scored = {**result, "cases": [dict(case) for case in result["cases"]]}
    case_reviews = reviews.get(str(result["retriever"]), {})
    for case in scored["cases"]:
        review = case_reviews.get(str(case["id"]))
        if review is None:
            raise ValueError(f"Missing manual review for {case['id']}")
        citation_valid, citation_reason, citations = validate_evaluation_citations(
            str(case.get("answer", "")),
            case.get("evidence_scenes") or case.get("evidence_scene_ids", []),
        )
        if not case.get("answer") and not (
            case.get("evidence_scenes") or case.get("evidence_scene_ids")
        ):
            citation_valid = bool(case["automated_citation_check"]["valid"])
            citation_reason = str(case["automated_citation_check"].get("reason", ""))
            citations = list(case.get("citations", []))
        case["citations"] = citations
        case["automated_citation_check"] = {
            "valid": citation_valid,
            "reason": citation_reason,
        }
        case["manual_scores"] = {
            **review,
            "citation_validity": (
                int(citation_valid) if citation_valid is not None else None
            ),
            "review_status": "reviewed",
        }

    groups = {
        "overall": scored["cases"],
        "answerable": [case for case in scored["cases"] if case["answerable"]],
        "unanswerable": [case for case in scored["cases"] if not case["answerable"]],
    }
    aggregates = {}
    for group_name, cases in groups.items():
        group_metrics = {}
        for metric in METRICS:
            values = [
                case["manual_scores"][metric]
                for case in cases
                if case["manual_scores"][metric] is not None
            ]
            group_metrics[metric] = sum(values) / len(values) if values else None
            group_metrics[f"{metric}_applicable_count"] = len(values)
        group_metrics["case_count"] = len(cases)
        aggregates[group_name] = group_metrics
    scored["manual_aggregates"] = aggregates
    return scored


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    arguments = parser.parse_args(argv)
    with arguments.reviews.open(encoding="utf-8") as file:
        reviews = json.load(file)

    for retriever in reviews:
        source = arguments.results_dir / f"answers-{retriever}.json"
        if not source.is_file():
            print(f"Skipping {retriever}: no generated results at {source}")
            continue
        with source.open(encoding="utf-8") as file:
            result = json.load(file)
        if result.get("status") != "complete":
            print(f"Skipping {retriever}: answer generation is {result.get('status')}")
            continue
        scored = score_answer_result(result, reviews)
        output = arguments.results_dir / f"scored-{retriever}.json"
        output.write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
        print(f"Scored {len(scored['cases'])} cases -> {output}")
        for group, metrics in scored["manual_aggregates"].items():
            print(f"{group}: {metrics}")


if __name__ == "__main__":
    main()