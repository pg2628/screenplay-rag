"""Run answer-level screenplay RAG evaluation with inspectable per-case outputs."""

import argparse
import hashlib
import json
from pathlib import Path
from collections.abc import Callable
import re

from screenplay_rag.grounding import (
    CITATION_PATTERN,
    MISSING_CITATION_MESSAGE,
    NO_EVIDENCE_MESSAGE,
    validate_answer,
)
from screenplay_rag.ingest import load_screenplays
from screenplay_rag.ollama import OllamaProvider
from screenplay_rag.prompts import Prompt
from screenplay_rag.roles import ASSISTANT_DIRECTOR

try:
    from .evaluate_retrieval import (
        CHROMA_PATH,
        RETRIEVER_NAMES,
        build_retriever,
        chroma_covers_corpus,
        chroma_scene_count,
    )
except ImportError:
    from evaluate_retrieval import (
        CHROMA_PATH,
        RETRIEVER_NAMES,
        build_retriever,
        chroma_covers_corpus,
        chroma_scene_count,
    )


REPO_ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = REPO_ROOT / "evaluation" / "answer_cases.json"
SCRIPTS_PATH = REPO_ROOT / "data" / "screenplays"
OUTPUT_PATH = REPO_ROOT / "evaluation" / "answer_results"
AnswerFunction = Callable[[object], str]
EVIDENCE_CITATION_PATTERN = re.compile(r"\[E(\d+)\]")
ABSTENTION_ANSWER = "The retrieved evidence does not establish this."


def load_cases(path: Path = CASES_PATH) -> dict[str, object]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def limit_evidence(
    retrieved: list[dict[str, object]],
    scenes_by_key: dict[tuple[str, str], dict[str, object]],
    scene_limit: int = 3,
    max_chars: int = 6000,
) -> list[dict[str, object]]:
    """Select ranked scenes under a fixed combined label-and-text character budget."""
    selected = []
    used_chars = 0
    for result in retrieved:
        if len(selected) >= scene_limit or used_chars >= max_chars:
            break
        key = (str(result.get("screenplay_id", "")), str(result.get("scene_number", "")))
        scene = scenes_by_key.get(key)
        if scene is None:
            continue
        screenplay_id = str(scene.get("screenplay_id", ""))
        scene_number = str(scene.get("scene_number", "unknown"))
        heading = str(scene.get("heading", "Untitled scene"))
        label_size = len(f"Screenplay {screenplay_id}, Scene {scene_number}: {heading}\n")
        text_budget = max_chars - used_chars - label_size
        if text_budget <= 0:
            break
        text = str(scene.get("text", ""))[:text_budget]
        if not text:
            continue
        selected.append({**scene, "text": text, "score": result.get("score", 0.0)})
        used_chars += label_size + len(text)
    return selected


def build_evaluation_prompt(
    question: str, scenes: list[dict[str, object]]
) -> Prompt:
    evidence = []
    for index, scene in enumerate(scenes, 1):
        evidence.append(
            f"[E{index}] Screenplay {scene['screenplay_id']}, "
            f"Scene {scene['scene_number']}: {scene['heading']}\n{scene['text']}"
        )
    evidence_text = "\n\n".join(evidence) or "No evidence retrieved."
    system = """You are an assistant director answering a screenplay question.
Use only the supplied evidence. Return exactly one sentence.
If the evidence answers the question, give the concise answer and end with one or more evidence labels copied exactly, such as [E1]. Use only labels shown in the evidence.
If the evidence does not answer the question, return exactly: The retrieved evidence does not establish this.
Do not add explanations, recommendations, a Sources footer, or facts from memory.

Evidence labels map to the screenplay and scene shown next to each label."""
    user = f"Question:\n{question}\n\nRetrieved evidence:\n{evidence_text}"
    return Prompt(system=system, user=user)


def validate_evaluation_citations(
    answer: str,
    evidence: list[dict[str, object]],
) -> tuple[bool | None, str, list[dict[str, str]]]:
    evidence_labels = [
        int(match.group(1)) for match in EVIDENCE_CITATION_PATTERN.finditer(answer)
    ]
    production_matches = list(CITATION_PATTERN.finditer(answer))
    citations = []
    evidence_labels_valid = all(1 <= index <= len(evidence) for index in evidence_labels)
    for index in evidence_labels:
        if 1 <= index <= len(evidence):
            citations.append(
                {
                    "evidence_label": f"E{index}",
                    "screenplay_id": str(evidence[index - 1]["screenplay_id"]),
                    "scene_number": str(evidence[index - 1]["scene_number"]),
                }
            )

    if production_matches:
        validation = validate_answer(answer, evidence)
        for match in production_matches:
            citations.append(
                {
                    "screenplay_id": match.group(1) or "",
                    "scene_number": match.group(2),
                }
            )
        production_valid = validation.valid
        validation_reason = validation.reason
    else:
        production_valid = True
        validation_reason = ""

    if evidence_labels or production_matches:
        valid = evidence_labels_valid and production_valid
        reason = "Evidence citations resolve to retrieved scenes." if valid else validation_reason or "Missing or invalid evidence label."
    else:
        explicit_abstention = answer.strip().casefold() in {
            ABSTENTION_ANSWER.casefold(),
            NO_EVIDENCE_MESSAGE.casefold(),
        }
        valid = None if explicit_abstention else False
        reason = (
            "Not applicable: explicit abstention makes no factual claim."
            if explicit_abstention
            else MISSING_CITATION_MESSAGE
        )
    return valid, reason, citations


def evaluate_cases(
    retriever_name: str,
    retriever,
    scenes: list[dict[str, object]],
    cases: list[dict[str, object]],
    provider: AnswerFunction,
    rubric: dict[str, object] | None = None,
    retrieval_top_k: int = 5,
    evidence_scene_limit: int = 3,
    max_evidence_chars: int = 6000,
    max_output_tokens: int = 160,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    scenes_by_key = {
        (str(scene["screenplay_id"]), str(scene["scene_number"])): scene
        for scene in scenes
    }
    results = []
    for case in cases:
        retrieved = retriever(str(case["question"]), scenes, retrieval_top_k)
        evidence = limit_evidence(
            retrieved,
            scenes_by_key,
            scene_limit=evidence_scene_limit,
            max_chars=max_evidence_chars,
        )
        prompt = build_evaluation_prompt(str(case["question"]), evidence)
        generation_error = None
        if not evidence:
            answer = NO_EVIDENCE_MESSAGE
        else:
            try:
                answer = provider(prompt)
            except RuntimeError as error:
                answer = ""
                generation_error = str(error)
        citation_valid, citation_reason, citations = validate_evaluation_citations(
            answer, evidence
        )
        prompt_hash = hashlib.sha256(
            f"{prompt.system}\0{prompt.user}".encode("utf-8")
        ).hexdigest()
        results.append(
            {
                "id": case["id"],
                "question": case["question"],
                "category": case["category"],
                "answerable": case["answerable"],
                "expected_facts": case["expected_facts"],
                "acceptable_evidence_scenes": case["acceptable_evidence_scenes"],
                "should_abstain": case["should_abstain"],
                "retrieved_scene_ids": [
                    {
                        "screenplay_id": str(item.get("screenplay_id", "")),
                        "scene_number": str(item.get("scene_number", "")),
                    }
                    for item in retrieved
                ],
                "evidence_scene_ids": [
                    {
                        "screenplay_id": str(scene["screenplay_id"]),
                        "scene_number": str(scene["scene_number"]),
                    }
                    for scene in evidence
                ],
                "evidence_scenes": [
                    {
                        "screenplay_id": str(scene["screenplay_id"]),
                        "scene_number": str(scene["scene_number"]),
                    }
                    for scene in evidence
                ],
                "prompt_sha256": prompt_hash,
                "answer": answer,
                "generation_error": generation_error,
                "citations": citations,
                "automated_citation_check": {
                    "valid": citation_valid,
                    "reason": citation_reason,
                },
                "manual_scores": {
                    "factual_correct": None,
                    "claims_supported_by_cited_evidence": None,
                    "appropriate_abstention": None,
                    "review_status": "pending",
                    "review_notes": "",
                },
            }
        )

        if progress_callback is not None:
            progress_callback(
                _answer_result(
                    retriever_name,
                    results,
                    provider,
                    rubric or load_cases()["rubric"],
                    retrieval_top_k,
                    evidence_scene_limit,
                    max_evidence_chars,
                    max_output_tokens,
                    status="in_progress",
                )
            )
    return _answer_result(
        retriever_name,
        results,
        provider,
        rubric or load_cases()["rubric"],
        retrieval_top_k,
        evidence_scene_limit,
        max_evidence_chars,
        max_output_tokens,
        status="complete",
    )


def _answer_result(
    retriever_name: str,
    results: list[dict[str, object]],
    provider: AnswerFunction,
    rubric: dict[str, object],
    retrieval_top_k: int,
    evidence_scene_limit: int,
    max_evidence_chars: int,
    max_output_tokens: int,
    status: str,
) -> dict[str, object]:
    return {
        "retriever": retriever_name,
        "status": status,
        "generation": {
            "model": getattr(provider, "model", "injected-provider"),
            "temperature": 0.0,
            "seed": 42,
            "max_output_tokens": max_output_tokens,
            "role": ASSISTANT_DIRECTOR.identifier,
            "retrieval_top_k": retrieval_top_k,
            "evidence_scene_limit": evidence_scene_limit,
            "max_evidence_chars": max_evidence_chars,
        },
        "rubric": rubric,
        "cases": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", nargs="+", default=[str(SCRIPTS_PATH)])
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--retrieval-top-k", type=int, default=5)
    parser.add_argument("--evidence-scene-limit", type=int, default=3)
    parser.add_argument("--max-evidence-chars", type=int, default=6000)
    parser.add_argument("--max-output-tokens", type=int, default=160)
    parser.add_argument(
        "--retrievers", nargs="+", choices=RETRIEVER_NAMES, default=["tfidf", "semantic"]
    )
    arguments = parser.parse_args(argv)
    if min(
        arguments.retrieval_top_k,
        arguments.evidence_scene_limit,
        arguments.max_evidence_chars,
        arguments.max_output_tokens,
    ) <= 0:
        parser.error("retrieval and evidence limits must be greater than zero")

    scenes = load_screenplays([Path(path) for path in arguments.scripts])
    cases = load_cases(arguments.cases)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    provider = OllamaProvider(
        think=False,
        options={
            "temperature": 0.0,
            "seed": 42,
            "num_predict": arguments.max_output_tokens,
        }
    )
    shared_semantic = None
    if any(name in {"semantic", "hybrid", "hybrid-reranked"} for name in arguments.retrievers):
        from screenplay_rag.semantic_retrieve import OllamaSemanticRetriever

        shared_semantic = OllamaSemanticRetriever()

    for name in arguments.retrievers:
        output_path = arguments.output_dir / f"answers-{name}.json"
        try:
            retriever = build_retriever(name, shared_semantic)
            if name == "chroma":
                indexed_count = chroma_scene_count(
                    CHROMA_PATH / "chroma.sqlite3", "screenplay_scenes"
                )
                if indexed_count != len(scenes):
                    raise ValueError(
                        f"Chroma index has {indexed_count} scenes; current corpus has {len(scenes)}"
                    )
                if not chroma_covers_corpus(retriever.vector_store, scenes):
                    raise ValueError("Chroma scene IDs do not match the current corpus")
            result = evaluate_cases(
                name,
                retriever,
                scenes,
                cases["cases"],
                provider,
                cases["rubric"],
                arguments.retrieval_top_k,
                arguments.evidence_scene_limit,
                arguments.max_evidence_chars,
                arguments.max_output_tokens,
                progress_callback=lambda partial: output_path.write_text(
                    json.dumps(partial, indent=2) + "\n", encoding="utf-8"
                ),
            )
        except (RuntimeError, ValueError) as error:
            result = {"retriever": name, "status": "unavailable", "reason": str(error)}
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {result['status']} -> {output_path}")


if __name__ == "__main__":
    main()