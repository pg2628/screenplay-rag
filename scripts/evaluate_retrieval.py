"""Evaluate screenplay identification and scene retrieval on the sample corpus."""

import argparse
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

from screenplay_rag.ingest import load_screenplays


CASES_PATH = REPO_ROOT / "evaluation" / "retrieval_cases.json"
SCRIPTS_PATH = REPO_ROOT / "data" / "screenplays"
CHROMA_PATH = REPO_ROOT / "data" / "chroma"
RETRIEVER_NAMES = ("tfidf", "hybrid", "hybrid-reranked", "semantic", "chroma")


def load_cases(path: Path = CASES_PATH) -> list[dict[str, object]]:
    """Load questions and screenplay-qualified expected scene references."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def scene_key(scene: dict[str, object]) -> tuple[str, str]:
    return str(scene.get("screenplay_id", "")), str(scene.get("scene_number", ""))


def evaluate_retriever(
    name: str,
    retriever: Callable[
        [str, list[dict[str, object]], int], list[dict[str, object]]
    ],
    scenes: list[dict[str, object]],
    cases: list[dict[str, object]],
    top_k: int = 5,
) -> dict[str, object]:
    """Return per-question results and macro-averaged retrieval metrics."""
    reciprocal_ranks = []
    recalls = []
    screenplay_hits = []
    category_results: dict[str, list[tuple[float, float, float]]] = {}
    question_results = []

    for case in cases:
        question = str(case["question"])
        expected = {
            (str(item["screenplay_id"]), str(item["scene_number"]))
            for item in case["expected_scenes"]
        }
        results = retriever(question, scenes, top_k)
        returned = [scene_key(result) for result in results]
        relevant_ranks = [index for index, key in enumerate(returned, 1) if key in expected]
        recall = len(set(returned).intersection(expected)) / len(expected)
        reciprocal_rank = 1 / relevant_ranks[0] if relevant_ranks else 0.0
        expected_scripts = {script_id for script_id, _ in expected}
        screenplay_hit = bool(returned) and returned[0][0] in expected_scripts
        recalls.append(recall)
        reciprocal_ranks.append(reciprocal_rank)
        screenplay_hits.append(float(screenplay_hit))
        category_results.setdefault(str(case["category"]), []).append(
            (recall, reciprocal_rank, float(screenplay_hit))
        )

        print(f"{question}")
        print(f"  expected: {sorted(expected)}")
        print(f"  returned: {returned}")
        print(f"  Recall@{top_k}: {recall:.2f}; RR: {reciprocal_rank:.2f}")
        question_results.append(
            {
                "question": question,
                "category": case["category"],
                "expected_scenes": [
                    {"screenplay_id": key[0], "scene_number": key[1]}
                    for key in sorted(expected)
                ],
                "retrieved_scenes": [
                    {
                        "screenplay_id": key[0],
                        "scene_number": key[1],
                        "score": float(result.get("score", 0.0)),
                    }
                    for key, result in zip(returned, results)
                ],
                "metrics": {
                    f"scene_recall@{top_k}": recall,
                    "reciprocal_rank": reciprocal_rank,
                    "screenplay_hit@1": float(screenplay_hit),
                },
            }
        )

    case_count = len(cases)
    metrics = {
        f"scene_recall@{top_k}": sum(recalls) / case_count,
        "scene_mrr": sum(reciprocal_ranks) / case_count,
        "screenplay_hit@1": sum(screenplay_hits) / case_count,
    }
    print(f"Scene Recall@{top_k}: {metrics[f'scene_recall@{top_k}']:.1%}")
    print(f"Scene MRR: {metrics['scene_mrr']:.3f}")
    print(f"Screenplay Hit@1: {metrics['screenplay_hit@1']:.1%}")
    category_metrics = {}
    for category, values in sorted(category_results.items()):
        count = len(values)
        category_metrics[category] = {
            f"scene_recall@{top_k}": sum(item[0] for item in values) / count,
            "scene_mrr": sum(item[1] for item in values) / count,
            "screenplay_hit@1": sum(item[2] for item in values) / count,
        }
        print(
            f"{category}: Recall@{top_k}={sum(item[0] for item in values) / count:.1%}, "
            f"MRR={sum(item[1] for item in values) / count:.3f}, "
            f"Screenplay Hit@1={sum(item[2] for item in values) / count:.1%}"
        )
    return {
        "retriever": name,
        "top_k": top_k,
        "overall": metrics,
        "categories": category_metrics,
        "questions": question_results,
    }


def build_retriever(name: str, semantic_retriever=None):
    if name == "tfidf":
        from screenplay_rag.retrieve import retrieve

        return retrieve
    if name == "semantic":
        from screenplay_rag.semantic_retrieve import OllamaSemanticRetriever

        return semantic_retriever or OllamaSemanticRetriever()
    if name == "chroma":
        from screenplay_rag.chroma_retrieve import ChromaRetriever

        return ChromaRetriever(persist_directory=str(CHROMA_PATH))
    from screenplay_rag.hybrid_retrieve import HybridRetriever

    hybrid_retriever = HybridRetriever(semantic_retriever=semantic_retriever)
    if name == "hybrid":
        return hybrid_retriever
    from screenplay_rag.rerank import TfidfReranker

    reranker = TfidfReranker()

    def hybrid_reranked(question, available_scenes, top_k):
        candidates = hybrid_retriever(
            question, available_scenes, max(top_k * 3, top_k)
        )
        return reranker(question, candidates, top_k)

    return hybrid_reranked


def chroma_covers_corpus(vector_store, scenes: list[dict[str, object]]) -> bool:
    screenplay_ids = sorted({str(scene["screenplay_id"]) for scene in scenes})
    indexed = vector_store.get(
        where={"screenplay_id": {"$in": screenplay_ids}}, include=["metadatas"]
    )
    indexed_keys = {
        (str(metadata.get("screenplay_id", "")), str(metadata.get("scene_number", "")))
        for metadata in indexed.get("metadatas", [])
        if metadata
    }
    current_keys = {scene_key(scene) for scene in scenes}
    return indexed_keys == current_keys


def chroma_scene_count(database_path: Path, collection_name: str) -> int:
    """Count indexed scene metadata without importing or opening Chroma itself."""
    if not database_path.is_file():
        return 0
    database_uri = f"file:{database_path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(database_uri, uri=True) as database:
        return int(
            database.execute(
                """
                SELECT COUNT(DISTINCT metadata.id)
                FROM embedding_metadata AS metadata
                JOIN embeddings ON embeddings.id = metadata.id
                JOIN segments ON segments.id = embeddings.segment_id
                JOIN collections ON collections.id = segments.collection
                WHERE collections.name = ?
                  AND segments.scope = 'METADATA'
                  AND metadata.key = 'scene_number'
                """,
                (collection_name,),
            ).fetchone()[0]
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", nargs="+", default=[str(SCRIPTS_PATH)])
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "evaluation" / "results"
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--retrievers", nargs="+", choices=RETRIEVER_NAMES, default=["tfidf"]
    )
    arguments = parser.parse_args(argv)
    if arguments.top_k <= 0:
        parser.error("--top-k must be greater than zero")

    scenes = load_screenplays([Path(path) for path in arguments.scripts])
    cases = load_cases(arguments.cases)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    shared_semantic_retriever = None
    if any(name in {"semantic", "hybrid", "hybrid-reranked"} for name in arguments.retrievers):
        from screenplay_rag.semantic_retrieve import OllamaSemanticRetriever

        shared_semantic_retriever = OllamaSemanticRetriever()
    print(
        f"Corpus: {len({scene['screenplay_id'] for scene in scenes})} screenplays, "
        f"{len(scenes)} scenes; {len(cases)} labeled questions"
    )
    for name in arguments.retrievers:
        print(f"=== {name} ===")
        result_path = arguments.output_dir / f"retrieval-{name}.json"
        try:
            if name == "chroma":
                indexed_count = chroma_scene_count(
                    CHROMA_PATH / "chroma.sqlite3", "screenplay_scenes"
                )
                if indexed_count != len(scenes):
                    raise ValueError(
                        f"Chroma index has {indexed_count} scenes; current corpus has {len(scenes)}"
                    )
            retriever = build_retriever(name, shared_semantic_retriever)
            if name == "chroma":
                if not chroma_covers_corpus(retriever.vector_store, scenes):
                    raise ValueError(
                        "Chroma index does not contain exactly the current corpus scenes"
                    )
            result = evaluate_retriever(
                name, retriever, scenes, cases, arguments.top_k
            )
            result["status"] = "complete"
        except (RuntimeError, ValueError) as error:
            result = {"retriever": name, "status": "unavailable", "reason": str(error)}
            print(f"Skipped {name}: {error}")
        result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Saved per-question and aggregate results to {result_path}")


if __name__ == "__main__":
    main()
