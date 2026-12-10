from pathlib import Path

from scripts.evaluate_retrieval import (
    chroma_covers_corpus,
    chroma_scene_count,
    evaluate_retriever,
    load_cases,
)
from scripts.evaluate_answers import (
    evaluate_cases,
    limit_evidence,
    load_cases as load_answer_cases,
    validate_evaluation_citations,
)
from scripts.score_answer_results import score_answer_result
from screenplay_rag.prompts import Prompt
from screenplay_rag.ingest import load_screenplays


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_cases_cover_all_sample_scripts_and_scene_ranges():
    cases = load_cases(PROJECT_ROOT / "evaluation" / "retrieval_cases.json")

    assert len(cases) == 30
    assert {case["category"] for case in cases} == {"early", "middle", "late"}
    assert {category: sum(case["category"] == category for case in cases) for category in ("early", "middle", "late")} == {
        "early": 10,
        "middle": 10,
        "late": 10,
    }
    assert len(
        {
            item["screenplay_id"]
            for case in cases
            for item in case["expected_scenes"]
        }
    ) == 10


def test_evaluation_ground_truth_resolves_to_existing_sample_scenes():
    cases = load_cases(PROJECT_ROOT / "evaluation" / "retrieval_cases.json")
    scenes = load_screenplays([PROJECT_ROOT / "data" / "screenplays"])
    available = {
        (str(scene["screenplay_id"]), str(scene["scene_number"])) for scene in scenes
    }
    expected = {
        (str(item["screenplay_id"]), str(item["scene_number"]))
        for case in cases
        for item in case["expected_scenes"]
    }

    assert expected <= available


def test_evaluate_retriever_computes_scene_recall_mrr_and_script_hit(capsys):
    cases = [
        {
            "question": "First question",
            "category": "early",
            "expected_scenes": [
                {"screenplay_id": "inception-2010", "scene_number": 1},
                {"screenplay_id": "tenet-2020", "scene_number": 1},
            ],
        },
        {
            "question": "Second question",
            "category": "late",
            "expected_scenes": [
                {"screenplay_id": "memento-2000", "scene_number": 8}
            ],
        },
    ]
    results_by_question = {
        "First question": [
            {"screenplay_id": "tenet-2020", "scene_number": 1},
            {"screenplay_id": "inception-2010", "scene_number": 1},
        ],
        "Second question": [
            {"screenplay_id": "tenet-2020", "scene_number": 8},
            {"screenplay_id": "memento-2000", "scene_number": 8},
        ],
    }

    metrics = evaluate_retriever(
        "fake",
        lambda question, scenes, top_k: results_by_question[question][:top_k],
        [],
        cases,
        top_k=2,
    )

    assert metrics["overall"] == {
        "scene_recall@2": 1.0,
        "scene_mrr": 0.75,
        "screenplay_hit@1": 0.5,
    }
    assert metrics["categories"]["early"]["scene_recall@2"] == 1.0
    assert metrics["questions"][1]["retrieved_scenes"][1]["screenplay_id"] == "memento-2000"
    assert "early: Recall@2=100.0%" in capsys.readouterr().out


def test_chroma_coverage_requires_exact_current_scene_ids():
    scenes = [
        {"screenplay_id": "sample", "scene_number": 1},
        {"screenplay_id": "sample", "scene_number": 2},
    ]

    class FakeStore:
        def __init__(self, metadatas):
            self.metadatas = metadatas

        def get(self, where, include):
            return {"metadatas": self.metadatas}

    assert chroma_covers_corpus(
        FakeStore(
            [
                {"screenplay_id": "sample", "scene_number": 1},
                {"screenplay_id": "sample", "scene_number": 2},
            ]
        ),
        scenes,
    )
    assert not chroma_covers_corpus(
        FakeStore([{"screenplay_id": "sample", "scene_number": 1}]), scenes
    )


def test_chroma_scene_count_reads_collection_metadata_without_chroma(tmp_path):
    database_path = tmp_path / "chroma.sqlite3"
    with __import__("sqlite3").connect(database_path) as database:
        database.executescript(
            """
            CREATE TABLE collections (id TEXT, name TEXT);
            CREATE TABLE segments (id TEXT, scope TEXT, collection TEXT);
            CREATE TABLE embeddings (id INTEGER, segment_id TEXT);
            CREATE TABLE embedding_metadata (id INTEGER, key TEXT);
            INSERT INTO collections VALUES ('collection-1', 'screenplay_scenes');
            INSERT INTO segments VALUES ('metadata-1', 'METADATA', 'collection-1');
            INSERT INTO embeddings VALUES (1, 'metadata-1');
            INSERT INTO embeddings VALUES (2, 'metadata-1');
            INSERT INTO embedding_metadata VALUES (1, 'scene_number');
            INSERT INTO embedding_metadata VALUES (2, 'scene_number');
            """
        )

    assert chroma_scene_count(database_path, "screenplay_scenes") == 2
    assert chroma_scene_count(database_path, "other") == 0


def test_limit_evidence_enforces_scene_count_and_character_budget():
    scenes = [
        {
            "screenplay_id": "sample",
            "scene_number": number,
            "heading": f"INT. ROOM {number} - DAY",
            "text": "A" * 100,
        }
        for number in (1, 2)
    ]
    scenes_by_key = {
        (scene["screenplay_id"], str(scene["scene_number"])): scene
        for scene in scenes
    }

    selected = limit_evidence(
        scenes,
        scenes_by_key,
        scene_limit=1,
        max_chars=60,
    )

    assert len(selected) == 1
    assert len(selected[0]["text"]) < 100


def test_answer_cases_balance_scripts_ranges_and_abstention():
    answer_cases = load_answer_cases(
        PROJECT_ROOT / "evaluation" / "answer_cases.json"
    )
    cases = answer_cases["cases"]
    answerable = [case for case in cases if case["answerable"]]
    unanswerable = [case for case in cases if not case["answerable"]]

    assert len(answerable) == 10
    assert len({case["screenplay_id"] for case in answerable}) == 10
    assert len(unanswerable) == 3
    assert {case["category"] for case in unanswerable} == {"early", "middle", "late"}
    assert all(case["should_abstain"] for case in unanswerable)


def test_answer_evaluation_keeps_citation_and_manual_scores_separate():
    scenes = [
        {
            "screenplay_id": "sample",
            "scene_number": 1,
            "heading": "INT. ROOM - DAY",
            "text": "A character opens a red door.",
        }
    ]
    case = {
        "id": "red-door",
        "question": "What does the character open?",
        "category": "early",
        "screenplay_id": "sample",
        "answerable": True,
        "expected_facts": ["They open a red door."],
        "acceptable_evidence_scenes": [{"screenplay_id": "sample", "scene_number": 1}],
        "should_abstain": False,
    }
    prompts = []
    progress = []

    def fake_provider(prompt: Prompt) -> str:
        prompts.append(prompt)
        return "The character opens a red door. [E1]"

    result = evaluate_cases(
        "fake",
        lambda question, available, top_k: available[:top_k],
        scenes,
        [case],
        fake_provider,
        rubric={"factual_correct": "manual"},
        max_evidence_chars=100,
        max_output_tokens=160,
        progress_callback=progress.append,
    )

    evaluated = result["cases"][0]
    assert evaluated["automated_citation_check"]["valid"] is True
    assert evaluated["citations"] == [
        {
            "evidence_label": "E1",
            "screenplay_id": "sample",
            "scene_number": "1",
        }
    ]
    assert evaluated["manual_scores"]["factual_correct"] is None
    assert evaluated["manual_scores"]["claims_supported_by_cited_evidence"] is None
    assert result["generation"]["max_output_tokens"] == 160
    assert progress[0]["status"] == "in_progress"
    assert progress[0]["cases"][0]["id"] == "red-door"
    assert len(prompts) == 1
    assert "A character opens a red door." in prompts[0].user


def test_score_answer_result_aggregates_manual_and_automatic_metrics():
    result = {
        "retriever": "fake",
        "status": "complete",
        "cases": [
            {
                "id": "answerable",
                "answerable": True,
                "automated_citation_check": {"valid": True},
            },
            {
                "id": "unanswerable",
                "answerable": False,
                "automated_citation_check": {"valid": True},
            },
        ],
    }
    reviews = {
        "fake": {
            "answerable": {
                "factual_correct": 1,
                "claims_supported_by_cited_evidence": 1,
                "appropriate_abstention": 1,
            },
            "unanswerable": {
                "factual_correct": 1,
                "claims_supported_by_cited_evidence": 1,
                "appropriate_abstention": 1,
            },
        },
    }

    scored = score_answer_result(result, reviews)

    assert scored["manual_aggregates"]["overall"] == {
        "factual_correct": 1.0,
        "claims_supported_by_cited_evidence": 1.0,
        "citation_validity": 1.0,
        "factual_correct_applicable_count": 2,
        "claims_supported_by_cited_evidence_applicable_count": 2,
        "citation_validity_applicable_count": 2,
        "appropriate_abstention_applicable_count": 2,
        "appropriate_abstention": 1.0,
        "case_count": 2,
    }
    assert scored["manual_aggregates"]["answerable"]["case_count"] == 1
    assert scored["manual_aggregates"]["unanswerable"]["case_count"] == 1


def test_evaluation_citation_checker_accepts_production_citations_and_abstention():
    evidence = [{
        "screenplay_id": "sample-script",
        "scene_number": 4,
        "heading": "INT. ROOM - DAY",
    }]

    valid, _, citations = validate_evaluation_citations(
        "A red door opens. [Screenplay sample-script, Scene 4: INT. ROOM - DAY]",
        evidence,
    )
    assert valid is True
    assert citations == [{"screenplay_id": "sample-script", "scene_number": "4"}]

    valid_abstention, _, _ = validate_evaluation_citations(
        "The retrieved evidence does not establish this.", evidence
    )
    assert valid_abstention is None

    invalid, _, _ = validate_evaluation_citations(
        "A red door opens.", evidence
    )
    assert invalid is False