from pathlib import Path

from scripts.evaluate_retrieval import evaluate_retriever, load_cases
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

    assert metrics == {
        "scene_recall@2": 1.0,
        "scene_mrr": 0.75,
        "screenplay_hit@1": 0.5,
    }
    assert "early: Recall@2=100.0%" in capsys.readouterr().out