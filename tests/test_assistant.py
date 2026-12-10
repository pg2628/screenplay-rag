import re

import pytest

from screenplay_rag.assistant import (
    build_retriever,
    main,
    run,
    run_conversation,
    select_screenplay,
)
from screenplay_rag.prompts import Prompt
from screenplay_rag.roles import ASSISTANT_DIRECTOR, PRODUCER


class FakeAnswerProvider:
    def __init__(self):
        self.prompt = None

    def __call__(self, prompt: Prompt) -> str:
        self.prompt = prompt
        screenplay_id = re.search(r"Screenplay ([\w-]+), Scene", prompt.user)
        scene_number = re.search(r"Scene (\d+):", prompt.user).group(1)
        citation = (
            f"[Screenplay {screenplay_id.group(1)}, Scene {scene_number}]"
            if screenplay_id
            else f"[Scene {scene_number}]"
        )
        return f"fake Assistant Director answer {citation}"


def test_run_uses_fake_provider_and_prints_answer():
    provider = FakeAnswerProvider()
    output = []

    answer = run(
        role=ASSISTANT_DIRECTOR,
        provider=provider,
        input_fn=lambda prompt: "What happens on Day Two?",
        output_fn=output.append,
    )

    assert answer.startswith("fake Assistant Director answer [Screenplay script, Scene ")
    assert output == [answer]
    assert provider.prompt is not None
    assert "What happens on Day Two?" in provider.prompt.user


def test_main_selects_producer_role():
    provider = FakeAnswerProvider()
    output = []
    questions = iter(["What are the production risks?", "exit"])

    main(
        ["--role", "producer"],
        provider=provider,
        input_fn=lambda prompt: next(questions),
        output_fn=output.append,
    )

    assert output[0].startswith("fake Assistant Director answer [Screenplay script, Scene ")
    assert PRODUCER.instructions in provider.prompt.system


def test_main_accepts_retriever_and_provider_flags():
    provider = FakeAnswerProvider()
    output = []
    questions = iter(["What are the production risks?", "exit"])
    retrieved = []

    def fake_retriever(query, scenes, top_k):
        retrieved.append((query, top_k))
        return scenes[:1]

    main(
        ["--role", "producer", "--retriever", "semantic", "--provider", "langchain"],
        provider=provider,
        retriever=fake_retriever,
        input_fn=lambda prompt: next(questions),
        output_fn=output.append,
    )

    assert output[0].startswith("fake Assistant Director answer [Screenplay script, Scene ")
    assert retrieved == [("What are the production risks?", 3)]


def test_main_accepts_reranker_and_candidate_count_flags():
    provider = FakeAnswerProvider()
    retriever_calls = []
    reranker_calls = []

    class FakeReranker:
        def __call__(self, query, candidates, top_k):
            reranker_calls.append((query, len(candidates), top_k))
            return candidates[:1]

    reranker = FakeReranker()

    def retriever(query, scenes, top_k):
        retriever_calls.append((query, top_k))
        return scenes[:top_k]

    questions = iter(["What happens?", "exit"])

    main(
        [
            "--role",
            "producer",
            "--retriever",
            "tfidf",
            "--reranker",
            "tfidf",
            "--candidate-count",
            "8",
        ],
        provider=provider,
        retriever=retriever,
        reranker=reranker,
        candidate_count=8,
        input_fn=lambda prompt: next(questions),
        output_fn=lambda answer: None,
    )

    assert retriever_calls == [("What happens?", 8)]
    assert reranker_calls
    assert reranker_calls[0][0] == "What happens?"
    assert reranker_calls[0][1] <= 8
    assert reranker_calls[0][2] == 3


def test_build_retriever_uses_tfidf_baseline():
    assert build_retriever("tfidf").__name__ == "retrieve"


def test_select_screenplay_filters_by_filename_identity():
    scenes = [
        {"screenplay_id": "inception-2010", "scene_number": 1},
        {"screenplay_id": "tenet-2020", "scene_number": 1},
    ]

    assert select_screenplay(scenes, "tenet-2020") == [scenes[1]]
    with pytest.raises(ValueError, match="No screenplay found"):
        select_screenplay(scenes, "unknown")


def test_main_accepts_script_directory_and_screenplay_selection(monkeypatch):
    scenes = [
        {
            "screenplay_id": "inception-2010",
            "scene_number": 1,
            "heading": "INT. ROOM - DAY",
            "text": "A dream begins.",
        },
        {
            "screenplay_id": "tenet-2020",
            "scene_number": 1,
            "heading": "INT. OPERA - NIGHT",
            "text": "A siege begins.",
        },
    ]
    monkeypatch.setattr("screenplay_rag.assistant.load_screenplays", lambda paths: scenes)
    provider = FakeAnswerProvider()
    received = []

    def fake_retriever(question, available_scenes, top_k):
        received.extend(available_scenes)
        return available_scenes[:1]

    questions = iter(["What happens?", "exit"])
    main(
        ["--role", "producer", "--scripts", "data/screenplays", "--screenplay", "tenet-2020"],
        provider=provider,
        retriever=fake_retriever,
        input_fn=lambda prompt: next(questions),
        output_fn=lambda answer: None,
    )

    assert received == [scenes[1]]
    assert "Screenplay tenet-2020, Scene 1" in provider.prompt.user


def test_main_rejects_unknown_role(capsys):
    with pytest.raises(SystemExit):
        main(["--role", "writer"])

    assert "invalid choice" in capsys.readouterr().err


def test_conversation_includes_recent_history_in_follow_up_prompt():
    class ConversationProvider:
        def __init__(self):
            self.prompts = []

        def __call__(self, prompt: Prompt) -> str:
            self.prompts.append(prompt)
            scene_number = re.search(r"Scene (\d+):", prompt.user).group(1)
            screenplay_id = re.search(r"Screenplay ([\w-]+), Scene", prompt.user)
            citation = (
                f"[Screenplay {screenplay_id.group(1)}, Scene {scene_number}]"
                if screenplay_id
                else f"[Scene {scene_number}]"
            )
            return f"answer {len(self.prompts)} {citation}"

    provider = ConversationProvider()
    output = []
    questions = iter(["What happens on Day Two?", "What should a producer watch?", "quit"])

    run_conversation(
        role=PRODUCER,
        provider=provider,
        input_fn=lambda prompt: next(questions),
        output_fn=output.append,
    )

    assert output[0].startswith("answer 1 [Screenplay script, Scene ")
    assert output[1].startswith("answer 2 [Screenplay script, Scene ")
    assert "What happens on Day Two?" in provider.prompts[1].user
    assert "answer 1" in provider.prompts[1].user
    assert "What should a producer watch?" in provider.prompts[1].user
