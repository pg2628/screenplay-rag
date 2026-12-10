from pathlib import Path

import pytest

from screenplay_rag.ingest import load_script, load_screenplays, parse_screenplay


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "data" / "script.txt"


@pytest.fixture(scope="module")
def scenes():
    return load_script(str(SCRIPT_PATH))


def test_parses_six_scenes(scenes):
    assert len(scenes) == 6


def test_scene_numbers(scenes):
    assert [scene["scene_number"] for scene in scenes] == [1, 2, 3, 4, 5, 6]


def test_scene_headings(scenes):
    headings = [scene["heading"] for scene in scenes]
    assert headings[0] == "EXT. FARM - EVENING"
    assert headings[-1] == "EXT. FARM - EVENING"
    assert headings[1] == "EXT. DESERT CRATER - DAY"


def test_second_scene_contains_expected_text(scenes):
    assert "Day One, 0-0" in scenes[1]["text"]


def test_every_scene_has_embedding_text(scenes):
    for scene in scenes:
        assert "embedding_text" in scene


def test_embedding_text_starts_with_heading(scenes):
    for scene in scenes:
        assert scene["embedding_text"].startswith(scene["heading"] + "\n")


def test_scene_text_excludes_heading(scenes):
    for scene in scenes:
        assert scene["heading"] not in scene["text"]


def test_preamble_is_not_in_first_scene():
    script = "Preamble text\nThis is not a scene.\n\nEXT. FARM - EVENING\nAction.\n"
    scenes = parse_screenplay(script)

    assert len(scenes) == 1
    assert "Preamble text" not in scenes[0]["text"]
    assert "This is not a scene" not in scenes[0]["text"]


def test_loaded_script_includes_stable_screenplay_identity(tmp_path):
    script_path = tmp_path / "sample-script.txt"
    script_path.write_text("INT. ROOM - DAY\nA conversation.\n", encoding="utf-8")

    scene = load_script(str(script_path))[0]

    assert scene["screenplay_id"] == "sample-script"
    assert scene["screenplay_title"] == "Sample Script"
    assert scene["source"] == script_path.resolve().as_posix()


def test_load_script_rejects_text_without_recognized_scene_headings(tmp_path):
    script_path = tmp_path / "unsupported.txt"
    script_path.write_text("A script without standard scene headings.", encoding="utf-8")

    with pytest.raises(ValueError, match="No INT./EXT. scene headings"):
        load_script(str(script_path))


def test_load_screenplays_expands_directory_in_deterministic_order(tmp_path):
    (tmp_path / "zeta.txt").write_text("INT. Z - DAY\nZ scene.\n", encoding="utf-8")
    (tmp_path / "alpha.txt").write_text("INT. A - DAY\nA scene.\n", encoding="utf-8")

    scenes = load_screenplays([tmp_path])

    assert [scene["screenplay_id"] for scene in scenes] == ["alpha", "zeta"]


def test_load_screenplays_rejects_duplicate_stems(tmp_path):
    (tmp_path / "script.txt").write_text("INT. A - DAY\nA scene.\n", encoding="utf-8")
    (tmp_path / "script.pdf").write_bytes(b"not parsed because stems collide")

    with pytest.raises(ValueError, match="unique stems"):
        load_screenplays([tmp_path])


def test_load_sample_pdf_extracts_scenes_and_identity():
    pdf_path = PROJECT_ROOT / "data" / "screenplays" / "inception-2010.pdf"

    scenes = load_script(str(pdf_path))

    assert scenes
    assert all(scene["screenplay_id"] == "inception-2010" for scene in scenes)
