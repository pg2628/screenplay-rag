"""Small, scene-aware parser for a screenplay."""

import re
from collections.abc import Iterable
from pathlib import Path

SCENE_HEADING_RE = re.compile(
    r"^\s*(?:(?P<number>\d+)\s+)?(?P<heading>(?:INT\.|EXT\.)(?:\s*/\s*(?:INT\.|EXT\.))?.*)$",
    re.IGNORECASE,
)


def parse_screenplay(
    script: str,
    source: str | None = None,
) -> list[dict[str, object]]:
    """Split screenplay text into scenes without changing the scene text."""
    scenes = []
    current_heading = None
    current_text = []
    source_path = Path(source) if source is not None else None
    screenplay_id = source_path.stem.lower().replace("_", "-") if source_path else None
    screenplay_title = (
        source_path.stem.replace("_", " ").replace("-", " ").title()
        if source_path
        else None
    )

    def save_scene() -> None:
        if current_heading is not None:
            scene_text = "".join(current_text)
            scene = {
                "scene_number": len(scenes) + 1,
                "heading": current_heading,
                "text": scene_text,
                "embedding_text": f"{current_heading}\n{scene_text}",
            }
            if source_path is not None:
                scene.update(
                    {
                        "source": source_path.resolve().as_posix(),
                        "screenplay_id": screenplay_id,
                        "screenplay_title": screenplay_title,
                    }
                )
            scenes.append(scene)

    for line in script.splitlines(keepends=True):
        match = SCENE_HEADING_RE.match(line)
        if match:
            save_scene()
            current_heading = match.group("heading").strip()
            scene_number_prefix = match.group("number")
            if scene_number_prefix:
                current_heading = re.sub(
                    rf"\s+{re.escape(scene_number_prefix)}$", "", current_heading
                )
            current_text = []
        elif current_heading is not None:
            current_text.append(line)

    save_scene()
    return scenes


def load_script(path: str = "data/script.txt") -> list[dict[str, object]]:
    """Read a screenplay and return its scene chunks."""
    script_path = Path(path)
    if script_path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        text = "\n".join(
            page.extract_text() or "" for page in PdfReader(script_path).pages
        )
        if not text.strip():
            raise ValueError(f"No extractable text found in PDF screenplay: {path}")
    elif script_path.suffix.lower() == ".txt":
        text = script_path.read_text(encoding="utf-8")
    else:
        raise ValueError(
            f"Unsupported screenplay format: {script_path.suffix or '(none)'}"
        )
    scenes = parse_screenplay(text, source=str(script_path))
    if not scenes:
        raise ValueError(
            f"No INT./EXT. scene headings found in screenplay: {script_path}"
        )
    return scenes


def load_screenplays(paths: Iterable[str | Path]) -> list[dict[str, object]]:
    """Load one or more .txt/.pdf scripts, expanding directory arguments."""
    script_paths = []
    for path in paths:
        source = Path(path)
        if source.is_dir():
            script_paths.extend(
                sorted(
                    candidate
                    for candidate in source.iterdir()
                    if candidate.is_file()
                    and candidate.suffix.lower() in {".txt", ".pdf"}
                )
            )
        else:
            script_paths.append(source)

    if not script_paths:
        raise ValueError("No .txt or .pdf screenplay files found")

    screenplay_ids = [path.stem.lower().replace("_", "-") for path in script_paths]
    if len(screenplay_ids) != len(set(screenplay_ids)):
        raise ValueError("Screenplay filenames must have unique stems")

    scenes = []
    for script_path in script_paths:
        scenes.extend(load_script(str(script_path)))
    return scenes


if __name__ == "__main__":
    for scene in load_script():
        print(scene)
