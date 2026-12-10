"""Validate screenplay scene citations in generated answers."""

from dataclasses import dataclass
import re


CITATION_PATTERN = re.compile(
    r"\[(?:Screenplay\s+([A-Za-z0-9][A-Za-z0-9_-]*),\s*)?"
    r"Scene\s+(\d+)(?::[^\]]*)?\]",
    re.IGNORECASE,
)
NO_EVIDENCE_MESSAGE = (
    "I can't provide a grounded answer because no screenplay evidence was retrieved."
)
MISSING_CITATION_MESSAGE = (
    "I can't provide a grounded answer because the response did not cite screenplay evidence."
)
INVALID_CITATION_MESSAGE = (
    "I can't provide a grounded answer because the response cited scenes outside the retrieved evidence."
)


@dataclass(frozen=True)
class GroundingResult:
    """Describe whether an answer is supported by retrieved screenplay scenes."""

    valid: bool
    cited_scene_numbers: frozenset[str]
    reason: str


def validate_answer(
    answer: str,
    retrieved_scenes: list[dict[str, object]],
) -> GroundingResult:
    """Validate that every answer citation refers to retrieved evidence."""
    if not retrieved_scenes:
        return GroundingResult(False, frozenset(), NO_EVIDENCE_MESSAGE)

    citations = list(CITATION_PATTERN.finditer(answer))
    cited_scene_numbers = frozenset(match.group(2) for match in citations)
    if not citations:
        return GroundingResult(False, cited_scene_numbers, MISSING_CITATION_MESSAGE)

    has_screenplay_ids = any(scene.get("screenplay_id") for scene in retrieved_scenes)
    if has_screenplay_ids:
        retrieved_citations = {
            (str(scene.get("screenplay_id", "")).lower(), str(scene.get("scene_number")))
            for scene in retrieved_scenes
        }
        cited_citations = {
            (match.group(1).lower() if match.group(1) else "", match.group(2))
            for match in citations
        }
        valid = all(screenplay_id for screenplay_id, _ in cited_citations)
        valid = valid and cited_citations.issubset(retrieved_citations)
    else:
        retrieved_scene_numbers = {
            str(scene.get("scene_number")) for scene in retrieved_scenes
        }
        valid = cited_scene_numbers.issubset(retrieved_scene_numbers)

    if not valid:
        return GroundingResult(False, cited_scene_numbers, INVALID_CITATION_MESSAGE)

    return GroundingResult(True, cited_scene_numbers, "")