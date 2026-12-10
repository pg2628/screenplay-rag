"""Deterministic prompt construction for screenplay roles."""

from dataclasses import dataclass

from .roles import Role


@dataclass(frozen=True)
class Prompt:
    """Separate stable role behavior from request-specific content."""

    system: str
    user: str


def build_prompt(
    role: Role,
    question: str,
    scenes: list[dict[str, object]],
) -> Prompt:
    """Build separate system and user prompts for a role and retrieved scenes."""
    output_sections = "\n".join(f"- {section}" for section in role.output_sections)
    grounding_rules = "\n".join(f"- {rule}" for rule in role.grounding_rules)
    abstention_rules = "\n".join(f"- {rule}" for rule in role.abstention_rules)

    evidence = []
    for scene in scenes:
        scene_number = scene.get("scene_number", "unknown")
        heading = scene.get("heading", "Untitled scene")
        text = scene.get("text", "")
        screenplay_id = scene.get("screenplay_id")
        source_label = f"Screenplay {screenplay_id}, " if screenplay_id else ""
        evidence.append(f"{source_label}Scene {scene_number}: {heading}\n{text}")

    evidence_text = "\n\n".join(evidence) or "No screenplay scenes were retrieved."

    system = f"""You are acting as the {role.display_name}.

Role instructions:
{role.instructions}

Use these topics as guidance when relevant; do not treat them as mandatory headings:
{output_sections}

Answer naturally unless the user requests a specific format.

Source attribution:
- When a screenplay ID is shown, cite as [Screenplay <actual ID>, Scene <actual number>: <actual heading>], replacing placeholders with the evidence metadata; otherwise cite as [Scene <actual number>: <actual heading>].
- Include a compact Sources footer containing only scenes you cited.
- Treat the retrieved screenplay evidence as authoritative.
- Treat conversation history as context, not evidence.
- Distinguish adjacent scenes and named days, especially Day Two and Day Three.
- Label professional suggestions as Recommendations, not screenplay facts.
- If the evidence is insufficient, say so plainly.

Grounding rules:
{grounding_rules}

Abstention rules:
{abstention_rules}
"""

    user = f"""User question:
{question}

Retrieved screenplay evidence:
{evidence_text}
"""

    return Prompt(system=system, user=user)
