from __future__ import annotations

from pathlib import Path

from ..utils import write_json


class ImprovementLogger:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.entries: list[dict] = []

    def add(self, report: dict) -> None:
        self.entries.append(report)
        write_json(self.output_dir / "training_history.json", self.entries)
        self.write_markdown()

    def write_markdown(self) -> None:
        lines = [
            "# Creator Improvement Log",
            "",
            "Generated automatically by the training pipeline. Scores and policy changes are derived from recorded player attempts.",
            "",
        ]
        for item in self.entries:
            lines.extend(
                [
                    f"## Round {item['round']}",
                    "",
                    f"- Sports fan: **{item['scores'].get('sports_fan', 'N/A')}/8**",
                    f"- Entertainment fan: **{item['scores'].get('entertainment_fan', 'N/A')}/8**",
                    f"- Current affairs fan: **{item['scores'].get('current_affairs_fan', 'N/A')}/8**",
                    f"- Average: **{item['average_words_solved']}/8**",
                    f"- Personas in target range: **{sum(1 for score in item['scores'].values() if 5 <= score <= 6)}/3**",
                    f"- Persona-accessible clue counts: `{item.get('persona_accessibility_counts', {})}`",
                    f"- Accepted hypotheses: `{item.get('accepted_hypotheses_per_persona', {})}`; blank guesses: `{item.get('blank_guesses_per_persona', {})}`",
                    f"- Source-access validation failures: `{item.get('source_access_validation_failures', {})}`",
                    "",
                    "### What changed",
                ]
            )
            lines.extend([f"- {change}" for change in item["changes"]])
            lines.extend(["", "### Interpretation", ""])
            if item["average_words_solved"] < 5:
                lines.append("Overall performance was below the target; the controller shifted toward more accessible candidate and clue settings.")
            elif item["average_words_solved"] > 6:
                lines.append("Overall performance was above the target; the controller modestly increased challenge.")
            else:
                lines.append("Average performance was within the target band; topic-level adjustments were used to address persona differences.")
            lines.append("")
        (self.output_dir / "improvement_log.md").write_text("\n".join(lines), encoding="utf-8")
