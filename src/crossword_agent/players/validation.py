from __future__ import annotations

from ..models.schemas import NewsArticle, PlayerPersona, Puzzle
from ..utils import normalize_answer
from .information_access import build_player_news_view


class PlayerProtocolError(RuntimeError):
    pass


def validate_play_results(puzzle: Puzzle, personas: list[PlayerPersona], articles: list[NewsArticle], diagnostics: list[dict]) -> list[str]:
    errors: list[str] = []
    expected = {persona.persona_id: persona for persona in personas}
    play_map = {play.persona: play for play in puzzle.plays}
    if len(play_map) != len(puzzle.plays) or set(play_map) != set(expected):
        errors.append("results must contain exactly one play for each configured persona")
    word_map = {word.id: word for word in puzzle.words}
    diagnostic_map = {item.get("persona"): item for item in diagnostics}
    if len(diagnostic_map) != len(diagnostics) or set(diagnostic_map) != set(expected):
        errors.append("diagnostics must contain exactly one record for each persona")
    for persona_id, play in play_map.items():
        persona = expected.get(persona_id)
        if persona is None:
            continue
        solved: set[str] = set()
        wrong_guesses: set[tuple[str, str]] = set()
        misses = 0
        for index, attempt in enumerate(play.attempts):
            if misses >= persona.miss_limit:
                errors.append(f"{persona_id}: attempt after reaching miss limit")
                break
            word_id = attempt.word
            if word_id not in word_map:
                errors.append(f"{persona_id}: invalid word id {word_id}")
                misses += 1
                continue
            if word_id in solved:
                errors.append(f"{persona_id}: attempted solved word {word_id}")
                misses += 1
                continue
            guess = normalize_answer(attempt.guess)
            correct = bool(guess) and guess == word_map[word_id].answer
            if not correct:
                key = (word_id, guess)
                if key in wrong_guesses:
                    errors.append(f"{persona_id}: repeated incorrect guess for {word_id}")
                wrong_guesses.add(key)
                misses += 1
            else:
                solved.add(word_id)
                misses = 0
        if play.words_solved != len(solved):
            errors.append(f"{persona_id}: words_solved does not match recorded attempts")
        if play.gave_up != (misses >= persona.miss_limit):
            errors.append(f"{persona_id}: gave_up does not match consecutive miss history")

        diag = diagnostic_map.get(persona_id, {})
        evidence_rows = diag.get("attempt_evidence", [])
        news_view = build_player_news_view(articles, persona)
        allowed = {
            ("headline", item.get("source_id", "")): item.get("headline", "")
            for item in news_view["headlines"]
        }
        allowed.update({("full_article", item.get("source_id", "")): item.get("full_text", "") for item in news_view["full_articles"]})
        if diag.get("player_class") == "PlayerAgent" and diag.get("llm_calls") != 1:
            errors.append(f"{persona_id}: planned player must make exactly one call")
        if diag.get("player_class") == "PlayerAgent":
            if diag.get("source_access_errors"):
                errors.append(f"{persona_id}: one or more hypotheses failed source-access validation")
            for evidence in evidence_rows:
                if not evidence.get("guess"):
                    continue
                scope = evidence.get("evidence_scope", evidence.get("evidence_type", ""))
                source_id = evidence.get("evidence_source_id", "")
                key = (scope, source_id)
                if key not in allowed:
                    errors.append(f"{persona_id}: attempted hypothesis cites inaccessible source or scope")
                quote = str(evidence.get("evidence_quote", ""))
                if quote:
                    quote_matches = quote in allowed.get(key, "")
                    if evidence.get("evidence_quote_matches_source") is not quote_matches:
                        errors.append(f"{persona_id}: evidence quote diagnostic does not match accessible source")
    return errors
