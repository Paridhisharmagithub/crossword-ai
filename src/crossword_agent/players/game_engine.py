from __future__ import annotations

from ..models.schemas import Attempt, NewsArticle, PlayResult, PlayerPersona, WordRecord
from ..utils import normalize_answer
from .information_access import build_player_news_view, build_public_game_view


class GameEngine:
    def __init__(self, player, max_turns: int = 64, max_news_articles: int = 24):
        self.player = player
        self.max_turns = max_turns
        self.max_news_articles = max_news_articles
        self.last_diagnostics: dict = {}

    def play(self, grid: list[str], words: list[WordRecord], articles: list[NewsArticle], persona: PlayerPersona) -> PlayResult:
        answer_by_id = {word.id: word.answer for word in words}
        word_by_id = {word.id: word for word in words}
        size = len(grid)
        visible = [["#" if grid[r][c] == "#" else "." for c in range(size)] for r in range(size)]
        solved: set[str] = set()
        attempts: list[Attempt] = []
        miss_streak = 0
        news_view = build_player_news_view(articles, persona, self.max_news_articles)
        previous_attempts: list[dict] = []
        diagnostics: dict = {
            "persona": persona.persona_id,
            "player_class": type(self.player).__name__,
            "llm_calls": 0,
            "accessible_headlines": len(news_view["headlines"]),
            "accessible_full_articles": len(news_view["full_articles"]),
            "attempt_evidence": [],
        }

        if hasattr(self.player, "prepare_session"):
            initial_view = build_public_game_view(grid, words, visible, solved, [], 0, news_view)
            plan = self.player.prepare_session(persona, initial_view)
            diagnostics["llm_calls"] = 1
            diagnostics["plan"] = getattr(self.player, "last_diagnostics", {"plan": plan})
            diagnostics["source_access_errors"] = diagnostics["plan"].get("source_access_errors", [])
            result, evidence = self._execute_plan(grid, words, visible, news_view, persona, plan)
            diagnostics["attempt_evidence"] = evidence
            diagnostics["attempt_count"] = len(result.attempts)
            self.last_diagnostics = diagnostics
            return result

        # Rule-based and test players retain a deterministic turn-by-turn interface.
        for _turn in range(self.max_turns):
            if len(solved) == len(words) or miss_streak >= persona.miss_limit:
                break
            game_view = build_public_game_view(grid, words, visible, solved, previous_attempts, miss_streak, news_view)
            word_id, guess = self.player.choose(persona, game_view)
            word_id = str(word_id).upper()
            if not word_id:
                break
            if word_id not in word_by_id or word_id in solved:
                raise ValueError(f"Player returned invalid or solved word ID {word_id!r}.")
            guess = normalize_answer(guess)
            if any(item["word_id"] == word_id and item["guess"] == guess and not item["was_correct"] for item in previous_attempts):
                raise ValueError(f"Player repeated an incorrect guess for {word_id}: {guess!r}.")
            result_attempt, miss_streak = self._record_attempt(word_id, guess, word_by_id, answer_by_id, visible, solved, attempts, miss_streak)
            previous_attempts.append({"word_id": word_id, "guess": guess, "was_correct": result_attempt.correct})
            diagnostics["attempt_evidence"].append({"word_id": word_id, "guess": guess, "source": "rule_or_test_player"})

        result = PlayResult(persona=persona.persona_id, attempts=attempts, gave_up=miss_streak >= persona.miss_limit, words_solved=len(solved))
        diagnostics["attempt_count"] = len(attempts)
        self.last_diagnostics = diagnostics
        return result

    def _execute_plan(self, grid, words, visible, news_view, persona, raw_plan):
        word_by_id = {word.id: word for word in words}
        answer_by_id = {word.id: word.answer for word in words}
        valid_plan = {item["word_id"]: item for item in raw_plan if isinstance(item, dict) and item.get("word_id") in word_by_id} if isinstance(raw_plan, list) else {}
        valid_hypotheses: dict[str, list[dict]] = {}
        for word_id, word in word_by_id.items():
            distinct: set[str] = set()
            accepted = []
            raw_guesses = valid_plan.get(word_id, {}).get("guesses", [])
            if isinstance(raw_guesses, list):
                for hypothesis in raw_guesses:
                    if not isinstance(hypothesis, dict):
                        continue
                    answer = normalize_answer(hypothesis.get("answer", ""))
                    if not answer or len(answer) != len(word.answer) or answer in distinct:
                        continue
                    distinct.add(answer)
                    accepted.append(hypothesis)
            valid_hypotheses[word_id] = accepted

        def order_key(word_id: str):
            entry = valid_plan.get(word_id, {})
            try:
                priority = int(entry.get("priority", 10_000))
            except (TypeError, ValueError):
                priority = 10_000
            hypotheses = valid_hypotheses[word_id]
            highest_confidence = max((float(item.get("confidence", 0.0) or 0.0) for item in hypotheses), default=0.0)
            return (priority, not bool(hypotheses), -highest_confidence, -len(hypotheses), word_id)

        order = sorted(word_by_id, key=order_key)
        queue = list(order)
        solved: set[str] = set()
        attempts: list[Attempt] = []
        miss_streak = 0
        previous_attempts: list[dict] = []
        last_pattern: dict[str, str] = {}
        used_guesses: dict[str, set[str]] = {word_id: set() for word_id in word_by_id}
        evidence_log: list[dict] = []
        turn = 0
        while queue and turn < self.max_turns and miss_streak < persona.miss_limit and len(solved) < len(words):
            word_id = queue.pop(0)
            if word_id in solved:
                continue
            game_view = build_public_game_view(grid, words, visible, solved, previous_attempts, miss_streak, news_view)
            word_public = next(item for item in game_view["words"] if item["id"] == word_id)
            pattern = word_public["pattern"]
            if word_id in last_pattern and last_pattern[word_id] == pattern:
                continue
            hypotheses = valid_hypotheses.get(word_id, [])
            selected = None
            for hypothesis in hypotheses:
                guess = normalize_answer(hypothesis.get("answer", ""))
                if not guess or guess in used_guesses[word_id]:
                    continue
                if self._matches_pattern(guess, pattern):
                    selected = hypothesis
                    break
            if selected is None:
                # Do not repeat a previous blank. Wait for another crossing if this clue
                # has a remaining distinct hypothesis; otherwise leave it unsolved.
                if "" in used_guesses[word_id]:
                    continue
                if hypotheses and not any(normalize_answer(h.get("answer", "")) not in used_guesses[word_id] for h in hypotheses):
                    continue
                guess = ""
                selected = {"answer": "", "confidence": 0.0, "evidence_type": "none", "evidence_title": "", "evidence_quote": ""}
            else:
                guess = normalize_answer(selected.get("answer", ""))
            used_guesses[word_id].add(guess)
            last_pattern[word_id] = pattern
            before_solved = len(solved)
            result_attempt, miss_streak = self._record_attempt(word_id, guess, word_by_id, answer_by_id, visible, solved, attempts, miss_streak)
            previous_attempts.append({"word_id": word_id, "guess": guess, "was_correct": result_attempt.correct})
            evidence_log.append({
                "word_id": word_id,
                "guess": guess,
                "confidence": selected.get("confidence", 0.0),
                "evidence_type": selected.get("evidence_type", "none"),
                "evidence_scope": selected.get("evidence_scope", selected.get("evidence_type", "none")),
                "evidence_source_id": selected.get("evidence_source_id", ""),
                "evidence_title": selected.get("evidence_title", ""),
                "evidence_quote": selected.get("evidence_quote", ""),
                "evidence_quote_matches_source": selected.get("evidence_quote_matches_source", False),
                "pattern": pattern,
                "correct": result_attempt.correct,
            })
            turn += 1
            if len(solved) > before_solved:
                # A newly revealed crossing may make a distinct alternative viable.
                for old_id in order:
                    if old_id in solved or old_id in queue or old_id not in last_pattern:
                        continue
                    next_view = build_public_game_view(grid, words, visible, solved, previous_attempts, miss_streak, news_view)
                    current_pattern = next(item["pattern"] for item in next_view["words"] if item["id"] == old_id)
                    hypotheses_left = any(
                        normalize_answer(h.get("answer", "")) not in used_guesses[old_id]
                        and self._matches_pattern(normalize_answer(h.get("answer", "")), current_pattern)
                        for h in valid_plan.get(old_id, {}).get("guesses", [])
                    )
                    if current_pattern != last_pattern[old_id] and hypotheses_left:
                        queue.append(old_id)

        result = PlayResult(persona=persona.persona_id, attempts=attempts, gave_up=miss_streak >= persona.miss_limit, words_solved=len(solved))
        return result, evidence_log

    def _record_attempt(self, word_id, guess, word_by_id, answer_by_id, visible, solved, attempts, miss_streak):
        target = answer_by_id[word_id]
        correct = bool(guess) and guess == target
        word = word_by_id[word_id]
        attempt = Attempt(word=word_id, guess=guess, correct=correct, topic=word.topic, headline_supported=word.headline_supported)
        attempts.append(attempt)
        if correct:
            solved.add(word_id)
            miss_streak = 0
            self._reveal(visible, word)
        else:
            miss_streak += 1
        return attempt, miss_streak

    @staticmethod
    def _matches_pattern(answer: str, pattern: str) -> bool:
        return len(answer) == len(pattern) and all(expected == "." or expected == actual for expected, actual in zip(pattern, answer))

    @staticmethod
    def _reveal(visible: list[list[str]], word: WordRecord) -> None:
        for index, letter in enumerate(word.answer):
            row = word.row - 1 + (index if word.direction == "down" else 0)
            col = word.col - 1 + (index if word.direction == "across" else 0)
            visible[row][col] = letter
