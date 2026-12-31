from __future__ import annotations

from ..models.schemas import Attempt, NewsArticle, PlayResult, PlayerPersona, WordRecord
from ..utils import normalize_answer
from .information_access import build_player_news_view


class GameEngine:
    def __init__(self, player, max_turns: int = 64):
        self.player = player
        self.max_turns = max_turns

    def play(self, grid: list[str], words: list[WordRecord], articles: list[NewsArticle], persona: PlayerPersona) -> PlayResult:
        answer_by_id = {word.id: word.answer for word in words}
        word_by_id = {word.id: word for word in words}
        size = len(grid)
        visible = [["#" if grid[r][c] == "#" else "." for c in range(size)] for r in range(size)]
        solved: set[str] = set()
        attempts: list[Attempt] = []
        miss_streak = 0
        news_view = build_player_news_view(articles, persona)
        # LLM players read permitted full texts once per puzzle and retain only compact
        # session-local notes. Raw full texts are not repeated in every turn prompt.
        session_notes = None
        turn_news_view = news_view
        if hasattr(self.player, "prepare_session"):
            session_notes = self.player.prepare_session(persona, news_view)
            turn_news_view = {"headlines": news_view["headlines"], "full_articles": []}

        for _turn in range(self.max_turns):
            if len(solved) == len(words) or miss_streak >= persona.miss_limit:
                break
            public_words = []
            for word in words:
                if word.id in solved:
                    continue
                pattern = "".join(visible[word.row - 1][word.col - 1 + index] if word.direction == "across" else visible[word.row - 1 + index][word.col - 1] for index in range(len(word.answer)))
                public_words.append(
                    {
                        "id": word.id,
                        "direction": word.direction,
                        "length": len(word.answer),
                        "clue": word.clue,
                        "pattern": pattern,
                    }
                )
            previous_attempts = [
                {"word_id": attempt.word, "guess": attempt.guess, "was_correct": attempt.correct}
                for attempt in attempts
            ]
            game_view = {
                "visible_grid": ["".join(row) for row in visible],
                "words": public_words,
                "solved_word_ids": sorted(solved),
                "previous_attempts": previous_attempts,
                "consecutive_misses": miss_streak,
                "news": turn_news_view,
                "session_notes": session_notes,
            }
            word_id, guess = self.player.choose(persona, game_view)
            word_id = str(word_id).upper()
            if word_id not in word_by_id or word_id in solved:
                word_id = public_words[0]["id"]
                guess = ""
            guess = normalize_answer(guess)
            target = answer_by_id[word_id]
            correct = bool(guess) and guess == target
            word = word_by_id[word_id]
            attempts.append(
                Attempt(
                    word=word_id,
                    guess=guess,
                    correct=correct,
                    topic=word.topic,
                    headline_supported=word.headline_supported,
                )
            )
            if correct:
                solved.add(word_id)
                miss_streak = 0
                self._reveal(visible, word)
            else:
                miss_streak += 1

        return PlayResult(
            persona=persona.persona_id,
            attempts=attempts,
            gave_up=miss_streak >= persona.miss_limit,
            words_solved=len(solved),
        )

    @staticmethod
    def _reveal(visible: list[list[str]], word: WordRecord) -> None:
        for index, letter in enumerate(word.answer):
            row = word.row - 1 + (index if word.direction == "down" else 0)
            col = word.col - 1 + (index if word.direction == "across" else 0)
            visible[row][col] = letter
