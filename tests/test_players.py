from __future__ import annotations

from crossword_agent.models.schemas import NewsArticle, PlayerPersona, WordRecord
from crossword_agent.players.game_engine import GameEngine
from crossword_agent.players.information_access import build_player_news_view


class SequencePlayer:
    def __init__(self, guesses):
        self.guesses = list(guesses)
        self.views = []

    def choose(self, persona, game_view):
        self.views.append(game_view)
        if self.guesses:
            return self.guesses.pop(0)
        first = next(word for word in game_view["words"] if word["id"] not in game_view["solved_word_ids"])
        return first["id"], ""


def fixture_data():
    grid = [
        "A########",
        "B########",
        "C########",
    ] + ["#########"] * 6
    words = [
        WordRecord("1D", "down", 1, 1, "ABC", "Three-letter example answer", "sports", {"title": "Sports story", "url": "https://example.com/s", "published_date": "2026-12-30"}),
    ]
    articles = [
        NewsArticle("sports1", "Sports Story", "https://example.com/s", "2026-12-30", "sports", "Sports headline", "Sports full text", True, True),
        NewsArticle("film1", "Film Story", "https://example.com/f", "2026-12-30", "entertainment", "Film headline", "Film full text", True, True),
    ]
    return grid, words, articles


def test_full_article_access_is_restricted():
    _grid, _words, articles = fixture_data()
    sports = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    view = build_player_news_view(articles, sports)
    assert len(view["headlines"]) == 2
    assert [item["title"] for item in view["full_articles"]] == ["Sports Story"]
    assert "Film full text" not in str(view)


def test_player_gives_up_after_exact_consecutive_miss_limit():
    grid, words, articles = fixture_data()
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    player = SequencePlayer([("1D", "XYZ"), ("1D", ""), ("1D", "ZZZ")])
    result = GameEngine(player, max_turns=10).play(grid, words, articles, persona)
    assert len(result.attempts) == 3
    assert result.gave_up is True
    assert result.words_solved == 0


def test_correct_guess_resets_consecutive_miss_streak():
    grid, words, articles = fixture_data()
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    player = SequencePlayer([("1D", "XYZ"), ("1D", "ABC")])
    result = GameEngine(player, max_turns=10).play(grid, words, articles, persona)
    assert result.gave_up is False
    assert result.words_solved == 1
    assert result.attempts[-1].correct is True


def test_player_view_never_contains_answer_key():
    grid, words, articles = fixture_data()
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    player = SequencePlayer([("1D", "ABC")])
    GameEngine(player).play(grid, words, articles, persona)
    view = player.views[0]
    assert all("answer" not in word for word in view["words"])
    assert "ABC" not in str(view)


def test_player_session_summarizes_permitted_articles_in_bounded_batches():
    from crossword_agent.players.player_agent import PlayerAgent

    class NotesLLM:
        def __init__(self):
            self.prompts = []

        def complete_json(self, system_prompt, user_prompt, max_tokens=3000):
            self.prompts.append(user_prompt)
            return {"notes": [{"article_title": f"batch-{len(self.prompts)}", "key_facts": ["fact"]}]}

    llm = NotesLLM()
    agent = PlayerAgent(llm)
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    news_view = {
        "headlines": [],
        "full_articles": [{"title": f"Story {i}", "text": "x" * 5000} for i in range(11)],
    }
    notes = agent.prepare_session(persona, news_view)
    assert len(llm.prompts) == 3  # five articles per request, with the final one-item batch
    assert len(notes) == 3
    assert all(len(prompt) < 30000 for prompt in llm.prompts)
