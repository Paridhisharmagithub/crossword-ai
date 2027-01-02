from __future__ import annotations

from crossword_agent.models.schemas import NewsArticle, PlayerPersona, WordRecord
from crossword_agent.players.game_engine import GameEngine
from crossword_agent.players.information_access import build_player_news_view
from crossword_agent.players.player_agent import PlayerAgent, RuleBasedPlayer
from crossword_agent.players.validation import validate_play_results


class SequencePlayer:
    def __init__(self, guesses):
        self.guesses = list(guesses)
        self.views = []

    def choose(self, persona, game_view):
        self.views.append(game_view)
        if self.guesses:
            return self.guesses.pop(0)
        first = next((word for word in game_view["words"] if (word["id"], "") not in {
            (attempt["word_id"], attempt["guess"]) for attempt in game_view["previous_attempts"]
        }), None)
        return (first["id"], "") if first else ("", "")


def fixture_data():
    grid = ["A########", "B########", "C########"] + ["#########"] * 6
    words = [WordRecord("1D", "down", 1, 1, "ABC", "Three-letter example answer", "sports", {"title": "Sports story", "url": "https://example.com/s", "published_date": "2026-12-30"})]
    articles = [
        NewsArticle("sports1", "Sports Story", "https://example.com/s", "2026-12-30", "sports", "Sports headline", "Sports full text", True, True),
        NewsArticle("film1", "Film Story", "https://example.com/f", "2026-12-30", "entertainment", "Film headline", "Film full text", True, True),
    ]
    return grid, words, articles


def test_full_article_access_is_restricted_but_all_headlines_are_shared():
    _grid, _words, articles = fixture_data()
    sports = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    view = build_player_news_view(articles, sports)
    assert len(view["headlines"]) == 2
    assert all(set(item) == {"source_id", "title", "headline"} for item in view["headlines"])
    assert view["full_articles"] == [{"source_id": "sports1", "title": "Sports Story", "full_text": "Sports full text"}]
    assert all(set(item) == {"source_id", "title", "full_text"} for item in view["full_articles"])
    assert "film1" not in {item["source_id"] for item in view["full_articles"]}
    assert "Film full text" not in str(view)


def test_player_gives_up_at_consecutive_miss_limit_and_makes_no_later_attempt():
    grid, words, articles = fixture_data()
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    player = SequencePlayer([("1D", "XYZ"), ("1D", "DEF"), ("1D", "ZZZ"), ("1D", "ABC")])
    result = GameEngine(player, max_turns=10).play(grid, words, articles, persona)
    assert len(result.attempts) == 3
    assert result.gave_up is True
    assert result.words_solved == 0


def test_correct_guess_resets_consecutive_misses():
    grid, words, articles = fixture_data()
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    player = SequencePlayer([("1D", "XYZ"), ("1D", "ABC")])
    result = GameEngine(player, max_turns=10).play(grid, words, articles, persona)
    assert result.gave_up is False
    assert result.words_solved == 1
    assert result.attempts[-1].correct is True


def test_public_game_view_has_no_private_word_fields_or_answer_key():
    grid, words, articles = fixture_data()
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    player = SequencePlayer([("1D", "XYZ")])
    GameEngine(player).play(grid, words, articles, persona)
    view = player.views[0]
    assert all(set(word) == {"id", "direction", "length", "clue", "pattern"} for word in view["words"])
    assert "ABC" not in str(view)
    assert "candidate_id" not in str(view)
    assert "'source':" not in str(view)


def test_player_plan_is_one_call_full_text_and_evidence_checked():
    grid, words, articles = fixture_data()
    articles[0].full_text = "SPORTS ARTICLE " + ("complete text " * 600)
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)

    class PlanLLM:
        def __init__(self): self.calls = []
        def complete_json(self, system, user, max_tokens=3000):
            self.calls.append((system, user, max_tokens))
            assert "complete text " * 600 in user
            assert "Film full text" not in user
            assert "ABC" not in user
            return {"play_plan": [{"word_id": "1D", "priority": 1, "guesses": [
                {"answer": "ABC", "confidence": .9, "evidence_source_id": "sports1", "evidence_scope": "full_article", "evidence_quote": "A paraphrase that is not an exact quote"},
                {"answer": "XYZ", "confidence": .2, "evidence_source_id": "sports1", "evidence_scope": "headline", "evidence_quote": "Sports headline"},
            ]}]}

    llm = PlanLLM()
    player = PlayerAgent(llm)
    result = GameEngine(player).play(grid, words, articles, persona)
    assert len(llm.calls) == 1
    assert result.words_solved == 1
    assert player.last_diagnostics["hypotheses_accepted"] == 2
    assert player.last_diagnostics["plan"][0]["guesses"][0]["evidence_quote_matches_source"] is False


def test_inaccessible_full_article_source_id_is_rejected():
    grid, words, articles = fixture_data()
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)

    class BadEvidenceLLM:
        def complete_json(self, *_args, **_kwargs):
            return {"play_plan": [{"word_id": "1D", "priority": 1, "guesses": [
                {"answer": "ABC", "confidence": 1, "evidence_source_id": "film1", "evidence_scope": "full_article", "evidence_quote": "Film full text"}
            ]}]}

    player = PlayerAgent(BadEvidenceLLM())
    engine = GameEngine(player)
    result = engine.play(grid, words, articles, persona)
    assert result.words_solved == 0
    assert player.last_diagnostics["rejected_items"][0]["reason"] == "source_scope_mismatch"
    assert validate_play_results(
        __import__("crossword_agent.models.schemas", fromlist=["Puzzle"]).Puzzle("p", "2026-12-30", grid, words, [result]),
        [persona], articles, [engine.last_diagnostics],
    )


def test_plan_reconsiders_alternative_after_crossing_changes():
    grid = ["ACT######", "#A#######", "#T#######"] + ["#########"] * 6
    words = [
        WordRecord("1A", "across", 1, 1, "ACT", "An action", "sports", {"title": "Story", "url": "https://e.test", "published_date": "2026-12-30"}),
        WordRecord("2D", "down", 1, 2, "CAT", "A pet", "sports", {"title": "Story", "url": "https://e.test", "published_date": "2026-12-30"}),
    ]
    articles = [NewsArticle("s", "Story", "https://e.test", "2026-12-30", "sports", "Evidence headline", "Evidence body", True, True)]
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)

    class PlanPlayer:
        last_diagnostics = {}
        def prepare_session(self, _persona, _view):
            return [
                {"word_id": "2D", "priority": 1, "guesses": [
                    {"answer": "CUT", "confidence": .9, "evidence_type": "headline", "evidence_title": "Story", "evidence_quote": "Evidence headline"},
                    {"answer": "CAT", "confidence": .8, "evidence_type": "headline", "evidence_title": "Story", "evidence_quote": "Evidence headline"},
                ]},
                {"word_id": "1A", "priority": 2, "guesses": [
                    {"answer": "ACT", "confidence": .9, "evidence_type": "headline", "evidence_title": "Story", "evidence_quote": "Evidence headline"}
                ]},
            ]

    result = GameEngine(PlanPlayer()).play(grid, words, articles, persona)
    assert [item.guess for item in result.attempts] == ["CUT", "ACT", "CAT"]
    assert result.words_solved == 2


def test_priority_ties_try_confident_valid_hypothesis_before_blank_clue():
    grid = ["A###DEF##", "B########", "C########"] + ["#########"] * 6
    words = [
        WordRecord("1D", "down", 1, 1, "ABC", "First clue", "sports", {"title": "Story", "url": "https://example.com", "published_date": "2026-12-30"}),
        WordRecord("2A", "across", 1, 5, "DEF", "Second clue", "sports", {"title": "Story", "url": "https://example.com", "published_date": "2026-12-30"}),
    ]
    articles = [NewsArticle("sports1", "Story", "https://example.com", "2026-12-30", "sports", "Public headline", "Full text", True, True)]
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)

    class TiedPlan:
        def prepare_session(self, *_args):
            return [
                {"word_id": "1D", "priority": 1, "confidence": .2, "guesses": []},
                {"word_id": "2A", "priority": 1, "confidence": .95, "guesses": [{"answer": "DEF", "confidence": .95}]},
            ]

    result = GameEngine(TiedPlan()).play(grid, words, articles, persona)
    assert result.attempts[0].word == "2A"
    assert result.attempts[0].correct


def test_plan_order_uses_confidence_then_alternative_count_for_ties():
    grid = ["A###DEF##", "B########", "C########"] + ["#########"] * 6
    words = [
        WordRecord("1D", "down", 1, 1, "ABC", "First clue", "sports", {"title": "Story", "url": "https://example.com", "published_date": "2026-12-30"}),
        WordRecord("2A", "across", 1, 5, "DEF", "Second clue", "sports", {"title": "Story", "url": "https://example.com", "published_date": "2026-12-30"}),
    ]
    articles = [NewsArticle("sports1", "Story", "https://example.com", "2026-12-30", "sports", "Public headline", "Full text", True, True)]
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    class TiedPlan:
        def prepare_session(self, *_args):
            return [
                {"word_id": "1D", "priority": 1, "guesses": [{"answer": "ABC", "confidence": .5}, {"answer": "XYZ", "confidence": .4}]},
                {"word_id": "2A", "priority": 1, "guesses": [{"answer": "DEF", "confidence": .8}]},
            ]
    result = GameEngine(TiedPlan()).play(grid, words, articles, persona)
    assert result.attempts[0].word == "2A"


def test_rule_player_does_not_repeat_wrong_guess():
    grid, words, articles = fixture_data()
    persona = PlayerPersona("sports_fan", "Sports fan", ("sports",), 3)
    player = RuleBasedPlayer()
    first = {"words": [{"id": "1D", "length": 3, "pattern": "...", "clue": "Story"}], "solved_word_ids": [], "previous_attempts": [], "news": {"headlines": [{"headline": "ABC sports", "title": "Story"}], "full_articles": []}}
    word_id, guess = player.choose(persona, first)
    view = {**first, "previous_attempts": [{"word_id": word_id, "guess": guess, "was_correct": False}]}
    second_id, second_guess = player.choose(persona, view)
    assert (second_id, second_guess) != (word_id, guess)
