from __future__ import annotations

from crossword_agent.creator.clue_generator import ClueGenerator
from crossword_agent.creator.evidence_verifier import EvidenceVerifier
from crossword_agent.models.schemas import NewsArticle, WordCandidate


class ClueLLM:
    def complete_json(self, system_prompt, user_prompt, max_tokens=1000):
        assert '"clues"' in system_prompt
        return {"clues": [{"candidate_id": "article1_ACTOR", "clue": "Performer appearing in the new drama", "headline_answerable": True}]}


class VerificationLLM:
    def complete_json(self, system_prompt, user_prompt, max_tokens=1000):
        assert '"verifications"' in system_prompt
        return {"verifications": [{"candidate_id": "article1_ACTOR", "supported": True, "headline_answerable": False, "reason": "The clue requires article body context."}]}


class BrokenLLM:
    def complete_json(self, system_prompt, user_prompt, max_tokens=1000):
        raise RuntimeError("simulated Gemini response failure")


def _article():
    return NewsArticle(
        article_id="article1",
        title="Actor joins new drama production",
        url="https://example.com/story",
        published_date="2026-12-26",
        topic="entertainment",
        headline="Actor joins new drama production",
        full_text="The actor joins a new drama production this week.",
        full_text_available=True,
        date_verified=True,
        date_source="test",
    )


def _candidate():
    return WordCandidate(
        candidate_id="article1_ACTOR",
        answer="ACTOR",
        topic="entertainment",
        clue="",
        source_id="article1",
        source_title="Actor joins new drama production",
        source_url="https://example.com/story",
        published_date="2026-12-26",
        evidence_quote="The actor joins a new drama production this week.",
        fact="An actor joins a new production.",
        recognizability=0.9,
        verification_passed=True,
    )


def test_clue_generator_uses_explicit_clues_wrapper():
    candidate = _candidate()
    generator = ClueGenerator(ClueLLM(), batch_size=4)
    generator.generate([candidate], {"article1": _article()}, {"clue_directness": {"entertainment": 0.7}})
    assert candidate.clue == "Performer appearing in the new drama"
    assert generator.last_report["clues_assigned"] == 1
    assert not generator.last_report["missing_clues"]


def test_semantic_verifier_uses_explicit_verifications_wrapper():
    candidate = _candidate()
    candidate.clue = "Performer appearing in the new drama"
    verifier = EvidenceVerifier(VerificationLLM())
    result = verifier.verify_clues([candidate], {"article1": _article()})
    assert result == [candidate]
    assert verifier.last_clue_report["semantic_supported"] == 1
    # The answer appears in this headline, but the verifier says this clue needs body context.
    assert candidate.headline_answerable is False


def test_semantic_verifier_surfaces_api_errors_instead_of_silently_rejecting_all():
    candidate = _candidate()
    candidate.clue = "Performer appearing in the new drama"
    verifier = EvidenceVerifier(BrokenLLM())
    try:
        verifier.verify_clues([candidate], {"article1": _article()})
    except RuntimeError as exc:
        assert "Semantic clue verification API call failed" in str(exc)
        assert verifier.last_clue_report["api_errors"]
    else:
        raise AssertionError("Expected API failures to be surfaced")
