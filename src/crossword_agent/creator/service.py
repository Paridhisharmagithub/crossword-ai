from __future__ import annotations

from ..llm import OpenAICompatibleClient
from ..models.schemas import CreatorPolicy, NewsArticle, WordCandidate
from .candidate_generator import CandidateGenerator
from .candidate_selector import CandidateSelector
from .clue_generator import ClueGenerator
from .evidence_verifier import EvidenceVerifier


class CreatorService:
    def __init__(self, llm: OpenAICompatibleClient, batch_size: int = 5, candidate_pool_size: int = 35):
        self.generator = CandidateGenerator(llm, batch_size=batch_size)
        self.clue_generator = ClueGenerator(llm)
        self.verifier = EvidenceVerifier(llm)
        self.selector = CandidateSelector()
        self.candidate_pool_size = candidate_pool_size

    def create_candidates(self, articles: list[NewsArticle], news_date: str, policy: CreatorPolicy) -> list[WordCandidate]:
        generated = self.generator.generate(articles, news_date)
        if len(generated) < 8:
            raise RuntimeError(f"LLM extracted only {len(generated)} candidates; at least 8 are required.")
        article_map = {article.article_id: article for article in articles}
        source_verified = self.verifier.verify_sources(generated, article_map, news_date)
        ranked = self.selector.score(source_verified, policy)
        if len(ranked) < 8:
            raise RuntimeError(f"Only {len(ranked)} answer candidates passed source verification; collect more articles.")
        # Generate and semantically review clues only for the best candidate pool, keeping API use bounded.
        pool = ranked[: self.candidate_pool_size]
        self.clue_generator.generate(pool, article_map, policy.to_dict())
        clue_verified = self.verifier.verify_clues(pool, article_map)
        selected = self.selector.score(clue_verified, policy)
        if len(selected) < 8:
            raise RuntimeError(
                f"Only {len(selected)} answer/clue pairs passed verification; collect more date-verified articles. "
                "The system will not invent answers or weaken the source/date rules."
            )
        return selected
