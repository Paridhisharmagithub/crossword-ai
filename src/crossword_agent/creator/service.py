from __future__ import annotations

from ..llm import OpenAICompatibleClient
from ..models.schemas import CreatorPolicy, NewsArticle, WordCandidate
from .candidate_generator import CandidateGenerator
from .candidate_selector import CandidateSelector
from .clue_generator import ClueGenerator
from .evidence_verifier import EvidenceVerifier


class CreatorService:
    def __init__(self, llm: OpenAICompatibleClient, batch_size: int = 4, candidate_pool_size: int = 30, article_text_chars: int = 1400, candidate_max_tokens: int = 1400, clue_batch_size: int = 4, verification_batch_size: int = 4):
        self.generator = CandidateGenerator(llm, batch_size=batch_size, article_text_chars=article_text_chars, max_tokens=candidate_max_tokens)
        self.clue_generator = ClueGenerator(llm, batch_size=clue_batch_size)
        self.verifier = EvidenceVerifier(llm, batch_size=verification_batch_size)
        self.selector = CandidateSelector()
        self.candidate_pool_size = candidate_pool_size
        self.last_diagnostics: dict = {}

    def create_candidates(self, articles: list[NewsArticle], news_date: str, policy: CreatorPolicy) -> list[WordCandidate]:
        generated = self.generator.generate(articles, news_date)
        article_map = {article.article_id: article for article in articles}
        if len(generated) < 8:
            self.last_diagnostics = {
                "news_date": news_date,
                "article_count": len(articles),
                "generated_candidate_count": len(generated),
                "stage": "candidate_generation",
                "message": "The LLM returned fewer than eight distinct candidates.",
            }
            raise RuntimeError(
                f"LLM generated only {len(generated)} distinct candidates from {len(articles)} articles; "
                "at least 8 are required. Increase verified article coverage or inspect model output."
            )
        source_verified = self.verifier.verify_sources(generated, article_map, news_date)
        ranked = self.selector.score(source_verified, policy)
        self.last_diagnostics = {
            "news_date": news_date,
            "article_count": len(articles),
            "generation": {
                "generated_candidates": len(generated),
                **self.generator.last_report,
            },
            "source_verification": self.verifier.last_source_report,
            "selection": self.selector.last_report,
        }
        if len(ranked) < 8:
            source_report = self.verifier.last_source_report
            selection_report = self.selector.last_report
            raise RuntimeError(
                "Not enough eligible answer candidates for an eight-word crossword. "
                f"Generated={len(generated)}, source_verified={len(source_verified)}, "
                f"eligible_after_familiarity_and_deduplication={len(ranked)}; "
                f"below_familiarity_threshold={selection_report.get('below_familiarity_threshold', 0)}, "
                f"duplicate_answers={selection_report.get('duplicate_answers_rejected', 0)}, "
                f"source_rejections={source_report.get('rejection_reasons', {})}. "
                "Do not weaken publication-date or evidence checks; collect more distinct, date-verified articles."
            )
        # Generate and semantically review clues only for the best candidate pool, keeping API use bounded.
        pool = self.selector.crossword_pool(ranked, self.candidate_pool_size)
        self.last_diagnostics["selection"] = self.selector.last_report
        try:
            self.clue_generator.generate(pool, article_map, policy.to_dict())
            clue_verified = self.verifier.verify_clues(pool, article_map)
        except Exception:
            self.last_diagnostics["clue_generation"] = self.clue_generator.last_report
            self.last_diagnostics["clue_verification"] = self.verifier.last_clue_report
            raise
        selected = self.selector.score(clue_verified, policy)
        self.last_diagnostics["selection_after_clue_verification"] = self.selector.last_report
        self.last_diagnostics["clue_generation"] = self.clue_generator.last_report
        self.last_diagnostics["clue_verification"] = self.verifier.last_clue_report
        self.last_diagnostics["clue_verification"].update({
            "clue_candidates_reviewed": len(pool),
            "clue_pairs_verified": len(clue_verified),
            "final_selected_candidates": len(selected),
        })
        if len(selected) < 8:
            raise RuntimeError(
                f"Only {len(selected)} answer/clue pairs passed verification. "
                f"Clues assigned={self.clue_generator.last_report.get('clues_assigned', 0)}; "
                f"deterministic clue rejections={self.verifier.last_clue_report.get('deterministic_rejections', {})}; "
                f"semantic supported={self.verifier.last_clue_report.get('semantic_supported', 0)}; "
                f"semantic rejected={self.verifier.last_clue_report.get('semantic_rejected', 0)}; "
                f"missing verdicts={len(self.verifier.last_clue_report.get('missing_verdicts', []))}; "
                f"API errors={len(self.verifier.last_clue_report.get('api_errors', []))}. "
                "Inspect candidate_diagnostics.json for details. The system will not invent answers or weaken source/date rules."
            )
        return selected
