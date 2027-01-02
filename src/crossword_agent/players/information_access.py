from __future__ import annotations

from ..models.schemas import NewsArticle, PlayerPersona, WordRecord


def build_player_news_view(articles: list[NewsArticle], persona: PlayerPersona, max_articles: int = 24) -> dict:
    """Return headlines for all stories and full text only for the persona's topics."""
    headlines = []
    full_articles = []
    for article in articles:
        headlines.append({
            "source_id": article.article_id,
            "title": article.title,
            "headline": article.headline,
        })
        if article.topic in persona.allowed_full_article_topics and article.full_text_available and len(full_articles) < max_articles:
            full_articles.append({
                "source_id": article.article_id,
                "title": article.title,
                "full_text": article.full_text,
            })
    return {"headlines": headlines, "full_articles": full_articles}


def build_public_game_view(
    grid: list[str], words: list[WordRecord], visible: list[list[str]], solved: set[str],
    previous_attempts: list[dict], miss_streak: int, news_view: dict,
) -> dict:
    """Explicit allowlist: no source mapping, candidate metadata, or answers."""
    public_words = []
    for word in words:
        if word.id in solved:
            continue
        pattern = "".join(
            visible[word.row - 1][word.col - 1 + index]
            if word.direction == "across" else visible[word.row - 1 + index][word.col - 1]
            for index in range(len(word.answer))
        )
        public_words.append({"id": word.id, "direction": word.direction, "length": len(word.answer), "clue": word.clue, "pattern": pattern})
    return {
        "visible_grid": ["".join(row) for row in visible],
        "words": public_words,
        "solved_word_ids": sorted(solved),
        "previous_attempts": [dict(item) for item in previous_attempts],
        "consecutive_misses": miss_streak,
        "news": news_view,
    }
