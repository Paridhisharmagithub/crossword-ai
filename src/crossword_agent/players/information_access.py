from __future__ import annotations

from ..models.schemas import NewsArticle, PlayerPersona


def build_player_news_view(articles: list[NewsArticle], persona: PlayerPersona) -> dict:
    """Return headlines for all stories and full text only for the persona's topics."""
    headlines = []
    full_articles = []
    for article in articles:
        headlines.append({"headline": article.headline, "title": article.title})
        if article.topic in persona.allowed_full_article_topics and article.full_text_available:
            full_articles.append({"title": article.title, "text": article.full_text})
    return {"headlines": headlines, "full_articles": full_articles}
