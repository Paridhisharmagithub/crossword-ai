from __future__ import annotations

from collections import Counter, deque
from itertools import combinations

from ..models.schemas import WordCandidate


def intersection_weight(left: str, right: str) -> float:
    """Score usable crossing options, including repeated-letter opportunities."""
    left_counts, right_counts = Counter(left), Counter(right)
    common = set(left_counts) & set(right_counts)
    if not common:
        return 0.0
    match_pairs = sum(left_counts[letter] * right_counts[letter] for letter in common)
    distinct_letters = len(common)
    # Reward several different crossing letters; cap repeated-letter inflation.
    return min(7.0, distinct_letters * 1.35 + min(match_pairs, 8) * .35)


def build_compatibility_graph(candidates: list[WordCandidate]) -> dict:
    nodes = {candidate.candidate_id: candidate.answer for candidate in candidates}
    edges = []
    adjacency = {candidate_id: set() for candidate_id in nodes}
    for left, right in combinations(candidates, 2):
        weight = intersection_weight(left.answer, right.answer)
        if weight > 0:
            adjacency[left.candidate_id].add(right.candidate_id)
            adjacency[right.candidate_id].add(left.candidate_id)
            edges.append({"left": left.candidate_id, "right": right.candidate_id, "weight": round(weight, 3)})
    components = []
    unseen = set(nodes)
    while unseen:
        start = unseen.pop()
        component, queue = {start}, deque([start])
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current] & unseen:
                unseen.remove(neighbor)
                component.add(neighbor)
                queue.append(neighbor)
        components.append(sorted(component))
    return {"nodes": nodes, "edges": edges, "adjacency": adjacency, "components": components}


def rank_connected_subsets(candidates: list[WordCandidate], required: int = 8, limit: int = 32, beam_width: int = 180) -> list[list[WordCandidate]]:
    """Beam-select connected subsets, rewarding answer quality and diversity."""
    graph = build_compatibility_graph(candidates)
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    edge_weight = {(edge["left"], edge["right"]): edge["weight"] for edge in graph["edges"]}
    edge_weight.update({(right, left): weight for (left, right), weight in list(edge_weight.items())})

    def subset_score(ids: tuple[str, ...]) -> float:
        subset = [by_id[value] for value in ids]
        crossing = sum(edge_weight.get((left, right), 0.0) for left, right in combinations(ids, 2))
        topics = len({candidate.topic for candidate in subset})
        sources = Counter(candidate.source_id for candidate in subset)
        source_penalty = sum(max(0, count - 2) * .35 for count in sources.values())
        topic_counts = Counter(candidate.topic for candidate in subset)
        topic_balance = sum(min(count, 3) * .10 - max(0, count - 4) * .16 for count in topic_counts.values())
        personas = ("sports_fan", "entertainment_fan", "current_affairs_fan")
        accessible = {
            persona_id: sum(
                candidate.accessibility.get(persona_id, "unavailable_full_text")
                in {"headline", "full_article"}
                for candidate in subset
            )
            for persona_id in personas
        }
        # Reward up to six accessible clues and softly penalize over-concentration
        # beyond the assignment's 5-6 word accessibility target.
        accessibility_score = sum(
            min(count, 6) * .24 - max(0, count - 6) * .30
            for count in accessible.values()
        )
        quality = sum(candidate.selection_score for candidate in subset)
        length_spread = len({len(candidate.answer) for candidate in subset})
        return quality + crossing * .12 + topics * .65 + topic_balance + accessibility_score + length_spread * .08 - source_penalty

    beam: list[tuple[str, ...]] = [(candidate.candidate_id,) for candidate in candidates]
    for _depth in range(1, required):
        expanded: dict[tuple[str, ...], float] = {}
        for state in beam:
            connected = set().union(*(graph["adjacency"][candidate_id] for candidate_id in state)) - set(state)
            for candidate_id in connected:
                key = tuple(sorted((*state, candidate_id)))
                expanded[key] = subset_score(key)
        beam = [state for state, _score in sorted(expanded.items(), key=lambda item: item[1], reverse=True)[:beam_width]]
        if not beam:
            return []
    final = sorted(beam, key=subset_score, reverse=True)[:limit]
    return [[by_id[candidate_id] for candidate_id in subset] for subset in final]

