"""Confidence-weighted propagation over the resolved call graph."""
from __future__ import annotations

from collections import defaultdict


def walk(graph, restart, reverse=False, damping=0.85, tolerance=1e-8):
    """Sparse personalized PageRank with dangling mass returned to the seeds."""
    edges = graph.pred if reverse else graph.succ
    transitions = {}
    current = restart.copy()
    for _ in range(100):
        following = defaultdict(float)
        teleport = 1 - damping
        for node, mass in current.items():
            if node not in transitions:
                neighbors = edges[node] if node in edges else {}
                total = sum(data["weight"] for data in neighbors.values())
                transitions[node] = [(n, neighbors[n]["weight"] / total) for n in sorted(neighbors)
                                     if neighbors[n]["weight"] > 0]
            links = transitions[node]
            if not links:
                teleport += damping * mass
            for target, weight in links:
                following[target] += damping * mass * weight
        for node, value in restart.items():
            following[node] += teleport * value
        delta = sum(abs(value - current.get(node, 0)) for node, value in following.items())
        current = following
        if delta < tolerance:
            break
    return current


def rerank(ranking, graph, strategy, caller_depth, callee_depth):
    scores = ranking.scores
    total = sum(scores.values())
    if strategy == "lexical" or not total:
        return scores, {}
    restart = {name: value / total for name, value in scores.items() if value > 0}
    sources = {}
    combined = restart.copy()
    if strategy == "fixed":
        for seed in list(restart)[:5]:
            for neighbor in sorted(graph.neighborhood(seed, caller_depth, callee_depth)):
                if neighbor not in restart:
                    combined[neighbor] = max(combined.get(neighbor, 0), restart[seed] * 0.5)
                    sources[neighbor] = "fixed"
    elif strategy == "graph":
        forward = walk(graph.graph, restart)
        reverse = walk(graph.graph, restart, reverse=True)
        for node in sorted(forward.keys() | reverse.keys()):
            f, r = forward.get(node, 0), reverse.get(node, 0)
            combined[node] = (f + r) / 2
            if node not in restart:
                sources[node] = "callee" if f >= r else "caller"
    else:
        raise ValueError(f"Unknown localization strategy: {strategy}")
    # Protect the best lexical anchor from high-degree utilities.
    anchor = next(iter(restart))
    ordered = sorted(combined, key=lambda n: (n != anchor, -combined[n], n))
    return {name: combined[name] for name in ordered}, sources
