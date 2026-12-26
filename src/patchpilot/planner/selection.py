"""Freeze only visible evidence so offline selectors cannot see judge labels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class VisibleCandidate:
    candidate_id: str
    content_hash: str
    applicable: bool
    verified: bool
    pass_ratio: float
    files: int
    lines: int

    @classmethod
    def capture(cls, patch):
        result = patch.full or patch.screen
        return cls(patch.patch_id, patch.content_hash, patch.applicable,
                   patch.test_passed, result.pass_ratio if result else 0.0,
                   len(patch.changed_files), patch.diff.count("\n"))

    def legacy_score(self):
        # Original weights and size penalty, retained for offline comparison.
        return (0.6 * self.pass_ratio + 0.25 / (1 + max(1, self.lines) / 40)
                + 0.15 / (1 + self.files))


def select(pool, strategy="verified") -> Optional[str]:
    """Input order breaks ties. Only verified selection is used for delivery."""
    valid = [item for item in pool if item.applicable]
    if strategy == "first":
        winner = next(iter(valid), None)
    elif strategy == "weighted":
        winner = max(valid, key=VisibleCandidate.legacy_score, default=None)
    elif strategy == "verified":
        winner = min((item for item in valid if item.verified),
                     key=lambda item: (item.files, item.lines), default=None)
    else:
        raise ValueError(f"Unknown selection strategy: {strategy}")
    return winner.candidate_id if winner else None
