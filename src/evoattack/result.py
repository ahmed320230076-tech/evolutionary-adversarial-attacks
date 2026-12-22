"""What every per-image attack returns."""

from dataclasses import dataclass

import numpy as np


@dataclass
class AttackResult:
    adv: np.ndarray  # (n, d); the clean image where the attack failed
    success: np.ndarray  # (n,) bool
    queries: np.ndarray  # (n,) every query spent on the image
    first_success_query: np.ndarray  # (n,) 1-based; -1 if never
    first_success_l2: np.ndarray  # (n,) L2 of that first success; nan if never
    history: list  # per image: best margin in each generation (GA only)


class Tracker:
    """Per-image bookkeeping shared by all the attacks."""

    def __init__(self, X: np.ndarray):
        n = len(X)
        self.X = X
        self.adv = X.copy()
        self.success = np.zeros(n, dtype=bool)
        self.best_l2 = np.full(n, np.inf)
        self.queries = np.zeros(n, dtype=int)
        self.first_q = np.full(n, -1, dtype=int)
        self.first_l2 = np.full(n, np.nan)
        self.history = [[] for _ in range(n)]

    def record(self, i: int, candidates: np.ndarray, margins: np.ndarray) -> None:
        """Count one batch of queries for image i and note the first success in it."""
        hits = np.where(margins < 0)[0]
        if len(hits) and self.first_q[i] < 0:
            j = hits[0]
            self.first_q[i] = self.queries[i] + j + 1
            self.first_l2[i] = np.linalg.norm(candidates[j] - self.X[i])
        self.queries[i] += len(candidates)

    def keep(self, i: int, image: np.ndarray, l2: float) -> None:
        self.adv[i], self.best_l2[i], self.success[i] = image, l2, True

    def result(self) -> AttackResult:
        return AttackResult(
            self.adv, self.success, self.queries, self.first_q, self.first_l2, self.history
        )
