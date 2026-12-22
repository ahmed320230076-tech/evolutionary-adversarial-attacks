"""Genetic algorithm attack: one perturbation vector per image, evolved from probabilities only.

Each image has its own random generator and draws from it in the same order as the course
notebook. The images are stacked so the model is called once per generation instead of once per
image per generation.
"""

import numpy as np

from .config import GAConfig
from .metrics import margin
from .result import AttackResult, Tracker


def ga_attack(
    target, X, y, eps: float, cfg: GAConfig | None = None, seed: int = 42, ids=None
) -> AttackResult:
    """Attack every row of X. Image i uses the generator seeded with seed + ids[i] (default i)."""
    cfg = cfg or GAConfig()
    n, d = X.shape
    ids = range(n) if ids is None else ids
    rngs = [np.random.default_rng(seed + int(i)) for i in ids]
    pop, sigma = cfg.pop, cfg.sigma * eps
    track = Tracker(X)
    best = [None] * n  # best successful perturbation so far
    stale = [0] * n
    fit = [None] * n
    m = [None] * n
    l2 = [None] * n

    def evaluate(P, active):
        xs = [np.clip(X[i] + P[i], 0, 1) for i in active]
        probs = target.proba(np.concatenate(xs)).reshape(len(active), pop, -1)  # only model access
        for xi, p, i in zip(xs, probs, active):
            m[i] = margin(p, y[i])
            l2[i] = np.linalg.norm(xi - X[i], axis=1)
            fooled = best[i] is not None or (m[i] < 0).any()
            lam = cfg.lam if fooled or not cfg.two_phase else 0.0
            fit[i] = np.maximum(m[i] + 0.02, 0) + lam * l2[i] / (eps * np.sqrt(d))
            track.record(i, xi, m[i])

    def final_check(i):
        # Like the notebook: once an image stops, any strictly smaller success in its last
        # population replaces the best one (the in-loop rule needs a gain of more than 1e-6).
        succ = np.where(m[i] < 0)[0]
        if len(succ):
            j = succ[np.argmin(l2[i][succ])]
            if l2[i][j] < track.best_l2[i]:
                track.keep(i, np.clip(X[i] + P[i][j], 0, 1), l2[i][j])

    active = list(range(n))
    P = {i: rngs[i].uniform(-eps, eps, (pop, d)) for i in active}
    evaluate(P, active)
    for _ in range(cfg.gens):
        survivors = []
        for i in active:
            succ = np.where(m[i] < 0)[0]
            improved = False
            if len(succ):  # keep the smallest successful perturbation
                j = succ[np.argmin(l2[i][succ])]
                if l2[i][j] < track.best_l2[i] - 1e-6:
                    best[i], improved = P[i][j].copy(), True
                    track.keep(i, np.clip(X[i] + best[i], 0, 1), l2[i][j])
            track.history[i].append(float(m[i].min()))
            if best[i] is not None:
                stale[i] = 0 if improved else stale[i] + 1
                if stale[i] >= cfg.patience:
                    final_check(i)
                    continue  # stopped: leaves the batch and costs no more queries
            survivors.append(i)
        active = survivors
        if not active:
            break
        for i in active:
            P[i] = _next_generation(P[i], fit[i], rngs[i], eps, sigma, cfg)
        evaluate(P, active)

    for i in active:  # ran out of generations
        final_check(i)
    return track.result()


def _next_generation(P, fit, rng, eps, sigma, cfg: GAConfig) -> np.ndarray:
    pop, d = P.shape
    elite = P[np.argsort(fit)[: cfg.elite]]

    def select():  # tournament selection
        idx = rng.integers(0, pop, (pop, cfg.tournament))
        return idx[np.arange(pop), np.argmin(fit[idx], axis=1)]

    A, B = P[select()], P[select()]
    do_cross = rng.random((pop, 1)) < cfg.pc
    child = np.where((rng.random((pop, d)) < 0.5) & do_cross, B, A)  # uniform crossover
    mutate = rng.random((pop, d)) < cfg.pm
    child = np.clip(child + mutate * rng.normal(0, sigma, (pop, d)), -eps, eps)
    child[: len(elite)] = elite
    return child
