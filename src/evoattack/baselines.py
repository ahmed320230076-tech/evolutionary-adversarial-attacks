"""Non-evolutionary attackers, with the same eps and query budget as the GA.

random_sign_attack, simba_attack and nearest_class_attack stop at their first success;
simba_shrink_attack goes on to make SimBA's change smaller. All but nearest_class_attack see
probabilities only. nearest_class_attack also needs labelled training images, so it is NOT
black-box.
"""

import numpy as np

from .metrics import margin
from .result import AttackResult, Tracker


def random_sign_attack(
    target, X, y, eps: float, max_queries: int = 1830, seed: int = 42, chunk: int = 30, ids=None
) -> AttackResult:
    """Try random +-eps patterns until one fools the model or the budget runs out."""
    n, d = X.shape
    ids = range(n) if ids is None else ids
    rngs = [np.random.default_rng(seed + int(i)) for i in ids]
    track = Tracker(X)
    active = list(range(n))
    spent = 0
    while active and spent < max_queries:
        size = min(chunk, max_queries - spent)
        xs = [
            np.clip(X[i] + eps * (2.0 * rngs[i].integers(0, 2, (size, d)) - 1.0), 0, 1)
            for i in active
        ]
        probs = target.proba(np.concatenate(xs)).reshape(len(active), size, -1)
        spent += size
        survivors = []
        for i, xi, p in zip(active, xs, probs):
            m = margin(p, y[i])
            track.record(i, xi, m)
            hits = np.where(m < 0)[0]
            if len(hits):
                l2 = np.linalg.norm(xi[hits] - X[i], axis=1)
                track.keep(i, xi[hits[np.argmin(l2)]], l2.min())
            else:
                survivors.append(i)
        active = survivors
    return track.result()


def _run_sequential(target, X, y, searches, max_queries: int) -> Tracker:
    """Drive one search generator per image, batching their next candidates into one call.

    A search yields a candidate image and receives the model's probabilities for it. The tracker
    is returned so that a later phase can go on counting queries in it.
    """
    track = Tracker(X)
    pending = {}
    for i, search in enumerate(searches):
        first = next(search, None)
        if first is not None:
            pending[i] = first
    while pending:
        order = list(pending)
        probs = target.proba(np.stack([pending[i] for i in order]))
        for i, p in zip(order, probs):
            candidate = pending.pop(i)
            m = margin(p[None], y[i])
            track.record(i, candidate[None], m)
            if m[0] < 0:
                track.keep(i, candidate, np.linalg.norm(candidate - X[i]))
            elif track.queries[i] < max_queries:
                try:
                    pending[i] = searches[i].send(p)
                except StopIteration:
                    pass
    return track


def _simba_search(x, label, eps, rng):
    """SimBA with a pixel basis: move one pixel by +-eps and keep it if p(true class) drops."""
    d = len(x)
    delta = np.zeros(d)
    current = x.copy()
    best_p = (yield current)[label]
    while True:
        changed = False
        for q in rng.permutation(d):
            for sign in (1.0, -1.0):
                trial = delta.copy()
                trial[q] = sign * eps
                candidate = np.clip(x + trial, 0, 1)
                if np.array_equal(candidate, current):
                    continue  # same image: nothing to learn, so no query
                p = (yield candidate)[label]
                if p < best_p:
                    best_p, delta, current, changed = p, trial, candidate, True
                    break
        if not changed:
            return  # a full pass changed nothing: the search has converged


def _simba(target, X, y, eps: float, max_queries: int, seed: int, ids) -> Tracker:
    searches = [
        _simba_search(x, label, eps, np.random.default_rng(seed + int(i)))
        for x, label, i in zip(X, y, ids)
    ]
    return _run_sequential(target, X, y, searches, max_queries)


def simba_attack(
    target, X, y, eps: float, max_queries: int = 1830, seed: int = 42, ids=None
) -> AttackResult:
    ids = range(len(X)) if ids is None else ids
    return _simba(target, X, y, eps, max_queries, seed, ids).result()


def simba_shrink_attack(
    target, X, y, eps: float, max_queries: int = 1830, seed: int = 42, ids=None
) -> AttackResult:
    """SimBA, then spend the rest of its budget on making the change smaller.

    The GA keeps improving after its first success and SimBA does not, so comparing their L2
    directly is unfair. Phase one is exactly simba_attack, so success, first-success query and
    first-success L2 are the same. Phase two is a hill climb with one candidate per step, kept
    only if it still fools the model with a strictly smaller L2.
    """
    ids = range(len(X)) if ids is None else ids
    track = _simba(target, X, y, eps, max_queries, seed, ids)
    # the trailing 1 keeps these streams apart from the ones SimBA used
    rngs = [np.random.default_rng([seed + int(i), 1]) for i in ids]
    while True:
        active = [i for i in np.flatnonzero(track.success) if track.queries[i] < max_queries]
        if not active:
            return track.result()
        candidates = [_shrink_step(X[i], track.adv[i], eps, rngs[i]) for i in active]
        probs = target.proba(np.stack(candidates))
        for i, candidate, p in zip(active, candidates, probs):
            m = margin(p[None], y[i])
            track.record(i, candidate[None], m)
            l2 = np.linalg.norm(candidate - X[i])
            if m[0] < 0 and l2 < track.best_l2[i]:
                track.keep(i, candidate, l2)


def _shrink_step(x, adv, eps: float, rng) -> np.ndarray:
    """Pull the whole change 3% towards zero and nudge an eighth of the pixels at random."""
    d = len(x)
    change = 0.97 * (adv - x)
    mask = rng.permutation(d)[: d // 8]
    change[mask] += rng.normal(0, 0.4 * eps, len(mask))
    return np.clip(x + np.clip(change, -eps, eps), 0, 1)


def _nearest_class_search(x, label, eps, X_train, y_train, alphas):
    """Step towards training images of other classes, nearest first."""
    others = X_train[y_train != label]
    order = np.argsort(np.linalg.norm(others - x, axis=1), kind="stable")
    for neighbour in others[order]:
        previous = x
        for alpha in alphas:
            candidate = np.clip(x + np.clip(alpha * (neighbour - x), -eps, eps), 0, 1)
            if not np.array_equal(candidate, previous):
                yield candidate
                previous = candidate


def nearest_class_attack(
    target,
    X,
    y,
    eps: float,
    X_train,
    y_train,
    max_queries: int = 1830,
    alphas=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0),
) -> AttackResult:
    """Deterministic. Uses labels of the training set, then checks candidates on the model."""
    searches = [
        _nearest_class_search(x, label, eps, X_train, y_train, alphas) for x, label in zip(X, y)
    ]
    return _run_sequential(target, X, y, searches, max_queries).result()
