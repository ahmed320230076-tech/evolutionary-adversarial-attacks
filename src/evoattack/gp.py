"""Genetic programming attack: evolve one image-to-image program and reuse it on any image.

A tree is a nested tuple such as ("ADD", ("X",), ("ERC", 0.5)). The calls to random.Random
happen in the same order as in the course notebook.
"""

import math
import random
import re

import numpy as np

from .config import GPConfig
from .metrics import margin

_ROWS, _COLS = np.indices((8, 8))
PATTERNS = {
    "CHK": ((_ROWS + _COLS) % 2).astype(float),  # checkerboard
    "HST": (_ROWS % 2).astype(float),  # horizontal stripes
    "VST": (_COLS % 2).astype(float),  # vertical stripes
}


def _pad(a):
    return np.pad(a, ((0, 0), (1, 1), (1, 1)), mode="edge")


def f_blur(a):
    p = _pad(a)
    return sum(p[:, i : i + 8, j : j + 8] for i in range(3) for j in range(3)) / 9.0


def f_edge(a):
    p = _pad(a)
    gx = p[:, 1:9, 2:10] - p[:, 1:9, 0:8]
    gy = p[:, 2:10, 1:9] - p[:, 0:8, 1:9]
    return (np.abs(gx) + np.abs(gy)) / 2


FUNCS = {  # name: (arity, implementation on a batch of 8x8 images)
    "ADD": (2, lambda a, b: a + b),
    "SUB": (2, lambda a, b: a - b),
    "MUL": (2, lambda a, b: a * b),
    "MAX": (2, np.maximum),
    "MIN": (2, np.minimum),
    "BLUR": (1, f_blur),
    "EDGE": (1, f_edge),
    "SHARP": (1, lambda a: a + (a - f_blur(a))),
    "INV": (1, lambda a: 1 - a),
    "SHIFTX": (1, lambda a: np.roll(a, 1, axis=2)),
    "SHIFTY": (1, lambda a: np.roll(a, 1, axis=1)),
}
TERMS = ["X", "CHK", "HST", "VST", "ERC"]


def rand_term(r):
    t = r.choice(TERMS)
    return ("ERC", round(float(r.uniform(-1, 1)), 2)) if t == "ERC" else (t,)


def grow(r, depth, full):
    if depth == 0 or (not full and r.random() < 0.3):
        return rand_term(r)
    f = r.choice(list(FUNCS))
    return (f,) + tuple(grow(r, depth - 1, full) for _ in range(FUNCS[f][0]))


def evaluate_tree(t, Xb):
    name = t[0]
    if name == "X":
        return Xb
    if name in PATTERNS:
        return np.broadcast_to(PATTERNS[name], Xb.shape)
    if name == "ERC":
        return np.full(Xb.shape, t[1])
    return FUNCS[name][1](*[evaluate_tree(c, Xb) for c in t[1:]])


def size(t) -> int:
    return 1 if t[0] in TERMS else 1 + sum(size(c) for c in t[1:])


def depth(t) -> int:
    return 0 if t[0] in TERMS else 1 + max(depth(c) for c in t[1:])


def subtrees(t, path=()):
    yield path, t
    if t[0] not in TERMS:
        for i, c in enumerate(t[1:], 1):
            yield from subtrees(c, path + (i,))


def replace_at(t, path, new):
    if not path:
        return new
    parts = list(t)
    parts[path[0]] = replace_at(t[path[0]], path[1:], new)
    return tuple(parts)


def apply_program(tree, X, eps: float) -> np.ndarray:
    """Adversarial images for flat 8x8 images, always within eps of X and inside [0, 1]."""
    Xb = X.reshape(-1, 8, 8)
    delta = np.clip(evaluate_tree(tree, Xb) - Xb, -eps, eps)
    return np.clip(Xb + delta, 0, 1).reshape(len(X), -1)


def to_text(t) -> str:
    if t[0] == "ERC":
        return str(t[1])
    if t[0] in TERMS:
        return t[0]
    return t[0] + "(" + ", ".join(to_text(c) for c in t[1:]) + ")"


def from_text(text: str):
    """Inverse of to_text. Anything to_text could not have written is an error, never skipped."""
    token = r"[A-Z]+|-?\d+(?:\.\d+)?(?:e-?\d+)?|[(),]"
    if re.sub(token, "", text).strip():
        raise ValueError(f"cannot parse program: {text!r}")
    tokens = re.findall(token, text)
    pos = 0

    def take(expected=None):
        nonlocal pos
        if pos >= len(tokens) or (expected and tokens[pos] != expected):
            raise ValueError(f"cannot parse program: {text!r}")
        pos += 1
        return tokens[pos - 1]

    def parse():
        tok = take()
        if tok in FUNCS:
            take("(")
            children = [parse()]
            for _ in range(FUNCS[tok][0] - 1):
                take(",")
                children.append(parse())
            take(")")
            return (tok, *children)
        if tok in TERMS and tok != "ERC":
            return (tok,)
        value = float(tok)
        if not math.isfinite(value):  # float() also reads words such as NAN and INF
            raise ValueError(f"cannot parse program: {text!r}")
        return ("ERC", value)

    tree = parse()
    if pos != len(tokens):
        raise ValueError(f"cannot parse program: {text!r}")
    return tree


_NAMES = {
    "X": "the input image",
    "CHK": "a checkerboard pattern",
    "HST": "horizontal stripes",
    "VST": "vertical stripes",
}
_UNARY = {
    "BLUR": "the blur of",
    "EDGE": "the edge map of",
    "SHARP": "the sharpened version of",
    "INV": "the inverse (1 - ...) of",
    "SHIFTX": "the horizontally shifted",
    "SHIFTY": "the vertically shifted",
}
_BINARY = {
    "ADD": "plus",
    "SUB": "minus",
    "MUL": "times",
    "MAX": "pixel-wise max with",
    "MIN": "pixel-wise min with",
}


def english(t) -> str:
    """A plain-English reading of a program."""
    if t[0] == "ERC":
        return f"a constant {t[1]}"
    if t[0] in _NAMES:
        return _NAMES[t[0]]
    if t[0] in _UNARY:
        return f"{_UNARY[t[0]]} ({english(t[1])})"
    return f"({english(t[1])} {_BINARY[t[0]]} {english(t[2])})"


def fitness(tree, target, X, y, eps: float, cfg: GPConfig) -> tuple[float, float]:
    """(fitness to minimise, share of the evolution images fooled)."""
    adv = apply_program(tree, X, eps)
    m = margin(target.proba(adv), y)
    l2 = np.linalg.norm(adv - X, axis=1) / (eps * 8)
    value = m.mean() + cfg.alpha * size(tree) + cfg.beta * l2.mean()
    return value, float((m < 0).mean())


def evolve(target, X, y, eps: float, seed: int, cfg: GPConfig | None = None) -> dict:
    """Evolve a program on (X, y). These images must not be the ones it is tested on."""
    cfg = cfg or GPConfig()
    r = random.Random(seed)
    queries_before = target.queries
    pop = cfg.pop
    P = [grow(r, 2 + (i % 3), i % 2 == 0) for i in range(pop)]  # ramped half-and-half
    cache, history = {}, []

    def score(t):
        if t not in cache:  # identical trees are evaluated once
            cache[t] = fitness(t, target, X, y, eps, cfg)
        return cache[t]

    for _ in range(cfg.gens):
        scores = [score(t) for t in P]
        fit = [s[0] for s in scores]
        b = int(np.argmin(fit))
        history.append((float(fit[b]), scores[b][1], float(np.mean(fit))))
        new = [P[i] for i in np.argsort(fit)[: cfg.elite]]

        def tour():
            contenders = r.sample(range(pop), cfg.tournament)
            return P[min(contenders, key=lambda i: fit[i])]  # noqa: B023 (called at once)

        while len(new) < pop:
            u = r.random()
            if u < cfg.p_cross:  # subtree crossover
                a, b2 = tour(), tour()
                path, _ = r.choice(list(subtrees(a)))
                _, sub = r.choice(list(subtrees(b2)))
                child = replace_at(a, path, sub)
            elif u < cfg.p_cross + cfg.p_submut:  # subtree mutation
                a = tour()
                path, _ = r.choice(list(subtrees(a)))
                child = replace_at(a, path, grow(r, 2, False))
            else:  # point mutation of a terminal
                a = tour()
                path, sub = r.choice(list(subtrees(a)))
                child = replace_at(a, path, rand_term(r)) if sub[0] in TERMS else a
            if depth(child) <= cfg.max_depth:
                new.append(child)
        P = new

    scores = [score(t) for t in P]
    b = int(np.argmin([s[0] for s in scores]))
    return {
        "seed": seed,
        "tree": P[b],
        "fitness": float(scores[b][0]),
        "train_asr": scores[b][1],
        "history": history,
        "queries": target.queries - queries_before,
    }
