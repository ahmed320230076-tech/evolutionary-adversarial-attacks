import random

import numpy as np
import pytest

from evoattack import gp
from evoattack.config import GPConfig
from evoattack.models import Target


def trees(n=60):
    r = random.Random(0)
    return [gp.grow(r, 2 + (i % 4), i % 2 == 0) for i in range(n)]


def test_text_round_trip():
    for tree in trees():
        assert gp.from_text(gp.to_text(tree)) == tree
        assert gp.english(tree)


@pytest.mark.parametrize("bad", ["", "ADD(X)", "FOO(X)", "X X", "BLUR(X", "ERC"])
def test_from_text_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        gp.from_text(bad)


@pytest.mark.parametrize("eps", [0.05, 0.25])
def test_programs_respect_eps_and_box(eps):
    X = np.random.default_rng(0).uniform(0, 1, (7, 64))
    for tree in trees():
        adv = gp.apply_program(tree, X, eps)
        assert adv.shape == X.shape
        assert np.abs(adv - X).max() <= eps + 1e-9
        assert adv.min() >= 0 and adv.max() <= 1


def test_evolve_depth_limit_queries_and_determinism(toy):
    model, X, y = toy(0, n=8)
    cfg = GPConfig(pop=20, gens=6, max_depth=4)
    target = Target("toy", model)
    a = gp.evolve(target, X, y, 0.25, 3, cfg)
    assert gp.depth(a["tree"]) <= 4
    assert a["queries"] == target.queries == model.calls
    assert a["queries"] % len(X) == 0 and len(a["history"]) == 6
    b = gp.evolve(Target("toy", model), X, y, 0.25, 3, cfg)
    assert a["tree"] == b["tree"] and a["fitness"] == b["fitness"]
