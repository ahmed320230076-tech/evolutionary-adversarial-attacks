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


BAD = ["", "ADD(X)", "FOO(X)", "X X", "BLUR(X", "ERC"]
BAD += ["X !!! junk", "add BLUR(X)", "BLUR(X);", "0..5", "NAN", "INF", "1e999"]


@pytest.mark.parametrize("bad", BAD)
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


def test_evolve_counts_only_its_own_queries(toy):
    model, X, y = toy(0, n=4)
    target = Target("toy", model)
    target.proba(X)
    run = gp.evolve(target, X, y, 0.25, 1, GPConfig(pop=6, gens=1))
    assert run["queries"] == target.queries - 4


def test_shifts_move_the_named_axis():
    a = np.arange(64.0).reshape(1, 8, 8)
    assert np.array_equal(gp.FUNCS["SHIFTX"][1](a)[0, :, 1], a[0, :, 0])
    assert np.array_equal(gp.FUNCS["SHIFTY"][1](a)[0, 1, :], a[0, 0, :])


def test_fitness_charges_each_node(toy):
    model, X, y = toy(0)
    target = Target("toy", model)
    cheap = gp.fitness(("X",), target, X, y, 0.25, GPConfig(alpha=0.0))[0]
    costly = gp.fitness(("X",), target, X, y, 0.25, GPConfig(alpha=0.5))[0]
    assert costly - cheap == pytest.approx(0.5)


def test_elitism_and_selection_improve_the_best_program(toy):
    model, X, y = toy(0, n=8)
    run = gp.evolve(Target("toy", model), X, y, 0.25, 3, GPConfig(pop=30, gens=12))
    best = [h[0] for h in run["history"]]
    mean = [h[2] for h in run["history"]]
    assert all(b <= a + 1e-12 for a, b in zip(best, best[1:]))  # elites are kept
    assert mean[-1] < mean[0]  # selection favours the fitter programs
