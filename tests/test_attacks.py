from dataclasses import replace

import numpy as np
import pytest

from evoattack.baselines import (
    nearest_class_attack,
    random_sign_attack,
    simba_attack,
    simba_shrink_attack,
)
from evoattack.config import GAConfig
from evoattack.ga import _next_generation, ga_attack
from evoattack.models import Target

SMALL = GAConfig(pop=8, gens=6, patience=3)
SMALL_TWO_PHASE = replace(SMALL, two_phase=True)


def run(name, target, X, y, eps, seed=1, ids=None):
    if name == "ga":
        return ga_attack(target, X, y, eps, SMALL, seed, ids=ids)
    if name == "two-phase ga":
        return ga_attack(target, X, y, eps, SMALL_TWO_PHASE, seed, ids=ids)
    if name == "random":
        return random_sign_attack(target, X, y, eps, 60, seed, chunk=8, ids=ids)
    if name == "simba":
        return simba_attack(target, X, y, eps, 60, seed, ids=ids)
    if name == "simba + shrink":
        return simba_shrink_attack(target, X, y, eps, 60, seed, ids=ids)
    X_train = np.random.default_rng(9).uniform(0, 1, (40, 64))
    y_train = np.arange(40) % 10
    return nearest_class_attack(target, X, y, eps, X_train, y_train, 60)


ATTACKS = ["ga", "two-phase ga", "random", "simba", "simba + shrink", "nearest"]


@pytest.mark.parametrize("attack", ATTACKS)
@pytest.mark.parametrize("seed", range(4))
def test_limits_and_query_count(toy, attack, seed):
    model, X, y = toy(seed)
    eps = [0.05, 0.1, 0.25, 0.4][seed]
    target = Target("toy", model)
    res = run(attack, target, X, y, eps, seed)

    assert np.abs(res.adv - X).max() <= eps + 1e-9
    assert res.adv.min() >= 0 and res.adv.max() <= 1
    # every image the model evaluated is counted, both globally and per image
    assert res.queries.sum() == target.queries == model.calls
    assert res.queries.max() <= (SMALL.max_queries if "ga" in attack else 60)
    # success means the model is really fooled; failures keep the clean image
    assert np.all(model(res.adv[res.success]).argmax(1) != y[res.success])
    assert np.array_equal(res.adv[~res.success], X[~res.success])
    assert np.all((res.first_success_query > 0) == res.success)
    assert np.all(res.first_success_query <= res.queries)


@pytest.mark.parametrize("attack", ATTACKS)
def test_deterministic(toy, attack):
    model, X, y = toy(1)
    a = run(attack, Target("toy", model), X, y, 0.2)
    b = run(attack, Target("toy", model), X, y, 0.2)
    assert np.array_equal(a.adv, b.adv)
    assert np.array_equal(a.queries, b.queries)


@pytest.mark.parametrize("attack", ["ga", "two-phase ga", "random", "simba", "simba + shrink"])
def test_batch_order_does_not_matter(toy, attack):
    model, X, y = toy(2)
    order = np.array([3, 0, 5, 1, 4, 2])
    whole = run(attack, Target("toy", model), X, y, 0.2)
    mixed = run(attack, Target("toy", model), X[order], y[order], 0.2, ids=order)
    assert np.array_equal(whole.success[order], mixed.success)
    assert np.array_equal(whole.queries[order], mixed.queries)
    assert np.allclose(whole.adv[order], mixed.adv, atol=1e-12)
    alone = run(attack, Target("toy", model), X[3:4], y[3:4], 0.2, ids=[3])
    assert alone.queries[0] == whole.queries[3]
    assert np.allclose(alone.adv[0], whole.adv[3], atol=1e-12)


@pytest.mark.parametrize("attack", ATTACKS)
def test_constant_model_is_never_fooled(toy, attack):
    _, X, _ = toy(0)

    def constant(batch):
        p = np.full((len(batch), 10), 0.05)
        p[:, 3] = 0.55
        return p

    res = run(attack, Target("constant", constant), X, np.full(len(X), 3), 0.25)
    assert not res.success.any()
    assert np.array_equal(res.adv, X)
    assert np.all(res.first_success_query == -1)


def test_two_phase_ga_is_not_held_back_by_its_size_penalty(toy):
    """With a huge L2 weight the plain GA prefers small failures; two phases must not."""
    model, X, y = toy(0, n=12)
    cfg = GAConfig(pop=10, gens=25, lam=20.0)
    plain = ga_attack(Target("toy", model), X, y, 0.15, cfg, 1)
    fixed = ga_attack(Target("toy", model), X, y, 0.15, replace(cfg, two_phase=True), 1)
    assert fixed.success.sum() > plain.success.sum()
    # and it still shrinks the change after the first success
    l2 = np.linalg.norm(fixed.adv - X, axis=1)[fixed.success]
    assert l2.mean() < 0.9 * fixed.first_success_l2[fixed.success].mean()


def test_ga_patience_stops_early(toy):
    model, X, y = toy(0)
    res = ga_attack(Target("toy", model), X, y, 0.4, GAConfig(pop=8, gens=60, patience=2), 1)
    assert res.success.any()
    assert res.queries[res.success].max() < 8 * 61
    assert all(len(h) == q // 8 or len(h) == q // 8 - 1 for h, q in zip(res.history, res.queries))


@pytest.mark.parametrize("seed", range(3))
def test_shrink_keeps_simba_successes_and_only_shrinks_them(toy, seed):
    model, X, y = toy(seed, n=10)
    simba = simba_attack(Target("toy", model), X, y, 0.25, 200, seed)
    shrunk = simba_shrink_attack(Target("toy", model), X, y, 0.25, 200, seed)
    ok = simba.success
    assert ok.any()
    assert np.array_equal(shrunk.success, ok)
    assert np.array_equal(shrunk.first_success_query, simba.first_success_query)
    assert np.array_equal(shrunk.first_success_l2, simba.first_success_l2, equal_nan=True)
    before, after = (np.linalg.norm(r.adv - X, axis=1)[ok] for r in (simba, shrunk))
    assert np.all(after <= before) and after.mean() < 0.9 * before.mean()
    # a fooled image gets the whole budget, a failed one only what SimBA spent
    assert np.all(shrunk.queries[ok] == 200)
    assert np.array_equal(shrunk.queries[~ok], simba.queries[~ok])


def test_shrink_tries_one_change_of_eight_pixels_per_query():
    """Always fooled, so SimBA stops at once and every later batch is one shrink candidate."""
    seen = []

    def always_fooled(batch):
        seen.append(batch.copy())
        p = np.full((len(batch), 10), 0.05)
        p[:, 1] = 0.55
        return p

    X = np.full((1, 64), 0.5)
    res = simba_shrink_attack(Target("t", always_fooled), X, [0], 0.25, 3, 1)
    assert [len(b) for b in seen] == [1, 1, 1] and res.queries[0] == 3
    # SimBA kept the clean image (change 0), so the first candidate is noise on 8 pixels only,
    # and it is not kept because its L2 is not smaller than 0
    assert (seen[1][0] != 0.5).sum() == 8
    assert np.array_equal(res.adv, X)


def test_patience_is_exact():
    calls = []

    def fooled_only_first(batch):
        p = np.full((len(batch), 10), 0.05)
        p[:, 1 if not calls else 0] = 0.55
        calls.append(1)
        return p

    cfg = GAConfig(pop=8, gens=20, patience=3)
    res = ga_attack(Target("t", fooled_only_first), np.full((1, 64), 0.5), [0], 0.2, cfg, 1)
    assert res.queries[0] == 8 * (1 + 3)


def test_final_check_keeps_gains_too_small_for_the_loop():
    """With eps far below the loop's 1e-6 threshold, only the final check can improve."""
    batches = []

    def always_fooled(batch):
        batches.append(batch.copy())
        p = np.full((len(batch), 10), 0.05)
        p[:, 1] = 0.55
        return p

    X = np.full((1, 64), 0.5)
    cfg = GAConfig(pop=8, gens=20, patience=3)
    res = ga_attack(Target("t", always_fooled), X, [0], 1e-8, cfg, 1)
    smallest = [np.linalg.norm(b - X, axis=1).min() for b in batches]
    assert len(batches) == 1 + 3 and smallest[-1] < smallest[0]
    assert np.linalg.norm(res.adv - X) == smallest[-1]


def test_elites_are_copied():
    rng = np.random.default_rng(0)
    P, fit = rng.uniform(-0.2, 0.2, (8, 64)), np.arange(8)[::-1].astype(float)
    child = _next_generation(P, fit, rng, 0.2, 0.08, GAConfig(pop=8))
    assert np.array_equal(child[:2], P[[7, 6]])
