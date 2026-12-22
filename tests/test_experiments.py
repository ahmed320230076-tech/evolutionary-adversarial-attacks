from pathlib import Path

import numpy as np
import pandas as pd

from evoattack import experiments
from evoattack.config import quick_config
from evoattack.models import BASELINE, Target
from evoattack.notebook import saved_results
from evoattack.result import AttackResult

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "original_course_notebook.ipynb"


class Disagreeing:
    """A model whose label never changes, whatever its probabilities say (like a Platt-SVM)."""

    def __init__(self, y):
        self.y = y

    def predict(self, name, X):
        return self.y

    def target(self, name):
        return None


class FakeContext:
    def __init__(self, out):
        self.cfg, self.out = quick_config(), out
        self.attack_set = np.zeros((4, 64)), np.arange(4)
        self.zoo = Disagreeing(self.attack_set[1])

    def attack(self, attack, target, X, y, s=0):
        n = len(X)
        ones = np.ones(n, dtype=int)
        return AttackResult(X + 0.1, ones.astype(bool), ones, ones, ones * 0.8, [])


def test_member_success_is_judged_by_the_label_not_the_probabilities(tmp_path):
    frames = experiments.members(FakeContext(tmp_path))
    table, images = frames["members.csv"], frames["members_images.csv"]
    assert (table.asr == 0).all() and (table.successes == 0).all()
    assert (table.asr_by_proba == 1).all()
    assert (images.success == 0).all() and (images.success_by_proba == 1).all()


def test_notebook_parser_reads_ga_and_gp_results():
    found = saved_results(NOTEBOOK)
    ga = [k for k in found if k[0] == "GA"]
    gp = [k for k in found if k[0].startswith("GP")]
    assert len(ga) == 7 * 2  # seven targets: success rate and mean queries
    assert len(gp) == 2 * 5 * 4  # two targets, five seeds: train, test, size, depth
    assert found[("GP seed 2", "Baseline MLP", "test_asr")] == 0.86
    assert found[("GP seed 3", "Soft-voting ensemble", "size")] == 11


def test_attack_names_pick_the_variant_and_the_seed(monkeypatch, tmp_path):
    seen = []
    for name in ("ga_attack", "simba_attack", "simba_shrink_attack"):

        def fake(*args, name=name):
            two_phase = args[4].two_phase if name == "ga_attack" else None
            seen.append((name, two_phase, args[-1]))

        monkeypatch.setattr(experiments, name, fake)
    ctx = experiments.Context(quick_config(), tmp_path)
    calls = [("GA", 0), ("Two-phase GA", 0), ("GA", 1), ("SimBA", 1), ("SimBA + shrink", 1)]
    for attack, s in calls:
        ctx.attack(attack, Target(BASELINE, None), None, None, s)
    assert [x[1] for x in seen[:3]] == [False, True, False]
    assert seen[0][2] != seen[2][2]  # another seed for s = 1
    assert [x[0] for x in seen[3:]] == ["simba_attack", "simba_shrink_attack"]
    assert seen[3][2] == seen[4][2]  # the control starts from the very same SimBA run


def test_gp_evolves_on_gp_set_and_chooses_by_training_fitness(monkeypatch):
    XG, XA = np.zeros((2, 64)), np.ones((3, 64))
    used = []

    def evolve(target, X, y, eps, seed, cfg):
        used.append(X)
        return {"tree": seed, "fitness": float(seed)}

    monkeypatch.setattr(experiments.gp, "evolve", evolve)
    # seed 2 is better on the test images, seed 1 on the training fitness
    monkeypatch.setattr(experiments.gp, "apply_program", lambda tree, X, eps: X * tree)

    class Zoo:
        def target(self, name):
            return None

        def predict(self, name, X):
            return (X[:, 0] == 2).astype(int)

    class Ctx:
        cfg, zoo = quick_config(), Zoo()
        gp_set, attack_set = (XG, np.zeros(2)), (XA, np.zeros(3))

    runs = experiments._run_gp(Ctx(), "x")
    assert [r["chosen"] for r in runs] == [True, False]
    assert all(x is XG for x in used)


def test_budget_counts_success_at_exactly_q(tmp_path):
    row = {"attack": "GA", "target": "t", "seed": 0, "first_success_query": 8}
    pd.DataFrame([row]).to_csv(tmp_path / "main_images.csv", index=False)

    class Ctx:
        cfg, out = quick_config(), tmp_path

    df = experiments.budget(Ctx())["budget.csv"]
    assert df.set_index("queries").asr_mean[8] == 1


def _all_fooled(X):
    n = len(X)
    ones = np.ones(n, int)
    return AttackResult(X.copy(), np.full(n, True), ones, ones, np.zeros(n), [])


def test_holdout_attacks_unused_images(zoo, splits, tmp_path):
    ctx = experiments.Context(quick_config(), tmp_path)
    ctx.__dict__.update(splits=splits, zoo=zoo)
    seen = []
    ctx.attack = lambda attack, target, X, y, s=0: seen.append(X) or _all_fooled(X)
    experiments.holdout(ctx)
    attacked = set(map(tuple, ctx.attack_set[0]))
    assert not attacked & set(map(tuple, seen[0]))


def test_defense_attacks_the_model_under_test(zoo, splits, tmp_path, monkeypatch):
    class After:
        def predict(self, X):
            return zoo.baseline.predict(X)

        def predict_proba(self, X):
            return zoo.baseline.predict_proba(X)

    after = After()
    monkeypatch.setattr(experiments, "harden", lambda *a, **k: (after, [], [], 0))
    ctx = experiments.Context(quick_config(), tmp_path)
    ctx.__dict__.update(splits=splits, zoo=zoo)
    owners = []
    ctx.attack = lambda a, t, X, y, s=0: owners.append(t.fn.__self__) or _all_fooled(X)
    experiments.defense(ctx)
    assert owners[:2] == [zoo.baseline, after]
