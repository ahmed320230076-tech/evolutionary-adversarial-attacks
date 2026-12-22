import numpy as np
import pytest

from evoattack.config import GAConfig
from evoattack.data import fixed_attack_set, gp_train_set, holdout_set
from evoattack.defense import harden
from evoattack.metrics import margin, mcnemar_exact, paired_l2, wilson_interval
from evoattack.models import hard_vote


def test_margin():
    p = np.array([[0.7, 0.2, 0.1], [0.3, 0.6, 0.1]])
    assert margin(p, np.array([0, 0])) == pytest.approx([0.5, -0.3])


def test_wilson_hand_checked():
    # 8 of 10, z = 1.96: centre (0.8 + 0.19208) / 1.38416, standard textbook result
    assert wilson_interval(8, 10) == pytest.approx((0.4902, 0.9433), abs=5e-4)
    assert wilson_interval(0, 10) == pytest.approx((0.0, 0.2775), abs=5e-4)
    assert wilson_interval(100, 100) == pytest.approx((0.9630, 1.0), abs=5e-4)


def test_mcnemar_hand_checked():
    # 1 pair one way and 7 the other: p = 2 * (1 + 8) / 256
    a = np.array([1] + [0] * 7 + [1, 0])
    b = np.array([0] + [1] * 7 + [1, 0])
    only_a, only_b, p = mcnemar_exact(a, b)
    assert (only_a, only_b) == (1, 7)
    assert p == pytest.approx(18 / 256)
    assert mcnemar_exact(a, a)[2] == 1.0
    assert mcnemar_exact([1, 0], [0, 1])[2] == 1.0


def test_paired_l2_counts_wins_and_leaves_out_ties():
    row = paired_l2([1, 1, 1, 1, 2, 3], [2, 2, 2, 2, 1, 3])
    assert (row["n"], row["a_smaller"], row["b_smaller"]) == (6, 4, 1)
    assert row["p_value"] == pytest.approx(2 * (1 + 5) / 32)  # the tie is not counted
    assert (row["l2_a"], row["l2_b"]) == pytest.approx((1.5, 2.0))
    assert paired_l2([], [])["p_value"] == 1.0


class Fixed:
    def __init__(self, label, probs):
        self.label, self.probs = label, np.array(probs)

    def predict(self, X):
        return np.full(len(X), self.label)

    def predict_proba(self, X):
        return np.tile(self.probs, (len(X), 1))


def test_hard_vote_tie_goes_to_higher_score_not_lower_index():
    low = [0.0, 0.6, 0.4] + [0.0] * 7
    high = [0.0, 0.1, 0.9] + [0.0] * 7
    members = {"a": Fixed(1, low), "b": Fixed(2, high)}  # one vote each, class 2 scores higher
    assert hard_vote(members, np.zeros((3, 64))).tolist() == [2, 2, 2]


def test_ensemble_probabilities_sum_to_one(zoo, splits):
    p = zoo.ensemble.predict_proba(splits.Xte[:20])
    assert p.shape == (20, 10)
    assert p.sum(1) == pytest.approx(np.ones(20))


def test_no_image_is_shared_by_evolution_and_attack_sets(splits, zoo):
    models = (zoo.baseline, zoo.ensemble)
    XA, _, ia = fixed_attack_set(splits, models)
    XG, _, ig = gp_train_set(splits, models)
    assert len(XA) == 100 and len(XG) == 60
    assert len(set(ia)) == len(ia) and len(set(ig)) == len(ig)
    # they come from different splits; compare the pixels themselves
    assert not set(map(tuple, XA)) & set(map(tuple, XG))
    assert not set(map(tuple, XA)) & set(map(tuple, splits.Xtr))


def test_holdout_images_are_correct_and_unused(splits, zoo):
    models = (zoo.baseline, zoo.ensemble)
    _, _, used = fixed_attack_set(splits, models)
    X, y, idx = holdout_set(splits, models, used)
    assert not set(idx) & set(used)
    assert all((m.predict(X) == y).all() for m in models)
    # together with the attack set they are every test image both models get right
    ok = (zoo.baseline.predict(splits.Xte) == splits.yte) & (
        zoo.ensemble.predict(splits.Xte) == splits.yte
    )
    assert len(idx) + len(used) == ok.sum()


def test_harden_uses_training_images_only(zoo, splits):
    before = zoo.baseline.predict_proba(splits.Xte[:5])
    model, X_adv, y_adv, queries = harden(
        zoo.baseline, splits.Xtr, splits.ytr, 0.25, GAConfig(pop=8, gens=2), n_images=20
    )
    assert model is not zoo.baseline and model.hidden_layer_sizes == (64,)
    assert len(X_adv) == len(y_adv) <= 20 and 0 < queries <= 20 * 24
    nearest = [np.abs(splits.Xtr[:20] - a).max(1).min() for a in X_adv]
    assert not nearest or max(nearest) <= 0.25 + 1e-9
    assert np.array_equal(before, zoo.baseline.predict_proba(splits.Xte[:5]))


def test_hardening_changes_the_model(zoo, splits):
    model, X_adv, _, _ = harden(
        zoo.baseline, splits.Xtr, splits.ytr, 0.25, GAConfig(pop=8, gens=2), n_images=200
    )
    assert len(X_adv)
    before = zoo.baseline.predict_proba(splits.Xte)
    assert not np.array_equal(model.predict_proba(splits.Xte), before)
