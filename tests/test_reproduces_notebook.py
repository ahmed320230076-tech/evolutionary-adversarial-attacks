"""The ported GA and GP must give exactly the numbers the course notebook printed.

Golden values come from the notebook's run. They were checked with the library versions listed in
results/environment.json; other BLAS builds or scikit-learn versions may train slightly different
models.
"""

import numpy as np
import pytest

from evoattack import gp
from evoattack.config import GAConfig, GPConfig
from evoattack.ga import ga_attack
from evoattack.models import BASELINE, ENSEMBLE

pytestmark = pytest.mark.reproduction

# seed: (size, depth, train ASR, test ASR), ASR printed by the notebook as fractions
GP_BASELINE = {
    1: (8, 5, 41 / 60, 0.39),
    2: (23, 6, 54 / 60, 0.86),
    3: (6, 5, 52 / 60, 0.86),
    4: (3, 2, 41 / 60, 0.39),
    5: (8, 4, 42 / 60, 0.54),
}


def test_ga_baseline(zoo, attack_set):
    X, y = attack_set
    target = zoo.target(BASELINE)
    res = ga_attack(target, X, y, 0.25, GAConfig(), seed=42)
    assert res.success.sum() == 85
    assert round(res.queries.mean(), 1) == 1647.6
    assert target.queries == res.queries.sum()


@pytest.mark.parametrize("seed", sorted(GP_BASELINE))
def test_gp_baseline(zoo, attack_set, gp_set, seed):
    X, y = attack_set
    XG, yG = gp_set
    size, depth, train_asr, test_asr = GP_BASELINE[seed]
    run = gp.evolve(zoo.target(BASELINE), XG, yG, 0.25, seed, GPConfig())
    adv = gp.apply_program(run["tree"], X, 0.25)
    assert (gp.size(run["tree"]), gp.depth(run["tree"])) == (size, depth)
    assert run["train_asr"] == pytest.approx(train_asr)
    assert (zoo.predict(BASELINE, adv) != y).mean() == pytest.approx(test_asr)


def test_ga_ensemble_image_matches_notebook_code(zoo, attack_set):
    """Image 41 once differed: the notebook checks the last population even after stopping."""
    X, y = attack_set
    res = ga_attack(zoo.target(ENSEMBLE), X[41:42], y[41:42], 0.25, GAConfig(), 6042, ids=[41])
    assert res.queries[0] == 1590
    # value from running the notebook's own per-image code
    assert res.adv[0] @ np.arange(64) == pytest.approx(518.8628111949206, abs=1e-6)
    assert np.linalg.norm(res.adv[0] - X[41]) == pytest.approx(0.9812459311708069, abs=1e-9)
