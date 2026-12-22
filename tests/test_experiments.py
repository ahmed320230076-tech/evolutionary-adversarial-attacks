from pathlib import Path

import numpy as np

from evoattack import experiments
from evoattack.config import quick_config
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
