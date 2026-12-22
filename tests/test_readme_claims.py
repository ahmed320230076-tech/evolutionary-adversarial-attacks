"""Every number in the README's text is recomputed here from the files in results/.

The tables are checked in test_experiments.py. A claim is a sentence part with {} where the number
belongs, and a function that computes that number.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
BASE, ENS = "Baseline MLP", "Soft-voting ensemble"


def table(name: str, **where) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results" / f"{name}.csv")
    for column, value in where.items():
        df = df[df[column] == value]
    assert len(df), (name, where)
    return df


def percent(name: str, column: str = "asr", digits: int = 0, **where) -> str:
    return f"{100 * table(name, **where)[column].mean():.{digits}f}"


def wrong(adversarial_set: str, model: str) -> str:
    accuracy = table("transfer", adversarial_set=adversarial_set, model=model).accuracy.iloc[0]
    return f"{100 * (1 - accuracy):.0f}"


def gp_break_even(attack: str) -> float:
    evolution = table("gp_runs", target=BASE).evolution_queries.sum()
    return evolution / table("main", target=BASE, attack=attack).mean_queries.mean()


def shrink_wins(pick) -> str:
    return str(pick(table("holdout_l2_paired", b="SimBA + shrink").b_smaller))


CLAIMS = {
    "On a small neural network it fooled {}% of the images": lambda: percent(
        "main", target=BASE, attack="GA"
    ),
    "Random patterns fooled {}%, and SimBA": lambda: percent(
        "main", target=BASE, attack="Random-sign"
    ),
    "took the GA from 83% to {}%, with changes just as small": lambda: percent(
        "main", target=BASE, attack="Two-phase GA"
    ),
    "smaller change on {} to": lambda: shrink_wins(min),
    "to {} of these 339 images": lambda: shrink_wins(max),
    "of these {} images, depending on the seed": lambda: str(table("holdout").n.iloc[0]),
    "its margin is above 0.99 on {}% of them": lambda: percent(
        "clean", "attack_set_margin_above_0.99", model=BASE
    ),
    "there the fix changes nothing ({}% either way)": lambda: percent(
        "main", target=ENS, attack="Two-phase GA"
    ),
    "GA fools {}% of the images on the baseline and": lambda: percent(
        "epsilon", target=BASE, attack="Two-phase GA", eps=0.15
    ),
    "on the baseline and {}% on the ensemble. From": lambda: percent(
        "epsilon", target=ENS, attack="Two-phase GA", eps=0.15
    ),
    "the GA fooled {}% of the images (mean of 5 seeds)": lambda: percent(
        "members", "asr_by_proba", 1, target="SVM"
    ),
    "By the SVM's own label, {}%.": lambda: percent("members", target="SVM"),
    "the GA fooled k-NN on only {}% of the images": lambda: percent("knn", attack="GA", seed=0),
    "The fix raises that to {}%": lambda: percent("knn", attack="Two-phase GA"),
    "random patterns reach {}%": lambda: percent("knn", attack="Random-sign"),
    "images of other digits reaches {}%": lambda: percent("knn", attack="Nearest-class"),
    "the {} successful examples": lambda: str(
        table("defense_models", model="after").adversarial_images.iloc[0]
    ),
    "The original GA then fooled {}% instead": lambda: percent(
        "defense", attack="GA", model="after"
    ),
    "instead of {}%, which looks like progress": lambda: percent(
        "defense", attack="GA", model="before"
    ),
    "Across five seeds it fooled {}% to": lambda: (
        f"{100 * table('gp_runs', target=BASE).test_asr.min():.0f}"
    ),
    "to {}% of the test images on the baseline": lambda: (
        f"{100 * table('gp_runs', target=BASE).test_asr.max():.0f}"
    ),
    "cheaper than the GA after about {} images": lambda: str(round(gp_break_even("GA"), -1))[:-2],
    "cheaper than SimBA after about {}.": lambda: f"{round(gp_break_even('SimBA'), -3):,.0f}",
    "for the baseline fooled the ensemble on {}% of cases": lambda: wrong(f"GA -> {BASE}", ENS),
    "Its images for the ensemble fooled the baseline on {}%": lambda: wrong(f"GA -> {ENS}", BASE),
    "and {}% when the same five models vote": lambda: wrong(f"GA -> {ENS}", "Hard-voting ensemble"),
    "{} compared values from the original notebook are reproduced": lambda: (
        f"{table('reproduction').match.sum()} of {len(table('reproduction'))}"
    ),
}


@pytest.fixture(scope="module")
def readme() -> str:
    return " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())


@pytest.mark.parametrize("claim", CLAIMS)
def test_number_in_readme_matches_results(claim, readme):
    assert claim.format(CLAIMS[claim]()) in readme


def test_attacks_said_to_fool_every_image_do():
    for attack in ("Two-phase GA", "SimBA"):
        assert (table("main", target=BASE, attack=attack).asr == 1).all()
        assert (table("defense", model="after", attack=attack).asr == 1).all()


def test_ensemble_is_never_easier_to_fool_with_the_repaired_attacks():
    for attack in ("Two-phase GA", "SimBA"):
        mean = table("epsilon", attack=attack).groupby(["eps", "target"]).asr.mean().unstack()
        assert (mean[ENS] <= mean[BASE]).all()


def test_other_members_score_the_same_by_label_and_by_probability():
    members = table("members")
    others = members[members.target != "SVM"]
    assert (others.asr == others.asr_by_proba).all()


def test_program_in_readme_is_the_best_one(readme):
    programs = json.loads((ROOT / "results" / "best_programs.json").read_text(encoding="utf-8"))
    program = programs[BASE]["program"]
    assert program.replace(" ", "") in readme.replace(" ", "")
    assert "X" not in program.replace("MAX", "")  # it never reads the input image
