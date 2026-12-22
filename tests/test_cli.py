import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evoattack import plots
from evoattack.cli import main

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"

EXPECTED = [
    "clean.csv",
    "main.csv",
    "main_images.csv",
    "main_paired.csv",
    "l2_paired.csv",
    "gp_runs.csv",
    "gp_history.csv",
    "best_programs.json",
    "examples.csv",
    "members.csv",
    "transfer.csv",
    "epsilon.csv",
    "budget.csv",
    "ablation_ga.csv",
    "ablation_gp.csv",
    "holdout.csv",
    "holdout_paired.csv",
    "holdout_l2_paired.csv",
    "knn.csv",
    "defense.csv",
    "defense_models.csv",
    "defense_paired.csv",
    "environment.json",
    "summary.md",
    "figures/attack_success.png",
    "figures/queries.png",
    "figures/transfer.png",
    "figures/examples.png",
    "figures/epsilon.png",
    "figures/knn_defense.png",
]


def test_quick_run_writes_everything_and_is_repeatable(tmp_path):
    out = tmp_path / "quick"
    main(["run", "--quick", "--out", str(out)])
    main(["figures", "--out", str(out)])
    main(["report", "--out", str(out)])
    missing = [name for name in EXPECTED if not (out / name).exists()]
    assert not missing

    env = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    assert set(env) == {
        "python",
        "numpy",
        "scikit-learn",
        "pandas",
        "matplotlib",
        "os",
        "cpu",
        "blas_threads",
    }
    # two targets: five per-image attacks with two seeds each, and one GP program
    assert len(pd.read_csv(out / "main.csv")) == 2 * (5 * 2 + 1)

    # the quick grid has none of the usual budgets, but the table must still have numbers
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "queries |" in summary.split("## budget")[1].split("##")[0]

    eps = pd.read_csv(out / "epsilon.csv").set_index(["attack", "eps", "seed", "target"]).asr
    for r in pd.read_csv(out / "epsilon_paired.csv").itertuples():
        assert r.asr_a == eps[(r.attack, r.eps, r.seed, "Baseline MLP")]
        assert r.asr_b == eps[(r.attack, r.eps, r.seed, "Soft-voting ensemble")]
    union = pd.read_csv(out / "knn_union.csv").fooled_by_any_attack[0]
    assert union >= pd.read_csv(out / "knn.csv").successes.max()

    # the L2 comparison, worked out again from the per-image rows
    images = pd.read_csv(out / "main_images.csv").set_index(["target", "seed", "attack", "image"])
    images = images.sort_index()
    for r in pd.read_csv(out / "l2_paired.csv").itertuples():
        a, b = (images.loc[(r.target, r.seed, name)] for name in (r.a, r.b))
        both = (a.success == 1) & (b.success == 1)
        assert r.n == both.sum()
        if r.n:
            assert (r.l2_a, r.l2_b) == pytest.approx((a.l2[both].mean(), b.l2[both].mean()))
            assert r.a_smaller == (a.l2[both] < b.l2[both]).sum()

    before = (out / "main.csv").read_bytes(), (out / "gp_runs.csv").read_bytes()
    main(["run", "--quick", "--only", "main", "--out", str(out)])
    assert before == ((out / "main.csv").read_bytes(), (out / "gp_runs.csv").read_bytes())


@pytest.mark.parametrize("command", ["report", "figures"])
def test_missing_results_give_a_clean_error(tmp_path, capsys, command):
    out = tmp_path / "nothing"
    with pytest.raises(SystemExit) as stop:
        main([command, "--out", str(out)])
    assert stop.value.code == 2 and "no results" in capsys.readouterr().err
    assert not out.exists()


def test_half_finished_results_give_a_clean_error(tmp_path, capsys):
    shutil.copy(RESULTS / "main.csv", tmp_path)
    with pytest.raises(SystemExit) as stop:
        main(["report", "--out", str(tmp_path)])
    assert stop.value.code == 2 and "file not found" in capsys.readouterr().err


def test_report_reproduces_the_committed_tables(tmp_path):
    shutil.copytree(RESULTS, tmp_path / "results")
    shutil.copy(ROOT / "README.md", tmp_path / "README.md")
    readme = tmp_path / "README.md"
    main(["report", "--out", str(tmp_path / "results"), "--readme", str(readme)])
    for name in ("results/summary.md", "README.md"):
        assert (tmp_path / name).read_text("utf-8") == (ROOT / name).read_text("utf-8")


def test_figures_show_the_right_rows(tmp_path, monkeypatch):
    figures = []
    monkeypatch.setattr(plots, "_save", lambda fig, path: figures.append(fig))
    runs = pd.read_csv(RESULTS / "main.csv")
    runs.assign(n=7).to_csv(tmp_path / "main.csv", index=False)  # a count the titles must follow
    shutil.copy(RESULTS / "transfer.csv", tmp_path)
    with plots.plt.rc_context(plots.STYLE):  # as make_figures draws them
        plots.attack_success(tmp_path, tmp_path)
        plots.transfer(tmp_path, tmp_path)
        plots.knn_defense(RESULTS, tmp_path)

    top, bottom = figures[0].axes
    ga = runs[(runs.attack == "GA") & (runs.target == plots.BASE)].sort_values("seed")
    assert top.patches[0].get_height() == ga.asr.iloc[0]
    assert bottom.patches[0].get_height() == pytest.approx(ga.mean_l2.mean())
    assert len(top.patches) == len(bottom.patches) == 6 * 2
    assert "7 images" in top.get_title(loc="left")
    assert "7 images" in figures[1].axes[0].get_title(loc="left")

    d = pd.read_csv(RESULTS / "defense.csv")
    expected = [d[(d.attack == "GA") & (d.model == m)].asr.mean() for m in ("before", "after")]
    bars = figures[2].axes[1].patches[:2]
    assert [b.get_height() for b in bars] == pytest.approx(expected)
    assert np.array_equal([b.get_alpha() for b in bars], [1.0, 0.45])
