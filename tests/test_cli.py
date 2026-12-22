import json

import pandas as pd

from evoattack.cli import main

EXPECTED = [
    "clean.csv",
    "main.csv",
    "main_images.csv",
    "main_paired.csv",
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
    # two targets: four per-image attacks with two seeds each, and one GP program
    assert len(pd.read_csv(out / "main.csv")) == 2 * (4 * 2 + 1)

    before = (out / "main.csv").read_bytes(), (out / "gp_runs.csv").read_bytes()
    main(["run", "--quick", "--only", "main", "--out", str(out)])
    assert before == ((out / "main.csv").read_bytes(), (out / "gp_runs.csv").read_bytes())
