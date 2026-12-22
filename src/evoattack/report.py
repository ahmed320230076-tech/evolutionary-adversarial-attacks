"""Turn the saved CSV files into Markdown tables (results/summary.md and the README)."""

import re
from pathlib import Path

import pandas as pd

from .experiments import MAIN_ATTACKS as PER_IMAGE
from .models import BASELINE, ENSEMBLE


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _f(value, digits: int = 2) -> str:
    return "-" if pd.isna(value) else f"{value:.{digits}f}"


def _p(value: float) -> str:
    return f"{value:.3f}" if value >= 0.001 else f"{value:.1e}"


def _span(series, digits: int = 2) -> str:
    return f"{_f(series.min(), digits)}-{_f(series.max(), digits)}"


def main_table(out: Path) -> str:
    df = pd.read_csv(out / "main.csv")
    rows = []
    for target in (BASELINE, ENSEMBLE):
        for attack in (*PER_IMAGE, "GP"):
            g = df[(df.target == target) & (df.attack == attack)].sort_values("seed")
            one, many = g.iloc[0], len(g) > 1
            rows.append(
                [
                    target,
                    attack,
                    f"{_f(one.asr)} [{_f(one.ci_low)}, {_f(one.ci_high)}]",
                    f"{_f(g.asr.mean())} ({_span(g.asr)})" if many else "-",
                    _f(g.mean_l2.mean()),
                    _f(g.mean_l2_first.mean()),
                    _f(g.mean_first_success_query.mean(), 0),
                    _f(g.mean_queries.mean(), 0),
                ]
            )
    header = [
        "Target",
        "Attack",
        "Success, one run [95% CI]",
        "Mean over seeds (range)",
        "L2",
        "L2 at first success",
        "Queries to first success",
        "Queries spent",
    ]
    return _table(header, rows)


def common_table(out: Path) -> str:
    """L2 on the images that every per-image attack fooled (first seed), so sets are equal."""
    df = pd.read_csv(out / "main_images.csv")
    rows = []
    for target in (BASELINE, ENSEMBLE):
        g = df[(df.target == target) & (df.seed == 0) & (df.attack != "GP")]
        hits = g.pivot(index="image", columns="attack", values="success")
        common = hits[(hits == 1).all(axis=1)].index
        l2 = g[g.image.isin(common)].groupby("attack").l2.mean()
        row = [target, str(len(common))]
        rows.append(row + [_f(l2.get(a, float("nan"))) for a in PER_IMAGE])
    return _table(["Target", "Images"] + [f"{a} L2" for a in PER_IMAGE], rows)


def clean_table(out: Path) -> str:
    df = pd.read_csv(out / "clean.csv")
    rows = []
    for _, r in df.iterrows():
        row = [r.model, _f(r.test_accuracy, 3), _f(r.attack_set_accuracy)]
        for column, digits in (
            ("attack_set_median_margin", 4),
            ("attack_set_margin_above_0.99", 2),
        ):
            row.append("-" if pd.isna(r[column]) else _f(r[column], digits))
        rows.append(row)
    header = ["Model", "Test accuracy", "Accuracy on the attacked images"]
    return _table(header + ["Median clean margin", "Share with margin above 0.99"], rows)


def members_table(out: Path) -> str:
    df = pd.read_csv(out / "members.csv")
    rows = [
        [
            name,
            str(g.n.iloc[0]),
            f"{_f(g.asr.mean())} ({_span(g.asr)})",
            f"{_f(g.asr_by_proba.mean())} ({_span(g.asr_by_proba)})",
            _f(g.mean_l2.mean()),
        ]
        for name, g in df.groupby("target", sort=False)
    ]
    header = ["Member", "Images", "GA success by the model's label, mean (range)"]
    return _table(header + ["By its probabilities", "L2"], rows)


def paired_table(out: Path) -> str:
    df = pd.read_csv(out / "main_paired.csv")
    rows = [
        [r.target, r.a, r.b, _f(r.asr_a), _f(r.asr_b), str(r.only_a), str(r.only_b), _p(r.p_value)]
        for r in df.itertuples()
    ]
    header = ["Target", "A", "B", "A rate", "B rate", "Only A", "Only B", "McNemar p"]
    return _table(header, rows)


def _l2_table(path: Path) -> str:
    df = pd.read_csv(path)
    rows = [
        [
            r.target,
            str(r.seed),
            r.b,
            str(r.n),
            _f(r.l2_a),
            _f(r.l2_b),
            str(r.a_smaller),
            str(r.b_smaller),
            _p(r.p_value),
        ]
        for r in df.itertuples()
    ]
    header = ["Target", "Seed", "Two-phase GA against", "Images fooled by both"]
    header += ["Two-phase L2", "Other L2", "Two-phase smaller", "Other smaller", "Sign test p"]
    return _table(header, rows)


def l2_table(out: Path) -> str:
    return _l2_table(out / "l2_paired.csv")


def holdout_l2_table(out: Path) -> str:
    return _l2_table(out / "holdout_l2_paired.csv")


def gp_table(out: Path) -> str:
    df = pd.read_csv(out / "gp_runs.csv")
    rows = [
        [
            r.target,
            str(r.seed),
            _f(r.train_asr),
            _f(r.test_asr),
            str(r.size),
            str(r.depth),
            str(r.evolution_queries),
            "yes" if r.chosen else "",
        ]
        for r in df.itertuples()
    ]
    header = ["Target", "Seed", "Train", "Test", "Size", "Depth", "Queries", "Chosen"]
    out_rows = _table(header, rows)
    totals = df.groupby("target", sort=False)
    extra = [
        [
            name,
            f"{_f(g.test_asr.mean())} ({_span(g.test_asr)})",
            str(int(g.evolution_queries.sum())),
            str(int(g[g.chosen == 1].evolution_queries.iloc[0])),
        ]
        for name, g in totals
    ]
    header = ["Target", "Test success, mean (range)", "Queries, all seeds", "Queries, chosen seed"]
    return out_rows + "\n\n" + _table(header, extra)


def breakeven_table(out: Path) -> str:
    """Images needed before GP's one-off evolution costs fewer queries than a per-image attack.

    Query cost only: the success rates of the attacks differ.
    """
    gp_runs = pd.read_csv(out / "gp_runs.csv")
    main = pd.read_csv(out / "main.csv")
    rows = []
    for target, g in gp_runs.groupby("target", sort=False):
        chosen = g[g.chosen == 1].evolution_queries.iloc[0]
        for attack in PER_IMAGE:
            q = main[(main.target == target) & (main.attack == attack)].mean_queries.mean()
            total = g.evolution_queries.sum()
            rows.append([target, attack, _f(chosen / q, 0), _f(total / q, 0)])
    header = ["Target", "Compared with", "Images, chosen seed only", "Images, all seeds"]
    return _table(header, rows)


def epsilon_table(out: Path) -> str:
    df = pd.read_csv(out / "epsilon.csv")
    paired = pd.read_csv(out / "epsilon_paired.csv")
    rows = []
    for eps in sorted(df.eps.unique()):
        row = [_f(eps)]
        for attack in ("GA", "Two-phase GA", "SimBA", "GP"):
            for target in (BASELINE, ENSEMBLE):
                g = df[(df.eps == eps) & (df.attack == attack) & (df.target == target)]
                row.append(_f(g.asr.mean()))
            p = paired[(paired.eps == eps) & (paired.attack == attack)].p_value
            row.append(_p(p.max()))
        rows.append(row)
    header = ["eps"]
    for attack in ("GA", "Two-phase GA", "SimBA"):
        header += [f"{attack} baseline", f"{attack} ensemble", f"{attack} p (largest)"]
    header += ["GP baseline", "GP ensemble", "GP p"]
    return _table(header, rows)


def budget_table(out: Path) -> str:
    df = pd.read_csv(out / "budget.csv")
    points = [q for q in (30, 90, 300, 900, 1830) if q in set(df.queries)]
    points = points or sorted(df.queries.unique())[-4:]  # quick runs have none of those
    rows = []
    for (target, attack), g in df.groupby(["target", "attack"], sort=False):
        g = g.set_index("queries")
        rows.append([target, attack] + [_f(g.asr_mean[q]) for q in points])
    return _table(["Target", "Attack"] + [f"{q} queries" for q in points], rows)


def ablation_table(out: Path) -> str:
    ga = pd.read_csv(out / "ablation_ga.csv")
    rows = [
        [
            name,
            f"{_f(g.asr.mean())} ({_span(g.asr)})",
            _f(g.mean_l2.mean()),
            _f(g.mean_l2_first.mean()),
            _f(g.mean_queries.mean(), 0),
        ]
        for name, g in ga.groupby("variant", sort=False)
    ]
    first = _table(
        ["GA variant", "Success, mean (range)", "L2", "L2 at first success", "Queries"], rows
    )
    gp = pd.read_csv(out / "ablation_gp.csv")
    rows = [
        [
            name,
            _f(g["size"].mean(), 1),
            _f(g.depth.mean(), 1),
            _f(g.train_asr.mean()),
            f"{_f(g.test_asr.mean())} ({_span(g.test_asr)})",
            _f(g[g.chosen == 1].test_asr.iloc[0]),
        ]
        for name, g in gp.groupby("variant", sort=False)
    ]
    header = ["GP variant", "Size", "Depth", "Train", "Test, mean (range)", "Test, chosen seed"]
    return first + "\n\n" + _table(header, rows)


def holdout_table(out: Path) -> str:
    df = pd.read_csv(out / "holdout.csv")
    paired = pd.read_csv(out / "holdout_paired.csv")
    rows = []
    for attack, g in df.groupby("attack", sort=False):
        p = paired[paired.b == attack]
        rows.append(
            [
                attack,
                str(g.n.iloc[0]),
                f"{_f(g.asr.mean(), 3)} ({_span(g.asr, 3)})",
                _f(p.l2_b.mean()) if len(p) else "-",
                _f(p.l2_a.mean()) if len(p) else "-",
                _f(g.mean_queries.mean(), 0),
                _p(p.p_value.max()) if len(p) else "-",
            ]
        )
    header = ["Attack", "Images", "Success, mean (range)"]
    header += ["L2", "Two-phase L2, same images", "Queries spent"]
    return _table(header + ["p against two-phase (largest)"], rows)


def knn_table(out: Path) -> str:
    df = pd.read_csv(out / "knn.csv")
    paired = pd.read_csv(out / "knn_paired.csv").set_index("b")
    rows = []
    for name, g in df.groupby("attack", sort=False):
        rows.append(
            [
                name,
                f"{_f(g.asr.mean())} ({_span(g.asr)})" if len(g) > 1 else _f(g.asr.iloc[0]),
                _f(g.mean_first_success_query.mean(), 0),
                _f(g.mean_queries.mean(), 0),
                _f(g.mean_l2.mean()),
                _p(paired.p_value[name]) if name in paired.index else "-",
            ]
        )
    header = ["Attack on k-NN", "Success", "Queries to first success", "Queries spent", "L2"]
    table = _table(header + ["p against nearest-class"], rows)
    u = pd.read_csv(out / "knn_union.csv").iloc[0]
    return table + f"\n\nFooled by at least one attack: {u.fooled_by_any_attack} of {u.n} images."


def defense_table(out: Path) -> str:
    info = pd.read_csv(out / "defense_models.csv")
    df = pd.read_csv(out / "defense.csv")
    paired = pd.read_csv(out / "defense_paired.csv")
    rows = [
        [
            r.model,
            str(r.training_images),
            str(r.adversarial_images),
            _f(r.test_accuracy, 3),
            _f(r.attack_set_accuracy),
        ]
        for r in info.itertuples()
    ]
    first = _table(
        ["Model", "Training images", "of which adversarial", "Test accuracy", "Attacked images"],
        rows,
    )
    after = info[info.model == "after"].iloc[0]
    note = (
        f"Hardening attacked {after.training_images_attacked} training images with "
        f"{after.hardening_queries} queries."
    )
    rows = []
    for attack, g in df.groupby("attack", sort=False):
        before, hard = g[g.model == "before"], g[g.model == "after"]
        p = paired[paired.attack == attack]
        rows.append(
            [
                attack,
                f"{_f(before.asr.mean())} ({_span(before.asr)})",
                f"{_f(hard.asr.mean())} ({_span(hard.asr)})",
                _f(before.mean_l2.mean()),
                _f(hard.mean_l2.mean()),
                str(p.n.iloc[0]),
                _p(p.p_value.max()),
            ]
        )
    header = ["Attack", "Success before", "Success after", "L2 before", "L2 after"]
    header += ["Paired images", "McNemar p (largest of seeds)"]
    return first + "\n\n" + note + "\n\n" + _table(header, rows)


def reproduction_table(out: Path) -> str:
    path = out / "reproduction.csv"
    if not path.exists():
        return "Not run (quick settings)."
    df = pd.read_csv(path)
    differ = df[df.match == 0]
    text = f"{int(df.match.sum())} of {len(df)} compared notebook values are reproduced."
    if len(differ):
        rows = [
            [r.run, r.target, r.quantity, str(r.notebook), f"{r.this_code:.4g}"]
            for r in differ.itertuples()
        ]
        text += "\n\n" + _table(["Run", "Target", "Quantity", "Notebook", "This code"], rows)
    return text


SECTIONS = {
    "main": main_table,
    "common": common_table,
    "clean": clean_table,
    "members": members_table,
    "paired": paired_table,
    "l2": l2_table,
    "gp": gp_table,
    "breakeven": breakeven_table,
    "epsilon": epsilon_table,
    "budget": budget_table,
    "ablation": ablation_table,
    "holdout": holdout_table,
    "holdout_l2": holdout_l2_table,
    "knn": knn_table,
    "defense": defense_table,
    "reproduction": reproduction_table,
}


def write_report(out: Path, readme: Path | None = None) -> None:
    """Write summary.md. With a README, replace the text between its results markers."""
    out = Path(out)
    tables = {name: make(out) for name, make in SECTIONS.items()}
    text = "# Result tables\n\nGenerated from the CSV files by `evoattack report`.\n"
    text += "".join(f"\n## {name}\n\n{table}\n" for name, table in tables.items())
    (out / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    if readme:
        body = readme.read_text(encoding="utf-8")
        for name, table in tables.items():
            pattern = rf"(<!-- results:{name} -->\n).*?(<!-- /results -->)"
            body = re.sub(pattern, lambda m, t=table: f"{m[1]}{t}\n{m[2]}", body, flags=re.DOTALL)
        readme.write_text(body, encoding="utf-8", newline="\n")
    print("summary.md written")
