"""One function per experiment. Each returns {file name: DataFrame} (or a JSON-able object).

A few experiments reuse files written by others (see NEEDS); everything else is recomputed, so
independent experiments can run side by side in separate processes.
"""

import json
from dataclasses import replace
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from . import gp
from .baselines import (
    nearest_class_attack,
    random_sign_attack,
    simba_attack,
    simba_shrink_attack,
)
from .config import ExperimentConfig
from .data import fixed_attack_set, gp_train_set, holdout_set, load_splits
from .defense import harden
from .ga import ga_attack
from .metrics import margin, mcnemar_exact, paired_l2, summarise
from .models import BASELINE, ENSEMBLE, HARD, MEMBER_NAMES, TARGET_NAMES, ModelZoo, Target
from .result import AttackResult

MAIN_TARGETS = (BASELINE, ENSEMBLE)
TWO_PHASE = "Two-phase GA"  # the GA with its L2 term off until the first success
SHRINK = "SimBA + shrink"  # SimBA with the rest of its budget spent on a smaller change
SEARCH_ATTACKS = ("GA", TWO_PHASE, "Random-sign", "SimBA")
# SHRINK fools exactly the images SimBA does, so only the experiments that compare L2 run it
MAIN_ATTACKS = (*SEARCH_ATTACKS, SHRINK)
SEED_STEP = 100_000  # seed s of an attack starts at base + s * SEED_STEP

NEEDS = {
    "transfer": ("adv_main.npz", "adv_members.npz"),
    "epsilon": ("best_programs.json",),
    "budget": ("main_images.csv",),
    "reproduce": ("main.csv", "members_images.csv", "gp_runs.csv"),
}


class Context:
    """Data, models and settings shared by the experiments of one process."""

    def __init__(self, cfg: ExperimentConfig, out: Path):
        self.cfg, self.out = cfg, Path(out)

    @cached_property
    def splits(self):
        return load_splits(self.cfg.seed)

    @cached_property
    def zoo(self) -> ModelZoo:
        return ModelZoo(self.splits.Xtr, self.splits.ytr, self.cfg.seed)

    @cached_property
    def attack_set(self):
        models = (self.zoo.baseline, self.zoo.ensemble)
        X, y, _ = fixed_attack_set(self.splits, models, self.cfg.n_attack, self.cfg.seed)
        return X, y

    @cached_property
    def gp_set(self):
        models = (self.zoo.baseline, self.zoo.ensemble)
        X, y, _ = gp_train_set(self.splits, models, self.cfg.n_gp_train)
        return X, y

    def ga_seed(self, target: str, s: int = 0) -> int:
        """Seed 0 is exactly the notebook's: SEED + 1000 * (position of the target)."""
        return self.cfg.seed + 1000 * TARGET_NAMES.index(target) + s * SEED_STEP

    def attack(self, attack: str, target: Target, X, y, s: int = 0, eps: float | None = None):
        cfg = self.cfg
        eps = cfg.eps if eps is None else eps
        seed = self.ga_seed(target.name if target.name in TARGET_NAMES else BASELINE, s)
        if attack in ("GA", TWO_PHASE):
            ga = replace(cfg.ga, two_phase=attack == TWO_PHASE)
            return ga_attack(target, X, y, eps, ga, seed)
        if attack == "Random-sign":
            return random_sign_attack(
                target, X, y, eps, cfg.ga.max_queries, seed + 500, chunk=cfg.ga.pop
            )
        if attack in ("SimBA", SHRINK):  # same seed: SHRINK starts from that very SimBA run
            run = simba_shrink_attack if attack == SHRINK else simba_attack
            return run(target, X, y, eps, cfg.ga.max_queries, seed + 700)
        raise ValueError(attack)


def _image_rows(X, result: AttackResult, correct=None, **labels) -> list[dict]:
    delta = result.adv - X
    return [
        {
            **labels,
            "image": i,
            "clean_correct": True if correct is None else bool(correct[i]),
            "success": int(result.success[i]),
            "queries": int(result.queries[i]),
            "first_success_query": int(result.first_success_query[i]),
            "l2": float(np.linalg.norm(delta[i])) if result.success[i] else np.nan,
            "linf": float(np.abs(delta[i]).max()) if result.success[i] else np.nan,
        }
        for i in range(len(X))
    ]


def _paired_row(first, second, **labels) -> dict:
    only_a, only_b, p = mcnemar_exact(first, second)
    return {
        **labels,
        "n": len(first),
        "asr_a": float(np.mean(first)),
        "asr_b": float(np.mean(second)),
        "only_a": only_a,
        "only_b": only_b,
        "p_value": p,
    }


def _l2_rows(X, results: dict, **labels) -> list[dict]:
    """L2 of the two-phase GA against SimBA, shrunk and not, on the images both fooled."""
    first = results[TWO_PHASE]
    rows = []
    for other in (SHRINK, "SimBA"):
        second = results[other]
        both = first.success & second.success
        l2 = [np.linalg.norm(r.adv[both] - X[both], axis=1) for r in (first, second)]
        rows.append({**labels, "a": TWO_PHASE, "b": other} | paired_l2(*l2))
    return rows


def clean(ctx: Context) -> dict:
    XA, yA = ctx.attack_set
    s = ctx.splits
    rows = [
        {
            "model": name,
            "test_accuracy": float((ctx.zoo.predict(name, s.Xte) == s.yte).mean()),
            "test_n": len(s.yte),
            "attack_set_accuracy": float((ctx.zoo.predict(name, XA) == yA).mean()),
            "attack_set_n": len(yA),
        }
        for name in (*TARGET_NAMES, HARD)
    ]
    for row in rows[:-1]:  # hard voting has no probabilities, so no margin
        m = margin(ctx.zoo.target(row["model"]).proba(XA), yA)
        row["attack_set_median_margin"] = float(np.median(m))
        row["attack_set_margin_above_0.99"] = float((m > 0.99).mean())
    return {"clean.csv": pd.DataFrame(rows)}


def _run_gp(ctx: Context, target_name: str, alpha: float | None = None) -> list[dict]:
    """Evolve one program per seed on validation images, then score each on the attack set."""
    cfg = ctx.cfg.gp if alpha is None else replace(ctx.cfg.gp, alpha=alpha)
    (XG, yG), (XA, yA) = ctx.gp_set, ctx.attack_set
    runs = []
    for seed in cfg.seeds:
        run = gp.evolve(ctx.zoo.target(target_name), XG, yG, ctx.cfg.eps, seed, cfg)
        adv = gp.apply_program(run["tree"], XA, ctx.cfg.eps)
        run["success"] = ctx.zoo.predict(target_name, adv) != yA
        run["adv"] = adv
        runs.append(run)
    best = min(runs, key=lambda d: d["fitness"])  # chosen on TRAINING fitness only
    for run in runs:
        run["chosen"] = run is best
    return runs


def _gp_row(target: str, run: dict) -> dict:
    return {
        "target": target,
        "seed": run["seed"],
        "train_fitness": run["fitness"],
        "train_asr": run["train_asr"],
        "test_asr": float(run["success"].mean()),
        "size": gp.size(run["tree"]),
        "depth": gp.depth(run["tree"]),
        "evolution_queries": run["queries"],
        "chosen": int(run["chosen"]),
    }


def main(ctx: Context) -> dict:
    """The per-image attacks (several seeds) and GP against the baseline and the ensemble."""
    XA, yA = ctx.attack_set
    rows, images, paired, programs, gp_rows, gp_history = [], [], [], {}, [], []
    adv_sets, first_seed, l2_paired = {}, {}, []
    for target_name in MAIN_TARGETS:
        results = [{} for _ in range(ctx.cfg.n_seeds)]  # per seed: {attack: result}
        for attack in MAIN_ATTACKS:
            for s in range(ctx.cfg.n_seeds):
                res = ctx.attack(attack, ctx.zoo.target(target_name), XA, yA, s)
                results[s][attack] = res
                labels = {"attack": attack, "target": target_name, "seed": s}
                rows.append({**labels, **summarise(XA, res)})
                images += _image_rows(XA, res, **labels)
                if s == 0:
                    adv_sets[f"{attack}|{target_name}"] = res.adv
                    first_seed[(attack, target_name)] = res.success
                print(f"main: {attack} vs {target_name} seed {s}: ASR {res.success.mean():.2f}")
        for s, by_attack in enumerate(results):
            l2_paired += _l2_rows(XA, by_attack, target=target_name, seed=s)

        runs = _run_gp(ctx, target_name)
        gp_rows += [_gp_row(target_name, r) for r in runs]
        gp_history += [
            {
                "target": target_name,
                "seed": r["seed"],
                "generation": g,
                "best_fitness": h[0],
                "best_train_asr": h[1],
                "mean_fitness": h[2],
            }
            for r in runs
            for g, h in enumerate(r["history"])
        ]
        best = next(r for r in runs if r["chosen"])
        programs[target_name] = {
            "seed": best["seed"],
            "program": gp.to_text(best["tree"]),
            "english": gp.english(best["tree"]),
            "size": gp.size(best["tree"]),
            "depth": gp.depth(best["tree"]),
            "train_asr": best["train_asr"],
        }
        adv = np.where(best["success"][:, None], best["adv"], XA)
        ok = best["success"]
        res = AttackResult(
            adv,
            ok,
            np.ones(len(XA), dtype=int),
            np.where(ok, 1, -1),
            np.where(ok, np.linalg.norm(adv - XA, axis=1), np.nan),
            [],
        )
        labels = {"attack": "GP", "target": target_name, "seed": best["seed"]}
        rows.append({**labels, **summarise(XA, res)})
        images += _image_rows(XA, res, **labels)
        adv_sets[f"GP|{target_name}"] = best["adv"]  # every image, fooled or not
        first_seed[("GP", target_name)] = ok

        for other in (TWO_PHASE, "Random-sign", "SimBA", "GP"):
            paired.append(
                _paired_row(
                    first_seed[("GA", target_name)],
                    first_seed[(other, target_name)],
                    target=target_name,
                    a="GA",
                    b=other,
                )
            )

    for attack in (*SEARCH_ATTACKS, "GP"):
        paired.append(
            _paired_row(
                first_seed[(attack, BASELINE)],
                first_seed[(attack, ENSEMBLE)],
                target="both",
                a=f"{attack} on {BASELINE}",
                b=f"{attack} on {ENSEMBLE}",
            )
        )

    np.savez_compressed(ctx.out / "adv_main.npz", **adv_sets)
    return {
        "main.csv": pd.DataFrame(rows),
        "main_images.csv": pd.DataFrame(images),
        "main_paired.csv": pd.DataFrame(paired),
        "l2_paired.csv": pd.DataFrame(l2_paired),
        "gp_runs.csv": pd.DataFrame(gp_rows),
        "gp_history.csv": pd.DataFrame(gp_history),
        "best_programs.json": programs,
        "examples.csv": _examples(ctx, adv_sets, first_seed),
    }


def _examples(ctx: Context, adv_sets, success, n: int = 5) -> pd.DataFrame:
    """Pixels of a few images that all attacks fooled (first ones by index), for the figure."""
    XA, yA = ctx.attack_set
    attacks = ("GA", "SimBA", "GP")
    every = np.logical_and.reduce([success[(a, BASELINE)] for a in attacks])
    chosen = list(np.where(every)[0]) + list(np.where(~every)[0])
    rows = []
    for i in chosen[:n]:
        versions = [("original", XA[i])] + [(a, adv_sets[f"{a}|{BASELINE}"][i]) for a in attacks]
        for kind, image in versions:
            rows.append(
                {
                    "image": int(i),
                    "kind": kind,
                    "true": int(yA[i]),
                    "predicted": int(ctx.zoo.predict(BASELINE, image[None])[0]),
                    **{f"p{j}": float(v) for j, v in enumerate(image)},
                }
            )
    return pd.DataFrame(rows)


def members(ctx: Context) -> dict:
    """GA against each member. ASR counts only images that member gets right when clean.

    Success is judged by the member's own label. The GA only sees probabilities, and for the SVM
    these (Platt scaling) can disagree with the label, so the share that looked fooled to the GA
    is saved separately as `asr_by_proba`.
    """
    XA, yA = ctx.attack_set
    rows, images, adv_sets = [], [], {}
    for name in MEMBER_NAMES:
        correct = ctx.zoo.predict(name, XA) == yA
        for s in range(ctx.cfg.n_seeds):
            res = ctx.attack("GA", ctx.zoo.target(name), XA, yA, s)
            fooled = res.success & (ctx.zoo.predict(name, res.adv) != yA)
            judged = replace(res, success=fooled)
            rows.append(
                {"target": name, "seed": s, **summarise(XA, judged, keep=correct)}
                | {"asr_by_proba": float(res.success[correct].mean())}
            )
            new = _image_rows(XA, judged, correct, attack="GA", target=name, seed=s)
            images += [row | {"success_by_proba": int(ok)} for row, ok in zip(new, res.success)]
            if s == 0:
                adv_sets[f"GA|{name}"] = res.adv
            print(f"members: GA vs {name} seed {s}: ASR {rows[-1]['asr']:.2f}")
    np.savez_compressed(ctx.out / "adv_members.npz", **adv_sets)
    return {"members.csv": pd.DataFrame(rows), "members_images.csv": pd.DataFrame(images)}


def transfer(ctx: Context) -> dict:
    """Accuracy of every model on every adversarial set (attack seed 0)."""
    XA, yA = ctx.attack_set
    sets = {"Clean": XA}
    rng = np.random.default_rng(ctx.cfg.seed)
    noise = ctx.cfg.eps * (2.0 * rng.integers(0, 2, XA.shape) - 1.0)
    sets["Random +-eps noise (no target)"] = np.clip(XA + noise, 0, 1)
    adv = {**np.load(ctx.out / "adv_main.npz"), **np.load(ctx.out / "adv_members.npz")}
    order = [("GA", t) for t in TARGET_NAMES]
    order += [(a, t) for a in ("Random-sign", "SimBA", "GP") for t in MAIN_TARGETS]
    for attack, target in order:
        sets[f"{attack} -> {target}"] = adv[f"{attack}|{target}"]
    rows = [
        {
            "adversarial_set": set_name,
            "model": model,
            "accuracy": float((ctx.zoo.predict(model, images) == yA).mean()),
        }
        for set_name, images in sets.items()
        for model in (*TARGET_NAMES, HARD)
    ]
    return {"transfer.csv": pd.DataFrame(rows)}


def epsilon(ctx: Context) -> dict:
    """Both GAs and SimBA re-run, GP programs re-applied (not re-evolved), over many eps."""
    XA, yA = ctx.attack_set
    programs = json.loads((ctx.out / "best_programs.json").read_text(encoding="utf-8"))
    rows, paired = [], []
    for eps in ctx.cfg.eps_list:
        flags = {}
        for target_name in MAIN_TARGETS:
            for attack in ("GA", TWO_PHASE, "SimBA"):
                for s in range(ctx.cfg.n_eps_seeds):
                    res = ctx.attack(attack, ctx.zoo.target(target_name), XA, yA, s, eps=eps)
                    flags[(attack, target_name, s)] = res.success
                    rows.append(
                        {"attack": attack, "target": target_name, "eps": eps, "seed": s}
                        | summarise(XA, res)
                    )
                    rate = res.success.mean()
                    print(f"epsilon: {eps} {attack} vs {target_name} seed {s}: {rate:.2f}")
            tree = gp.from_text(programs[target_name]["program"])
            adv = gp.apply_program(tree, XA, eps)
            ok = ctx.zoo.predict(target_name, adv) != yA
            flags[("GP", target_name, 0)] = ok
            res = AttackResult(
                adv,
                ok,
                np.ones(len(XA), dtype=int),
                np.where(ok, 1, -1),
                np.where(ok, np.linalg.norm(adv - XA, axis=1), np.nan),
                [],
            )
            rows.append(
                {"attack": "GP", "target": target_name, "eps": eps, "seed": 0} | summarise(XA, res)
            )
        n = ctx.cfg.n_eps_seeds
        for attack, seeds in (("GA", n), (TWO_PHASE, n), ("SimBA", n), ("GP", 1)):
            for s in range(seeds):
                paired.append(
                    _paired_row(
                        flags[(attack, BASELINE, s)],
                        flags[(attack, ENSEMBLE, s)],
                        attack=attack,
                        eps=eps,
                        seed=s,
                    )
                )
    return {"epsilon.csv": pd.DataFrame(rows), "epsilon_paired.csv": pd.DataFrame(paired)}


def budget(ctx: Context) -> dict:
    """Share of images fooled after q queries, from main's first_success_query."""
    images = pd.read_csv(ctx.out / "main_images.csv")
    images = images[images.attack.isin(SEARCH_ATTACKS)]
    top = ctx.cfg.ga.max_queries
    grid = sorted({1, *range(ctx.cfg.ga.pop, top + 1, ctx.cfg.ga.pop), 5, 10, 20, 50, top})
    rows = []
    for (attack, target), group in images.groupby(["attack", "target"], sort=False):
        for q in grid:
            hit = (group.first_success_query > 0) & (group.first_success_query <= q)
            per_seed = hit.groupby(group.seed).mean()
            rows.append(
                {
                    "attack": attack,
                    "target": target,
                    "queries": q,
                    "asr_mean": float(per_seed.mean()),
                    "asr_min": float(per_seed.min()),
                    "asr_max": float(per_seed.max()),
                }
            )
    return {"budget.csv": pd.DataFrame(rows)}


def ablation(ctx: Context) -> dict:
    """GA without one ingredient at a time, and GP without parsimony. Baseline MLP only."""
    XA, yA = ctx.attack_set
    ga = ctx.cfg.ga
    variants = {
        "full GA": ga,
        "no crossover": replace(ga, pc=0.0),
        "no mutation": replace(ga, pm=0.0),
        "no elitism": replace(ga, elite=0),
        "no L2 term": replace(ga, lam=0.0),
    }
    rows = []
    for name, cfg in variants.items():
        for s in range(ctx.cfg.n_seeds):
            res = ga_attack(
                ctx.zoo.target(BASELINE), XA, yA, ctx.cfg.eps, cfg, ctx.ga_seed(BASELINE, s)
            )
            rows.append({"variant": name, "seed": s} | summarise(XA, res))
            print(f"ablation: {name} seed {s}: ASR {res.success.mean():.2f}")
    gp_rows = []
    for name, alpha in (("with parsimony", ctx.cfg.gp.alpha), ("no parsimony", 0.0)):
        for run in _run_gp(ctx, BASELINE, alpha=alpha):
            gp_rows.append({"variant": name} | _gp_row(BASELINE, run))
        print(f"ablation: GP {name} done")
    return {"ablation_ga.csv": pd.DataFrame(rows), "ablation_gp.csv": pd.DataFrame(gp_rows)}


def holdout(ctx: Context) -> dict:
    """The per-image attacks on the baseline again, on test images not used anywhere else.

    The two-phase GA was designed after seeing results on the attack set, so this is the fair
    test of it.
    """
    models = (ctx.zoo.baseline, ctx.zoo.ensemble)
    _, _, used = fixed_attack_set(ctx.splits, models, ctx.cfg.n_attack, ctx.cfg.seed)
    X, y, _ = holdout_set(ctx.splits, models, used, ctx.cfg.n_holdout)
    rows, paired, l2_paired = [], [], []
    for s in range(ctx.cfg.n_seeds):
        results = {}
        for attack in MAIN_ATTACKS:
            results[attack] = ctx.attack(attack, ctx.zoo.target(BASELINE), X, y, s)
            rows.append({"attack": attack, "seed": s} | summarise(X, results[attack]))
            print(f"holdout: {attack} seed {s}: ASR {rows[-1]['asr']:.2f}")
        new = results[TWO_PHASE]
        for other in ("GA", "Random-sign", "SimBA", SHRINK):
            old = results[other]
            both = new.success & old.success
            l2 = [np.linalg.norm(r.adv[both] - X[both], axis=1).mean() for r in (new, old)]
            paired.append(
                _paired_row(new.success, old.success, a=TWO_PHASE, b=other, seed=s)
                | {"images_both_fooled": int(both.sum()), "l2_a": l2[0], "l2_b": l2[1]}
            )
        l2_paired += _l2_rows(X, results, target=BASELINE, seed=s)
    return {
        "holdout.csv": pd.DataFrame(rows),
        "holdout_paired.csv": pd.DataFrame(paired),
        "holdout_l2_paired.csv": pd.DataFrame(l2_paired),
    }


def knn(ctx: Context) -> dict:
    """Is k-NN robust, or was the GA just lost? Compare with an attack that walks to neighbours."""
    XA, yA = ctx.attack_set
    s_ = ctx.splits
    correct = ctx.zoo.predict("kNN", XA) == yA
    rows, images, flags = [], [], {}
    no_l2 = replace(ctx.cfg.ga, lam=0.0)
    for attack in (*SEARCH_ATTACKS, "GA, no L2 term", "Nearest-class"):
        seeds = 1 if attack == "Nearest-class" else ctx.cfg.n_seeds
        for s in range(seeds):
            target = ctx.zoo.target("kNN")
            if attack == "Nearest-class":
                res = nearest_class_attack(
                    target, XA, yA, ctx.cfg.eps, s_.Xtr, s_.ytr, ctx.cfg.ga.max_queries
                )
            elif attack == "GA, no L2 term":
                seed = ctx.ga_seed("kNN", s)
                res = ga_attack(target, XA, yA, ctx.cfg.eps, no_l2, seed)
            else:
                res = ctx.attack(attack, target, XA, yA, s)
            flags[(attack, s)] = res.success[correct]
            labels = {"attack": attack, "target": "kNN", "seed": s}
            rows.append(labels | summarise(XA, res, keep=correct))
            images += _image_rows(XA, res, correct, **labels)
            print(f"knn: {attack} seed {s}: ASR {rows[-1]['asr']:.2f}")
    paired = [
        _paired_row(flags[("Nearest-class", 0)], flags[(a, 0)], a="Nearest-class", b=a)
        for a in (*SEARCH_ATTACKS, "GA, no L2 term")
    ]
    union = np.logical_or.reduce(list(flags.values()))
    summary = pd.DataFrame([{"n": int(correct.sum()), "fooled_by_any_attack": int(union.sum())}])
    return {
        "knn.csv": pd.DataFrame(rows),
        "knn_images.csv": pd.DataFrame(images),
        "knn_paired.csv": pd.DataFrame(paired),
        "knn_union.csv": summary,
    }


def defense(ctx: Context) -> dict:
    """Harden the baseline with GA examples from training images, then attack it again."""
    XA, yA = ctx.attack_set
    s_, cfg = ctx.splits, ctx.cfg
    before = ctx.zoo.baseline
    after, X_adv, _, queries = harden(
        before, s_.Xtr, s_.ytr, cfg.eps, cfg.ga, cfg.seed, n_images=cfg.n_harden
    )
    n_attacked = len(s_.Xtr[: cfg.n_harden])
    print(f"defense: {len(X_adv)} adversarial training images from {n_attacked}")

    models = {"before": before, "after": after}
    correct = {k: m.predict(XA) == yA for k, m in models.items()}
    both = correct["before"] & correct["after"]
    info = [
        {
            "model": k,
            "test_accuracy": float((m.predict(s_.Xte) == s_.yte).mean()),
            "attack_set_accuracy": float(correct[k].mean()),
            "training_images": len(s_.Xtr) + (len(X_adv) if k == "after" else 0),
            "adversarial_images": len(X_adv) if k == "after" else 0,
            "training_images_attacked": n_attacked if k == "after" else 0,
            "hardening_queries": queries if k == "after" else 0,
        }
        for k, m in models.items()
    ]
    rows, paired = [], []
    for attack in SEARCH_ATTACKS:
        for s in range(cfg.n_seeds):
            flags = {}
            for k, m in models.items():
                # a fresh attack that queries the model it is attacking (adaptive)
                res = ctx.attack(attack, Target(BASELINE, m.predict_proba), XA, yA, s)
                flags[k] = res.success
                rows.append(
                    {"attack": attack, "model": k, "seed": s} | summarise(XA, res, keep=correct[k])
                )
                print(f"defense: {attack} vs {k} seed {s}: ASR {rows[-1]['asr']:.2f}")
            paired.append(
                _paired_row(flags["before"][both], flags["after"][both], attack=attack, seed=s)
            )
    return {
        "defense_models.csv": pd.DataFrame(info),
        "defense.csv": pd.DataFrame(rows),
        "defense_paired.csv": pd.DataFrame(paired),
    }


def reproduce(ctx: Context) -> dict:
    """Compare seed 0 and the GP runs with the outputs saved inside the course notebook."""
    from .notebook import saved_results

    path = ctx.out.parent / "notebooks" / "original_course_notebook.ipynb"
    if not path.exists():
        print("reproduce: skipped, the notebook is not next to the output folder")
        return {}
    notebook = saved_results(path)
    main_df = pd.read_csv(ctx.out / "main.csv")
    member_images = pd.read_csv(ctx.out / "members_images.csv")
    ours = {}
    for target in MAIN_TARGETS:
        row = main_df[(main_df.attack == "GA") & (main_df.target == target) & (main_df.seed == 0)]
        ours[("GA", target, "asr")] = float(row.asr.iloc[0])
        ours[("GA", target, "mean_queries")] = float(row.mean_queries.iloc[0])
    # The notebook counted all 100 images, correct or not, and judged by probabilities.
    for target in MEMBER_NAMES:
        g = member_images[(member_images.target == target) & (member_images.seed == 0)]
        ours[("GA", target, "asr")] = float(g.success_by_proba.mean())
        ours[("GA", target, "mean_queries")] = float(g.queries.mean())
    for _, r in pd.read_csv(ctx.out / "gp_runs.csv").iterrows():
        for column in ("train_asr", "test_asr", "size", "depth"):
            ours[(f"GP seed {r.seed}", r.target, column)] = float(r[column])
    rows = []
    for key, saved in notebook.items():
        if key not in ours:
            continue
        digits = {"mean_queries": 1, "size": 0, "depth": 0}.get(key[2], 2)
        rows.append(
            {
                "run": key[0],
                "target": key[1],
                "quantity": key[2],
                "notebook": saved,
                "this_code": ours[key],
                "match": int(round(ours[key], digits) == round(saved, digits)),
            }
        )
    return {"reproduction.csv": pd.DataFrame(rows)}


EXPERIMENTS = {  # in an order that satisfies NEEDS
    "clean": clean,
    "main": main,
    "members": members,
    "transfer": transfer,
    "epsilon": epsilon,
    "budget": budget,
    "ablation": ablation,
    "holdout": holdout,
    "knn": knn,
    "defense": defense,
    "reproduce": reproduce,
}
