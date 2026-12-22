"""All settings in one place. The defaults are the values used in the course notebook."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GAConfig:
    pop: int = 30
    gens: int = 60
    pc: float = 0.8  # probability of crossover
    pm: float = 0.10  # per-pixel mutation probability
    sigma: float = 0.4  # mutation step, as a fraction of eps
    tournament: int = 3
    elite: int = 2
    lam: float = 0.10  # weight of the L2 term in the fitness
    patience: int = 8  # generations without improvement after the first success
    two_phase: bool = False  # leave the L2 term out until the image has been fooled once

    @property
    def max_queries(self) -> int:
        """Most queries one image can cost: the first population plus one per generation."""
        return self.pop * (self.gens + 1)


@dataclass(frozen=True)
class GPConfig:
    pop: int = 100
    gens: int = 40
    seeds: tuple[int, ...] = (1, 2, 3, 4, 5)
    tournament: int = 5
    elite: int = 2
    max_depth: int = 6
    alpha: float = 0.002  # parsimony: cost per tree node
    beta: float = 0.05  # cost of the mean L2 distance
    p_cross: float = 0.7
    p_submut: float = 0.2  # the remaining 10% is point mutation


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    eps: float = 0.25  # L-infinity limit; pixels are in [0, 1]
    n_attack: int = 100
    n_gp_train: int = 60
    n_seeds: int = 5  # seeds for the per-image attacks
    n_eps_seeds: int = 3
    eps_list: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
    n_harden: int | None = None  # training images used for hardening (None = all)
    n_holdout: int | None = None  # unused test images for the holdout check (None = all)
    ga: GAConfig = field(default_factory=GAConfig)
    gp: GPConfig = field(default_factory=GPConfig)


def quick_config() -> ExperimentConfig:
    """Tiny settings for tests and smoke runs. The numbers mean nothing."""
    return ExperimentConfig(
        n_attack=6,
        n_gp_train=8,
        n_seeds=2,
        n_eps_seeds=1,
        eps_list=(0.10, 0.25),
        n_harden=30,
        n_holdout=10,
        ga=GAConfig(pop=8, gens=3),
        gp=GPConfig(pop=10, gens=3, seeds=(1, 2)),
    )
