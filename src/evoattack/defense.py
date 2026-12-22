"""Adversarial training: retrain on clean images plus GA examples made from training images."""

import numpy as np

from .config import GAConfig
from .ga import ga_attack
from .models import Target, train_baseline


def harden(
    model,
    X_train,
    y_train,
    eps: float,
    cfg: GAConfig | None = None,
    model_seed: int = 42,
    attack_seed: int = 7_000_000,
    n_images: int | None = None,
):
    """Return (hardened model, adversarial images used, their labels, queries spent).

    Only training images are attacked. The new model has the same architecture and seed and is
    trained from scratch.
    """
    X, y = X_train[:n_images], y_train[:n_images]
    target = Target("model being hardened", model.predict_proba)
    result = ga_attack(target, X, y, eps, cfg, seed=attack_seed)
    X_adv, y_adv = result.adv[result.success], y[result.success]
    hardened = train_baseline(
        np.concatenate([X_train, X_adv]), np.concatenate([y_train, y_adv]), model_seed
    )
    return hardened, X_adv, y_adv, target.queries
