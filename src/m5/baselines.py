"""Modèles de référence (baselines).

Toutes les fonctions prennent un historique `train` (n_series x T) et renvoient
une prévision (n_series x horizon). Elles sont vectorisées sur les séries :
quelques secondes pour les 30 490 séries de M5.

Pourquoi des baselines ? Un modèle de ML n'a de valeur que s'il bat
nettement ces méthodes simples, utilisées depuis longtemps en supply chain.
"""
from __future__ import annotations

import numpy as np

HORIZON = 28


def naive(train: np.ndarray, h: int = HORIZON) -> np.ndarray:
    """Dernière valeur observée, répétée."""
    return np.repeat(train[:, -1:], h, axis=1).astype(np.float32)


def seasonal_naive(train: np.ndarray, h: int = HORIZON, season: int = 7) -> np.ndarray:
    """La dernière semaine observée, répétée (capte l'effet week-end)."""
    last = train[:, -season:]
    reps = int(np.ceil(h / season))
    return np.tile(last, reps)[:, :h].astype(np.float32)


def moving_average(train: np.ndarray, h: int = HORIZON, window: int = 28) -> np.ndarray:
    """Moyenne des `window` derniers jours, répétée."""
    m = train[:, -window:].mean(axis=1, keepdims=True)
    return np.repeat(m, h, axis=1).astype(np.float32)


def seasonal_moving_average(train: np.ndarray, h: int = HORIZON, weeks: int = 4, season: int = 7) -> np.ndarray:
    """Pour chaque jour de la semaine, moyenne des `weeks` dernières occurrences."""
    last = train[:, -weeks * season:].reshape(train.shape[0], weeks, season).mean(axis=1)
    reps = int(np.ceil(h / season))
    return np.tile(last, reps)[:, :h].astype(np.float32)


def ma_with_weekday_profile(train: np.ndarray, h: int = HORIZON, window: int = 28,
                            profile_weeks: int = 12, season: int = 7) -> np.ndarray:
    """Niveau = moyenne 28 j ; forme = profil jour de semaine estimé sur 12 semaines.

    Le profil est calculé au niveau de toutes les séries réunies (plus stable
    que série par série, où beaucoup de jours valent 0).
    """
    level = train[:, -window:].mean(axis=1, keepdims=True)
    hist = train[:, -profile_weeks * season:].sum(axis=0).reshape(profile_weeks, season).mean(axis=0)
    profile = hist / hist.mean() if hist.mean() > 0 else np.ones(season)
    reps = int(np.ceil(h / season))
    return (level * np.tile(profile, reps)[:h]).astype(np.float32)


def croston_sba(train: np.ndarray, h: int = HORIZON, alpha: float = 0.1) -> np.ndarray:
    """Croston avec correction Syntetos-Boylan (SBA), adapté à la demande intermittente.

    On lisse séparément la taille des ventes non nulles (z) et l'intervalle
    entre deux ventes (p). Prévision = (1 - alpha/2) * z / p, constante.
    """
    n, T = train.shape
    z = np.zeros(n)
    p = np.ones(n)
    q = np.ones(n)  # jours écoulés depuis la dernière vente
    seen = np.zeros(n, dtype=bool)
    for t in range(T):
        y = train[:, t]
        pos = y > 0
        first = pos & ~seen
        upd = pos & seen
        z[first] = y[first]
        p[first] = q[first]
        z[upd] += alpha * (y[upd] - z[upd])
        p[upd] += alpha * (q[upd] - p[upd])
        seen |= pos
        q = np.where(pos, 1, q + 1)
    f = np.where(seen, (1 - alpha / 2) * z / p, 0.0)
    return np.repeat(f[:, None], h, axis=1).astype(np.float32)


BASELINES = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "moving_average_28": moving_average,
    "seasonal_ma_4w": seasonal_moving_average,
    "ma28_x_weekday": ma_with_weekday_profile,
    "croston_sba": croston_sba,
}
