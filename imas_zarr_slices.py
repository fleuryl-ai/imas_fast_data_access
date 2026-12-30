"""Logique temporelle pure pour ``get_slice`` / ``get_sample`` sur le backend Zarr.

Aucune dépendance à IMAS-Python : les fonctions opèrent sur des
``numpy.ndarray`` 1D (``timebase`` croissant) et des feuilles 1D ou ND
dont le premier axe est temporel.

Conventions (calquées sur l'Access Layer) :
    * ``CLOSEST_INTERP`` : indice de ``t`` le plus proche de ``t_req``.
    * ``PREVIOUS_INTERP`` : dernier indice avec ``t <= t_req`` (le premier
      si ``t_req`` est avant le début).
    * ``LINEAR_INTERP`` : interpolation linéaire entre les deux voisins ;
      hors intervalle, on renvoie la première/dernière valeur (pas d'erreur).
    * ``UNDEFINED_INTERP`` / ``None`` : sélection brute dans ``[tmin, tmax]``
      (aucune interpolation).
"""

import numpy as np

# Valeurs alignées sur imas.ids_defs (dupliquées ici pour éviter de
# dépendre d'IMAS-Python dans ce module pur).
CLOSEST_INTERP = 1
PREVIOUS_INTERP = 2
LINEAR_INTERP = 3
UNDEFINED_INTERP = 0
UNDEFINED_TIME = -9e+40


def _check_timebase(timebase) -> np.ndarray:
    """Valide et convertit un timebase 1D croissant (strictement)."""
    t = np.asarray(timebase, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError(f"Timebase attendu 1D, reçu de forme {t.shape}.")
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        raise ValueError("Timebase non strictement croissant.")
    return t


def _check_leaf(data, name: str = "data") -> np.ndarray:
    arr = np.asarray(data)
    if arr.ndim == 0:
        raise ValueError(f"{name} attendu au moins 1D, reçu scalaire.")
    return arr


def select_index(timebase, t_requested: float, interpolation_method: int) -> int:
    """Indice de ``timebase`` correspondant à ``t_requested``."""
    t = _check_timebase(timebase)
    if len(t) == 0:
        raise ValueError("Timebase vide : impossible de sélectionner un indice.")
    if interpolation_method == CLOSEST_INTERP:
        return int(np.argmin(np.abs(t - t_requested)))
    if interpolation_method == PREVIOUS_INTERP:
        idx = int(np.searchsorted(t, t_requested, side="right")) - 1
        return max(idx, 0)
    raise ValueError(
        f"Interpolation {interpolation_method!r} non supportée pour "
        "select_index (attendu CLOSEST_INTERP ou PREVIOUS_INTERP)."
    )


def slice_leaf(data, timebase, t_requested: float, interpolation_method: int):
    """Feuille réduite à une tranche temporelle (forme ``(1, ...)``).

    Retourne ``(leaf_slice, [t_out])`` où ``leaf_slice`` a le même nombre
    de dimensions que ``data`` mais avec un premier axe de taille 1, et
    ``t_out`` est le timebase de sortie (la valeur requise, pour
    ``LINEAR_INTERP`` ; le temps effectif pour CLOSEST/PREVIOUS).
    """
    arr = _check_leaf(data)
    t = _check_timebase(timebase)
    if len(arr) == 0 or len(t) == 0:
        # Feuille vide : aucune valeur à extraire, forme restante conservée.
        return arr[:0], [t_requested]
    if interpolation_method == CLOSEST_INTERP:
        idx = select_index(t, t_requested, CLOSEST_INTERP)
        return arr[idx : idx + 1], [t[idx]]
    if interpolation_method == PREVIOUS_INTERP:
        idx = select_index(t, t_requested, PREVIOUS_INTERP)
        return arr[idx : idx + 1], [t[idx]]
    if interpolation_method == LINEAR_INTERP:
        if len(t) == 1:
            return arr[:1], [t_requested]
        if t_requested <= t[0]:
            return arr[:1], [t_requested]
        if t_requested >= t[-1]:
            return arr[-1:], [t_requested]
        lo = int(np.searchsorted(t, t_requested, side="right")) - 1
        hi = lo + 1
        frac = (t_requested - t[lo]) / (t[hi] - t[lo])
        # `arr[lo]` est scalaire pour une feuille 1D et un tableau pour
        # les feuilles ND : `expand_dims(..., 0)` donne toujours (1, *rest).
        return np.expand_dims(arr[lo] * (1.0 - frac) + arr[hi] * frac, 0), [t_requested]
    raise ValueError(f"Interpolation {interpolation_method!r} non supportée pour get_slice.")


def select_aos_indices(time_vector, t_requested: float, interpolation_method: int):
    """Indices ``(i_lo, i_hi, frac)`` d'un AoS temporel pour ``t_requested``.

    ``frac`` est la fraction d'interpolation entre les éléments ``i_lo``
    et ``i_hi`` : 0 pour CLOSEST/PREVIOUS (``i_lo == i_hi``), dans
    ``[0, 1)`` pour LINEAR. Hors intervalle, on borne sur le premier /
    dernier élément (comportement de ``slice_leaf``).
    """
    t = _check_timebase(time_vector)
    if len(t) == 0:
        raise ValueError("Vecteur de temps vide : impossible de sélectionner un élément d'AoS.")
    if interpolation_method == CLOSEST_INTERP:
        idx = select_index(t, t_requested, CLOSEST_INTERP)
        return idx, idx, 0.0
    if interpolation_method == PREVIOUS_INTERP:
        idx = select_index(t, t_requested, PREVIOUS_INTERP)
        return idx, idx, 0.0
    if interpolation_method == LINEAR_INTERP:
        if len(t) == 1:
            return 0, 0, 0.0
        if t_requested <= t[0]:
            return 0, 0, 0.0
        if t_requested >= t[-1]:
            return len(t) - 1, len(t) - 1, 0.0
        lo = int(np.searchsorted(t, t_requested, side="right")) - 1
        hi = lo + 1
        return lo, hi, (t_requested - t[lo]) / (t[hi] - t[lo])
    raise ValueError(f"Interpolation {interpolation_method!r} non supportée pour les AoS temporels.")


def sample_aos_indices(time_vector, tmin: float, tmax: float, dtime, interpolation_method):
    """Liste d'indices ``(i_lo, i_hi, frac)`` pour un ``get_sample`` sur un AoS temporel.

    Sans ``dtime`` ni interpolation : sélection brute dans ``[tmin, tmax]``
    (chaque élément ``(i, i, 0)``). Avec grille : un triplet par point de
    grille, interpolation par ``interpolation_method`` (défaut PREVIOUS).
    """
    t = _check_timebase(time_vector)
    if len(t) == 0:
        raise ValueError("Vecteur de temps vide : impossible d'échantillonner un AoS temporel.")
    if dtime is None and interpolation_method in (None, UNDEFINED_INTERP):
        return [(i, i, 0.0) for i in np.flatnonzero((t >= tmin) & (t <= tmax))]
    grid = _sample_grid(tmin, tmax, dtime, interpolation_method)
    method = interpolation_method if interpolation_method is not None else PREVIOUS_INTERP
    return [select_aos_indices(t, float(t_req), method) for t_req in grid]


def _sample_grid(tmin: float, tmax: float, dtime, interpolation_method) -> np.ndarray:
    """Grille de sortie pour ``get_sample`` avec ``dtime`` fourni.

    ``dtime`` scalaire **ou** tableau 0D / de taille 1 (``DBEntry`` convertit
    toujours ``dtime`` en ``np.atleast_1d``) : pas uniforme ``[tmin, tmin+dtime, …]``.
    Tableau de taille >= 2 : grille explicite.
    """
    if dtime is None:
        raise ValueError("Grille de sortie : dtime requis.")
    if np.isscalar(dtime) or np.asarray(dtime).size <= 1:
        step = float(np.asarray(dtime).ravel()[0])
        if step <= 0:
            raise ValueError(f"dtime doit être > 0, reçu {step}.")
        # np.arange arrondit mal les bords : on génère avec un compteur.
        n = int(np.floor((tmax - tmin) / step + 1e-9)) + 1
        grid = tmin + step * np.arange(n, dtype=np.float64)
        if len(grid) and grid[-1] < tmax - 1e-12:
            grid = np.append(grid, tmax)
        return grid
    grid = np.asarray(dtime, dtype=np.float64)
    if grid.ndim != 1:
        raise ValueError(f"dtime explicite attendu 1D, reçu de forme {grid.shape}.")
    return grid


def sample_leaf(data, timebase, tmin: float, tmax: float, dtime, interpolation_method):
    """Feuille réduite à la plage ``[tmin, tmax]`` (forme ``(k, ...)``).

    Retourne ``(leaf_sample, t_out)``. Sans ``dtime`` ni
    ``interpolation_method`` : sélection brute (``tmin <= t <= tmax``).
    Avec grille : interpolation point par point selon
    ``interpolation_method`` (défaut ``PREVIOUS_INTERP``).
    """
    arr = _check_leaf(data)
    t = _check_timebase(timebase)
    if len(arr) == 0 or len(t) == 0:
        # Feuille vide : sortie vide de même forme restante.
        return arr[:0], np.array([], dtype=np.float64)
    if dtime is None and interpolation_method in (None, UNDEFINED_INTERP):
        mask = (t >= tmin) & (t <= tmax)
        return arr[mask], t[mask]
    grid = _sample_grid(tmin, tmax, dtime, interpolation_method)
    method = interpolation_method if interpolation_method is not None else PREVIOUS_INTERP
    if method in (CLOSEST_INTERP, PREVIOUS_INTERP):
        indices = np.array(
            [select_index(t, t_req, method) for t_req in grid], dtype=np.int64
        )
        return arr[indices], np.asarray(grid, dtype=np.float64)
    if method == LINEAR_INTERP:
        out = np.empty((len(grid),) + arr.shape[1:], dtype=np.result_type(arr, np.float64))
        for i, t_req in enumerate(grid):
            # slice_leaf LINEAR renvoie une forme (1, *rest) : on enlève
            # l'axe temporel avant d'affecter la ligne `out[i]`.
            out[i] = np.squeeze(slice_leaf(arr, t, float(t_req), LINEAR_INTERP)[0], axis=0)
        return out, np.asarray(grid, dtype=np.float64)
    raise ValueError(f"Interpolation {method!r} non supportée pour get_sample.")
