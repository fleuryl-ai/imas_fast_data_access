"""Backend Zarr pour ``DBEntry.get()`` d'IMAS-Python, sans modifier IMAS-Python.

``install()`` monkeypatche ``DBEntry._select_implementation`` : les URI
contenant un paramètre ``zarr_store=...`` sont routées vers
``ZarrDBEntryImpl`` ; toutes les autres URI (``imas:``, ``.nc``) suivent
l'implémentation d'origine. ``uninstall()`` restaure le comportement
d'origine. IMAS-Python et IMAS-Core ne sont jamais modifiés.

Exemple :

    import imas
    from imas_zarr_backend import install

    install()
    uri = ("imas:hdf5?path=/data/west/54924/0;"
           "zarr_store=/tmp/test_imas_cache.zarr")
    with imas.DBEntry(uri, "r", dd_version="3.35.0") as db:
        ids = db.get("spectrometer_visible")  # lu depuis le store Zarr

Portée : ``get()``, ``get_slice()`` et ``get_sample()`` (lecture seule).
Le chargement paresseux (``lazy=True``) est supporté pour ``get()`` et
``get_slice()``. La conversion de version DD (``nbc_map``) est supportée
à la manière de ``db_entry_helpers.get_children`` : renommages 1:1,
absences ignorées, ``type_change`` ignorés. ``list_all_occurrences`` et
``list_filled_paths`` sont supportés. ``put`` / ``delete_data`` lèvent
``NotImplementedError``. Les datasets texte (``name``, ``identifier``, ...)
sont stockés en attr JSON sous ``texts/`` et lus par ``get()`` (non-lazy
et lazy). Les AoS temporels (ex. ``core_profiles/profiles_1d``) sont
supportés par ``get_slice``/``get_sample``.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

import numpy as np

from imas.backends.db_entry_impl import (
    DBEntryImpl,
    GetSampleParameters,
    GetSliceParameters,
)
from imas.exception import DataEntryException
from imas.ids_data_type import IDSDataType
from imas.ids_defs import IDS_TIME_MODES, IDS_TIME_MODE_INDEPENDENT
from imas.ids_factory import IDSFactory
from imas.ids_toplevel import IDSToplevel
from imas.ids_convert import NBCPathMap

from imas_zarr_cache import (
    AosView,
    FastImasZarrReader,
    parse_imas_hdf5_uri,
    read_dd_versions_from_master,
    resolve_ids_name,
)
from imas_zarr_slices import sample_leaf, slice_leaf

logger = logging.getLogger(__name__)

_ORIGINAL_SELECT_IMPLEMENTATION = None


# =====================================================================
# URI
# =====================================================================

def _query_params(uri: str) -> Dict[str, str]:
    """Paramètres de l'URI, séparés par ``&`` ou ``;`` (comme l'Access Layer).

    ``urllib.parse.parse_qs`` ne sépare pas sur ``;`` (Python >= 3.10) :
    ``imas:hdf5?path=/x;zarr_store=/y`` y donnerait ``path='/x;zarr_store=/y'``.
    """
    params: Dict[str, str] = {}
    for part in re.split(r"[&;]", urlparse(uri).query):
        if not part:
            continue
        name, _, value = part.partition("=")
        params[name] = value
    return params


def _is_zarr_uri(uri: Optional[str]) -> bool:
    """Vrai si l'URI porte un ``zarr_store=`` non vide."""
    if not uri:
        return False
    try:
        return bool(_query_params(uri).get("zarr_store"))
    except ValueError:
        return False


def _split_zarr_uri(uri: str) -> Tuple[str, str]:
    """Découpe l'URI en (URI IMAS propre, chemin du store Zarr)."""
    params = _query_params(uri)
    zarr_store = params.get("zarr_store")
    if not zarr_store:
        raise ValueError(f"URI Zarr sans paramètre 'zarr_store=' : {uri}")
    parsed = urlparse(uri)
    query = "&".join(f"{k}={v}" for k, v in params.items() if k != "zarr_store")
    return urlunparse(parsed._replace(query=query)), zarr_store


# =====================================================================
# Installation du monkeypatch
# =====================================================================

def install() -> None:
    """Route les URI ``zarr_store=`` vers ``ZarrDBEntryImpl``.

    Ne fait rien si déjà installé. Restaurer avec :func:`uninstall`.
    """
    global _ORIGINAL_SELECT_IMPLEMENTATION
    if _ORIGINAL_SELECT_IMPLEMENTATION is not None:
        return
    from imas.db_entry import DBEntry

    _ORIGINAL_SELECT_IMPLEMENTATION = DBEntry._select_implementation
    original = _ORIGINAL_SELECT_IMPLEMENTATION

    @staticmethod
    def _patched(uri: Optional[str]):
        if _is_zarr_uri(uri):
            return ZarrDBEntryImpl
        return original(uri)

    DBEntry._select_implementation = _patched


def uninstall() -> None:
    """Restaure ``DBEntry._select_implementation`` d'origine (no-op si non installé)."""
    global _ORIGINAL_SELECT_IMPLEMENTATION
    if _ORIGINAL_SELECT_IMPLEMENTATION is None:
        return
    from imas.db_entry import DBEntry

    DBEntry._select_implementation = staticmethod(_ORIGINAL_SELECT_IMPLEMENTATION)
    _ORIGINAL_SELECT_IMPLEMENTATION = None


def is_installed() -> bool:
    return _ORIGINAL_SELECT_IMPLEMENTATION is not None


# =====================================================================
# Helpers DD
# =====================================================================

def _iter_numeric_leaves(child_meta):
    """Descendants numériques (ni STRUCTURE, ni STRUCT_ARRAY, ni STR), dans l'ordre DD.

    On descend aussi dans les AoS imbriqués : ``next_level_size()`` ne
    dépend que du préfixe fixé, pas du nombre de niveaux restants.
    Les datasets texte (``name`` ...) ne sont pas sérialisés en Zarr, et
    la première feuille numérique n'est pas forcément sérialisée
    (ex. ``flux_loop/type/index``) : l'appelant essaie les candidates.
    """
    for child in child_meta._children.values():
        if child.data_type is IDSDataType.STRUCTURE or child.data_type is IDSDataType.STRUCT_ARRAY:
            yield from _iter_numeric_leaves(child)
        elif child.data_type is not IDSDataType.STR:
            yield child


def _resolve_path(child_meta, nbc_map: Optional[NBCPathMap]):
    """Chemin absolu à lire (version stockée) + timebase, comme ``get_children``.

    Retourne ``(new_path, timebase)`` où ``new_path`` est le chemin DD
    **absolu** de la version stockée (``path_string`` en l'absence de
    ``nbc_map`` ; ``ctxpath`` est relatif à l'AoS parent et doit être
    re-rattaché au chemin absolu), ou ``None`` pour « ignorer »
    (élément absent ou ``type_change``).
    """
    path = child_meta.path_string
    if nbc_map and path in nbc_map:
        if nbc_map.path[path] is None:
            return None, None  # élément absent dans la version stockée
        return _absolutize(nbc_map.ctxpath[path], path), nbc_map.tbp[path]
    if nbc_map and path in nbc_map.type_change:
        return None, None  # type_change : non géré (comme get_children)
    return path, child_meta.timebasepath


def _absolutize(ctxpath: str, path_string: str) -> str:
    """Chemin absolu à partir d'un ``ctxpath`` relatif (ex. ``flux/data``).

    Le ``ctxpath`` est la queue relative dans la version stockée ; on
    conserve le préfixe (AoS et structures parentes) de ``path_string``
    et on y rattache ``ctxpath``. Si ``ctxpath`` est déjà un suffixe de
    ``path_string``, le chemin absolu est inchangé.
    """
    parts = path_string.split("/")
    tail = ctxpath.split("/")
    if len(tail) <= len(parts) and parts[-len(tail):] == tail:
        return path_string
    return "/".join(parts[: len(parts) - len(tail)]) + "/" + ctxpath


# =====================================================================
# Contextes paresseux
# =====================================================================

class LazyZarrContext:
    """Contexte paresseux Zarr : miroir de ``LazyContext`` (netCDF).

    Implémente ``get_child(child)``, appelé par ``IDSStructure.__getattr__``
    pour charger un enfant à la demande. ``indices`` : préfixe AoS fixé
    pour la structure parente (dans l'ordre des AoS du tenseur).
    """

    __slots__ = ("backend", "ids_name", "occurrence", "indices", "time_mode", "nbc_map", "parameters")

    def __init__(
        self,
        backend: "ZarrDBEntryImpl",
        ids_name: str,
        occurrence: int,
        indices: Tuple[int, ...] = (),
        time_mode: int = 0,
        nbc_map: Optional[NBCPathMap] = None,
        parameters: Optional[Any] = None,
    ) -> None:
        self.backend = backend
        self.ids_name = ids_name
        self.occurrence = occurrence
        self.indices = indices
        self.time_mode = time_mode
        self.nbc_map = nbc_map
        self.parameters = parameters

    def get_child(self, child) -> None:
        backend = self.backend
        if backend._closed:
            raise RuntimeError(
                "Cannot lazy load the requested data: the data entry is no longer "
                "available for reading. Hint: did you close() the DBEntry?"
            )
        meta = child.metadata
        if self.time_mode == IDS_TIME_MODE_INDEPENDENT and meta.type.is_dynamic:
            return
        resolved = _resolve_path(meta, self.nbc_map)
        if resolved[0] is None:
            return
        new_path, timebase = resolved
        if self.nbc_map and (new_path != meta.path_string or timebase != meta.timebasepath):
            # Chemin renommé : on lit via le chemin de la version stockée.
            backend._fill_leaf_lazy(child, new_path, timebase, self.ids_name,
                                    self.occurrence, self.indices, self.time_mode,
                                    self.parameters)
            return
        if meta.data_type is IDSDataType.STRUCT_ARRAY:
            if self.parameters is not None and backend._is_temporal_aos(meta, self.nbc_map):
                # Slice/sample sur un AoS temporel : remplir l'array
                # directement (pas de lazy sur ses éléments, comme
                # get_children qui appelle get_children sur chaque item).
                backend._fill_temporal_aos_into(
                    child, meta, self.ids_name, self.occurrence,
                    self.indices, self.time_mode, self.nbc_map, self.parameters,
                )
                return
            size = backend._aos_size(meta, self.ids_name, self.occurrence, self.indices,
                                     self.nbc_map, self.time_mode)
            child._set_lazy_context(LazyArrayStructContext(self, size))
        elif meta.data_type is IDSDataType.STRUCTURE:
            child._set_lazy_context(self)
        else:
            backend._fill_leaf_lazy(child, new_path, timebase, self.ids_name,
                                    self.occurrence, self.indices, self.time_mode,
                                    self.parameters)


class LazyArrayStructContext(LazyZarrContext):
    """Contexte paresseux pour un ``IDSStructArray`` : ``size`` + ``iterate_to_index``."""

    __slots__ = ("size",)

    def __init__(self, parent: LazyZarrContext, size: int) -> None:
        super().__init__(
            parent.backend, parent.ids_name, parent.occurrence, parent.indices,
            parent.time_mode, parent.nbc_map, parent.parameters,
        )
        self.size = size

    def get_context(self) -> "LazyArrayStructContext":
        # IDSStructArray._load() s'attend à un objet avec un attribut ``size``.
        if self.backend._closed:
            raise RuntimeError("Database entry is not open.")
        return self

    def iterate_to_index(self, index: int) -> LazyZarrContext:
        return LazyZarrContext(
            self.backend, self.ids_name, self.occurrence, self.indices + (index,),
            self.time_mode, self.nbc_map, self.parameters,
        )


# =====================================================================
# Backend
# =====================================================================

class ZarrDBEntryImpl(DBEntryImpl):
    """Implémentation lecture seule de ``DBEntryImpl`` sur le store Zarr.

    ``get()`` remplit un ``IDSToplevel`` en parcourant sa métadonnée DD
    (comme ``db_entry_helpers.get_children``), en lisant chaque tenseur
    via ``FastImasZarrReader.view()`` (matérialisé une fois, vues
    partagées) et chaque feuille texte via ``read_text()``. ``lazy=True``
    installe un ``LazyZarrContext`` à la place du remplissage immédiat.
    ``get_slice``/``get_sample`` réduisent les feuilles dynamiques et les
    AoS temporels. ``nbc_map`` est appliqué comme dans ``get_children``
    (renommages 1:1, absences et ``type_change`` ignorés).
    ``list_all_occurrences`` / ``list_filled_paths`` lisent les manifestes
    du store.
    """

    def __init__(self, uri: str, mode: str, factory: IDSFactory) -> None:
        clean_uri, zarr_store = _split_zarr_uri(uri)
        self._clean_uri = clean_uri
        self._zarr_store = zarr_store
        # auto_serialize=False : la sérialisation du store doit être faite
        # explicitement (serialize_uris_to_zarr). Un tenseur absent doit
        # lever KeyError, pas déclencher une lecture HDF5 ici.
        self._reader = FastImasZarrReader(zarr_store, auto_serialize=False)
        self._factory = factory
        # Vues matérialisées par (ids_name, occurrence, nom de tenseur) :
        # une AosView est immuable et partageable entre extractions.
        self._views: Dict[Tuple[str, int, str], AosView] = {}
        # Positions des AoS par tenseur (chemin DD -> tuple de positions).
        self._tensor_aos_positions: Dict[Tuple[str, str], Tuple[int, ...]] = {}
        # Index par IDS résolu : chemin DD (sans '[]') -> noms d'AoS.
        self._path_aos_index: Dict[str, Dict[str, Tuple[str, ...]]] = {}
        self._closed = False

    @classmethod
    def from_uri(cls, uri: str, mode: str, factory: IDSFactory) -> "ZarrDBEntryImpl":
        if mode != "r":
            raise ValueError(
                f"Le backend Zarr est en lecture seule : mode {mode!r} refusé, "
                "seul 'r' est supporté."
            )
        return cls(uri, mode, factory)

    def close(self, *, erase: bool = False) -> None:
        if erase:
            logger.info("Le backend Zarr ignore 'erase' (lecture seule).")
        self._closed = True
        self._views.clear()
        self._tensor_aos_positions.clear()
        self._path_aos_index.clear()

    # ------------------------------------------------------------------
    # get()
    # ------------------------------------------------------------------

    def get(
        self,
        ids_name: str,
        occurrence: int,
        parameters: Optional[Any],
        destination: IDSToplevel,
        lazy: bool,
        nbc_map: Optional[NBCPathMap],
    ) -> IDSToplevel:
        if self._closed:
            raise RuntimeError("Database entry is not open.")
        if parameters is not None and not isinstance(
            parameters, (GetSliceParameters, GetSampleParameters)
        ):
            raise TypeError(f"Incorrect type for parameters: {type(parameters)}.")
        time_mode = self._read_time_mode(ids_name, occurrence)
        if parameters is not None and destination.metadata.type is not None:
            # Les IDS de type CONSTANT n'ont pas de données temporelles :
            # le slice/sample se comporte comme un get() (cf. ALDBEntryImpl).
            from imas.ids_metadata import IDSType

            if destination.metadata.type is IDSType.CONSTANT:
                parameters = None
        if lazy:
            destination._set_lazy_context(
                LazyZarrContext(self, ids_name, occurrence, (), time_mode, nbc_map, parameters)
            )
            return destination
        self._fill_structure(
            destination, ids_name, occurrence, (), time_mode, nbc_map, parameters
        )
        return destination

    def _read_time_mode(self, ids_name: str, occurrence: int) -> int:
        """``ids_properties/homogeneous_time`` du tenseur (sans AoS)."""
        try:
            value = self._reader.read(
                self._clean_uri,
                ids_name,
                "ids_properties&homogeneous_time",
                occurrence=occurrence,
            )
        except KeyError as exc:
            raise DataEntryException(
                f"IDS {ids_name!r}, occurrence {occurrence} is not filled."
            ) from exc
        time_mode = int(np.asarray(value).ravel()[0])
        if time_mode not in IDS_TIME_MODES:
            raise DataEntryException(
                f"IDS {ids_name!r}, occurrence {occurrence} is empty."
            )
        return time_mode

    def _fill_structure(
        self,
        structure,
        ids_name: str,
        occurrence: int,
        indices: Tuple[int, ...],
        time_mode: int,
        nbc_map: Optional[NBCPathMap] = None,
        parameters: Optional[Any] = None,
    ) -> None:
        """Remplissage récursif, miroir de ``get_children`` (sans lazy).

        ``indices`` : indices AoS fixés, dans l'ordre des AoS (dérivé du
        chemin DD, cf. ``_resolve_tensor``)."""
        for name, child_meta in structure._children.items():
            if time_mode == IDS_TIME_MODE_INDEPENDENT and child_meta.type.is_dynamic:
                continue
            if child_meta.data_type is IDSDataType.STRUCT_ARRAY:
                if parameters is not None and self._is_temporal_aos(child_meta, nbc_map):
                    self._fill_temporal_aos_into(
                        getattr(structure, name), child_meta, ids_name, occurrence,
                        indices, time_mode, nbc_map, parameters,
                    )
                    continue
                size = self._aos_size(child_meta, ids_name, occurrence, indices,
                                      nbc_map, time_mode)
                if size > 0:
                    element = getattr(structure, name)
                    element.resize(size)
                    for i, item in enumerate(element):
                        self._fill_structure(
                            item, ids_name, occurrence, indices + (i,), time_mode,
                            nbc_map, parameters,
                        )
            elif child_meta.data_type is IDSDataType.STRUCTURE:
                self._fill_structure(
                    getattr(structure, name), ids_name, occurrence, indices, time_mode,
                    nbc_map, parameters,
                )
            else:
                new_path, timebase = _resolve_path(child_meta, nbc_map)
                if new_path is None:
                    continue
                # Feuille : le nombre d'indices à fixer est celui des AoS
                # présents dans son chemin DD (les AoS frère, ex.
                # `channel/energy` sous `channel`, ne doivent pas être fixés).
                n_ao = len(
                    self._tensor_aos_names_for(ids_name, occurrence, new_path)
                )
                self._fill_leaf(
                    structure, name, child_meta, new_path, timebase,
                    ids_name, occurrence, indices[:n_ao], time_mode,
                    nbc_map, parameters,
                )

    @staticmethod
    def _is_temporal_aos(child_meta, nbc_map: Optional[NBCPathMap]) -> bool:
        """AoS temporel : son timebase est lui-même un chemin (ex. ``profiles_1d/time``)."""
        _new_path, timebase = _resolve_path(child_meta, nbc_map)
        return bool(timebase) and timebase.endswith("/time")

    # ------------------------------------------------------------------
    # AoS temporels (get_slice / get_sample)
    # ------------------------------------------------------------------

    def _temporal_aos_time_vector(self, child_meta, ids_name, occurrence, indices,
                                  nbc_map) -> np.ndarray:
        """Vecteur de temps d'un AoS temporel (ex. ``profiles_1d[]&time``)."""
        _new_path, timebase = _resolve_path(child_meta, nbc_map)
        parts = child_meta.path_string.split("/")
        # `timebase` est relatif au parent de l'AoS (ex. `profiles_1d/time`
        # sous `profiles_1d` -> chemin absolu `profiles_1d/time`).
        time_path = "/".join(parts[:-1]) + "/" + timebase.split("/")[-1] if len(parts) > 1 else timebase
        view = self._get_view(ids_name, occurrence, time_path)
        selected = view
        for ao_name, idx in zip(view.aos_names, indices):
            selected = selected.select(**{ao_name: idx})
        return np.asarray(selected.to_array(), dtype=np.float64)

    def _fill_temporal_aos_into(self, element, child_meta, ids_name, occurrence,
                                indices, time_mode, nbc_map, parameters) -> None:
        """Réduit un AoS temporel selon ``parameters`` (slice ou sample)."""
        from imas_zarr_slices import sample_aos_indices, select_aos_indices

        time_vector = self._temporal_aos_time_vector(
            child_meta, ids_name, occurrence, indices, nbc_map
        )
        if isinstance(parameters, GetSliceParameters):
            selection = [
                (select_aos_indices(
                    time_vector, parameters.time_requested, parameters.interpolation_method
                ), parameters.time_requested)
            ]
        elif isinstance(parameters, GetSampleParameters):
            triplets = sample_aos_indices(
                time_vector, parameters.tmin, parameters.tmax,
                parameters.dtime, parameters.interpolation_method,
            )
            if parameters.dtime is None and parameters.interpolation_method in (None, 0):
                # Sélection brute : `time` = temps stocké de l'élément.
                selection = [(t, float(time_vector[i])) for t, (i, _hi, _f) in
                             zip(triplets, triplets)]
            else:
                selection = [
                    (triplet, float(t_req))
                    for triplet, t_req in zip(
                        triplets, self._sample_grid_points(parameters)
                    )
                ]
        else:
            raise TypeError(f"Incorrect type for parameters: {type(parameters)}.")

        if element._lazy:
            # resize() est interdit sur les IDS paresseux : on écrit
            # `value` directement, comme IDSStructArray._load().
            from imas.ids_structure import IDSStructure

            element.value = [IDSStructure(element, element.metadata) for _ in selection]
        else:
            element.resize(len(selection))
        for out_idx, ((i_lo, i_hi, frac), t_req) in enumerate(selection):
            item = element[out_idx]
            self._fill_structure(
                item, ids_name, occurrence, indices + (i_lo,), time_mode,
                nbc_map, parameters=None,
            )
            if frac > 0.0 and i_hi != i_lo:
                other = element._element_structure
                self._fill_structure(
                    other, ids_name, occurrence, indices + (i_hi,), time_mode,
                    nbc_map, parameters=None,
                )
                self._blend_element(item, other, frac)
                # Le `time` interpolé vaut la valeur requise (comme l'AL).
                self._set_time_leaf(item, child_meta, t_req)
            elif isinstance(parameters, GetSampleParameters) and parameters.dtime is not None:
                # Grille d'échantillonnage : l'AL laisse `time` à défaut.
                self._unset_time_leaf(item, child_meta)

    @staticmethod
    def _sample_grid_points(parameters: GetSampleParameters) -> List[float]:
        """Points de grille de sortie d'un ``get_sample`` (cf. ``_sample_grid``)."""
        from imas_zarr_slices import _sample_grid

        return [float(t) for t in _sample_grid(
            parameters.tmin, parameters.tmax, parameters.dtime,
            parameters.interpolation_method,
        )]

    def _set_time_leaf(self, element, child_meta, t_requested: float) -> None:
        """Écrit le `time` interpolé d'un élément d'AoS temporel."""
        time_meta = child_meta._children.get("time")
        if time_meta is None:
            return
        primitive = getattr(element, "time")
        primitive._IDSPrimitive__value = float(t_requested)

    def _unset_time_leaf(self, element, child_meta) -> None:
        """Remet `time` à défaut (quirk ALCore sur les grilles `get_sample`)."""
        if "time" not in child_meta._children:
            return
        primitive = getattr(element, "time")
        primitive._IDSPrimitive__value = None

    def _blend_element(self, lo, hi, frac: float) -> None:
        """Mélange les feuilles numériques de ``hi`` dans ``lo`` (interpolation)."""
        for child_name, child_meta in lo._children.items():
            if child_meta.data_type is IDSDataType.STRUCTURE:
                self._blend_element(getattr(lo, child_name), getattr(hi, child_name), frac)
            elif child_meta.data_type is IDSDataType.STRUCT_ARRAY:
                lo_arr, hi_arr = getattr(lo, child_name), getattr(hi, child_name)
                n = min(len(lo_arr), len(hi_arr))
                for i in range(n):
                    self._blend_element(lo_arr[i], hi_arr[i], frac)
            elif child_meta.data_type is IDSDataType.STR:
                continue  # texte : valeur de l'élément `lo` conservée
            else:
                lo_prim, hi_prim = getattr(lo, child_name), getattr(hi, child_name)
                lo_val, hi_val = lo_prim.value, hi_prim.value
                if isinstance(lo_val, np.ndarray) and isinstance(hi_val, np.ndarray):
                    if lo_val.shape == hi_val.shape and lo_val.ndim > 0:
                        lo_prim._IDSPrimitive__value = (1.0 - frac) * lo_val + frac * hi_val
                    elif lo_val.ndim == 0 and hi_val.ndim == 0:
                        lo_prim._IDSPrimitive__value = (1.0 - frac) * lo_val + frac * hi_val
                elif isinstance(lo_val, (int, float, np.number)) and isinstance(
                    hi_val, (int, float, np.number)
                ):
                    lo_prim._IDSPrimitive__value = (1.0 - frac) * lo_val + frac * hi_val

    def _aos_size(
        self,
        child_meta,
        ids_name: str,
        occurrence: int,
        indices: Tuple[int, ...],
        nbc_map: Optional[NBCPathMap] = None,
        time_mode: int = 0,
    ) -> int:
        """Nombre d'éléments du prochain AoS, via une vue sur une feuille descendante."""
        for leaf in _iter_numeric_leaves(child_meta):
            new_path, _timebase = _resolve_path(leaf, nbc_map)
            if new_path is None:
                continue
            try:
                view = self._get_view(ids_name, occurrence, new_path)
            except KeyError:
                continue  # feuille descendante non sérialisée : essayer la suivante
            selected = view
            for ao_name, idx in zip(view.aos_names, indices):
                selected = selected.select(**{ao_name: idx})
            return selected.next_level_size()
        return 0  # AoS sans données numériques sérialisées

    # ------------------------------------------------------------------
    # Feuilles
    # ------------------------------------------------------------------

    def _fill_leaf(
        self,
        structure,
        name: str,
        child_meta,
        new_path: str,
        timebase: str,
        ids_name: str,
        occurrence: int,
        indices: Tuple[int, ...],
        time_mode: int,
        nbc_map: Optional[NBCPathMap] = None,
        parameters: Optional[Any] = None,
    ) -> None:
        """Remplit une feuille de données (non-lazy)."""
        if child_meta.data_type is IDSDataType.STR:
            self._fill_text_leaf(
                structure, name, child_meta, new_path, ids_name, occurrence, indices
            )
            return
        try:
            view = self._get_view(ids_name, occurrence, new_path)
        except KeyError:
            # Tenseur absent du store : garder le défaut.
            return
        selected = view
        for ao_name, idx in zip(view.aos_names, indices):
            selected = selected.select(**{ao_name: idx})
        data = selected.to_array()
        if data is None:
            return
        if parameters is not None and child_meta.type.is_dynamic:
            data, _t_out = self._apply_slice(
                data, view, indices, timebase, time_mode, parameters, ids_name, occurrence
            )
            self._set_leaf(structure, name, child_meta, data, force=True)
            return
        self._set_leaf(structure, name, child_meta, data)

    def _fill_text_leaf(
        self,
        structure,
        name: str,
        child_meta,
        new_path: str,
        ids_name: str,
        occurrence: int,
        indices: Tuple[int, ...],
    ) -> None:
        """Remplit une feuille texte (STR) depuis ``texts/`` (attr JSON)."""
        try:
            values = self._read_text(
                ids_name, occurrence, new_path, indices
            )
        except KeyError:
            # Store sérialisé avant la phase 4 : garder le défaut.
            return
        if child_meta.ndim == 0:
            if values is None or values == child_meta.data_type.default:
                return
            getattr(structure, name)._IDSPrimitive__value = values
        else:
            arr = np.asarray(values, dtype=object)
            if arr.size == 0:
                return
            getattr(structure, name)._IDSPrimitive__value = arr

    def _fill_leaf_lazy(
        self,
        child,
        new_path: str,
        timebase: str,
        ids_name: str,
        occurrence: int,
        indices: Tuple[int, ...],
        time_mode: int,
        parameters: Optional[Any] = None,
    ) -> None:
        """Remplit une feuille à la demande (mode lazy, valeurs en lecture seule)."""
        meta = child.metadata
        if meta.data_type is IDSDataType.STR:
            try:
                values = self._read_text(ids_name, occurrence, new_path, indices)
            except KeyError:
                return
            if meta.ndim == 0:
                if values is None or values == meta.data_type.default:
                    return
                child._IDSPrimitive__value = values
            else:
                arr = np.asarray(values, dtype=object)
                if arr.size == 0:
                    return
                arr = arr.view()
                arr.flags.writeable = False
                child._IDSPrimitive__value = arr
            return
        try:
            view = self._get_view(ids_name, occurrence, new_path)
        except KeyError:
            return
        selected = view
        for ao_name, idx in zip(view.aos_names, indices):
            selected = selected.select(**{ao_name: idx})
        data = selected.to_array()
        if data is None:
            return
        if parameters is not None and meta.type.is_dynamic:
            data, _t_out = self._apply_slice(
                data, view, indices, timebase, time_mode, parameters, ids_name, occurrence
            )
        if meta.ndim == 0:
            arr = np.asarray(data)
            if arr.size != 1:
                return
            value = arr.ravel()[0]
            if value == meta.data_type.default:
                return
        else:
            value = np.asarray(data)
            if value.ndim:
                value = value.view()
                value.flags.writeable = False
        child._IDSPrimitive__value = value

    @staticmethod
    def _set_leaf(structure, name: str, child_meta, data, *, force: bool = False) -> None:
        primitive = getattr(structure, name)
        if child_meta.ndim == 0:
            arr = np.asarray(data)
            if arr.size != 1:
                return
            value = arr.ravel()[0]
            if not force and value == child_meta.data_type.default:
                # Même règle que get_children : ne pas écrire la valeur par défaut.
                return
        else:
            value = data
        # Contournage du setter IDSPrimitive, comme get_children.
        primitive._IDSPrimitive__value = value

    # ------------------------------------------------------------------
    # Slice / sample
    # ------------------------------------------------------------------

    def _apply_slice(self, data, view, indices, timebase, time_mode, parameters,
                     ids_name, occurrence):
        """Réduit une feuille dynamique selon ``parameters`` ; retourne (data, t_out).

        Le ``timebasepath`` est relatif au contexte AoS courant (ex.
        ``flux/time`` pour ``flux_loop/flux/data``) : on le résout en
        remplaçant son premier composant par le chemin absolu du tenseur
        jusqu'à l'AoS courant (le ``view`` courant donne le chemin via
        ``data_key``). En mode homogène, le timebase est le ``time`` global
        de l'IDS (chemin ``time``).
        """
        from imas.ids_defs import IDS_TIME_MODE_HOMOGENEOUS

        if not timebase:
            raise NotImplementedError(
                "Feuille dynamique sans timebase : get_slice()/get_sample() non supportés."
            )
        tensor_path = self._view_tensor_path(view)
        if time_mode == IDS_TIME_MODE_HOMOGENEOUS:
            timebase_path = "time"
        else:
            # `timebase` = `radiance/time` : le dernier composant du
            # tenseur est le champ (`data`), le précédent est le nœud
            # parent (`radiance`). On rattache `timebase` à ce parent.
            parent = "/".join(tensor_path.split("/")[:-1])
            timebase_path = f"{parent}/{timebase.split('/')[-1]}"
        try:
            tb_view = self._get_view(ids_name, occurrence, timebase_path)
        except KeyError as exc:
            raise DataEntryException(
                f"Timebase '{timebase_path}' introuvable pour le tenseur "
                f"'{tensor_path}' (get_slice()/get_sample() impossible)."
            ) from exc
        selected_tb = tb_view
        for ao_name, idx in zip(tb_view.aos_names, indices):
            selected_tb = selected_tb.select(**{ao_name: idx})
        tb_data = np.asarray(selected_tb.to_array())
        if isinstance(parameters, GetSliceParameters):
            return slice_leaf(data, tb_data, parameters.time_requested,
                              parameters.interpolation_method)
        if isinstance(parameters, GetSampleParameters):
            return sample_leaf(data, tb_data, parameters.tmin, parameters.tmax,
                               parameters.dtime, parameters.interpolation_method)
        raise TypeError(f"Incorrect type for parameters: {type(parameters)}.")

    def _view_tensor_path(self, view: AosView) -> str:
        """Chemin DD (sans ``[]``) du tenseur d'une vue, depuis son ``data_key``."""
        return "/".join(p[:-2] if p.endswith("[]") else p
                        for p in view.data_key.rsplit("/", 1)[-1].split("&"))

    # ------------------------------------------------------------------
    # Résolution chemin DD -> nom de tenseur Zarr / vue
    # ------------------------------------------------------------------

    def _tensor_aos_names_for(
        self, ids_name: str, occurrence: int, path_string: str
    ) -> Tuple[str, ...]:
        """Noms d'AoS du chemin DD, depuis l'index du shot (``()`` si absent)."""
        resolved = resolve_ids_name(ids_name, occurrence)
        if resolved not in self._path_aos_index:
            self._path_aos_index[resolved] = self._build_path_aos_index(resolved)
        return self._path_aos_index[resolved].get(path_string, ())

    def _resolve_tensor(self, ids_name: str, occurrence: int, path_string: str) -> str:
        """``channel/grating_spectrometer/processed_line/radiance/data`` ->
        ``channel[]&grating_spectrometer&processed_line[]&radiance&data``.

        Les AoS sont identifiés par les ``attrs["data_key"]`` du groupe
        shot (posées à la sérialisation) : seuls les tokens avec un
        ``*_AOS_SHAPE`` y portent ``[]``. Les sous-structures statiques
        (``grid``) ne sont pas des AoS. L'index est construit une fois
        par IDS résolu.
        """
        parts = path_string.split("/")
        resolved = resolve_ids_name(ids_name, occurrence)
        if resolved not in self._path_aos_index:
            self._path_aos_index[resolved] = self._build_path_aos_index(resolved)
        index = self._path_aos_index[resolved]
        key = (resolved, path_string)
        if key not in self._tensor_aos_positions:
            aos_names = index.get(path_string, ())
            positions = []
            search_from = 0
            for ao_name in aos_names:
                for pos in range(search_from, len(parts)):
                    if parts[pos] == ao_name:
                        positions.append(pos)
                        search_from = pos + 1
                        break
            self._tensor_aos_positions[key] = tuple(positions)
        positions = self._tensor_aos_positions[key]
        return "&".join(p + "[]" if i in positions else p for i, p in enumerate(parts))

    def _build_path_aos_index(self, resolved_ids_name: str) -> Dict[str, Tuple[str, ...]]:
        """Chemin DD (sans ``[]``) -> noms d'AoS, depuis les ``data_key``."""
        from imas_zarr_cache import uri_to_store_key

        index: Dict[str, Tuple[str, ...]] = {}
        root = self._reader.root
        if root is None:
            return index
        try:
            shot = root[uri_to_store_key(self._clean_uri)]
        except Exception:
            return index

        def _walk(grp) -> None:
            try:
                data_key = grp.attrs.get("data_key", "")
                aos_names = grp.attrs.get("aos_names", [])
            except Exception:
                data_key, aos_names = "", []
            if data_key.startswith(f"{resolved_ids_name}/") and aos_names:
                path = data_key[len(resolved_ids_name) + 1 :]
                index[
                    "/".join(p[:-2] if p.endswith("[]") else p for p in path.split("&"))
                ] = tuple(aos_names)
            for _name, child in grp.groups():
                _walk(child)

        _walk(shot)
        return index

    def _read_text(self, ids_name: str, occurrence: int, new_path: str,
                   indices: Tuple[int, ...]):
        """Lire une feuille texte par son chemin DD absolu (avec ``[]``)."""
        tensor_name = self._resolve_tensor(ids_name, occurrence, new_path)
        aos_names = self._tensor_aos_names_for(ids_name, occurrence, new_path)
        return self._reader.read_text(
            self._clean_uri,
            ids_name,
            tensor_name,
            occurrence=occurrence,
            **dict(zip(aos_names, indices)),
        )

    def _get_view(self, ids_name: str, occurrence: int, path_string: str) -> AosView:
        tensor_name = self._resolve_tensor(ids_name, occurrence, path_string)
        key = (ids_name, occurrence, tensor_name)
        view = self._views.get(key)
        if view is None:
            view = self._reader.view(
                self._clean_uri, ids_name, tensor_name, occurrence=occurrence
            )
            self._views[key] = view
        return view

    # ------------------------------------------------------------------
    # Métadonnées / autres opérations
    # ------------------------------------------------------------------

    def read_dd_version(self, ids_name: str, occurrence: int) -> str:
        """Version DD stockée, lue dans le store Zarr (attr ``dd_versions``).

        Repli sur ``master.h5`` si l'attr est absent (store sérialisé
        avant son introduction) ; ``DataEntryException`` si l'IDS est
        introuvable, comme ``ALDBEntryImpl``.
        """
        if self._closed:
            raise RuntimeError("Database entry is not open.")
        resolved = resolve_ids_name(ids_name, occurrence)
        versions = self._reader.dd_versions(self._clean_uri)
        if resolved in versions:
            return versions[resolved]
        try:
            versions = read_dd_versions_from_master(
                parse_imas_hdf5_uri(self._clean_uri) / "master.h5", [resolved]
            )
        except Exception:
            versions = {}
        if resolved in versions:
            return versions[resolved]
        raise DataEntryException(
            f"IDS {ids_name!r}, occurrence {occurrence} is not filled."
        )

    def access_layer_version(self) -> str:
        return "zarr"

    def put(self, ids: IDSToplevel, occurrence: int, is_slice: bool) -> None:
        raise NotImplementedError("Le backend Zarr est en lecture seule (put non supporté).")

    def delete_data(self, ids_name: str, occurrence: int) -> None:
        raise NotImplementedError("Le backend Zarr est en lecture seule (delete_data non supporté).")

    def list_all_occurrences(self, ids_name: str) -> List[int]:
        """Occurrences présentes dans le store (dérivées du manifeste ``filled_paths``)."""
        if self._closed:
            raise RuntimeError("Database entry is not open.")
        base = ids_name.rsplit("_", 1)[0] if ids_name.rsplit("_", 1)[-1].isdigit() else ids_name
        occurrences = set()
        for resolved in self._reader.filled_paths(self._clean_uri):
            parts = resolved.rsplit("_", 1)
            if resolved == base:
                occurrences.add(0)
            elif len(parts) == 2 and parts[0] == base and parts[1].isdigit():
                occurrences.add(int(parts[1]))
        return sorted(occurrences)

    def list_filled_paths(self, ids_name: str, occurrence: int) -> List[str]:
        """Chemins remplis (format ``list_filled_paths`` d'IMAS-Python, sans ``[]``)."""
        if self._closed:
            raise RuntimeError("Database entry is not open.")
        resolved = resolve_ids_name(ids_name, occurrence)
        filled = self._reader.filled_paths(self._clean_uri)
        if resolved not in filled:
            raise DataEntryException(
                f"IDS {ids_name!r}, occurrence {occurrence} is empty."
            )
        return list(filled[resolved])
