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

Portée (phase 1) : ``get()`` complet uniquement, lecture seule, sans
``lazy`` ni conversion de version DD (``nbc_map``). ``get_slice`` /
``get_sample`` / ``put`` lèvent ``NotImplementedError``. Les datasets
texte (``name``, ``identifier``, ``ids_properties/comment``, ...) ne sont
pas sérialisés : leurs valeurs restent à défaut.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

import numpy as np

from imas.backends.db_entry_impl import DBEntryImpl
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
# Backend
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


class ZarrDBEntryImpl(DBEntryImpl):
    """Implémentation lecture seule de ``DBEntryImpl`` sur le store Zarr.

    ``get()`` remplit un ``IDSToplevel`` en parcourant sa métadonnée DD
    (comme ``db_entry_helpers.get_children``), en lisant chaque tenseur
    via ``FastImasZarrReader.view()`` (matérialisé une fois, vues
    partagées). Seuls ``get()`` et ``read_dd_version()`` sont implémentés.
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
        if parameters is not None:
            raise NotImplementedError(
                "get_slice()/get_sample() ne sont pas supportés par le backend Zarr."
            )
        if lazy:
            raise NotImplementedError(
                "Le chargement paresseux (lazy=True) n'est pas supporté "
                "par le backend Zarr."
            )
        if nbc_map is not None:
            raise NotImplementedError(
                "La conversion de version DD (nbc_map) n'est pas supportée "
                "par le backend Zarr : utiliser la version DD stockée."
            )
        time_mode = self._read_time_mode(ids_name, occurrence)
        self._fill_structure(destination, ids_name, occurrence, (), time_mode)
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
    ) -> None:
        """Remplissage récursif, miroir de ``get_children`` (sans lazy).

        ``indices`` : indices AoS fixés, dans l'ordre des AoS (dérivé du
        chemin DD, cf. ``_resolve_tensor``)."""
        for name, child_meta in structure._children.items():
            if time_mode == IDS_TIME_MODE_INDEPENDENT and child_meta.type.is_dynamic:
                continue
            if child_meta.data_type is IDSDataType.STRUCT_ARRAY:
                size = self._aos_size(child_meta, ids_name, occurrence, indices)
                if size > 0:
                    element = getattr(structure, name)
                    element.resize(size)
                    for i, item in enumerate(element):
                        self._fill_structure(
                            item, ids_name, occurrence, indices + (i,), time_mode
                        )
            elif child_meta.data_type is IDSDataType.STRUCTURE:
                self._fill_structure(
                    getattr(structure, name), ids_name, occurrence, indices, time_mode
                )
            else:
                # Feuille : le nombre d'indices à fixer est celui des AoS
                # présents dans son chemin DD (les AoS frère, ex.
                # `channel/energy` sous `channel`, ne doivent pas être fixés).
                n_ao = len(
                    self._tensor_aos_names_for(ids_name, occurrence, child_meta.path_string)
                )
                self._fill_leaf(
                    structure, name, child_meta, ids_name, occurrence, indices[:n_ao]
                )

    def _aos_size(
        self,
        child_meta,
        ids_name: str,
        occurrence: int,
        indices: Tuple[int, ...],
    ) -> int:
        """Nombre d'éléments du prochain AoS, via une vue sur une feuille descendante."""
        for leaf in _iter_numeric_leaves(child_meta):
            try:
                view = self._get_view(ids_name, occurrence, leaf.path_string)
            except KeyError:
                continue  # feuille descendante non sérialisée : essayer la suivante
            selected = view
            for ao_name, idx in zip(view.aos_names, indices):
                selected = selected.select(**{ao_name: idx})
            return selected.next_level_size()
        return 0  # AoS sans données numériques sérialisées

    def _fill_leaf(
        self,
        structure,
        name: str,
        child_meta,
        ids_name: str,
        occurrence: int,
        indices: Tuple[int, ...],
    ) -> None:
        try:
            view = self._get_view(ids_name, occurrence, child_meta.path_string)
        except KeyError:
            # Dataset texte (name, identifier, ...) : non sérialisé, garder le défaut.
            return
        selected = view
        for ao_name, idx in zip(view.aos_names, indices):
            selected = selected.select(**{ao_name: idx})
        data = selected.to_array()
        if data is None:
            return
        primitive = getattr(structure, name)
        if child_meta.ndim == 0:
            arr = np.asarray(data)
            if arr.size != 1:
                return
            value = arr.ravel()[0]
            if value == child_meta.data_type.default:
                # Même règle que get_children : ne pas écrire la valeur par défaut.
                return
        else:
            value = data
        # Contournage du setter IDSPrimitive, comme get_children.
        primitive._IDSPrimitive__value = value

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
        raise NotImplementedError("list_all_occurrences n'est pas supporté par le backend Zarr.")

    def list_filled_paths(self, ids_name: str, occurrence: int) -> List[str]:
        raise NotImplementedError("list_filled_paths n'est pas supporté par le backend Zarr.")
