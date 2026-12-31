import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import h5py
import numpy as np
import zarr
from numcodecs import Blosc


# =====================================================================
# UTILITAIRES : URI & TOKENIZATION
# =====================================================================

def parse_imas_hdf5_uri(uri: str) -> Path:
    """
    Extrait le chemin vers le dossier contenant master.h5 depuis une URI IMAS.
    Ex: 'imas:hdf5?path=/chemin/vers/master' -> Path('/chemin/vers/master')
    """
    parsed = urlparse(uri)
    if parsed.scheme != "imas" or parsed.path != "hdf5":
        raise ValueError(f"URI IMAS HDF5 non supportée : {uri}")
    qs = parse_qs(parsed.query)
    if "path" not in qs or not qs["path"]:
        raise ValueError(f"Paramètre 'path' manquant dans l'URI : {uri}")
    return Path(qs["path"][0])


def uri_to_store_key(uri: str) -> str:
    """
    Convertit une URI en un identifiant de groupe Zarr sûr et déterministe.
    Ex: /data/west/57000/1 -> west_57000_1_<hash_court>
    """
    path = parse_imas_hdf5_uri(uri).resolve()
    short_hash = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    tail = "_".join(path.parts[-3:]) if len(path.parts) >= 3 else path.name
    return f"{tail}_{short_hash}".replace(" ", "_")


def parse_tensor_name(data_key: str) -> Tuple[str, List[str], str]:
    """
    Découpe 'magnetics/flux_loop[]&flux&data' en ('magnetics', ['flux_loop[]'], 'flux&data' -> 'data')
    Les tokens conservent leur suffixe '[]' brut ; la détection des vrais AoS
    renvoie des noms nettoyés (sans '[]').
    """
    if "/" in data_key:
        ids_name, path = data_key.split("/", 1)
    else:
        ids_name, path = "", data_key
    tokens = path.split("&")
    return ids_name, tokens[:-1], tokens[-1]


def detect_true_aos_names(hf: h5py.File, ids_name: str, candidate_tokens: List[str]) -> Tuple[List[str], List[str]]:
    """
    Filtre les tokens pour ne garder que les VRAIS AoS (ceux qui ont un *_AOS_SHAPE),
    en ignorant les sous-structures statiques IMAS (ex: 'grid' dans 'profiles_1d&grid&rho').

    Les noms renvoyés sont nettoyés du suffixe '[]' : ce sont eux qui servent de
    clés 'offsets_*' et de noms de paramètres dans FastImasZarrReader.read().
    """
    aos_names: List[str] = []
    aos_shape_keys: List[str] = []
    prefix = f"{ids_name}/" if ids_name else ""

    for i, name in enumerate(candidate_tokens):
        shape_key = f"{prefix}{'&'.join(candidate_tokens[: i + 1])}&AOS_SHAPE"
        if shape_key in hf:
            aos_names.append(name[:-2] if name.endswith("[]") else name)
            aos_shape_keys.append(shape_key)

    return aos_names, aos_shape_keys


# =====================================================================
# ÉVICTION DU CACHE (LRU par groupe shot / URI)
# =====================================================================

def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _evict_lru(zarr_root_path: str, max_cache_bytes: Optional[int], protected_uri: Optional[str] = None) -> None:
    """
    Évict les groupes shot (URIs) les moins récemment utilisés tant que la taille
    totale du store dépasse max_cache_bytes. L'URI protégée (vient d'être lue ou
    sérialisée) n'est jamais évincée : si elle seule dépasse la limite, on
    conserve le cache et on prévient.
    """
    if max_cache_bytes is None:
        return
    root_path = Path(zarr_root_path)
    if not root_path.exists():
        return
    try:
        root = zarr.open_group(str(root_path), mode="a")
    except Exception:
        return
    protected_key = uri_to_store_key(protected_uri) if protected_uri else None
    shot_keys = [name for name, _ in root.groups()]
    if not shot_keys:
        return
    while _dir_size_bytes(root_path) > max_cache_bytes:
        # Récence : attrs last_accessed (posées par read/serialize), sinon l'horodatage
        # du dossier du groupe (tous les groupes datent de leur dernière écriture).
        def _recency(key: str) -> float:
            try:
                value = root[key].attrs.get("last_accessed")
                if value is not None:
                    return float(value)
            except Exception:
                pass
            try:
                return (root_path / key).stat().st_mtime
            except Exception:
                return 0.0

        candidates = sorted(
            (k for k in shot_keys if k != protected_key), key=_recency
        )
        if not candidates:
            print(
                f"[WARN] Cache de {zarr_root_path} au-dessus de la limite "
                f"({max_cache_bytes} octets) : seule l'URI protégée reste, conservation forcée"
            )
            return
        victim = candidates[0]
        del root[victim]
        shot_keys.remove(victim)
        print(f"[EVICT] Groupe shot '{victim}' supprimé (limite de cache dépassée)")


# =====================================================================
# 1. SÉRIALISATION : HDF5/IMAS (master.h5 + liens externes) -> ZARR CSR
# =====================================================================

def read_dd_versions_from_master(
    master_path: "str | Path", ids_filter: Optional[List[str]] = None
) -> Dict[str, str]:
    """Version DD stockée par IDS, lue dans ``master.h5``.

    Le dataset ``ids_properties&version_put&data_dictionary`` est un
    dataset texte : il n'est pas sérialisé en Zarr, mais sa version est
    enregistrée (attr JSON ``dd_versions`` du groupe shot) pour permettre
    à un backend lecture seule de répondre à ``read_dd_version()`` sans
    passer par imas-core.
    """
    versions: Dict[str, str] = {}
    with h5py.File(master_path, "r") as hf:
        for ids_name in hf.keys():
            if ids_filter is not None and ids_name not in ids_filter:
                continue
            try:
                grp = hf[ids_name]
                if not isinstance(grp, h5py.Group):
                    continue
                raw = grp["ids_properties&version_put&data_dictionary"][()]
            except Exception:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            versions[ids_name] = str(raw)
    return versions


def _backfill_dd_versions(root, store_key: str, uri: str) -> None:
    """Complète l'attr ``dd_versions`` d'un store déjà sérialisé (best-effort)."""
    if "dd_versions" in root[store_key].attrs:
        return
    try:
        master_file = parse_imas_hdf5_uri(uri) / "master.h5"
        versions = read_dd_versions_from_master(master_file)
    except Exception:
        return
    if versions:
        root[store_key].attrs["dd_versions"] = json.dumps(versions)


def _decode_text_value(raw) -> str:
    """Décode une valeur texte HDF5 (bytes ou str) en ``str``."""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _convert_dataset_to_zarr_text(
    hf: h5py.File,
    data_key: str,
    target_group: zarr.Group,
) -> None:
    """Stocke un dataset texte en attr JSON.

    Les datasets texte (``name``, ``identifier``, ...) sont des tableaux
    d'``object`` de bytes, non stockables par Zarr/Blosc. On les stocke
    sous ``texts/<ids>/<chemin>`` avec les mêmes ``attrs`` que les
    tenseurs CSR (``data_key``, ``aos_names``, ``field``) et un attr
    ``values`` JSON : liste aplatie (row-major) des chaînes décodées en
    UTF-8, avec ``shape`` pour reconstruire le tenseur. Les dims
    d'AoS sont exactement les premières dims du tableau brut
    (``_SHAPE`` non présent pour les textes).
    """
    ids_name, candidate_tokens, field = parse_tensor_name(data_key)
    aos_names, _aos_shape_keys = detect_true_aos_names(hf, ids_name, candidate_tokens)

    raw = hf[data_key][()]
    raw = np.asarray(raw, dtype=object)
    decoded = np.array(
        [_decode_text_value(v) for v in np.ravel(raw)], dtype=object
    ).reshape(raw.shape)

    target_group.attrs["data_key"] = data_key
    target_group.attrs["aos_names"] = aos_names
    target_group.attrs["field"] = field
    target_group.attrs["is_text"] = True
    target_group.attrs["shape"] = list(decoded.shape)
    target_group.attrs["values"] = json.dumps(
        [str(v) for v in np.ravel(decoded)]
    )


def read_filled_paths_from_master(
    master_path: "str | Path", ids_filter: Optional[List[str]] = None
) -> Dict[str, List[str]]:
    """Chemins remplis par IDS résolu, depuis ``master.h5``.

    Inclut les datasets texte (``name``, ``identifier``, ...) : le store
    Zarr n'en contient pas, mais ``list_filled_paths`` doit les renvoyer
    comme l'Access Layer. Les datasets auxiliaires ``*_SHAPE`` /
    ``*_AOS_SHAPE`` sont exclus. Les chemins sont renvoyés sans ``[]`` et
    avec des ``/`` (format ``list_filled_paths`` d'IMAS-Python).
    """
    filled: Dict[str, List[str]] = {}
    with h5py.File(master_path, "r") as hf:
        for ids_name in hf.keys():
            if ids_filter is not None and ids_name not in ids_filter:
                continue
            try:
                grp = hf[ids_name]
            except Exception:
                continue
            if not isinstance(grp, h5py.Group):
                continue
            paths: List[str] = []
            grp.visititems(
                lambda rel, obj: paths.append("/".join(
                    p[:-2] if p.endswith("[]") else p for p in rel.split("&")
                ))
                if isinstance(obj, h5py.Dataset)
                and not rel.endswith("_AOS_SHAPE")
                and not rel.endswith("_SHAPE")
                else None
            )
            if paths:
                filled[ids_name] = sorted(set(paths))
    return filled


def _backfill_filled_paths(root, store_key: str, uri: str) -> None:
    """Complète l'attr ``filled_paths`` d'un store déjà sérialisé (best-effort)."""
    if "filled_paths" in root[store_key].attrs:
        return
    try:
        master_file = parse_imas_hdf5_uri(uri) / "master.h5"
        filled = read_filled_paths_from_master(master_file)
    except Exception:
        return
    if filled:
        root[store_key].attrs["filled_paths"] = json.dumps(filled)

def _convert_dataset_to_zarr_csr(
    hf: h5py.File,
    data_key: str,
    target_group: zarr.Group,
    compressor,
    chunk_size_0: int = 8192,
) -> None:
    """Convertit un dataset HDF5 IMAS (0 à N AoS imbriqués) en groupe Zarr CSR."""
    ids_name, candidate_tokens, field = parse_tensor_name(data_key)
    aos_names, aos_shape_keys = detect_true_aos_names(hf, ids_name, candidate_tokens)

    # h5py interdit le slicing '[]' sur les datasets scalaires 0-dim.
    raw_data = hf[data_key][()] if hf[data_key].ndim == 0 else hf[data_key][:]
    aos_shapes = [np.asarray(hf[k][:], dtype=np.int64) for k in aos_shape_keys]

    f_shape_key = f"{data_key}_SHAPE"
    f_shape = np.asarray(hf[f_shape_key][:], dtype=np.int64) if f_shape_key in hf else None

    n_levels = len(aos_names)
    # children_counts[L] : nombre d'enfants (éléments du niveau L+1, ou longueurs
    # de feuilles pour le dernier niveau) par élément du niveau L, ordre row-major.
    children_counts: List[List[int]] = [[] for _ in range(n_levels)]
    valid_slices: List[np.ndarray] = []
    leaf_shapes: List[Tuple[int, ...]] = []

    def walk(level: int, index_prefix: Tuple[int, ...]) -> None:
        if level == n_levels:
            if f_shape is not None:
                dims = tuple(int(x) for x in np.ravel(f_shape[index_prefix]))
                # Ne pas sauter les feuilles vides : un offset par élément
                # du dernier AoS doit toujours exister (taille 0 incluse).
                sl = raw_data[index_prefix + tuple(slice(0, d) for d in dims)]
                children_counts[-1].append(sl.shape[0])
                leaf_shapes.append(dims)
            else:
                # 1 tenseur fixe par feuille (slicing de toutes les dimensions restantes)
                n_leaf_dims = raw_data.ndim - n_levels
                if n_leaf_dims == 0:
                    sl = np.array(raw_data[index_prefix], copy=True)
                    children_counts[-1].append(1)
                else:
                    sl = raw_data[index_prefix + (slice(None),) * n_leaf_dims]
                    children_counts[-1].append(sl.shape[0])
            valid_slices.append(sl)
            return

        if level == 0:
            arr0 = aos_shapes[0]
            count = int(arr0.ravel()[0]) if arr0.size == 1 else len(arr0)
        else:
            count = int(np.asarray(aos_shapes[level][index_prefix]).ravel()[0])
            # Ce compte appartient au niveau parent (level-1).
            children_counts[level - 1].append(count)
        # `AOS_SHAPE` dit combien d'éléments le parent *devrait* avoir ;
        # le dataset ne stocke que le maximum des parents remplis
        # (ex. grids_ggd : parent 2 déclare 13857 objets, l'axe n'en
        # tient que 7229). Ne jamais marcher au-delà de l'axe stocké.
        count = min(count, raw_data.shape[level])

        for idx in range(count):
            walk(level + 1, index_prefix + (idx,))

    if n_levels == 0:
        if raw_data.ndim == 0:
            # Dataset scalaire 0-dim (ex: ids_properties&homogeneous_time).
            values = np.asarray(raw_data).reshape((1,)).copy()
        elif f_shape is not None:
            dims = tuple(int(x) for x in np.ravel(f_shape))
            if any(d <= 0 for d in dims):
                values = np.empty(dims, dtype=raw_data.dtype)
            else:
                values = np.ascontiguousarray(raw_data[tuple(slice(0, d) for d in dims)])
        else:
            values = np.ascontiguousarray(raw_data)
        offsets_dict: Dict[str, np.ndarray] = {}
        ragged_leaf = False
        leaf_offsets = None
        leaf_shapes_arr = None
    else:
        walk(0, ())
        # Feuilles "ragged" : *_SHAPE varie sur une dimension de feuille
        # autre que la première (ex: intensity_spectrum&data, 2594x1024
        # puis 2594x512 selon channel). np.concatenate(axis=0) y échoue.
        # On aplatit alors chaque feuille et on stocke ses dimensions :
        # offsets_<dernier AoS> compte les feuilles (1 par élément), pas
        # les lignes, et leaf_offsets/leaf_shapes localisent chaque feuille.
        ragged_leaf = (
            f_shape is not None
            and bool(valid_slices)
            and any(s != leaf_shapes[0] for s in leaf_shapes[1:])
        )
        leaf_offsets: Optional[np.ndarray] = None
        leaf_shapes_arr: Optional[np.ndarray] = None
        if valid_slices:
            if valid_slices[0].ndim == 0:
                # Feuille scalaire : une valeur par élément d'AoS.
                values = np.ascontiguousarray(np.stack(valid_slices, axis=0))
            elif ragged_leaf:
                values = np.ascontiguousarray(
                    np.concatenate([np.ravel(sl) for sl in valid_slices], axis=0)
                )
                sizes = np.asarray(
                    [int(np.prod(s, dtype=np.int64)) if s else 1 for s in leaf_shapes],
                    dtype=np.int64,
                )
                leaf_offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
                leaf_offsets[1:] = np.cumsum(sizes)
                leaf_shapes_arr = np.asarray(leaf_shapes, dtype=np.int64)
            else:
                values = np.ascontiguousarray(np.concatenate(valid_slices, axis=0))
        else:
            trailing = raw_data.shape[n_levels:]
            values = np.empty((0,) + trailing, dtype=raw_data.dtype)

        offsets_dict = {}
        for level, name in enumerate(aos_names):
            if ragged_leaf and level == n_levels - 1:
                arr = np.ones(len(valid_slices), dtype=np.int64)
            else:
                arr = np.asarray(children_counts[level], dtype=np.int64)
            off = np.zeros(len(arr) + 1, dtype=np.int64)
            off[1:] = np.cumsum(arr)
            offsets_dict[name] = off

    # Écriture Zarr
    target_group.attrs["data_key"] = data_key
    target_group.attrs["aos_names"] = aos_names
    target_group.attrs["field"] = field
    target_group.attrs["has_var_leaf"] = f_shape is not None
    target_group.attrs["ragged_leaf"] = ragged_leaf

    if leaf_offsets is not None:
        target_group.create_dataset(
            "leaf_offsets", data=leaf_offsets, chunks=(max(1, len(leaf_offsets)),), compressor=compressor
        )
        target_group.create_dataset(
            "leaf_shapes", data=leaf_shapes_arr, chunks=(max(1, len(leaf_shapes_arr)),) + leaf_shapes_arr.shape[1:], compressor=compressor
        )

    for name, off in offsets_dict.items():
        target_group.create_dataset(
            f"offsets_{name}",
            data=off,
            chunks=(max(1, len(off)),),
            compressor=compressor,
        )

    if values.ndim == 0:
        values = values.reshape((1,))
    c0 = min(chunk_size_0, max(1, values.shape[0]))
    chunks = (c0,) + values.shape[1:] if values.ndim > 0 else ()
    target_group.create_dataset("values", data=values, chunks=chunks, compressor=compressor)


def resolve_ids_name(ids_name: str, occurrence: int = 0) -> str:
    """
    Traduit (nom de base, occurrence) en nom de groupe IDS du master.h5.

    Ex: ('magnetics', 0) -> 'magnetics', ('magnetics', 1) -> 'magnetics_1'.
    Un suffixe '_N' présent dans ids_name est ignoré : l'occurrence fait foi.
    """
    if occurrence < 0:
        raise ValueError(f"Occurrence négative : {occurrence}")
    parts = ids_name.rsplit("_", 1)
    base = parts[0] if len(parts) == 2 and parts[1].isdigit() else ids_name
    return base if occurrence == 0 else f"{base}_{occurrence}"


def serialize_uris_to_zarr(
    uris: List[str],
    zarr_root_path: str,
    ids_filter: Optional[List[str]] = None,
    tensor_filter: Optional[List[str]] = None,
    chunk_size_0: int = 8192,
    ids_by_uri: Optional[Dict[str, Optional[List[str]]]] = None,
    force: bool = False,
    additive: bool = False,
    max_cache_bytes: Optional[int] = None,
) -> Dict[str, str]:
    """
    Parcourt une liste d'URIs IMAS HDF5 (master.h5 + liens externes relatifs),
    et sérialise leurs tenseurs dans un store Zarr unique au format CSR.

    Args:
        uris: Liste d'URIs du type 'imas:hdf5?path=/chemin/vers/master'
        zarr_root_path: Dossier de sortie du store Zarr (ex: '/scratch/imas_cache.zarr')
        ids_filter: Optionnel, liste des groupes IDS à sérialiser pour toutes les URIs
            (ex: ['magnetics', 'camera_visible']). Ignoré pour une URI présente dans
            ids_by_uri.
        tensor_filter: Optionnel, liste exacte des tenseurs à sérialiser (ex: ['magnetics/flux_loop[]&flux&data'])
        ids_by_uri: Optionnel, filtre par URI : {uri: ['magnetics', ...]} ou
            {uri: None} pour tout sérialiser. Prend le pas sur ids_filter.
        force: Si False (défaut), une URI déjà sérialisée dans le store avec le
            même filtre d'IDS est ignorée (sérialisation préalable idempotente).
            Passer True pour (re)sérialiser.
        additive: Si True, ne supprime jamais le groupe shot existant et
            complète le filtre d'IDS par union (utilisé par la sérialisation
            à la demande). Si False (défaut), un filtre différent supprime le
            groupe avant ré-sérialisation.
        max_cache_bytes: Optionnel, limite totale du store Zarr ; au-delà,
            les groupes shot les moins récemment utilisés sont évictés
            (l'URI en cours est protégée).
    """
    compressor = Blosc(cname="lz4", clevel=5, shuffle=Blosc.BITSHUFFLE)
    root = zarr.open_group(zarr_root_path, mode="a")
    uri_map: Dict[str, str] = {}

    for uri in uris:
        master_dir = parse_imas_hdf5_uri(uri)
        master_file = master_dir / "master.h5"
        if not master_file.exists():
            print(f"[WARN] Fichier introuvable, ignoré : {master_file}")
            continue

        effective_ids_filter = ids_by_uri.get(uri, ids_filter) if ids_by_uri is not None else ids_filter

        store_key = uri_to_store_key(uri)
        if additive and store_key in root:
            # Mode additif (sérialisation à la demande) : on complète sans
            # rien supprimer. Un filtre None (tout) absorbe l'existant.
            existing_filter = root[store_key].attrs.get("ids_filter", None)
            if effective_ids_filter is None or existing_filter is None:
                effective_ids_filter = None
            elif effective_ids_filter != existing_filter:
                effective_ids_filter = sorted(set(existing_filter) | set(effective_ids_filter))
            if existing_filter is None or effective_ids_filter == existing_filter:
                print(f"[SKIP] {uri} déjà sérialisée dans {zarr_root_path} (même filtre d'IDS)")
                uri_map[uri] = store_key
                _backfill_dd_versions(root, store_key, uri)
                _backfill_filled_paths(root, store_key, uri)
                continue
        elif store_key in root and not force:
            existing = root[store_key].attrs.get("ids_filter", None)
            if existing == effective_ids_filter:
                print(f"[SKIP] {uri} déjà sérialisée dans {zarr_root_path} (même filtre d'IDS)")
                uri_map[uri] = store_key
                _backfill_dd_versions(root, store_key, uri)
                _backfill_filled_paths(root, store_key, uri)
                continue
            print(f"[WARN] {uri} déjà sérialisée avec un filtre différent ({existing}) : ré-sérialisation")
        if store_key in root and not additive:
            # Supprime l'ancien groupe : évite des tenseurs résiduels d'un filtre
            # précédent plus large, que create_group(overwrite=True) ne nettoie pas.
            del root[store_key]

        existed_before = store_key in root
        shot_group = root.require_group(store_key)
        # attrs posés seulement après succès : un échec ne doit pas faire
        # croire (via [SKIP] sur ids_filter égal) que l'IDS est complète.
        print(f"[SERIALIZE] {uri} -> {zarr_root_path}/{store_key}")

        # h5py suit automatiquement les liens externes relatifs depuis master.h5,
        # mais File.visititems() ne descend PAS dans ces liens : on parcourt donc
        # chaque groupe IDS séparément.
        n_serialized = 0
        n_text = 0
        created_groups: List[str] = []
        try:
            with h5py.File(master_file, "r") as hf:
                def _visit(rel_name: str, obj, ids_name: str) -> None:
                    nonlocal n_serialized, n_text
                    if not isinstance(obj, h5py.Dataset):
                        return
                    # Ignorer les datasets auxiliaires IMAS
                    if rel_name.endswith("_AOS_SHAPE") or rel_name.endswith("_SHAPE"):
                        return
                    if effective_ids_filter is not None and ids_name not in effective_ids_filter:
                        return
                    name = f"{ids_name}/{rel_name}"
                    if tensor_filter is not None and name not in tensor_filter:
                        return

                    # Chemin Zarr : on remplace '&' par '/' pour un nommage propre et sans ambiguïté
                    safe_name = name.replace("&", "__")
                    if obj.dtype.kind in ("O", "S", "U"):
                        # Datasets texte (name, identifier, ...) : non
                        # stockables par Zarr/Blosc, stockés en attr JSON
                        # sous `texts/<chemin>`.
                        text_group = shot_group.create_group(
                            f"texts/{safe_name}", overwrite=True
                        )
                        created_groups.append(f"texts/{safe_name}")
                        _convert_dataset_to_zarr_text(hf, name, text_group)
                        n_text += 1
                        return

                    created_groups.append(safe_name)
                    t_group = shot_group.create_group(safe_name, overwrite=True)
                    _convert_dataset_to_zarr_csr(hf, name, t_group, compressor, chunk_size_0)
                    n_serialized += 1

                for ids_name in hf.keys():
                    try:
                        grp = hf[ids_name]
                    except Exception:
                        continue
                    if not isinstance(grp, h5py.Group):
                        continue
                    grp.visititems(lambda rel, obj, _ids=ids_name: _visit(rel, obj, _ids))

                dd_versions = read_dd_versions_from_master(
                    master_file, effective_ids_filter
                )
                filled_paths = read_filled_paths_from_master(
                    master_file, effective_ids_filter
                )

        except Exception:
            # Nettoyage : ne laisser ni groupe shot partiel (nouveau) ni
            # tenseurs partiels d'un IDS additif, sinon le prochain appel
            # [SKIP] sur ids_filter égal servirait un cache incomplet.
            for safe_name in reversed(created_groups):
                try: del shot_group[safe_name]
                except Exception: pass
            if not existed_before:
                try: del root[store_key]
                except Exception: pass
            raise
        shot_group.attrs["uri"] = uri
        shot_group.attrs["ids_filter"] = effective_ids_filter
        # Version DD stockée par IDS (les datasets texte sont sous `texts/`).
        if dd_versions:
            existing = shot_group.attrs.get("dd_versions")
            merged = json.loads(existing) if existing else {}
            merged.update(dd_versions)
            shot_group.attrs["dd_versions"] = json.dumps(merged)
        # Chemins remplis par IDS résolu (texte inclus) pour list_filled_paths.
        if filled_paths:
            existing = shot_group.attrs.get("filled_paths")
            merged = json.loads(existing) if existing else {}
            merged.update(filled_paths)
            shot_group.attrs["filled_paths"] = json.dumps(merged)
        shot_group.attrs["last_accessed"] = time.time()
        uri_map[uri] = store_key
        print(f"[SERIALIZE] {store_key}: {n_serialized} tenseurs, {n_text} datasets texte")

    root.attrs["uri_map"] = uri_map
    print(f"[DONE] {len(uri_map)}/{len(uris)} URIs sérialisées dans {zarr_root_path}")
    if max_cache_bytes is not None:
        _evict_lru(zarr_root_path, max_cache_bytes, protected_uri=uris[-1] if uris else None)
    return uri_map


# =====================================================================
# 2. API DE LECTURE HAUTE PERFORMANCE
# =====================================================================

class AosView:
    """Vue lazy sur un tenseur AoS, partageant un tableau matérialisé unique.

    Créée par ``FastImasZarrReader.view()`` : le tableau ``values`` est lu
    une fois depuis Zarr et conservé ; les extractions ultérieures sont
    des tranches / ``reshape`` de ce tableau, sans copie (sauf les cas où
    plusieurs feuilles ragged doivent être fusionnées en un seul
    ``ndarray`` : concaténation ou padding, cf. ``to_array``).

    La sélection se fait en préfixe, dans l'ordre des AoS :
    ``view.select(channel=29).select(processed_line=2)`` (ou les deux
    d'un coup). ``select`` retourne une nouvelle ``AosView`` ; la vue
    d'origine est inchangée et réutilisable.
    """

    def __init__(
        self,
        data_key: str,
        values: np.ndarray,
        aos_names: List[str],
        offsets: List[np.ndarray],
        leaf_meta: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        _next_level: int = 0,
        _window: Tuple[int, int] = (0, 0),
        _selection: Tuple[Optional[int], ...] = (),
    ):
        self._data_key = data_key
        self._values = values
        self._aos_names = aos_names
        self._offsets = offsets
        self._leaf_meta = leaf_meta
        # _next_level : nombre de niveaux déjà fixés. _window : fenêtre
        # (lo, hi) en coordonnées globales du niveau _next_level
        # (hi exclusif, indice dans offsets[_next_level]).
        self._next_level = _next_level
        self._window = _window
        self._selection = _selection

    @property
    def data_key(self) -> str:
        return self._data_key

    @property
    def aos_names(self) -> List[str]:
        return list(self._aos_names)

    @property
    def selection(self) -> Dict[str, int]:
        return {
            name: idx
            for name, idx in zip(self._aos_names, self._selection)
            if idx is not None
        }

    def next_level_size(self) -> int:
        """Nombre d'éléments du prochain AoS à fixer (0 si tout est fixé).

        ``_window`` est déjà exprimé dans les coordonnées globales du
        niveau courant : la taille est ``window[1] - window[0]``.
        """
        if self._next_level >= len(self._aos_names):
            return 0
        return self._window[1] - self._window[0]

    def __repr__(self) -> str:
        return f"AosView({self._data_key!r}, selection={self.selection!r})"

    def select(self, **indices: int) -> "AosView":
        """Fixe le prochain niveau d'AoS (préfixe, dans l'ordre).

        Retourne une nouvelle vue ; celle-ci est inchangée.
        """
        if not indices:
            return self
        unknown = set(indices) - set(self._aos_names)
        if unknown:
            raise ValueError(
                f"Paramètres AoS inconnus {sorted(unknown)} pour '{self._data_key}' "
                f"(attendus : {self._aos_names})"
            )
        # Préfixe obligatoire : seuls les niveaux non encore fixés, sans
        # saut, peuvent être fixés (un niveau déjà fixé ne l'est pas deux fois).
        expected = self._aos_names[self._next_level : self._next_level + len(indices)]
        if set(indices) != set(expected):
            raise ValueError(
                f"Sélection '{sorted(indices)}' invalide pour '{self._data_key}' : "
                f"les prochains niveaux attendus sont {expected} "
                f"(préfixe obligatoire, dans l'ordre des AoS)"
            )
        window = self._window
        selection = list(self._selection)
        next_level = self._next_level
        for aos_name in expected:
            level = self._aos_names.index(aos_name)
            idx = indices[aos_name]
            if idx < 0 or idx >= (window[1] - window[0]):
                raise IndexError(
                    f"Indice {aos_name}={idx} hors limites pour '{self._data_key}' "
                    f"(taille : {window[1] - window[0]})"
                )
            global_idx = window[0] + idx
            off = self._offsets[level]
            window = (int(off[global_idx]), int(off[global_idx + 1]))
            selection.append(idx)
            next_level += 1
        return AosView(
            self._data_key,
            self._values,
            self._aos_names,
            self._offsets,
            self._leaf_meta,
            _next_level=next_level,
            _window=window,
            _selection=tuple(selection),
        )

    def _resolve_range(self) -> Tuple[int, int]:
        """Déplie les niveaux non fixés : borne finale dans l'unité du
        dernier niveau (lignes pour non-ragged, feuilles pour ragged)."""
        start, end = self._window
        for level in range(self._next_level, len(self._aos_names)):
            off = self._offsets[level]
            start, end = int(off[start]), int(off[end])
        return start, end

    def to_array(self, padding: bool = False):
        """Extrait la sélection courante.

        Sans copie : tranche ``values[start:end]`` (non-ragged) ou
        ``values[lo:hi].reshape(forme)`` par feuille (ragged). Plusieurs
        feuilles ragged hétérogènes renvoient une ``list[np.ndarray]`` de
        vues, sauf ``padding=True`` (empilement avec zéros, copie
        inévitable) ou formes uniformes (concaténation, copie inévitable).
        """
        if not self._aos_names:
            return self._values[:]
        start, end = self._resolve_range()
        if self._leaf_meta is not None:
            leaf_offsets, leaf_shapes = self._leaf_meta
            # Tranche 1D contiguë -> reshape sans copie.
            leaves = [
                self._values[leaf_offsets[i] : leaf_offsets[i + 1]].reshape(
                    tuple(int(x) for x in leaf_shapes[i])
                )
                for i in range(start, end)
            ]
            if len(leaves) == 1:
                return leaves[0]
            if padding:
                if not leaves:
                    if start < len(leaf_shapes):
                        return np.empty(
                            (0,) + tuple(int(x) for x in leaf_shapes[start]), dtype=self._values.dtype
                        )
                    return np.empty((0,), dtype=self._values.dtype)
                if len({leaf.ndim for leaf in leaves}) != 1:
                    raise ValueError(
                        f"padding=True impossible pour '{self._data_key}' : "
                        f"les feuilles sélectionnées n'ont pas toutes le même nombre de dimensions "
                        f"({sorted({leaf.ndim for leaf in leaves})})"
                    )
                max_shape = tuple(
                    max(leaf.shape[d] for leaf in leaves) for d in range(leaves[0].ndim)
                )
                padded = np.zeros((len(leaves),) + max_shape, dtype=self._values.dtype)
                for i, leaf in enumerate(leaves):
                    padded[(i,) + tuple(slice(0, d) for d in leaf.shape)] = leaf
                return padded
            if all(s.shape == leaves[0].shape for s in leaves):
                return np.concatenate(leaves, axis=0)
            return leaves
        return self._values[start:end]


class FastImasZarrReader:
    """
    Lecteur haute performance pour le cache Zarr CSR créé par serialize_uris_to_zarr.
    Met en cache les handles Zarr et les tableaux offsets_* en RAM pour un accès O(1).
    """

    def __init__(
        self,
        zarr_root_path: str,
        auto_serialize: bool = True,
        max_cache_bytes: Optional[int] = 1024 * 1024 * 1024,
    ):
        self.zarr_root_path = zarr_root_path
        self.auto_serialize = auto_serialize
        self.max_cache_bytes = max_cache_bytes
        try:
            self.root = zarr.open_group(zarr_root_path, mode="r")
        except Exception:
            # Store absent : la première lecture tentera la sérialisation à
            # la demande (auto_serialize). Sinon l'erreur de lecture suivante
            # (KeyError) lèvera explicitement.
            self.root = None  # type: ignore[assignment]
        self._group_cache: Dict[Tuple[str, str], Tuple[zarr.Array, List[str], List[np.ndarray]]] = {}
        self._last_touch: Dict[str, float] = {}

    def _open_root(self):
        """Ouvre (ou rouvre) le store en lecture ; None si toujours absent."""
        try:
            self.root = zarr.open_group(self.zarr_root_path, mode="r")
            return self.root
        except Exception:
            self.root = None
            return None

    def _touch(self, uri: str) -> None:
        """Met à jour la récence du groupe shot (LRU). Best-effort : jamais fatal.

        Au plus une écriture par seconde et par URI : une écriture d'attr à
        chaque lecture coûterait plus que la lecture Zarr elle-même, pour une
        résolution LRU largement suffisante.
        """
        now = time.time()
        if now - self._last_touch.get(uri, 0.0) < 1.0:
            return
        try:
            # Les attrs ne sont pas inscriptibles sur un handle ouvert en mode
            # 'r' : on rouvre le groupe shot en mode 'a' pour la mise à jour.
            root = zarr.open_group(self.zarr_root_path, mode="a")
            root[uri_to_store_key(uri)].attrs["last_accessed"] = now
            self._last_touch[uri] = now
        except Exception:
            pass

    def dd_versions(self, uri: str) -> Dict[str, str]:
        """Versions DD stockées par IDS (attr ``dd_versions`` du groupe shot).

        Dictionnaire vide si le store est absent ou l'attr pas encore
        enregistré (les lectures ne lèvent pas d'erreur : c'est au backend
        de décider quoi faire)."""
        if self.root is None:
            return {}
        try:
            raw = self.root[uri_to_store_key(uri)].attrs.get("dd_versions")
        except Exception:
            return {}
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return {}

    def filled_paths(self, uri: str) -> Dict[str, List[str]]:
        """Chemins remplis par IDS résolu (attr ``filled_paths`` du groupe shot).

        Dictionnaire vide si le store est absent ou l'attr pas encore
        enregistré (les lectures ne lèvent pas d'erreur : c'est au backend
        de décider quoi faire)."""
        if self.root is None:
            return {}
        try:
            raw = self.root[uri_to_store_key(uri)].attrs.get("filled_paths")
        except Exception:
            return {}
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return {}

    def read_text(
        self, uri: str, ids_name: str, name: str, occurrence: int = 0, **aos_indices
    ):
        """Lit un dataset texte (``name``, ``identifier``, ...) depuis ``texts/``.

        Retourne une ``str`` pour les feuilles 0D, un ``ndarray`` object
        (de chaînes) pour les feuilles ND, en appliquant les indices AoS
        (préfixe, dans l'ordre). Lève ``KeyError`` si le dataset n'est pas
        stocké (ex. store sérialisé avant la phase 4).
        """
        if self.root is None:
            raise KeyError(f"Texte '{name}' introuvable pour l'URI '{uri}' (store absent)")
        resolved = resolve_ids_name(ids_name, occurrence)
        group_path = (
            f"{uri_to_store_key(uri)}/texts/{resolved}/{name.replace('&', '__')}"
        )
        if group_path not in self.root:
            raise KeyError(f"Texte '{name}' introuvable pour l'URI '{uri}' (clé: {group_path})")
        grp = self.root[group_path]
        aos_names = list(grp.attrs["aos_names"])
        shape = list(grp.attrs["shape"])
        values = json.loads(grp.attrs["values"])
        arr = np.array(values, dtype=object).reshape(shape)
        if not aos_names:
            return arr[()] if arr.ndim == 0 else arr
        # indices AoS : on découpe les premières dims (dans l'ordre).
        sl = tuple(aos_indices[n] for n in aos_names)
        result = arr[sl]
        return result if isinstance(result, str) else result

    def _serialize_on_demand(self, uri: str, resolved_ids_name: str) -> None:
        """Sérialise uniquement l'IDS demandé, en mode additif, puis rouvre le store."""
        serialize_uris_to_zarr(
            [uri],
            self.zarr_root_path,
            ids_filter=[resolved_ids_name],
            additive=True,
            max_cache_bytes=self.max_cache_bytes,
        )
        self._group_cache.clear()
        self._open_root()

    def _load_tensor_meta(self, uri: str, data_key: str):
        key = (uri, data_key)
        if key not in self._group_cache:
            if self.root is None:
                raise KeyError(f"Tenseur '{data_key}' introuvable pour l'URI '{uri}' (store absent)")
            store_key = uri_to_store_key(uri)
            safe_name = data_key.replace("&", "__")
            group_path = f"{store_key}/{safe_name}"

            if group_path not in self.root:
                raise KeyError(f"Tenseur '{data_key}' introuvable pour l'URI '{uri}' (clé: {group_path})")

            grp = self.root[group_path]
            aos_names = list(grp.attrs["aos_names"])
            values = grp["values"]
            offsets = [grp[f"offsets_{n}"][:] for n in aos_names]
            ragged = bool(grp.attrs.get("ragged_leaf", False))
            leaf_meta = None
            if ragged:
                leaf_meta = (grp["leaf_offsets"][:], grp["leaf_shapes"][:])
            self._group_cache[key] = (values, aos_names, offsets, leaf_meta)

        return self._group_cache[key]

    def _resolve_tensor_meta(self, uri: str, ids_name: str, name: str, occurrence: int = 0):
        """Valide le nom, résout l'occurrence et charge les métadonnées
        (sérialisation à la demande si le tenseur est absent du store)."""
        if "/" in name:
            raise ValueError(
                f"Le nom de tenseur ne doit pas contenir de '/' (le nom de l'IDS est passé séparément) : {name}"
            )
        resolved_ids_name = resolve_ids_name(ids_name, occurrence)
        data_key = f"{resolved_ids_name}/{name}"
        try:
            meta = self._load_tensor_meta(uri, data_key)
        except KeyError as original_error:
            if not self.auto_serialize:
                raise
            # Erreur de sérialisation : la propager (chaînée à l'origine)
            # plutôt que de la masquer derrière un KeyError trompeur, qui
            # laissait croire qu'un store partiel était complet.
            self._serialize_on_demand(uri, resolved_ids_name)
            try:
                meta = self._load_tensor_meta(uri, data_key)
            except KeyError:
                # Sérialisation réussie mais tenseur absent : KeyError d'origine.
                raise original_error from None
        self._touch(uri)
        return data_key, meta

    def view(self, uri: str, ids_name: str, name: str, occurrence: int = 0) -> AosView:
        """Retourne une ``AosView`` sur le tenseur, tableau matérialisé
        une seule fois : les extractions ultérieures via ``select()`` /
        ``to_array()`` sont des vues sans copie (voir ``AosView``).
        Contrairement à ``read()``, l'intégralité de ``values`` est chargée
        en RAM dès cet appel.
        """
        data_key, (zarr_values, aos_names, offsets, leaf_meta) = self._resolve_tensor_meta(
            uri, ids_name, name, occurrence
        )
        window = (0, len(offsets[0]) - 1) if aos_names else (0, 0)
        return AosView(
            data_key,
            np.asarray(zarr_values[:]),
            aos_names,
            offsets,
            leaf_meta,
            _window=window,
        )

    def read(
        self, uri: str, ids_name: str, name: str, occurrence: int = 0, padding: bool = False, **aos_indices
    ):
        """
        Lit instantanément un tenseur (ou une tranche d'AoS) depuis le store Zarr.

        L'utilisateur fournit le nom de base de l'IDS, le nom du tenseur
        (chemin complet sous l'IDS, sans préfixe) et l'occurrence de l'IDS :
        occurrence=0 -> 'magnetics', occurrence=1 -> 'magnetics_1', etc.

        Exemples :
            reader.read(uri, "magnetics", "flux_loop[]&flux&data", flux_loop=4)
            reader.read(uri, "magnetics", "flux_loop[]&flux&data", occurrence=1, flux_loop=4)
            reader.read(uri, "calorimetry", "group[]&component[]&power&data", group=2, component=1)
            reader.read(uri, "calorimetry", "group[]&component[]&power&data", group=2)  # Tous les f de group[2]

        Retour : un ``numpy.ndarray`` pour les tenseurs non-ragged, et pour
        les tenseurs ragged quand une seule feuille est sélectionnée ou que
        les feuilles sélectionnées ont toutes la même forme. Sans ``padding``,
        une sélection de feuilles ragged de formes différentes renvoie une
        ``list[np.ndarray]`` (une feuille par élément du dernier AoS).
        Avec ``padding=True``, ces feuilles sont au contraire empilées dans
        un unique ``ndarray`` de forme ``(nb_feuilles, *forme_max)``, où
        ``forme_max`` est le maximum par dimension sur la sélection demandée
        et les zones manquantes sont remplies de zéros. ``padding`` est sans
        effet sur les tenseurs non-ragged (déjà un ``ndarray``) et sur une
        sélection d'une seule feuille.

        Les indices doivent former un préfixe des AoS, dans l'ordre
        (ex. ``processed_line`` sans ``channel`` est rejeté). Pour
        matérialiser le tableau une seule fois et extraire ensuite
        plusieurs fois sans copie, utiliser ``view()``.
        """
        return (
            self.view(uri, ids_name, name, occurrence=occurrence)
            .select(**aos_indices)
            .to_array(padding=padding)
        )


# =====================================================================
# EXEMPLE D'UTILISATION
# =====================================================================
if __name__ == "__main__":
    uris = [
        "imas:hdf5?path=/data/west/57000/1",
        "imas:hdf5?path=/data/west/57001/1",
    ]
    zarr_store = "/tmp/imas_cache.zarr"

    # 1. Sérialisation (une seule fois)
    serialize_uris_to_zarr(
        uris=uris,
        zarr_root_path=zarr_store,
        ids_filter=["magnetics"],  # Optionnel : tout prendre si None
    )

    # 2. Relecture ultra-rapide
    reader = FastImasZarrReader(zarr_store)
    flux_4 = reader.read(uris[0], "magnetics", "flux_loop[]&flux&data", flux_loop=4)
    print("Forme du signal flux_loop[4].flux&data :", flux_4.shape)
