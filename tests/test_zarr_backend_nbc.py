"""Tests de la conversion de version DD (nbc_map) du backend Zarr.

Deux niveaux :
  1. `NBCPathMap` factice sur le store synthétique (renommage, absence,
     type_change) — vérifie le branchement `_resolve_path` / `_absolutize`.
  2. Conversion réelle 3.35.0 -> 3.39.0 sur le choc 54924 (cf.
     test_zarr_backend_real_shot.py, test séparé car lent).
"""

import numpy as np
import pytest

import imas

from imas_zarr_backend import ZarrDBEntryImpl
from imas_zarr_cache import uri_to_store_key


def _make_store(tmp_path, dd_versions='{"magnetics": "3.35.0"}'):
    import zarr

    store = str(tmp_path / "cache.zarr")
    root = zarr.open_group(store, mode="w")
    shot = root.create_group(uri_to_store_key("imas:hdf5?path=/data/west/54924/0"))
    shot.attrs["dd_versions"] = dd_versions

    def _add(data_key, aos_names, offsets, values, ragged=False, leaf_shapes=None):
        grp = shot.create_group(data_key.replace("&", "__"))
        grp.attrs["data_key"] = data_key
        grp.attrs["aos_names"] = list(aos_names)
        grp.attrs["field"] = data_key.rsplit("&", 1)[-1]
        grp.attrs["ragged_leaf"] = ragged
        grp.create_dataset("values", data=np.asarray(values))
        for name, off in offsets.items():
            grp.create_dataset(f"offsets_{name}", data=np.asarray(off, dtype=np.int64))
        if ragged:
            leaf_offsets = np.zeros(len(leaf_shapes) + 1, dtype=np.int64)
            leaf_offsets[1:] = np.cumsum([int(np.prod(s)) if s else 1 for s in leaf_shapes])
            grp.create_dataset("leaf_offsets", data=leaf_offsets)
            grp.create_dataset("leaf_shapes", data=np.asarray(leaf_shapes, dtype=np.int64))

    _add("magnetics/ids_properties&homogeneous_time", [], {}, [1])
    # Chemin stocké (version "ancienne") : flux_loop/flux/data.
    _add(
        "magnetics/flux_loop[]&flux&data", ["flux_loop"],
        {"flux_loop": [0, 2, 4, 6]}, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    _add(
        "magnetics/flux_loop[]&flux&time", ["flux_loop"],
        {"flux_loop": [0, 2, 4, 6]}, [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    )
    _add("magnetics/time", [], {}, [0.0, 1.0])
    return store


def _get(store, ids_name, destination, nbc_map):
    return ZarrDBEntryImpl.from_uri(
        f"imas:hdf5?path=/data/west/54924/0;zarr_store={store}", "r",
        imas.IDSFactory(version="3.35.0"),
    ).get(ids_name, 0, None, destination, False, nbc_map)


def test_nbc_rename_reads_stored_path(tmp_path):
    """`flux_loop/flux/data` (destination) -> `flux_loop/flux/data` (stocké) via ctxpath."""
    from imas.ids_convert import NBCPathMap

    store = _make_store(tmp_path)
    nbc = NBCPathMap()
    # Renommage fictif : la destination lit `flux_loop/flux/data`, le
    # store porte `flux_loop/flux/data` (même chemin, ctxpath relatif).
    # `path` = nom dans l'autre version, non None = élément présent.
    nbc["flux_loop/flux/data"] = ("flux_loop/flux/data", "", "flux/data")
    dest = imas.IDSFactory(version="3.35.0").new("magnetics")
    _get(store, "magnetics", dest, nbc)
    assert len(dest.flux_loop) == 3
    np.testing.assert_array_equal(dest.flux_loop[0].flux.data, [1.0, 2.0])


def test_nbc_missing_path_skipped(tmp_path):
    """`path is None` : le nœud n'est pas rempli (comme get_children)."""
    from imas.ids_convert import NBCPathMap

    store = _make_store(tmp_path)
    nbc = NBCPathMap()
    nbc["flux_loop/flux/data"] = (None, "", "")  # absent dans la version stockée
    dest = imas.IDSFactory(version="3.35.0").new("magnetics")
    _get(store, "magnetics", dest, nbc)
    assert len(dest.flux_loop) == 3  # AoS résolu via `flux/time` (encore présent)
    assert dest.flux_loop[0].flux.data.shape == (0,)  # non rempli


def test_nbc_type_change_skipped(tmp_path):
    """`type_change` : le nœud est ignoré (même choix que get_children)."""
    from imas.ids_convert import NBCPathMap

    store = _make_store(tmp_path)
    nbc = NBCPathMap()
    nbc.type_change["flux_loop/flux/data"] = None
    dest = imas.IDSFactory(version="3.35.0").new("magnetics")
    _get(store, "magnetics", dest, nbc)
    assert dest.flux_loop[0].flux.data.shape == (0,)


def test_nbc_no_map_unchanged(tmp_path):
    store = _make_store(tmp_path)
    dest = imas.IDSFactory(version="3.35.0").new("magnetics")
    _get(store, "magnetics", dest, None)
    np.testing.assert_array_equal(dest.flux_loop[2].flux.data, [5.0, 6.0])
