"""Tests des AoS temporels (core_profiles/profiles_1d) — store synthétique.

3 éléments : t = [0, 1, 2], `grid/rho_tor` = [0,1] / [10,11] / [20,21],
`electrons/density` = [100,101] / [200,201] / [300,301].
"""

import numpy as np
import pytest

import imas
import zarr

from imas.backends.db_entry_impl import GetSampleParameters, GetSliceParameters
from imas.ids_defs import CLOSEST_INTERP, LINEAR_INTERP, PREVIOUS_INTERP

from imas_zarr_backend import ZarrDBEntryImpl, install, uninstall
from imas_zarr_cache import uri_to_store_key

URI = "imas:hdf5?path=/data/west/54924/0"
DD_VERSION = "3.35.0"


def _add(shot, data_key, aos_names, offsets, values, ragged=False, leaf_shapes=None):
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


@pytest.fixture()
def store(tmp_path):
    store = str(tmp_path / "cache.zarr")
    root = zarr.open_group(store, mode="w")
    shot = root.create_group(uri_to_store_key(URI))
    shot.attrs["dd_versions"] = '{"core_profiles": "3.35.0"}'
    _add(shot, "core_profiles/ids_properties&homogeneous_time", [], {}, [0])
    # profiles_1d[]&time : 3 éléments, t = 0, 1, 2.
    _add(shot, "core_profiles/profiles_1d[]&time", ["profiles_1d"],
         {"profiles_1d": [0, 1, 2, 3]}, [0.0, 1.0, 2.0])
    _add(shot, "core_profiles/profiles_1d[]&grid&rho_tor", ["profiles_1d"],
         {"profiles_1d": [0, 2, 4, 6]}, [0.0, 1.0, 10.0, 11.0, 20.0, 21.0])
    _add(shot, "core_profiles/profiles_1d[]&electrons&density", ["profiles_1d"],
         {"profiles_1d": [0, 2, 4, 6]}, [100.0, 101.0, 200.0, 201.0, 300.0, 301.0])
    return store


@pytest.fixture()
def installed():
    install()
    yield
    uninstall()


def _get(store, parameters):
    return ZarrDBEntryImpl.from_uri(
        f"{URI};zarr_store={store}", "r", imas.IDSFactory(version=DD_VERSION)
    ).get(
        "core_profiles", 0, parameters,
        imas.IDSFactory(version=DD_VERSION).new("core_profiles"), False, None,
    )


def test_slice_previous(store):
    idc = _get(store, GetSliceParameters(1.5, PREVIOUS_INTERP))
    assert len(idc.profiles_1d) == 1
    assert idc.profiles_1d[0].time == 1.0
    np.testing.assert_array_equal(idc.profiles_1d[0].grid.rho_tor, [10.0, 11.0])
    np.testing.assert_array_equal(idc.profiles_1d[0].electrons.density, [200.0, 201.0])


def test_slice_closest(store):
    idc = _get(store, GetSliceParameters(1.6, CLOSEST_INTERP))
    assert len(idc.profiles_1d) == 1
    assert idc.profiles_1d[0].time == 2.0
    np.testing.assert_array_equal(idc.profiles_1d[0].grid.rho_tor, [20.0, 21.0])


def test_slice_linear(store):
    idc = _get(store, GetSliceParameters(0.5, LINEAR_INTERP))
    assert len(idc.profiles_1d) == 1
    assert idc.profiles_1d[0].time == 0.5
    np.testing.assert_array_equal(idc.profiles_1d[0].grid.rho_tor, [5.0, 6.0])
    np.testing.assert_array_equal(idc.profiles_1d[0].electrons.density, [150.0, 151.0])


def test_slice_linear_out_of_bounds(store):
    idc = _get(store, GetSliceParameters(99.0, LINEAR_INTERP))
    assert len(idc.profiles_1d) == 1
    assert idc.profiles_1d[0].time == 2.0
    np.testing.assert_array_equal(idc.profiles_1d[0].grid.rho_tor, [20.0, 21.0])


def test_sample_raw_range(store):
    idc = _get(store, GetSampleParameters(0.5, 1.5, None, None))
    assert len(idc.profiles_1d) == 1
    assert idc.profiles_1d[0].time == 1.0
    np.testing.assert_array_equal(idc.profiles_1d[0].grid.rho_tor, [10.0, 11.0])


def test_sample_grid_linear(store):
    idc = _get(store, GetSampleParameters(0.0, 2.0, 1.0, LINEAR_INTERP))
    assert len(idc.profiles_1d) == 3
    np.testing.assert_array_equal(idc.profiles_1d[0].grid.rho_tor, [0.0, 1.0])
    np.testing.assert_array_equal(idc.profiles_1d[1].grid.rho_tor, [10.0, 11.0])
    np.testing.assert_array_equal(idc.profiles_1d[2].grid.rho_tor, [20.0, 21.0])
    # Grille d'échantillonnage : `time` laissé à défaut (quirk ALCore).
    assert idc.profiles_1d[0].time == -9e+40


def test_sample_grid_linear_half(store):
    idc = _get(store, GetSampleParameters(0.0, 1.0, 0.5, LINEAR_INTERP))
    assert len(idc.profiles_1d) == 3
    np.testing.assert_array_equal(idc.profiles_1d[1].grid.rho_tor, [5.0, 6.0])


def test_slice_via_dbentry(store, installed):
    with imas.DBEntry(f"{URI};zarr_store={store}", "r", dd_version=DD_VERSION) as db:
        idc = db.get_slice("core_profiles", 0.5, LINEAR_INTERP)
    np.testing.assert_array_equal(idc.profiles_1d[0].grid.rho_tor, [5.0, 6.0])
    assert idc.profiles_1d[0].time == 0.5


def test_slice_lazy(store, installed):
    with imas.DBEntry(f"{URI};zarr_store={store}", "r", dd_version=DD_VERSION) as db:
        idc = db.get_slice("core_profiles", 0.5, LINEAR_INTERP, lazy=True)
        assert len(idc.profiles_1d) == 1
        np.testing.assert_array_equal(idc.profiles_1d[0].grid.rho_tor, [5.0, 6.0])
        assert idc.profiles_1d[0].time == 0.5


def test_get_full_still_works(store):
    idc = _get(store, None)
    assert len(idc.profiles_1d) == 3
    np.testing.assert_array_equal(idc.profiles_1d[2].grid.rho_tor, [20.0, 21.0])
