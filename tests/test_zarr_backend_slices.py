"""Tests de get_slice()/get_sample() du backend Zarr (store synthétique).

Store : même fixture que tests/test_zarr_backend.py, étendu avec
`flux_loop[]&flux&time` (timebase par boucle) et `magnetics/time` (global).
"""

import numpy as np
import pytest

import imas
from imas.backends.db_entry_impl import GetSampleParameters, GetSliceParameters
from imas.ids_defs import CLOSEST_INTERP, LINEAR_INTERP, PREVIOUS_INTERP

URI = "imas:hdf5?path=/data/west/54924/0"
DD_VERSION = "3.35.0"


@pytest.fixture()
def installed():
    from imas_zarr_backend import install, uninstall

    install()
    yield
    uninstall()


@pytest.fixture()
def store(tmp_path):
    import zarr

    from imas_zarr_cache import uri_to_store_key

    def _add_tensor(shot, data_key, aos_names, offsets, values, ragged=False,
                    leaf_shapes=None):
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
        return grp

    store = str(tmp_path / "cache.zarr")
    root = zarr.open_group(store, mode="w")
    shot = root.create_group(uri_to_store_key(URI))
    shot.attrs["uri"] = URI
    shot.attrs["ids_filter"] = ["magnetics"]
    shot.attrs["dd_versions"] = '{"magnetics": "3.35.0"}'
    _add_tensor(shot, "magnetics/ids_properties&homogeneous_time", [], {}, [1])
    _add_tensor(
        shot, "magnetics/flux_loop[]&flux&data", ["flux_loop"],
        {"flux_loop": [0, 2, 4, 6]}, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    _add_tensor(
        shot, "magnetics/flux_loop[]&flux&time", ["flux_loop"],
        {"flux_loop": [0, 2, 4, 6]}, [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    )
    _add_tensor(shot, "magnetics/time", [], {}, [0.0, 1.0])
    return store


def _get(store, ids_name, occurrence=0, parameters=None, lazy=False):
    from imas_zarr_backend import ZarrDBEntryImpl

    return ZarrDBEntryImpl.from_uri(
        f"{URI};zarr_store={store}", "r", imas.IDSFactory(version=DD_VERSION)
    ).get(
        ids_name, occurrence, parameters,
        imas.IDSFactory(version=DD_VERSION).new(ids_name), lazy, None,
    )


def test_get_slice_closest(store):
    idc = _get(store, "magnetics", parameters=GetSliceParameters(0.6, CLOSEST_INTERP))
    np.testing.assert_array_equal(idc.flux_loop[0].flux.data, [2.0])
    np.testing.assert_array_equal(idc.flux_loop[0].flux.time, [1.0])
    assert idc.flux_loop[0].flux.data.shape == (1,)


def test_get_slice_previous(store):
    idc = _get(store, "magnetics", parameters=GetSliceParameters(0.6, PREVIOUS_INTERP))
    np.testing.assert_array_equal(idc.flux_loop[0].flux.data, [1.0])
    np.testing.assert_array_equal(idc.flux_loop[0].flux.time, [0.0])


def test_get_slice_linear(store):
    idc = _get(store, "magnetics", parameters=GetSliceParameters(0.5, LINEAR_INTERP))
    np.testing.assert_array_equal(idc.flux_loop[0].flux.data, [1.5])
    np.testing.assert_array_equal(idc.flux_loop[0].flux.time, [0.5])


def test_get_slice_via_dbentry(store, installed):
    with imas.DBEntry(f"{URI};zarr_store={store}", "r", dd_version=DD_VERSION) as db:
        idc = db.get_slice("magnetics", 0.5, LINEAR_INTERP)
    np.testing.assert_array_equal(idc.flux_loop[1].flux.data, [3.5])
    np.testing.assert_array_equal(idc.flux_loop[1].flux.time, [0.5])


def test_get_sample_raw_range(store):
    idc = _get(store, "magnetics", parameters=GetSampleParameters(0.0, 0.0, None, None))
    np.testing.assert_array_equal(idc.flux_loop[0].flux.data, [1.0])
    idc = _get(store, "magnetics", parameters=GetSampleParameters(0.0, 1.0, None, None))
    np.testing.assert_array_equal(idc.flux_loop[0].flux.data, [1.0, 2.0])


def test_get_sample_grid_dtime_linear(store):
    idc = _get(
        store, "magnetics",
        parameters=GetSampleParameters(0.0, 1.0, 0.5, LINEAR_INTERP),
    )
    np.testing.assert_array_equal(idc.flux_loop[0].flux.data, [1.0, 1.5, 2.0])
    np.testing.assert_array_equal(idc.flux_loop[0].flux.time, [0.0, 0.5, 1.0])


def test_get_slice_lazy(store, installed):
    with imas.DBEntry(f"{URI};zarr_store={store}", "r", dd_version=DD_VERSION) as db:
        idc = db.get_slice("magnetics", 0.5, LINEAR_INTERP, lazy=True)
        assert len(idc.flux_loop) == 3
        np.testing.assert_array_equal(idc.flux_loop[0].flux.data, [1.5])
        np.testing.assert_array_equal(idc.flux_loop[0].flux.time, [0.5])


def test_get_sample_grid_explicit_array(store):
    idc = _get(
        store, "magnetics",
        parameters=GetSampleParameters(0.0, 0.0, np.array([0.25, 0.75]), PREVIOUS_INTERP),
    )
    np.testing.assert_array_equal(idc.flux_loop[2].flux.data, [5.0, 5.0])
