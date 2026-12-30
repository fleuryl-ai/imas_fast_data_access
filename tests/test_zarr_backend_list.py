"""Tests de list_all_occurrences / list_filled_paths du backend Zarr."""

import pytest

import imas

from imas_zarr_backend import ZarrDBEntryImpl, install, uninstall
from imas.exception import DataEntryException


@pytest.fixture()
def installed():
    install()
    yield
    uninstall()


def _write_store(tmp_path, filled_paths):
    import json

    import zarr

    from imas_zarr_cache import uri_to_store_key

    store = str(tmp_path / "cache.zarr")
    root = zarr.open_group(store, mode="w")
    shot = root.create_group(uri_to_store_key("imas:hdf5?path=/data/west/54924/0"))
    shot.attrs["filled_paths"] = json.dumps(filled_paths)
    shot.attrs["dd_versions"] = json.dumps(
        {name: "3.35.0" for name in filled_paths}
    )
    return store


def test_list_all_occurrences(tmp_path):
    store = _write_store(tmp_path, {
        "magnetics": ["time"],
        "magnetics_1": ["time"],
        "core_profiles": ["time"],
        "core_profiles_1": ["time"],
        "core_profiles_2": ["time"],
        "core_profiles_3": ["time"],
        "other_ids": ["time"],
    })
    impl = ZarrDBEntryImpl.from_uri(
        f"imas:hdf5?path=/data/west/54924/0;zarr_store={store}", "r",
        imas.IDSFactory(version="3.35.0"),
    )
    assert impl.list_all_occurrences("magnetics") == [0, 1]
    assert impl.list_all_occurrences("core_profiles") == [0, 1, 2, 3]
    assert impl.list_all_occurrences("unknown_ids") == []


def test_list_filled_paths(tmp_path):
    store = _write_store(tmp_path, {
        "magnetics": ["bpol_probe/area", "bpol_probe/name", "time"],
        "magnetics_1": ["time"],
    })
    impl = ZarrDBEntryImpl.from_uri(
        f"imas:hdf5?path=/data/west/54924/0;zarr_store={store}", "r",
        imas.IDSFactory(version="3.35.0"),
    )
    assert impl.list_filled_paths("magnetics", 0) == ["bpol_probe/area", "bpol_probe/name", "time"]
    assert impl.list_filled_paths("magnetics", 1) == ["time"]
    with pytest.raises(DataEntryException):
        impl.list_filled_paths("magnetics", 5)
    with pytest.raises(DataEntryException):
        impl.list_filled_paths("unknown_ids", 0)


def test_list_via_dbentry(tmp_path, installed):
    store = _write_store(tmp_path, {"magnetics": ["time"], "magnetics_1": ["time"]})
    with imas.DBEntry(
        f"imas:hdf5?path=/data/west/54924/0;zarr_store={store}", "r", dd_version="3.35.0"
    ) as db:
        assert db.list_all_occurrences("magnetics") == [0, 1]
        assert db.list_filled_paths("magnetics", 0) == ["time"]
