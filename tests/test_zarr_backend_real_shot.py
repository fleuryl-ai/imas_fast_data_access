"""Tests du backend Zarr sur le choc réel 54924 (sérialisation + comparaison).

Sérialise ``magnetics`` et ``spectrometer_visible`` dans un store Zarr
``tmp_path`` puis compare ``DBEntry.get()`` via le backend Zarr et via
imas-core (``dd_version="3.35.0"``).
"""

import numpy as np
import pytest

import imas

from imas_zarr_backend import install, uninstall
from imas_zarr_cache import (
    parse_imas_hdf5_uri,
    serialize_uris_to_zarr,
)

URI = "imas:hdf5?path=/afs/eufus.eu/user/g/g2lfleur/public/imasdb/west/3/54924/0"
DD_VERSION = "3.35.0"

pytestmark = pytest.mark.skipif(
    not (parse_imas_hdf5_uri(URI) / "master.h5").exists(),
    reason="Choc 54924 absent sur cette machine",
)


@pytest.fixture()
def zarr_store(tmp_path):
    store = str(tmp_path / "cache.zarr")
    serialize_uris_to_zarr(
        [URI],
        store,
        ids_filter=["magnetics", "spectrometer_visible"],
        force=True,
    )
    return store


@pytest.fixture()
def installed():
    install()
    yield
    uninstall()


def test_real_shot_magnetics_matches_imas_core(zarr_store, installed):
    with imas.DBEntry(f"{URI};zarr_store={zarr_store}", "r", dd_version=DD_VERSION) as db:
        zarr_ids = db.get("magnetics")
    with imas.DBEntry(URI, "r", dd_version=DD_VERSION) as db:
        core_ids = db.get("magnetics")

    assert len(zarr_ids.flux_loop) == len(core_ids.flux_loop)
    np.testing.assert_array_equal(
        zarr_ids.flux_loop[4].flux.data, core_ids.flux_loop[4].flux.data
    )
    assert zarr_ids.ids_properties.homogeneous_time == core_ids.ids_properties.homogeneous_time


def test_real_shot_spectrometer_visible_matches_imas_core(zarr_store, installed):
    with imas.DBEntry(f"{URI};zarr_store={zarr_store}", "r", dd_version=DD_VERSION) as db:
        zarr_ids = db.get("spectrometer_visible")
    with imas.DBEntry(URI, "r", dd_version=DD_VERSION) as db:
        core_ids = db.get("spectrometer_visible")

    assert len(zarr_ids.channel) == len(core_ids.channel) == 238
    # Les compteurs de processed_line varient par canal (channel[0] : 1,
    # channel[29] : 24) : on compare Zarr vs imas-core plutôt qu'à une
    # valeur codée en dur.
    assert len(zarr_ids.channel[0].grating_spectrometer.processed_line) == 1
    assert len(
        zarr_ids.channel[29].grating_spectrometer.processed_line
    ) == len(core_ids.channel[29].grating_spectrometer.processed_line)
    np.testing.assert_array_equal(
        zarr_ids.channel[29].grating_spectrometer.processed_line[2].radiance.data,
        core_ids.channel[29].grating_spectrometer.processed_line[2].radiance.data,
    )
    # feuille vide (processed_line=0) sur les premiers canaux
    assert (
        zarr_ids.channel[0].grating_spectrometer.processed_line[0].radiance.data.shape == (0,)
    )
    np.testing.assert_array_equal(
        zarr_ids.channel[233].grating_spectrometer.processed_line[0].radiance.data,
        core_ids.channel[233].grating_spectrometer.processed_line[0].radiance.data,
    )


def test_real_shot_lazy_matches_imas_core(zarr_store, installed):
    with imas.DBEntry(f"{URI};zarr_store={zarr_store}", "r", dd_version=DD_VERSION) as db:
        zarr_ids = db.get("magnetics", lazy=True)
        assert len(zarr_ids.flux_loop) > 4
        zarr_value = zarr_ids.flux_loop[4].flux.data
    with imas.DBEntry(URI, "r", dd_version=DD_VERSION) as db:
        core_ids = db.get("magnetics")
    np.testing.assert_array_equal(zarr_value, core_ids.flux_loop[4].flux.data)


def test_real_shot_get_slice_matches_imas_core(zarr_store, installed):
    from imas.ids_defs import PREVIOUS_INTERP

    with imas.DBEntry(f"{URI};zarr_store={zarr_store}", "r", dd_version=DD_VERSION) as db:
        zarr_ids = db.get_slice("magnetics", 370.0, PREVIOUS_INTERP)
    with imas.DBEntry(URI, "r", dd_version=DD_VERSION) as db:
        core_ids = db.get_slice("magnetics", 370.0, PREVIOUS_INTERP)
    assert zarr_ids.flux_loop[4].flux.data.shape == (1,)
    np.testing.assert_array_equal(zarr_ids.flux_loop[4].flux.data, core_ids.flux_loop[4].flux.data)


def test_real_shot_dd_conversion_3_35_to_3_39(zarr_store, installed):
    """Conversion de version (nbc_map) : store DD 3.35.0 -> destination 3.39.0."""
    with imas.DBEntry(
        f"{URI};zarr_store={zarr_store}", "r", dd_version="3.39.0"
    ) as db:
        zarr_ids = db.get("magnetics", autoconvert=True)
    with imas.DBEntry(URI, "r", dd_version="3.39.0") as db:
        core_ids = db.get("magnetics", autoconvert=True)
    assert zarr_ids.metadata.name == "magnetics"
    np.testing.assert_array_equal(
        zarr_ids.flux_loop[4].flux.data, core_ids.flux_loop[4].flux.data
    )
