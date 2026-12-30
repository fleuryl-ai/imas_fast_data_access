"""Tests du backend Zarr (DBEntry.get) — store synthétique, DD 3.35.0.

Le store imite le format CSR de imas_zarr_cache.serialize_uris_to_zarr :
groupes ``<ids>/<chemin avec '__'>`` avec attrs ``data_key``/``aos_names``/
``ragged_leaf`` et datasets ``values``/``offsets_*`` (+ ``leaf_*``).

Les tenseurs testés existent dans la DD 3.35.0 (vérifié) :
  - magnetics/ids_properties&homogeneous_time            (scalaire, homogène)
  - magnetics/flux_loop[]&flux&data                     (1 AoS, 2 lignes/feuille)
  - spectrometer_visible/channel[]&grating_spectrometer&processed_line[]&radiance&data
        (2 AoS, feuilles ragged 1D)
"""

import numpy as np
import pytest
import zarr

import imas

from imas_zarr_backend import ZarrDBEntryImpl, install, is_installed, uninstall
from imas_zarr_cache import uri_to_store_key

URI = "imas:hdf5?path=/data/west/54924/0"
DD_VERSION = "3.35.0"


def _add_tensor(shot, data_key, aos_names, offsets, values, ragged=False,
                leaf_shapes=None):
    # `shot` est déjà le groupe du shot ; les tenseurs y sont créés
    # directement (comme serialize_uris_to_zarr).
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


@pytest.fixture()
def store(tmp_path):
    store = str(tmp_path / "cache.zarr")
    root = zarr.open_group(store, mode="w")
    shot = root.create_group(uri_to_store_key(URI))
    shot.attrs["uri"] = URI
    shot.attrs["ids_filter"] = ["magnetics", "spectrometer_visible"]
    # Version DD enregistrée (comme le fait serialize_uris_to_zarr).
    shot.attrs["dd_versions"] = '{"magnetics": "3.35.0", "spectrometer_visible": "3.35.0"}'

    # homogeneous_time (scalaire, sans AoS) : 1 = homogène pour les deux IDS.
    _add_tensor(shot, "magnetics/ids_properties&homogeneous_time", [], {}, [1])
    _add_tensor(shot, "spectrometer_visible/ids_properties&homogeneous_time", [], {}, [1])

    # magnetics/flux_loop[]&flux&data : 3 boucles, 2 valeurs par boucle.
    # `values` est aplati (offsets compte les valeurs, pas les lignes).
    _add_tensor(
        shot,
        "magnetics/flux_loop[]&flux&data",
        ["flux_loop"],
        {"flux_loop": [0, 2, 4, 6]},
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    # Timebase de flux/data : même offsets (flux_loop) ; valeurs temps.
    _add_tensor(
        shot,
        "magnetics/flux_loop[]&flux&time",
        ["flux_loop"],
        {"flux_loop": [0, 2, 4, 6]},
        [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    )
    # time global (homogène) de l'IDS.
    _add_tensor(shot, "magnetics/time", [], {}, [0.0, 1.0])
    # spectrometer_visible/.../radiance&data : channel[0] : (3,) et (2,) ;
    # channel[1] : (0,) et (1,). offsets_channel : cumsum des processed_line
    # par canal (2 + 2) ; offsets_processed_line : positions globales des
    # feuilles (1 par élément du dernier AoS).
    _add_tensor(
        shot,
        "spectrometer_visible/channel[]&grating_spectrometer&processed_line[]&radiance&data",
        ["channel", "processed_line"],
        {"channel": [0, 2, 4], "processed_line": [0, 1, 2, 3, 4]},
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ragged=True,
        leaf_shapes=[(3,), (2,), (0,), (1,)],
    )
    return store


@pytest.fixture()
def installed():
    install()
    yield
    uninstall()


@pytest.fixture()
def factory():
    return imas.IDSFactory(version=DD_VERSION)


def _get(store, ids_name, occurrence=0):
    return ZarrDBEntryImpl.from_uri(
        f"{URI};zarr_store={store}", "r", imas.IDSFactory(version=DD_VERSION)
    ).get(ids_name, occurrence, None, imas.IDSFactory(version=DD_VERSION).new(ids_name), False, None)


def test_read_dd_version_from_store(store):
    impl = ZarrDBEntryImpl.from_uri(
        f"{URI};zarr_store={store}", "r", imas.IDSFactory(version=DD_VERSION)
    )
    assert impl.read_dd_version("magnetics", 0) == DD_VERSION
    assert impl.read_dd_version("spectrometer_visible", 0) == DD_VERSION
    with pytest.raises(Exception):
        impl.read_dd_version("nonexistent_ids", 0)


def test_get_magnetics_single_aos(store):
    idc = _get(store, "magnetics")
    assert idc.ids_properties.homogeneous_time == 1
    assert len(idc.flux_loop) == 3
    np.testing.assert_array_equal(idc.flux_loop[0].flux.data, [1.0, 2.0])
    np.testing.assert_array_equal(idc.flux_loop[2].flux.data, [5.0, 6.0])


def test_get_ragged_two_aos(store):
    idc = _get(store, "spectrometer_visible")
    assert idc.ids_properties.homogeneous_time == 1
    assert len(idc.channel) == 2
    np.testing.assert_array_equal(
        idc.channel[0].grating_spectrometer.processed_line[0].radiance.data,
        [1.0, 2.0, 3.0],
    )
    np.testing.assert_array_equal(
        idc.channel[0].grating_spectrometer.processed_line[1].radiance.data, [4.0, 5.0]
    )
    # Feuille vide : forme (0,) conservée.
    assert idc.channel[1].grating_spectrometer.processed_line[0].radiance.data.shape == (0,)
    np.testing.assert_array_equal(
        idc.channel[1].grating_spectrometer.processed_line[1].radiance.data, [6.0]
    )


def test_get_via_dbentry_monkeypatch(store, installed, factory):
    # DBEntry avec URI zarr_store : doit passer par ZarrDBEntryImpl.
    with imas.DBEntry(f"{URI};zarr_store={store}", "r", dd_version=DD_VERSION) as db:
        assert isinstance(db._dbe_impl, ZarrDBEntryImpl)
        idc = db.get("magnetics")
    assert len(idc.flux_loop) == 3
    np.testing.assert_array_equal(idc.flux_loop[1].flux.data, [3.0, 4.0])


def test_monkeypatch_falls_back_for_plain_uri(installed, factory):
    # Sans zarr_store=, l'implémentation d'origine (imas-core) est choisie.
    from imas.backends.imas_core.db_entry_al import ALDBEntryImpl

    from imas.db_entry import DBEntry

    assert DBEntry._select_implementation(URI) is ALDBEntryImpl
    assert DBEntry._select_implementation(f"{URI};zarr_store=/tmp/x.zarr") is ZarrDBEntryImpl


def test_install_uninstall_roundtrip():
    assert not is_installed()
    install()
    assert is_installed()
    install()  # idempotent
    uninstall()
    assert not is_installed()
    uninstall()  # idempotent


def test_get_rejects_non_r_mode(store):
    with pytest.raises(ValueError):
        ZarrDBEntryImpl.from_uri(
            f"{URI};zarr_store={store}", "w", imas.IDSFactory(version=DD_VERSION)
        )


def test_get_lazy_and_slice_now_supported(store, installed):
    # lazy=True via DBEntry (qui crée la destination avec _lazy=True).
    # La lecture à la demande doit se faire avant la fermeture du DBEntry.
    with imas.DBEntry(f"{URI};zarr_store={store}", "r", dd_version=DD_VERSION) as db:
        dest = db.get("magnetics", lazy=True)
        assert len(dest.flux_loop) == 3  # taille résolue à la demande
        np.testing.assert_array_equal(dest.flux_loop[0].flux.data, [1.0, 2.0])
        np.testing.assert_array_equal(dest.flux_loop[2].flux.data, [5.0, 6.0])


def test_put_and_delete_not_supported(store):
    impl = ZarrDBEntryImpl.from_uri(
        f"{URI};zarr_store={store}", "r", imas.IDSFactory(version=DD_VERSION)
    )
    with pytest.raises(NotImplementedError):
        impl.put(imas.IDSFactory(version=DD_VERSION).new("magnetics"), 0, False)
    with pytest.raises(NotImplementedError):
        impl.delete_data("magnetics", 0)
