"""Tests de FastImasZarrReader.view() / AosView (vues sans copie).

Store Zarr synthétique, même format que tests/test_padding.py.
"""

import numpy as np
import pytest
import zarr

from imas_zarr_cache import FastImasZarrReader, uri_to_store_key

URI = "imas:hdf5?path=/data/west/54924/0"
RAGGED = ("spectrometer_visible", "channel[]&grating_spectrometer&processed_line[]&radiance&data")
PLAIN = ("magnetics", "flux_loop[]&flux&data")
NO_AOS = ("magnetics", "time")


def _make_reader(tmp_path, data_key, aos_names, offsets, values, ragged, leaf_shapes=None):
    # Nom unique par tenseur : plusieurs fixtures d'un même test partagent
    # le même tmp_path, un store commun s'écraserait.
    safe = "".join(c if c.isalnum() else "_" for c in data_key)[:40]
    store = str(tmp_path / f"cache_{safe}.zarr")
    root = zarr.open_group(store, mode="w")
    grp = root.create_group(f"{uri_to_store_key(URI)}/{data_key.replace('&', '__')}")
    grp.attrs["aos_names"] = list(aos_names)
    grp.attrs["ragged_leaf"] = ragged
    grp.create_dataset("values", data=np.asarray(values))
    for name, off in offsets.items():
        grp.create_dataset(f"offsets_{name}", data=np.asarray(off, dtype=np.int64))
    if ragged:
        leaf_offsets = np.zeros(len(leaf_shapes) + 1, dtype=np.int64)
        leaf_offsets[1:] = np.cumsum([int(np.prod(s)) if s else 1 for s in leaf_shapes])
        grp.create_dataset("leaf_offsets", data=leaf_offsets)
        grp.create_dataset("leaf_shapes", data=np.asarray(leaf_shapes, dtype=np.int64))
    return FastImasZarrReader(store, auto_serialize=False)


@pytest.fixture()
def ragged_reader(tmp_path):
    # channel[0]: (2, 2) et (2, 1) ; channel[1]: (1, 3)
    return _make_reader(
        tmp_path,
        f"{RAGGED[0]}/{RAGGED[1]}",
        ["channel", "processed_line"],
        {"channel": [0, 2, 3], "processed_line": [0, 1, 2, 3]},
        [1, 2, 3, 4, 5, 6, 7, 8, 9],
        ragged=True,
        leaf_shapes=[(2, 2), (2, 1), (1, 3)],
    )


@pytest.fixture()
def plain_reader(tmp_path):
    # Deux feuilles (2, 2) : values déjà concaténées axis=0.
    return _make_reader(
        tmp_path,
        f"{PLAIN[0]}/{PLAIN[1]}",
        ["flux_loop"],
        {"flux_loop": [0, 2, 4]},
        [[1, 2], [3, 4], [5, 6], [7, 8]],
        ragged=False,
    )


@pytest.fixture()
def no_aos_reader(tmp_path):
    return _make_reader(tmp_path, f"{NO_AOS[0]}/{NO_AOS[1]}", [], {}, [1, 2, 3], ragged=False)


def test_view_single_ragged_leaf_is_a_view(ragged_reader):
    view = ragged_reader.view(URI, *RAGGED)
    leaf = view.select(channel=1, processed_line=0).to_array()
    np.testing.assert_array_equal(leaf, [[7, 8, 9]])
    # Deux extractions de la même feuille partagent la même mémoire :
    # ce sont des vues du tableau matérialisé, pas des copies.
    assert np.shares_memory(leaf, view.select(channel=1, processed_line=0).to_array())


def test_view_partial_ragged_returns_list_of_views(ragged_reader):
    view = ragged_reader.view(URI, *RAGGED)
    leaves = view.select(channel=0).to_array()
    assert isinstance(leaves, list)
    np.testing.assert_array_equal(leaves[0], [[1, 2], [3, 4]])
    np.testing.assert_array_equal(leaves[1], [[5], [6]])
    assert np.shares_memory(leaves[0], view.select(channel=0, processed_line=0).to_array())


def test_view_non_ragged_slice_is_a_view(plain_reader):
    view = plain_reader.view(URI, *PLAIN)
    got = view.select(flux_loop=1).to_array()
    np.testing.assert_array_equal(got, [[5, 6], [7, 8]])
    assert np.shares_memory(got, view.to_array())


def test_select_chaining_is_immutable_and_equivalent(ragged_reader):
    view = ragged_reader.view(URI, *RAGGED)
    chained = view.select(channel=0).select(processed_line=1).to_array()
    combined = view.select(channel=0, processed_line=1).to_array()
    np.testing.assert_array_equal(chained, [[5], [6]])
    np.testing.assert_array_equal(chained, combined)
    assert view.selection == {}  # la vue d'origine est inchangée
    assert view.select(channel=0).selection == {"channel": 0}


def test_view_padding_matches_read(ragged_reader):
    view = ragged_reader.view(URI, *RAGGED)
    np.testing.assert_array_equal(
        view.to_array(padding=True),
        ragged_reader.read(URI, *RAGGED, padding=True),
    )
    assert view.to_array(padding=True).shape == (3, 2, 3)


def test_read_delegates_to_view(ragged_reader, plain_reader):
    np.testing.assert_array_equal(
        ragged_reader.read(URI, *RAGGED, channel=0, processed_line=1),
        ragged_reader.view(URI, *RAGGED).select(channel=0, processed_line=1).to_array(),
    )
    np.testing.assert_array_equal(
        plain_reader.read(URI, *PLAIN, flux_loop=0),
        plain_reader.view(URI, *PLAIN).select(flux_loop=0).to_array(),
    )


def test_view_no_aos(no_aos_reader):
    np.testing.assert_array_equal(no_aos_reader.view(URI, *NO_AOS).to_array(), [1, 2, 3])
    with pytest.raises(ValueError):
        no_aos_reader.view(URI, *NO_AOS).select(flux_loop=0)


@pytest.mark.parametrize("kwargs", [{"processed_line": 0}, {"channel": 0, "processed_line": 0, "channel2": 0}])
def test_select_rejects_skipped_level_or_unknown(ragged_reader, kwargs):
    with pytest.raises(ValueError):
        ragged_reader.view(URI, *RAGGED).select(**kwargs)


@pytest.mark.parametrize("kwargs", [{"channel": 2}, {"channel": -1}, {"channel": 0, "processed_line": 2}])
def test_select_rejects_out_of_bounds(ragged_reader, kwargs):
    with pytest.raises(IndexError):
        ragged_reader.view(URI, *RAGGED).select(**kwargs)


def test_select_rejects_refixing_a_level(ragged_reader):
    with pytest.raises(ValueError):
        ragged_reader.view(URI, *RAGGED).select(channel=0).select(channel=1)


def test_read_rejects_skipped_level(ragged_reader):
    with pytest.raises(ValueError):
        ragged_reader.read(URI, *RAGGED, processed_line=0)
