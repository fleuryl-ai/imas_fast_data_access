"""Tests de l'option ``padding`` de FastImasZarrReader.read().

Store Zarr synthétique construit directement (même format que
``_convert_dataset_to_zarr_csr``) : pas de dépendance au choc réel.
"""

import numpy as np
import pytest
import zarr

from imas_zarr_cache import FastImasZarrReader, uri_to_store_key

URI = "imas:hdf5?path=/data/west/54924/0"
RAGGED = ("spectrometer_visible", "channel[]&grating_spectrometer&processed_line[]&radiance&data")
PLAIN = ("magnetics", "flux_loop[]&flux&data")


def _make_reader(tmp_path, data_key, aos_names, offsets, values, ragged, leaf_shapes=None):
    store = str(tmp_path / "cache.zarr")
    root = zarr.open_group(store, mode="w")
    safe_name = data_key.replace("&", "__")
    grp = root.create_group(f"{uri_to_store_key(URI)}/{safe_name}")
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
    # channel[0]: processed_line (2, 2) et (2, 1) ; channel[1]: (1, 3)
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


def test_padding_default_is_list_for_heterogeneous_leaves(ragged_reader):
    got = ragged_reader.read(URI, *RAGGED)
    assert isinstance(got, list)
    np.testing.assert_array_equal(got[0], [[1, 2], [3, 4]])
    np.testing.assert_array_equal(got[1], [[5], [6]])
    np.testing.assert_array_equal(got[2], [[7, 8, 9]])


def test_padding_true_stacks_and_zero_pads_all(ragged_reader):
    got = ragged_reader.read(URI, *RAGGED, padding=True)
    assert isinstance(got, np.ndarray)
    assert got.shape == (3, 2, 3)  # (nb_feuilles, max_dim0, max_dim1)
    expected = np.array(
        [
            [[1, 2, 0], [3, 4, 0]],
            [[5, 0, 0], [6, 0, 0]],
            [[7, 8, 9], [0, 0, 0]],
        ]
    )
    np.testing.assert_array_equal(got, expected)


def test_padding_true_max_shape_is_per_selection(ragged_reader):
    got = ragged_reader.read(URI, *RAGGED, channel=0, padding=True)
    # Seulement channel[0] : max (2, 2), pas la forme globale (2, 3).
    assert got.shape == (2, 2, 2)
    np.testing.assert_array_equal(got[1], [[5, 0], [6, 0]])


def test_padding_true_single_leaf_unchanged(ragged_reader):
    got = ragged_reader.read(URI, *RAGGED, channel=1, processed_line=0, padding=True)
    np.testing.assert_array_equal(got, [[7, 8, 9]])


def test_padding_no_effect_on_non_ragged(plain_reader):
    np.testing.assert_array_equal(
        plain_reader.read(URI, *PLAIN, padding=True),
        [[1, 2], [3, 4], [5, 6], [7, 8]],
    )
    np.testing.assert_array_equal(
        plain_reader.read(URI, *PLAIN, flux_loop=1, padding=True),
        [[5, 6], [7, 8]],
    )
