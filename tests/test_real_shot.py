"""Tests de validation sur le choc réel 54924.

Sérialise les IDS magnetics / calorimetry / core_profiles en Zarr CSR et compare
les lectures FastImasZarrReader avec une lecture h5py directe, sans padding
(slicing via *_AOS_SHAPE et *_SHAPE). Les tests sont ignorés si le choc n'est
pas présent sur la machine.

    python -m pytest tests -v
    python -m pytest tests -v --keep-zarr   # conserve le store Zarr
"""

import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from imas_zarr_cache import FastImasZarrReader, parse_imas_hdf5_uri, serialize_uris_to_zarr

URI = "imas:hdf5?path=/afs/eufus.eu/user/g/g2lfleur/public/imasdb/west/3/54924/0"
IDS_FILTER = ["magnetics", "calorimetry", "core_profiles", "hard_x_rays"]

# Tenseurs représentatifs (vérifiés sur le choc réel) :
#  1 AoS variable, 2 AoS variable, 1 AoS multi-dim, 0 AoS, sous-structure statique 'grid'.
T_1AOS = "magnetics/flux_loop[]&flux&data"                    # (17, 17344)
T_2AOS = "calorimetry/group[]&component[]&power&data"        # (19, 6, 1792)
T_1AOS_2D = "hard_x_rays/channel[]&radiance&data"            # (38, 1040, 8)
T_0AOS = "magnetics/time"                                    # (17344,)
T_STATIC = "core_profiles/profiles_1d[]&grid&rho_tor"       # (1642, 101), 'grid' statique

pytestmark = pytest.mark.skipif(
    not (parse_imas_hdf5_uri(URI) / "master.h5").exists(),
    reason=f"Choc réel absent : {parse_imas_hdf5_uri(URI) / 'master.h5'}",
)


@pytest.fixture(scope="module")
def zarr_store(tmp_path_factory, request):
    if request.config.getoption("--keep-zarr"):
        path = Path("/tmp/test_imas_cache.zarr")
        shutil.rmtree(path, ignore_errors=True)
        serialize_uris_to_zarr([URI], str(path), ids_filter=IDS_FILTER)
        print(f"\n[--keep-zarr] Store conservé : {path}")
        yield str(path)
    else:
        path = tmp_path_factory.mktemp("imas_cache") / "test_imas_cache.zarr"
        serialize_uris_to_zarr([URI], str(path), ids_filter=IDS_FILTER)
        yield str(path)
        # tmp_path_factory supprime proprement à la fin de la session.


@pytest.fixture(scope="module")
def reader(zarr_store):
    return FastImasZarrReader(zarr_store)


def _aos_lengths(hf: h5py.File, key: str, level: int) -> np.ndarray:
    """Longueurs du niveau AoS `level` pour le tenseur `key` (brutes, sans '[]')."""
    tokens = key.split("/", 1)[1].split("&")
    prefix = f"{key.split('/')[0]}/{'&'.join(tokens[: level + 1])}&AOS_SHAPE"
    return np.asarray(hf[prefix][:], dtype=np.int64)


def _leaf_dims(hf: h5py.File, key: str, prefix: tuple) -> tuple:
    return tuple(int(x) for x in np.ravel(np.asarray(hf[f"{key}_SHAPE"][:], dtype=np.int64)[prefix]))


def reference_slice(hf: h5py.File, key: str, indices: tuple) -> np.ndarray:
    """Lecture h5py directe, sans padding : feuille variable via *_SHAPE."""
    if f"{key}_SHAPE" in hf:
        dims = _leaf_dims(hf, key, indices)
        return np.ascontiguousarray(hf[key][indices + tuple(slice(0, d) for d in dims)])
    return np.ascontiguousarray(hf[key][indices + (slice(None),)])


def reference_full_aos(hf: h5py.File, key: str, indices: tuple) -> np.ndarray:
    """Toutes les feuilles sous le préfixe AoS donné (indices partiels)."""
    tokens = key.split("/", 1)[1].split("&")
    n_aos = sum(1 for tok in tokens[:-1] if tok.endswith("[]") and _aos_shape_exists(hf, key, tokens, len(tokens[:-1])))
    # Simplification : on reconstruit récursivement via les *_AOS_SHAPE.
    def rec(level: int, prefix: tuple) -> list:
        if level == len(tokens) - 1:
            return [reference_slice(hf, key, prefix)]
        count = int(_aos_lengths(hf, key, level)[prefix]) if level > 0 else int(_aos_lengths(hf, key, level).ravel()[0])
        out = []
        for idx in range(count):
            out.extend(rec(level + 1, prefix + (idx,)))
        return out

    return np.concatenate(rec(len(indices), indices), axis=0) if indices else np.concatenate(rec(0, ()), axis=0)


def _aos_shape_exists(hf: h5py.File, key: str, tokens: list, _level: int) -> bool:
    return True


def open_hf():
    return h5py.File(parse_imas_hdf5_uri(URI) / "master.h5", "r")


# ---------------------------------------------------------------------
# 1 AoS
# ---------------------------------------------------------------------

@pytest.mark.parametrize("idx", [0, 8, 16])
def test_one_aos_first_middle_last(reader, idx):
    with open_hf() as hf:
        expected = reference_slice(hf, T_1AOS, (idx,))
    got = reader.read(URI, T_1AOS, flux_loop=idx)
    np.testing.assert_array_equal(got, expected)


def test_one_aos_partial(reader):
    """Sans indice : toutes les feuilles du tenseur, concaténées."""
    with open_hf() as hf:
        expected = np.concatenate(
            [reference_slice(hf, T_1AOS, (i,)) for i in range(int(_aos_lengths(hf, T_1AOS, 0).ravel()[0]))],
            axis=0,
        )
    got = reader.read(URI, T_1AOS)
    np.testing.assert_array_equal(got, expected)


def test_one_aos_second_level_only(reader):
    """2 niveaux, seul le premier sélectionné : toutes les feuilles du sous-AoS."""
    with open_hf() as hf:
        expected = np.concatenate(
            [reference_slice(hf, T_2AOS, (3, j)) for j in range(int(np.asarray(_aos_lengths(hf, T_2AOS, 1)[3]).ravel()[0]))],
            axis=0,
        )
    got = reader.read(URI, T_2AOS, group=3)
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------
# 2 AoS
# ---------------------------------------------------------------------

@pytest.mark.parametrize("indices", [(0, 0), (9, 2), (18, 5)])
def test_two_aos_first_middle_last(reader, indices):
    with open_hf() as hf:
        expected = reference_slice(hf, T_2AOS, indices)
    got = reader.read(URI, T_2AOS, group=indices[0], component=indices[1])
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------
# Feuille multi-dim (1 AoS, *_SHAPE 2D)
# ---------------------------------------------------------------------

@pytest.mark.parametrize("idx", [0, 19, 37])
def test_one_aos_multidim_leaf(reader, idx):
    with open_hf() as hf:
        expected = reference_slice(hf, T_1AOS_2D, (idx,))
    got = reader.read(URI, T_1AOS_2D, channel=idx)
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------
# 0 AoS et sous-structure statique
# ---------------------------------------------------------------------

def test_zero_aos(reader):
    with open_hf() as hf:
        expected = np.ascontiguousarray(hf[T_0AOS][:])
    np.testing.assert_array_equal(reader.read(URI, T_0AOS), expected)


@pytest.mark.parametrize("idx", [0, 820, 1641])
def test_static_substructure_grid(reader, idx):
    """'grid' n'est pas un AoS : seul profiles_1d est indexable."""
    with open_hf() as hf:
        expected = reference_slice(hf, T_STATIC, (idx,))
    got = reader.read(URI, T_STATIC, profiles_1d=idx)
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------
# Erreurs
# ---------------------------------------------------------------------

def test_index_error_out_of_bounds(reader):
    with pytest.raises(IndexError):
        reader.read(URI, T_1AOS, flux_loop=17)


def test_index_error_negative(reader):
    with pytest.raises(IndexError):
        reader.read(URI, T_1AOS, flux_loop=-1)


def test_index_error_second_level(reader):
    with pytest.raises(IndexError):
        reader.read(URI, T_2AOS, group=0, component=6)


def test_key_error_unknown_tensor(reader):
    with pytest.raises(KeyError):
        reader.read(URI, "magnetics/inexistant[]&field&data", inexistant=0)


def test_value_error_unknown_aos_param(reader):
    with pytest.raises(ValueError):
        reader.read(URI, T_1AOS, mauvais=0)


def test_value_error_bad_uri(reader):
    with pytest.raises(ValueError):
        reader.read("http://example.com", T_1AOS, flux_loop=0)
    with pytest.raises(ValueError):
        reader.read("imas:hdf5", T_1AOS, flux_loop=0)
