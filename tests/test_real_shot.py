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
IDS_FILTER = ["magnetics", "magnetics_1", "calorimetry", "core_profiles", "hard_x_rays"]

# Tenseurs représentatifs (vérifiés sur le choc réel) :
#  1 AoS variable, 2 AoS variable, 1 AoS multi-dim, 0 AoS, sous-structure statique 'grid'.
# Tenseurs représentatifs (vérifiés sur le choc réel) : (ids_name, name) :
#  1 AoS variable, 2 AoS variable, 1 AoS multi-dim, 0 AoS, sous-structure statique 'grid'.
T_1AOS = ("magnetics", "flux_loop[]&flux&data")                  # (17, 17344)
T_2AOS = ("calorimetry", "group[]&component[]&power&data")      # (19, 6, 1792)
T_1AOS_2D = ("hard_x_rays", "channel[]&radiance&data")          # (38, 1040, 8)
T_0AOS = ("magnetics", "time")                                  # (17344,)
T_STATIC = ("core_profiles", "profiles_1d[]&grid&rho_tor")     # (1642, 101), 'grid' statique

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


def _aos_lengths(hf: h5py.File, tensor, level: int) -> np.ndarray:
    """Longueurs du niveau AoS `level` pour le tenseur `tensor` (brutes, sans '[]')."""
    key = _full_key(tensor)
    tokens = key.split("/", 1)[1].split("&")
    prefix = f"{key.split('/')[0]}/{'&'.join(tokens[: level + 1])}&AOS_SHAPE"
    return np.asarray(hf[prefix][:], dtype=np.int64)


def _leaf_dims(hf: h5py.File, tensor, prefix: tuple) -> tuple:
    key = _full_key(tensor)
    return tuple(int(x) for x in np.ravel(np.asarray(hf[f"{key}_SHAPE"][:], dtype=np.int64)[prefix]))


def _full_key(tensor) -> str:
    return f"{tensor[0]}/{tensor[1]}"


def reference_slice(hf: h5py.File, tensor, indices: tuple) -> np.ndarray:
    """Lecture h5py directe, sans padding : feuille variable via *_SHAPE."""
    key = _full_key(tensor)
    if f"{key}_SHAPE" in hf:
        dims = _leaf_dims(hf, tensor, indices)
        return np.ascontiguousarray(hf[key][indices + tuple(slice(0, d) for d in dims)])
    return np.ascontiguousarray(hf[key][indices + (slice(None),)])


def open_hf():
    return h5py.File(parse_imas_hdf5_uri(URI) / "master.h5", "r")


# ---------------------------------------------------------------------
# 1 AoS
# ---------------------------------------------------------------------

@pytest.mark.parametrize("idx", [0, 8, 16])
def test_one_aos_first_middle_last(reader, idx):
    with open_hf() as hf:
        expected = reference_slice(hf, T_1AOS, (idx,))
    got = reader.read(URI, *T_1AOS, flux_loop=idx)
    np.testing.assert_array_equal(got, expected)


def test_one_aos_partial(reader):
    """Sans indice : toutes les feuilles du tenseur, concaténées."""
    with open_hf() as hf:
        expected = np.concatenate(
            [reference_slice(hf, T_1AOS, (i,)) for i in range(int(_aos_lengths(hf, T_1AOS, 0).ravel()[0]))],
            axis=0,
        )
    got = reader.read(URI, *T_1AOS)
    np.testing.assert_array_equal(got, expected)


def test_one_aos_second_level_only(reader):
    """2 niveaux, seul le premier sélectionné : toutes les feuilles du sous-AoS."""
    with open_hf() as hf:
        expected = np.concatenate(
            [reference_slice(hf, T_2AOS, (3, j)) for j in range(int(np.asarray(_aos_lengths(hf, T_2AOS, 1)[3]).ravel()[0]))],
            axis=0,
        )
    got = reader.read(URI, *T_2AOS, group=3)
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------
# 2 AoS
# ---------------------------------------------------------------------

@pytest.mark.parametrize("indices", [(0, 0), (9, 2), (18, 5)])
def test_two_aos_first_middle_last(reader, indices):
    with open_hf() as hf:
        expected = reference_slice(hf, T_2AOS, indices)
    got = reader.read(URI, *T_2AOS, group=indices[0], component=indices[1])
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------
# Feuille multi-dim (1 AoS, *_SHAPE 2D)
# ---------------------------------------------------------------------

@pytest.mark.parametrize("idx", [0, 19, 37])
def test_one_aos_multidim_leaf(reader, idx):
    with open_hf() as hf:
        expected = reference_slice(hf, T_1AOS_2D, (idx,))
    got = reader.read(URI, *T_1AOS_2D, channel=idx)
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------
# 0 AoS et sous-structure statique
# ---------------------------------------------------------------------

def test_zero_aos(reader):
    with open_hf() as hf:
        expected = np.ascontiguousarray(hf[_full_key(T_0AOS)][:])
    np.testing.assert_array_equal(reader.read(URI, *T_0AOS), expected)


@pytest.mark.parametrize("idx", [0, 820, 1641])
def test_static_substructure_grid(reader, idx):
    """'grid' n'est pas un AoS : seul profiles_1d est indexable."""
    with open_hf() as hf:
        expected = reference_slice(hf, T_STATIC, (idx,))
    got = reader.read(URI, *T_STATIC, profiles_1d=idx)
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------
# Erreurs
# ---------------------------------------------------------------------

def test_index_error_out_of_bounds(reader):
    with pytest.raises(IndexError):
        reader.read(URI, *T_1AOS, flux_loop=17)


def test_index_error_negative(reader):
    with pytest.raises(IndexError):
        reader.read(URI, *T_1AOS, flux_loop=-1)


def test_index_error_second_level(reader):
    with pytest.raises(IndexError):
        reader.read(URI, *T_2AOS, group=0, component=6)


def test_key_error_unknown_tensor(reader):
    with pytest.raises(KeyError):
        reader.read(URI, "magnetics", "inexistant[]&field&data", inexistant=0)


def test_value_error_unknown_aos_param(reader):
    with pytest.raises(ValueError):
        reader.read(URI, *T_1AOS, mauvais=0)


def test_value_error_bad_uri(reader):
    with pytest.raises(ValueError):
        reader.read("http://example.com", *T_1AOS, flux_loop=0)
    with pytest.raises(ValueError):
        reader.read("imas:hdf5", *T_1AOS, flux_loop=0)


def test_value_error_slash_in_name(reader):
    with pytest.raises(ValueError):
        reader.read(URI, "magnetics", "flux_loop[]&flux&data/extra", flux_loop=0)


def test_value_error_negative_occurrence(reader):
    with pytest.raises(ValueError):
        reader.read(URI, "magnetics", "flux_loop[]&flux&data", occurrence=-1, flux_loop=0)


# ---------------------------------------------------------------------
# Occurrence (magnetics_1, equilibrium_1)
# ---------------------------------------------------------------------

@pytest.mark.parametrize("idx", [0, 21, 41])
def test_occurrence_one(reader, idx):
    """occurrence=1 -> magnetics_1/b_field_pol_probe[]&voltage&data (42, 1000000)."""
    tensor = ("magnetics", "b_field_pol_probe[]&voltage&data")
    with open_hf() as hf:
        expected = reference_slice(hf, ("magnetics_1", tensor[1]), (idx,))
    got = reader.read(URI, *tensor, occurrence=1, b_field_pol_probe=idx)
    np.testing.assert_array_equal(got, expected)


def test_occurrence_zero_explicit(reader):
    with open_hf() as hf:
        expected = reference_slice(hf, T_1AOS, (8,))
    got = reader.read(URI, *T_1AOS, occurrence=0, flux_loop=8)
    np.testing.assert_array_equal(got, expected)


def test_key_error_occurrence_not_serialized(reader):
    """occurrence=2 (magnetics_2) n'est pas dans IDS_FILTER du fixture principal."""
    with pytest.raises(KeyError):
        reader.read(URI, "magnetics", "b_field_pol_probe[]&voltage&data", occurrence=2, b_field_pol_probe=0)


# ---------------------------------------------------------------------
# Sérialisation préalable : idempotence et filtrage par URI
# ---------------------------------------------------------------------

def test_serialize_idempotent_same_filter(tmp_path):
    store = str(tmp_path / "cache.zarr")
    serialize_uris_to_zarr([URI], store, ids_filter=["magnetics"])
    import zarr

    before = zarr.open_group(store, mode="r")["3_54924_0_271e0bb5"].attrs.get("ids_filter")
    serialize_uris_to_zarr([URI], store, ids_filter=["magnetics"])
    after = zarr.open_group(store, mode="r")["3_54924_0_271e0bb5"].attrs.get("ids_filter")
    assert before == after == ["magnetics"]


def test_serialize_ids_by_uri(tmp_path):
    store = str(tmp_path / "cache.zarr")
    serialize_uris_to_zarr(
        [URI],
        store,
        ids_filter=["core_profiles"],  # doit être ignoré au profit du dict
        ids_by_uri={URI: ["magnetics"]},
    )
    reader2 = FastImasZarrReader(store)
    with open_hf() as hf:
        expected = reference_slice(hf, T_1AOS, (4,))
    np.testing.assert_array_equal(reader2.read(URI, *T_1AOS, flux_loop=4), expected)
    with pytest.raises(KeyError):
        reader2.read(URI, *T_STATIC, profiles_1d=0)


def test_serialize_force_overwrites_filter(tmp_path):
    store = str(tmp_path / "cache.zarr")
    serialize_uris_to_zarr([URI], store, ids_filter=["magnetics"])
    serialize_uris_to_zarr([URI], store, ids_filter=["calorimetry"], force=True)
    reader2 = FastImasZarrReader(store)
    with open_hf() as hf:
        expected = reference_slice(hf, T_2AOS, (0, 0))
    np.testing.assert_array_equal(reader2.read(URI, *T_2AOS, group=0, component=0), expected)
    with pytest.raises(KeyError):
        reader2.read(URI, *T_1AOS, flux_loop=0)


# ---------------------------------------------------------------------
# CLI : parsing du fichier d'URIs avec filtre '|'
# ---------------------------------------------------------------------

def test_read_uri_file_with_pipe_filter(tmp_path):
    from cli import read_uri_file

    f = tmp_path / "uris.txt"
    f.write_text(
        f"# commentaire\n{URI} | magnetics,calorimetry\n\n{URI}2\n",
        encoding="utf-8",
    )
    uris, ids_by_uri = read_uri_file(str(f))
    assert uris == [URI, f"{URI}2"]
    assert ids_by_uri == {URI: ["magnetics", "calorimetry"]}
